"""End-to-end: pipeline, determinism, concurrency and the HTTP API."""
import hashlib
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from bondengine.cli import main
from bondengine.engine import PricingEngine
from bondengine.instruments import BondSpec
from bondengine.daycount import DayCount
from bondengine.server import serve


def test_pipeline_end_to_end_and_deterministic(sample_dir, tmp_path):
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        assert main(["run", "--data", str(sample_dir), "--out", str(out), "--bench-bonds", "200"]) == 0
        report = json.loads((out / "report.json").read_text())
        assert all(report["checks"].values())
        digests.append(hashlib.sha256((out / "quote_results.csv").read_bytes()
                                      + (out / "eod_marks.csv").read_bytes()).hexdigest())
    assert digests[0] == digests[1], "pricing output must be bit-for-bit reproducible"


def test_duplicate_bond_ids_rejected():
    s = BondSpec("DUP", date(2024, 1, 1), date(2030, 1, 1), 0.05, 2, DayCount.THIRTY_360_US)
    with pytest.raises(ValueError, match="duplicate"):
        PricingEngine([s, s])


def test_settlement_date_respects_calendar(sample_dir):
    eng = PricingEngine.from_directory(sample_dir)
    # Thursday 24-Dec-2026, T+1 with 25-Dec holiday in INDIA calendar -> Monday 28-Dec.
    assert eng.settlement_date("IN-GSEC-7.18-2033", date(2026, 12, 24)) == date(2026, 12, 28)
    # Trade on a Saturday rolls to Monday first, then T+1.
    assert eng.settlement_date("IN-GSEC-7.18-2033", date(2026, 12, 5)) == date(2026, 12, 8)


def test_concurrent_pricing_is_consistent(sample_dir):
    eng = PricingEngine.from_directory(sample_dir)
    ids = sorted(eng.bond_ids)
    settle = date(2026, 12, 4)
    expected = {b: eng.from_yield(b, settle, 0.07) for b in ids}
    fresh = PricingEngine.from_directory(sample_dir)        # cold cache, contended
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda b: (b, fresh.from_yield(b, settle, 0.07)), ids * 50))
    assert all(a == expected[b] for b, a in results)


@pytest.fixture()
def api(sample_dir):
    httpd = serve(PricingEngine.from_directory(sample_dir), "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_api(api):
    with urllib.request.urlopen(api + "/health") as r:
        assert json.loads(r.read())["status"] == "ok"
    with urllib.request.urlopen(api + "/bonds/IN-GSEC-7.18-2033/cashflows") as r:
        assert len(json.loads(r.read())) == 20
    code, body = _post(api + "/analytics", {"bond_id": "IN-GSEC-7.18-2033", "settlement_date": "2026-12-04",
                                            "yield": 0.065})
    assert code == 200 and body["clean_price"] > 100 and "z_spread_bps" in body
    code, body2 = _post(api + "/analytics", {"bond_id": "IN-GSEC-7.18-2033", "settlement_date": "2026-12-04",
                                             "clean_price": body["clean_price"]})
    assert code == 200 and body2["yield_to_maturity"] == pytest.approx(0.065, abs=1e-13)


@pytest.mark.parametrize("body, code", [
    ({"bond_id": "NOPE", "settlement_date": "2026-12-04", "yield": 0.05}, 404),
    ({"bond_id": "IN-GSEC-7.18-2033", "settlement_date": "2026-12-04"}, 400),
    ({"bond_id": "IN-GSEC-7.18-2033", "settlement_date": "2040-01-01", "yield": 0.05}, 400),
    ({"bond_id": "IN-GSEC-7.18-2033", "settlement_date": "2026-12-04", "clean_price": -1}, 400),
    ({"bond_id": "IN-GSEC-7.18-2033", "settlement_date": "bad-date", "yield": 0.05}, 400),
    ({"bond_id": 7, "yield": 0.05}, 400),
])
def test_http_api_rejects_bad_requests(api, body, code):
    status, payload = _post(api + "/analytics", body)
    assert status == code and "error" in payload
