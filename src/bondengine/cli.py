"""Command-line entry point: ``python -m bondengine <command>``.

Commands
  run          end-to-end pipeline on a data directory (the `make run` target)
  price        one-off analytics for a bond from a yield or clean price
  cashflows    print a bond's cash-flow schedule
  bench        latency / throughput benchmark on a random bond universe
  serve        start the JSON HTTP API
  gen-sample   regenerate the deterministic quote tape and RFQ history
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from .benchmark import run_benchmark
from .datagen import synthetic_rfq_history, write_sample_quotes
from .demand import demand_aware_offer, fit_constant_elasticity
from .engine import PricingEngine, QuoteResult
from .market_data import load_quotes
from .pricing import yield_from_clean

SAMPLE_SEED = 20261204


def _print_table(rows: list[dict], cols: list[tuple[str, str, str]]) -> None:
    """cols: (key, header, format)."""
    rendered = [[format(r[k], f) if isinstance(r[k], float) else str(r[k]) for k, _, f in cols] for r in rows]
    widths = [max(len(h), *(len(x[i]) for x in rendered)) for i, (_, h, _) in enumerate(cols)]
    print("  ".join(h.ljust(w) for (_, h, _), w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for x in rendered:
        print("  ".join(v.rjust(w) if i else v.ljust(w) for i, (v, w) in enumerate(zip(x, widths))))


def cmd_run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = PricingEngine.from_directory(data)
    print(f"[1/6] loaded {len(engine.bond_ids)} term sheets, calendars={engine.calendars.names()}, "
          f"curve={'yes' if engine.curve else 'no'}")

    # -- market data -> analytics ------------------------------------------------
    quotes = load_quotes(data / "quotes.csv")
    results = engine.process_quotes(quotes)
    with open(out / "quote_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(QuoteResult.__dataclass_fields__))
        w.writeheader()
        w.writerows(r.to_dict() for r in results)
    status = Counter(r.status for r in results)
    reasons = Counter(r.reason.split(":")[0] for r in results if r.status == "REJECTED")
    print(f"[2/6] processed {len(results)} quotes: {dict(status)}; rejects by reason: {dict(reasons)}")

    # -- end-of-day marks ------------------------------------------------------------
    last: dict[str, QuoteResult] = {}
    for r in results:
        if r.status == "ACCEPTED":
            last[r.bond_id] = r
    eod = []
    for bond_id in sorted(last):
        r = last[bond_id]
        settle = date.fromisoformat(r.settlement_date)
        row = {"bond_id": bond_id, "settle": r.settlement_date, "clean": r.mid_clean, "accrued": r.accrued,
               "dirty": r.mid_dirty, "ytm_pct": r.mid_yield * 100, "mod_dur": r.modified_duration,
               "convexity": r.convexity, "dv01": r.dv01, "z_bps": r.z_spread_bps}
        if engine.curve is not None and engine.curve.applies_to(engine.spec(bond_id).currency, settle):
            row["curve_fair"] = engine.curve_price(bond_id, settle)
        else:
            row["curve_fair"] = math.nan
        eod.append(row)
    with open(out / "eod_marks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(eod[0]))
        w.writeheader()
        w.writerows(eod)
    print("[3/6] end-of-day marks (per 100 face):")
    _print_table(eod, [("bond_id", "bond", ""), ("settle", "settle", ""), ("clean", "clean", ".4f"),
                       ("accrued", "accrued", ".4f"), ("ytm_pct", "ytm%", ".4f"), ("mod_dur", "modDur", ".3f"),
                       ("convexity", "convex", ".2f"), ("dv01", "dv01", ".4f"), ("z_bps", "Z(bp)", ".1f")])

    # -- batch revaluation and invariant self-check ---------------------------------
    checks: dict[str, bool] = {}
    by_settle: dict[str, list[dict]] = {}
    for row in eod:
        by_settle.setdefault(row["settle"], []).append(row)
    max_diff = 0.0
    for settle_s, rows in by_settle.items():
        book = engine.batch([r["bond_id"] for r in rows], date.fromisoformat(settle_s))
        ys = book.yields_from_clean(np.array([r["clean"] for r in rows]))
        max_diff = max(max_diff, float(np.max(np.abs(ys * 100 - np.array([r["ytm_pct"] for r in rows])))))
    checks["batch_vs_scalar_yield_parity(<1e-9 %)"] = max_diff < 1e-9
    checks["clean == dirty - accrued"] = all(abs(r["dirty"] - r["accrued"] - r["clean"]) < 1e-9 for r in eod)
    rt = []
    for row in eod:
        v = engine.view(row["bond_id"], date.fromisoformat(row["settle"]))
        rt.append(abs(yield_from_clean(v, row["clean"]) * 100 - row["ytm_pct"]))
    checks["yield round-trip (<1e-10 %)"] = max(rt) < 1e-10
    checks["no accepted quote from a bad tick"] = all(
        r.status == "REJECTED" for r in results
        if any(q.seq == r.seq and q.source in ("BAD", "FATFINGER", "LATE", "STALE") for q in quotes))
    print(f"[4/6] batch revaluation + invariant self-check: "
          + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in checks.items()))

    # -- demand elasticity -------------------------------------------------------------
    demand = {}
    rfq_path = data / "rfq_history.csv"
    if rfq_path.exists():
        with open(rfq_path) as fh:
            rows = list(csv.DictReader(fh))
        bond_id = rows[0]["bond_id"]
        fit = fit_constant_elasticity([float(r["clean_price"]) for r in rows], [float(r["quantity_cr"]) for r in rows])
        fair = last[bond_id].mid_clean if bond_id in last else float(np.median([float(r["clean_price"]) for r in rows]))
        settle = date.fromisoformat(last[bond_id].settlement_date) if bond_id in last else None
        offer_qty = demand_aware_offer(fit, fair, target_quantity=55.0, max_deviation_pct=0.75)
        offer_margin = demand_aware_offer(fit, fair, inventory_cost=fair - 0.25, max_deviation_pct=0.75)
        demand = {"bond_id": bond_id, "fit": fit.to_dict(), "offer_for_target_qty": offer_qty.to_dict(),
                  "offer_margin_optimal": offer_margin.to_dict()}
        if settle is not None:
            v = engine.view(bond_id, settle)
            demand["offer_for_target_qty"]["quote_yield"] = yield_from_clean(v, offer_qty.quote_clean)
            demand["offer_margin_optimal"]["quote_yield"] = yield_from_clean(v, offer_margin.quote_clean)
        (out / "demand.json").write_text(json.dumps(demand, indent=2))
        print(f"[5/6] demand elasticity for {bond_id}: e = {fit.elasticity:.2f} "
              f"(95% CI {fit.ci_low:.2f} .. {fit.ci_high:.2f}, R2={fit.r_squared:.2f}, n={fit.n_obs}); "
              f"offer for 55cr = {offer_qty.quote_clean:.4f} (exp. qty {offer_qty.expected_quantity:.1f}cr), "
              f"margin-optimal = {offer_margin.quote_clean:.4f}{' [clipped to risk band]' if offer_margin.clipped else ''}")

    # -- benchmark -----------------------------------------------------------------------
    bench = run_benchmark(args.bench_bonds, seed=7)
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2))
    print(f"[6/6] benchmark on {bench['universe']['bonds']} random bonds "
          f"({bench['universe']['total_cashflows']} cash flows): "
          f"scalar price p50/p99 = {bench['scalar_price_from_yield_us']['p50']:.1f}/"
          f"{bench['scalar_price_from_yield_us']['p99']:.1f} us, "
          f"scalar yield p50/p99 = {bench['scalar_yield_from_price_us']['p50']:.1f}/"
          f"{bench['scalar_yield_from_price_us']['p99']:.1f} us, "
          f"batch = {bench['batch_price_from_yield']['bonds_per_second']:,.0f} prices/s, "
          f"{bench['batch_yield_from_price']['bonds_per_second']:,.0f} yields/s")

    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "quote_status": dict(status), "reject_reasons": dict(reasons), "eod_marks": eod,
              "demand": demand, "benchmark": bench, "elapsed_seconds": time.perf_counter() - started}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    ok = all(checks.values())
    print(f"done in {time.perf_counter() - started:.1f}s -> {out}/ "
          f"({'ALL INVARIANT CHECKS PASSED' if ok else 'INVARIANT CHECK FAILURE'})")
    return 0 if ok else 1


def cmd_price(args: argparse.Namespace) -> int:
    engine = PricingEngine.from_directory(args.data)
    settle = date.fromisoformat(args.settle) if args.settle else engine.settlement_date(args.bond_id, date.today())
    if (args.yield_ is None) == (args.clean is None):
        print("give exactly one of --yield or --clean", file=sys.stderr)
        return 2
    a = (engine.from_yield(args.bond_id, settle, args.yield_) if args.yield_ is not None
         else engine.from_clean_price(args.bond_id, settle, args.clean))
    out = a.to_dict()
    if engine.curve is not None and engine.curve.applies_to(engine.spec(args.bond_id).currency, settle):
        out["z_spread_bps"] = engine.z_spread(args.bond_id, settle, a.clean_price) * 1e4
    print(json.dumps(out, indent=2))
    return 0


def cmd_cashflows(args: argparse.Namespace) -> int:
    engine = PricingEngine.from_directory(args.data)
    rows = [{"start": f.accrual_start.isoformat(), "end": f.accrual_end.isoformat(),
             "pay": f.payment_date.isoformat(), "regular": str(f.period.is_regular),
             "notional": f.notional, "yf": f.accrual_fraction, "coupon": f.coupon, "principal": f.principal}
            for f in engine.cashflows(args.bond_id)]
    _print_table(rows, [("start", "accrual start", ""), ("end", "accrual end", ""), ("pay", "payment", ""),
                        ("regular", "regular", ""), ("notional", "notional", ".4f"), ("yf", "year frac", ".8f"),
                        ("coupon", "coupon", ".6f"), ("principal", "principal", ".4f")])
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    print(json.dumps(run_benchmark(args.bonds, seed=args.seed), indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve
    engine = PricingEngine.from_directory(args.data)
    httpd = serve(engine, args.host, args.port)
    print(f"serving {len(engine.bond_ids)} bonds on http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def cmd_gen_sample(args: argparse.Namespace) -> int:
    data = Path(args.data)
    engine = PricingEngine.from_directory(data)
    start = datetime(2026, 12, 3, 9, 15)
    settle = engine.settlement_date
    # Target yields: curve + credit spread by rating bucket (generic, drawn from the spec).
    spread_bps = {"Government": 5, "State": 35, "AAA": 85, "AA": 140, "A-": 280, "BBB": 520, "US": 0, "Euro": 0, "PSU": 60}
    marks = {}
    for i, b in enumerate(sorted(engine.bond_ids)):
        spec = engine.spec(b)
        sp = next((v for k, v in spread_bps.items() if k in spec.issuer), 100)
        v = engine.view(b, settle(b, start.date()))
        tenor = max(v.times_in_years) if v.times else 1.0
        # Continuously-compounded level -> the bond's own quoting convention.
        r = {"USD": 0.0425, "EUR": 0.0260}.get(spec.currency) or engine.curve.zero_rate(tenor)
        r += sp / 1e4
        conv = spec.yield_convention.value
        f = spec.periodic_frequency
        y = r if conv == "CONTINUOUS" else (math.expm1(r) if conv == "ANNUAL_ACT365" else f * math.expm1(r / f))
        if i % 2 == 0:
            marks[b] = ("YIELD", y)
        else:
            marks[b] = ("PRICE", engine.from_yield(b, v.settle, y).clean_price)
    write_sample_quotes(data / "quotes.csv", marks, start, SAMPLE_SEED)
    rfq_bond = "IN-NCD-AAA-8.10-2029"
    v = engine.view(rfq_bond, settle(rfq_bond, start.date()))
    fair = marks[rfq_bond][1] if marks[rfq_bond][0] == "PRICE" else engine.from_yield(rfq_bond, v.settle, marks[rfq_bond][1]).clean_price
    prices, qty = synthetic_rfq_history(120, SAMPLE_SEED, true_elasticity=-120.0, fair=fair, base_qty=45.0,
                                        noise=0.35, width=0.006)
    with open(data / "rfq_history.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "rfq_id", "clean_price", "quantity_cr"])
        for k, (p, q) in enumerate(zip(prices, qty)):
            w.writerow([rfq_bond, k, f"{p:.4f}", f"{q:.3f}"])
    print(f"wrote {data / 'quotes.csv'} and {data / 'rfq_history.csv'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondengine", description="Deterministic bond pricing engine")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="end-to-end pipeline")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="out")
    r.add_argument("--bench-bonds", type=int, default=5000)
    r.set_defaults(func=cmd_run)

    pr = sub.add_parser("price", help="analytics for one bond")
    pr.add_argument("bond_id")
    pr.add_argument("--data", default="data/sample")
    pr.add_argument("--settle")
    pr.add_argument("--yield", dest="yield_", type=float)
    pr.add_argument("--clean", type=float)
    pr.set_defaults(func=cmd_price)

    cf = sub.add_parser("cashflows", help="print cash-flow schedule")
    cf.add_argument("bond_id")
    cf.add_argument("--data", default="data/sample")
    cf.set_defaults(func=cmd_cashflows)

    b = sub.add_parser("bench", help="benchmark")
    b.add_argument("--bonds", type=int, default=5000)
    b.add_argument("--seed", type=int, default=7)
    b.set_defaults(func=cmd_bench)

    s = sub.add_parser("serve", help="HTTP API")
    s.add_argument("--data", default="data/sample")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=cmd_serve)

    g = sub.add_parser("gen-sample", help="regenerate sample quotes / RFQ history")
    g.add_argument("--data", default="data/sample")
    g.set_defaults(func=cmd_gen_sample)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
