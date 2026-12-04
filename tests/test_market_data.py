import math
from datetime import datetime, timedelta

import pytest

from bondengine.engine import PricingEngine
from bondengine.market_data import (MarketDataConfig, Quote, QuoteBook, QuoteType, RejectedQuote,
                                    RejectReason, validate_raw)

T0 = datetime(2026, 12, 3, 10, 0)
CFG = MarketDataConfig()
IDS = {"B"}


def q(bid, ask, qt=QuoteType.PRICE, bond="B", seq=0, ts=T0):
    return Quote(seq, ts, bond, bid, ask, qt)


@pytest.mark.parametrize("quote, reason", [
    (q(99, 100, bond="ZZZ"), RejectReason.UNKNOWN_BOND),
    (q(math.nan, 100), RejectReason.NON_FINITE),
    (q(99, math.inf), RejectReason.NON_FINITE),
    (q(-1, 100), RejectReason.NON_POSITIVE),
    (q(100.5, 100), RejectReason.CROSSED),
    (q(90, 100), RejectReason.TOO_WIDE),
    (q(0.070, 0.071, QuoteType.YIELD), RejectReason.CROSSED),     # bid yield must be >= ask yield
    (q(0.10, 0.06, QuoteType.YIELD), RejectReason.TOO_WIDE),
    (q(60.0, 59.0, QuoteType.YIELD), RejectReason.YIELD_OUT_OF_RANGE),
    (q(-0.08, -0.09, QuoteType.YIELD), RejectReason.YIELD_OUT_OF_RANGE),
])
def test_raw_validation(quote, reason):
    with pytest.raises(RejectedQuote) as exc:
        validate_raw(quote, IDS, CFG)
    assert exc.value.reason is reason


def test_valid_quotes_pass():
    validate_raw(q(99.9, 100.1), IDS, CFG)
    validate_raw(q(0.0712, 0.0708, QuoteType.YIELD), IDS, CFG)


def test_out_of_order_and_stale():
    book = QuoteBook(CFG)
    book.admit("B", T0, 100.0)
    with pytest.raises(RejectedQuote) as e1:
        book.admit("B", T0 - timedelta(seconds=1), 100.0)
    assert e1.value.reason is RejectReason.OUT_OF_ORDER
    book.admit("C", T0 + timedelta(hours=3), 100.0)
    with pytest.raises(RejectedQuote) as e2:
        book.admit("B", T0 + timedelta(minutes=30), 100.0)
    assert e2.value.reason is RejectReason.STALE


def test_single_fat_finger_cannot_move_mark_but_confirmed_move_can():
    book = QuoteBook(CFG)
    book.admit("B", T0, 100.0)
    with pytest.raises(RejectedQuote) as e:
        book.admit("B", T0 + timedelta(seconds=1), 80.0)
    assert e.value.reason is RejectReason.PRICE_JUMP_UNCONFIRMED
    assert book.mark("B") == 100.0
    book.admit("B", T0 + timedelta(seconds=2), 100.1)         # normal tick clears the candidate
    with pytest.raises(RejectedQuote):
        book.admit("B", T0 + timedelta(seconds=3), 90.0)      # new jump candidate
    book.admit("B", T0 + timedelta(seconds=4), 90.2)          # confirmed by a consistent tick
    assert book.mark("B") == 90.2


def test_engine_processes_sample_tape_and_rejects_every_injected_fault(sample_dir):
    from bondengine.market_data import load_quotes
    eng = PricingEngine.from_directory(sample_dir)
    quotes = load_quotes(sample_dir / "quotes.csv")
    res = {r.seq: r for r in eng.process_quotes(quotes)}
    bad = [qq for qq in quotes if qq.source in ("BAD", "FATFINGER", "LATE", "STALE")]
    assert len(bad) == 6
    assert all(res[qq.seq].status == "REJECTED" for qq in bad)
    good = [r for r in res.values() if r.status == "ACCEPTED"]
    assert len(good) == len(quotes) - len(bad)
    for r in good:
        assert r.bid_clean <= r.ask_clean and r.bid_yield >= r.ask_yield
        assert abs(r.mid_dirty - r.accrued - r.mid_clean) < 1e-9


def test_unpriceable_quote_rejected_not_raised(sample_dir):
    eng = PricingEngine.from_directory(sample_dir)
    res = eng.process_quotes([Quote(0, T0, "IN-TBILL-364D-2027", 1e9, 1e9 + 1, QuoteType.PRICE)])
    assert res[0].status == "REJECTED" and res[0].reason.startswith("UNPRICEABLE")


def test_solvable_but_absurd_price_rejected(sample_dir):
    eng = PricingEngine.from_directory(sample_dir)
    res = eng.process_quotes([Quote(0, T0, "IN-GSEC-7.18-2033", 400.0, 401.0, QuoteType.PRICE)])
    assert res[0].status == "REJECTED" and res[0].reason.startswith("YIELD_OUT_OF_RANGE")
