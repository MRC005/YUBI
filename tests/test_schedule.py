from datetime import date

import pytest
from hypothesis import given, strategies as st

from bondengine.calendar import BusinessDayConvention as BDC, WEEKENDS_ONLY
from bondengine.dates import add_months
from bondengine.schedule import StubType, generate_schedule

D = date


def sched(start, mat, freq=2, stub=StubType.SHORT_FRONT, eom=True, first=None, bdc=BDC.UNADJUSTED):
    return generate_schedule(start=start, maturity=mat, frequency=freq, calendar=WEEKENDS_ONLY,
                             bdc=bdc, stub=stub, eom=eom, first_coupon=first)


def ends(periods):
    return [p.accrual_end for p in periods]


def test_regular_semiannual():
    p = sched(D(2023, 8, 14), D(2026, 8, 14))
    assert ends(p) == [D(2024, 2, 14), D(2024, 8, 14), D(2025, 2, 14), D(2025, 8, 14), D(2026, 2, 14), D(2026, 8, 14)]
    assert all(x.is_regular for x in p)


def test_eom_rolls_from_anchor_without_drift():
    p = sched(D(2022, 2, 28), D(2025, 2, 28), eom=True)
    assert ends(p)[:3] == [D(2022, 8, 31), D(2023, 2, 28), D(2023, 8, 31)]
    p2 = sched(D(2024, 8, 31), D(2026, 8, 31), freq=4, eom=False)
    # Non-EOM: Nov-30 (clamped) must NOT drag later dates to the 30th.
    assert ends(p2) == [D(2024, 11, 30), D(2025, 2, 28), D(2025, 5, 31), D(2025, 8, 31),
                        D(2025, 11, 30), D(2026, 2, 28), D(2026, 5, 31), D(2026, 8, 31)]


def test_short_and_long_front_stub():
    short = sched(D(2024, 3, 1), D(2026, 8, 15))
    assert ends(short)[0] == D(2024, 8, 15) and not short[0].is_regular
    long_ = sched(D(2024, 3, 1), D(2026, 8, 15), stub=StubType.LONG_FRONT)
    assert ends(long_)[0] == D(2025, 2, 15) and not long_[0].is_regular
    assert len(long_) == len(short) - 1


def test_back_stubs():
    short = sched(D(2024, 4, 10), D(2025, 12, 20), freq=4, stub=StubType.SHORT_BACK)
    assert ends(short)[-2:] == [D(2025, 10, 10), D(2025, 12, 20)]
    assert not short[-1].is_regular and short[-1].stub_at_end
    long_ = sched(D(2024, 4, 10), D(2025, 12, 20), freq=4, stub=StubType.LONG_BACK)
    assert ends(long_)[-2:] == [D(2025, 7, 10), D(2025, 12, 20)]


def test_first_coupon_on_and_off_roll():
    p = sched(D(2025, 2, 10), D(2030, 9, 15), first=D(2025, 9, 15))
    assert ends(p)[0] == D(2025, 9, 15) and not p[0].is_regular
    with pytest.raises(ValueError, match="not on the coupon roll"):
        sched(D(2025, 2, 10), D(2030, 9, 15), first=D(2025, 9, 10))


def test_zero_coupon_single_period():
    p = sched(D(2026, 1, 15), D(2031, 1, 15), freq=0)
    assert len(p) == 1 and p[0].accrual_start == D(2026, 1, 15)


def test_payment_dates_adjusted_accruals_not():
    p = sched(D(2025, 12, 5), D(2026, 12, 5), freq=2, bdc=BDC.FOLLOWING)
    assert p[0].accrual_end == D(2026, 6, 5)          # Friday
    assert p[1].accrual_end == D(2026, 12, 5)         # Saturday, unadjusted accrual
    assert p[1].payment_date == D(2026, 12, 7)        # Monday payment


@pytest.mark.parametrize("bad", [dict(freq=3), dict(mat=D(2020, 1, 1))])
def test_invalid(bad):
    with pytest.raises(ValueError):
        sched(D(2024, 1, 1), bad.get("mat", D(2030, 1, 1)), freq=bad.get("freq", 2))


@given(st.dates(D(2000, 1, 1), D(2060, 1, 1)), st.integers(20, 365 * 40),
       st.sampled_from([1, 2, 4, 12]), st.sampled_from(list(StubType)), st.booleans())
def test_schedule_invariants(start, tenor, freq, stub, eom):
    from datetime import timedelta
    mat = start + timedelta(days=tenor)
    p = sched(start, mat, freq=freq, stub=stub, eom=eom)
    assert p[0].accrual_start == start and p[-1].accrual_end == mat
    for a, b in zip(p, p[1:]):
        assert a.accrual_end == b.accrual_start                 # contiguous, no gaps/overlaps
        assert a.accrual_end < b.accrual_end                    # strictly increasing
    step = 12 // freq
    for x in p:
        if x.is_regular:
            assert add_months(x.accrual_start, step, eom) == x.accrual_end or \
                   add_months(x.accrual_end, -step, eom) == x.accrual_start or \
                   (x.accrual_end - x.accrual_start).days in range(27, 368)
    irregular = [x for x in p if not x.is_regular]
    assert len(irregular) <= 1                                   # at most one stub
    if irregular and len(p) > 1:
        assert irregular[0] is (p[-1] if stub.at_end else p[0])  # stub sits where requested
