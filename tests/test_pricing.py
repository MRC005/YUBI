"""Pricing correctness: published reference values + mathematical invariants."""
import math
from datetime import date

import pytest
from hypothesis import assume, given, strategies as st

from bondengine.daycount import DayCount
from bondengine.instruments import BondSpec, YieldConvention
from bondengine.pricing import (SettlementError, analytics, clean_price, dirty_price, settlement_view,
                                yield_from_clean, yield_from_dirty)
from bondengine.solver import NoSolutionError
from conftest import make_bond

D = date


class TestExcelParity:
    """Microsoft Excel documentation examples for PRICE, YIELD, DURATION, MDURATION."""

    def test_price_basis0(self):
        s, cf = make_bond(D(2007, 11, 15), D(2017, 11, 15), 0.0575)
        assert clean_price(settlement_view(s, cf, D(2008, 2, 15)), 0.065) == pytest.approx(94.63436, abs=5e-6)

    def test_yield_basis0(self):
        s, cf = make_bond(D(2007, 11, 15), D(2016, 11, 15), 0.0575)
        assert yield_from_clean(settlement_view(s, cf, D(2008, 2, 15)), 95.04287) == pytest.approx(0.065, abs=1e-7)

    def test_duration_basis1(self):
        s, cf = make_bond(D(2018, 1, 1), D(2048, 1, 1), 0.08, dc=DayCount.ACT_ACT_ICMA)
        a = analytics(settlement_view(s, cf, D(2018, 7, 1)), 0.09)
        assert a.macaulay_duration == pytest.approx(10.9191453, abs=5e-8)

    def test_mduration_basis1(self):
        s, cf = make_bond(D(2007, 7, 1), D(2016, 1, 1), 0.08, dc=DayCount.ACT_ACT_ICMA)
        a = analytics(settlement_view(s, cf, D(2008, 1, 1)), 0.09)
        assert a.modified_duration == pytest.approx(5.73567, abs=5e-6)


@pytest.mark.parametrize("dc", [DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA])
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_bond_on_coupon_date_prices_at_exactly_par(dc, freq):
    s, cf = make_bond(D(2020, 1, 15), D(2035, 1, 15), 0.0725, freq=freq, dc=dc)
    v = settlement_view(s, cf, D(2025, 1, 15))
    assert v.accrued == 0.0
    assert dirty_price(v, 0.0725) == pytest.approx(100.0, abs=1e-11)


def test_accrued_interest_30_360():
    s, cf = make_bond(D(2023, 8, 14), D(2033, 8, 14), 0.0718)
    v = settlement_view(s, cf, D(2026, 12, 4))
    # 30/360 from 14-Aug to 4-Dec = 110 days.
    assert v.accrued == pytest.approx(100 * 0.0718 * 110 / 360, abs=1e-12)


def test_settlement_on_coupon_date_seller_keeps_coupon():
    s, cf = make_bond(D(2020, 1, 15), D(2030, 1, 15), 0.06)
    v = settlement_view(s, cf, D(2025, 7, 15))
    assert v.accrued == 0.0 and v.flows[0].accrual_start == D(2025, 7, 15)


def test_ex_coupon_negative_accrued_and_coupon_dropped():
    s, cf = make_bond(D(2024, 11, 20), D(2029, 11, 20), 0.081, freq=1, dc=DayCount.ACT_365F, ex_coupon_days=15)
    cum = settlement_view(s, cf, D(2026, 11, 4))   # 16 days before coupon: cum-coupon
    ex = settlement_view(s, cf, D(2026, 11, 6))    # 14 days before coupon: ex-coupon
    assert not cum.ex_coupon and cum.accrued > 0
    assert ex.ex_coupon and ex.accrued == pytest.approx(-100 * 0.081 * 14 / 365, abs=1e-12)
    assert len(ex.flows) == len(cum.flows) - 1
    # Economic continuity: dirty prices either side of the ex date differ by ~one coupon's PV.
    y = 0.08
    assert dirty_price(cum, y) - dirty_price(ex, y) == pytest.approx(8.1, rel=0.01)


def test_final_shut_period_is_not_tradeable():
    s, cf = make_bond(D(2024, 1, 10), D(2027, 1, 10), 0.08, freq=1, dc=DayCount.ACT_365F, ex_coupon_days=10)
    with pytest.raises(SettlementError):
        settlement_view(s, cf, D(2027, 1, 5))


def test_zero_coupon_closed_forms():
    s, cf = make_bond(D(2026, 7, 2), D(2027, 7, 1), 0.0, freq=0, dc=DayCount.ACT_365F,
                      yield_convention=YieldConvention.ANNUAL_ACT365)
    v = settlement_view(s, cf, D(2026, 12, 4))
    days = (D(2027, 7, 1) - D(2026, 12, 4)).days
    assert dirty_price(v, 0.055) == pytest.approx(100 / 1.055 ** (days / 365), rel=1e-15)
    s2, cf2 = make_bond(D(2026, 1, 15), D(2031, 1, 15), 0.0, freq=0, dc=DayCount.ACT_365F,
                        compounding_frequency=2)
    v2 = settlement_view(s2, cf2, D(2026, 12, 4))
    t = (D(2031, 1, 15) - D(2026, 12, 4)).days / 365
    assert dirty_price(v2, 0.07) == pytest.approx(100 / 1.035 ** (2 * t), rel=1e-14)


def test_continuous_convention_closed_form():
    s, cf = make_bond(D(2025, 12, 1), D(2027, 12, 1), 0.06, freq=1, dc=DayCount.ACT_365F,
                      yield_convention=YieldConvention.CONTINUOUS)
    v = settlement_view(s, cf, D(2025, 12, 1))
    expected = sum(f.amount * math.exp(-0.05 * (f.payment_date - D(2025, 12, 1)).days / 365) for f in v.flows)
    assert dirty_price(v, 0.05) == pytest.approx(expected, rel=1e-15)


def test_redemption_premium():
    s, cf = make_bond(D(2024, 1, 1), D(2029, 1, 1), 0.05, redemption=102.0)
    assert cf[-1].principal == 102.0


@pytest.mark.parametrize("settle", [D(2019, 12, 31), D(2030, 1, 15), D(2031, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    s, cf = make_bond(D(2020, 1, 15), D(2030, 1, 15), 0.06)
    with pytest.raises(SettlementError):
        settlement_view(s, cf, settle)


@pytest.mark.parametrize("price", [0.0, -5.0, math.nan, math.inf])
def test_invalid_prices_rejected(price):
    s, cf = make_bond(D(2020, 1, 15), D(2030, 1, 15), 0.06)
    with pytest.raises(ValueError):
        yield_from_dirty(settlement_view(s, cf, D(2024, 3, 1)), price)


def test_unreachable_price_raises_no_solution():
    s, cf = make_bond(D(2020, 1, 15), D(2030, 1, 15), 0.06)
    v = settlement_view(s, cf, D(2024, 3, 1))
    with pytest.raises(NoSolutionError):
        yield_from_dirty(v, 1e12)      # would need yield < -99 %
    with pytest.raises(NoSolutionError):
        yield_from_dirty(v, 1e-9)      # would need yield > 1000 %


def test_negative_yields_supported():
    s, cf = make_bond(D(2020, 1, 15), D(2030, 1, 15), 0.0, freq=1, dc=DayCount.THIRTY_E_360)
    v = settlement_view(s, cf, D(2021, 1, 15))
    assert yield_from_clean(v, 104.0) < 0
    assert yield_from_clean(v, 104.0) == pytest.approx(1.04 ** (-1 / 9) - 1, abs=1e-14)


def test_invalid_term_sheets_rejected():
    with pytest.raises(ValueError):
        BondSpec("X", D(2025, 1, 1), D(2024, 1, 1), 0.05, 2, DayCount.ACT_365F)
    with pytest.raises(ValueError):
        BondSpec("X", D(2024, 1, 1), D(2025, 1, 1), 0.05, 0, DayCount.ACT_365F)   # zero with coupon
    with pytest.raises(ValueError):
        BondSpec("X", D(2024, 1, 1), D(2025, 1, 1), math.nan, 2, DayCount.ACT_365F)
    with pytest.raises(ValueError):
        BondSpec.from_dict({"bond_id": "X"})


# ----------------------------------------------------------------- properties
bond_params = st.tuples(
    st.dates(D(2000, 1, 1), D(2030, 1, 1)),                 # issue
    st.integers(90, 365 * 30),                              # tenor days
    st.floats(0.0, 0.2).map(lambda x: round(x, 5)),         # coupon
    st.sampled_from([1, 2, 4, 12]),
    st.sampled_from(list(DayCount)),
    st.sampled_from(list(YieldConvention)),
)


def _draw_view(params, frac):
    from datetime import timedelta
    issue, tenor, cpn, freq, dc, conv = params
    s, cf = make_bond(issue, issue + timedelta(days=tenor), cpn, freq=freq, dc=dc, yield_convention=conv)
    settle = issue + timedelta(days=int(frac * (tenor - 1)))
    return settlement_view(s, cf, settle)


@given(bond_params, st.floats(0, 1), st.floats(-0.02, 0.5))
def test_yield_price_round_trip(params, frac, y):
    v = _draw_view(params, frac)
    p = clean_price(v, y)
    assert yield_from_clean(v, p) == pytest.approx(y, abs=1e-12)


@given(bond_params, st.floats(0, 1), st.floats(-0.02, 0.4), st.floats(1e-4, 0.1))
def test_price_strictly_decreasing_and_convex_in_yield(params, frac, y, dy):
    v = _draw_view(params, frac)
    p0, p1, p2 = dirty_price(v, y), dirty_price(v, y + dy), dirty_price(v, y + 2 * dy)
    assert p0 > p1 > p2
    assert p0 + p2 >= 2 * p1 - 1e-9 * p0          # convexity
    assert analytics(v, y).convexity > 0


@given(bond_params, st.floats(0, 1), st.floats(0.0, 0.3))
def test_accrued_bounds_and_identity(params, frac, y):
    v = _draw_view(params, frac)
    a = analytics(v, y)
    assert a.dirty_price - a.accrued_interest == a.clean_price
    cur_coupon = max(cf.coupon for cf in v.flows[:1]) if not v.ex_coupon else math.inf
    assert 0.0 <= a.accrued_interest <= cur_coupon + 1e-12


@given(bond_params, st.floats(0, 1), st.floats(0.0, 0.3))
def test_duration_matches_finite_difference(params, frac, y):
    v = _draw_view(params, frac)
    a = analytics(v, y)
    h = 1e-6
    fd = -(dirty_price(v, y + h) - dirty_price(v, y - h)) / (2 * h) / a.dirty_price
    assert a.modified_duration == pytest.approx(fd, rel=1e-6, abs=1e-8)
    assert a.dv01 == pytest.approx(a.modified_duration * a.dirty_price * 1e-4, rel=1e-12)
    fd2 = (dirty_price(v, y + 1e-4) - 2 * a.dirty_price + dirty_price(v, y - 1e-4)) / 1e-8 / a.dirty_price
    assert a.convexity == pytest.approx(fd2, rel=1e-4, abs=1e-6)


@given(bond_params, st.floats(0, 1), st.floats(0.0, 0.3))
def test_macaulay_vs_modified_relationship(params, frac, y):
    v = _draw_view(params, frac)
    a = analytics(v, y)
    conv = v.spec.yield_convention
    k = v.base
    expected = a.macaulay_duration if conv is YieldConvention.CONTINUOUS else a.macaulay_duration / (1 + y / k)
    assert a.modified_duration == pytest.approx(expected, rel=1e-12)


@given(bond_params, st.floats(0, 1), st.floats(-0.01, 0.3))
def test_bitwise_determinism(params, frac, y):
    a1 = analytics(_draw_view(params, frac), y)
    a2 = analytics(_draw_view(params, frac), y)
    assert a1 == a2   # dataclass equality: every float identical, not approximately equal
