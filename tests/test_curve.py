import math
from datetime import date

import pytest
from hypothesis import given, strategies as st

from bondengine.curve import Interpolation, ZeroCurve, curve_dirty_price, flat_curve, z_spread
from bondengine.daycount import DayCount
from bondengine.instruments import YieldConvention
from bondengine.pricing import dirty_price, settlement_view
from conftest import make_bond

D = date


def _view(settle=D(2026, 12, 4)):
    s, cf = make_bond(D(2025, 12, 1), D(2035, 12, 1), 0.076, freq=2, dc=DayCount.ACT_ACT_ISDA,
                      yield_convention=YieldConvention.CONTINUOUS)
    return settlement_view(s, cf, settle)


def test_flat_curve_matches_continuous_yield():
    v = _view()
    curve = flat_curve(D(2026, 12, 4), 0.07)
    assert curve_dirty_price(v, curve) == pytest.approx(dirty_price(v, 0.07), rel=1e-14)


def test_z_spread_round_trip_and_forward_valuation():
    curve = ZeroCurve(D(2026, 12, 1), (0.5, 1, 5, 10), (0.055, 0.057, 0.063, 0.066))
    v = _view(D(2026, 12, 4))   # settlement after curve date: forward-valued
    for z in (-0.01, 0.0, 0.0123, 0.05):
        p = curve_dirty_price(v, curve, z)
        assert z_spread(v, curve, p) == pytest.approx(z, abs=1e-13)


def test_interpolation_schemes_hit_nodes_and_extrapolate_flat():
    for interp in Interpolation:
        c = ZeroCurve(D(2026, 1, 1), (1, 2, 5), (0.05, 0.06, 0.065), interp)
        assert c.zero_rate(2) == pytest.approx(0.06, abs=1e-16)
        assert c.zero_rate(0.1) == 0.05 and c.zero_rate(50) == 0.065
    assert c.discount(0) == 1.0


@given(st.lists(st.floats(0.0, 0.15), min_size=2, max_size=8).map(sorted))
def test_log_linear_forwards_non_negative_for_upward_curve(rates):
    tenors = tuple(float(i + 1) for i in range(len(rates)))
    c = ZeroCurve(D(2026, 1, 1), tenors, tuple(rates))
    ts = [0.05 * i for i in range(1, int(20 * tenors[-1]) + 20)]
    for a, b in zip(ts, ts[1:]):
        assert c.forward_rate(a, b) >= -1e-12
        assert c.discount(b) <= c.discount(a) + 1e-15


@pytest.mark.parametrize("tenors, rates", [
    ((), ()), ((1, 1), (0.05, 0.05)), ((2, 1), (0.05, 0.06)), ((-1, 1), (0.05, 0.05)),
    ((1, 2), (0.05, math.nan)), ((1, 2), (0.05, 5.0)), ((1,), (0.05, 0.06)),
])
def test_bad_curves_rejected(tenors, rates):
    with pytest.raises(ValueError):
        ZeroCurve(D(2026, 1, 1), tenors, rates)


def test_settlement_before_curve_date_rejected():
    v = _view(D(2026, 12, 4))
    with pytest.raises(ValueError):
        curve_dirty_price(v, flat_curve(D(2026, 12, 10), 0.05))


def test_currency_guard():
    c = flat_curve(D(2026, 1, 1), 0.05)
    assert c.applies_to("INR", D(2026, 2, 1)) and not c.applies_to("USD", D(2026, 2, 1))
    assert not c.applies_to("INR", D(2025, 12, 31))
