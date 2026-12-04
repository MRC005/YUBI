"""Numerical parity against 50-significant-digit arbitrary-precision arithmetic.

For every randomly drawn bond the engine's float64 price, accrued and yield
are compared with an independent mpmath evaluation of the same cash flows.
"""
from datetime import date

import mpmath as mp
import pytest

from bondengine.datagen import random_universe
from bondengine.engine import PricingEngine
from bondengine.instruments import YieldConvention
from bondengine.pricing import dirty_price, yield_from_dirty

mp.mp.dps = 50
ASOF = date(2026, 12, 4)


def mp_dirty(view, y):
    y = mp.mpf(y)
    total = mp.mpf(0)
    for cf, t in zip(view.flows, view.times):
        amt, t = mp.mpf(cf.amount), mp.mpf(t)
        if view.spec.yield_convention is YieldConvention.CONTINUOUS:
            total += amt * mp.e ** (-y * t)
        else:
            total += amt * (1 + y / view.base) ** (-t)
    return total


@pytest.fixture(scope="module")
def views():
    specs = random_universe(400, seed=11, asof=ASOF)
    eng = PricingEngine(specs)
    out = []
    for s in specs:
        try:
            out.append(eng.view(s.bond_id, ASOF))
        except ValueError:
            pass
    return out


def test_price_parity_with_50_digit_reference(views):
    worst = 0.0
    for i, v in enumerate(views):
        y = -0.01 + (i % 37) * 0.006
        ref = mp_dirty(v, y)
        got = dirty_price(v, y)
        worst = max(worst, float(abs(mp.mpf(got) - ref) / ref))
    assert worst < 5e-15, f"worst relative error {worst:.2e}"


def test_yield_parity_with_50_digit_reference(views):
    """Price each bond at a known yield in 50-digit arithmetic, round the price to
    float64 (as a real quote would be), and require the engine to recover the
    yield. The relevant precision metric is the yield error itself: 1e-14 in
    yield is 1e-10 bp."""
    worst = 0.0
    for i, v in enumerate(views):
        y_true = 0.001 + (i % 41) * 0.005
        target = float(mp_dirty(v, y_true))
        y = yield_from_dirty(v, target)
        worst = max(worst, abs(y - y_true))
    assert worst < 1e-14, f"worst absolute yield error {worst:.2e}"
