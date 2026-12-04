"""Out-of-sample stress: thousands of randomly drawn term sheets, every
convention combination, many settlement dates. Each must satisfy the core
invariants. Nothing here is tuned to specific bonds."""
from datetime import date, timedelta

import numpy as np
import pytest

from bondengine.datagen import random_universe
from bondengine.engine import PricingEngine
from bondengine.pricing import SettlementError

ASOF = date(2026, 12, 4)


@pytest.mark.parametrize("seed", [101, 202, 303])
def test_random_universe_invariants(seed):
    specs = random_universe(700, seed=seed, asof=ASOF)
    eng = PricingEngine(specs)
    rng = np.random.default_rng(seed)
    checked = 0
    for s in specs:
        # cash-flow invariants
        flows = eng.cashflows(s.bond_id)
        assert abs(sum(f.principal for f in flows) - (100.0 if s.amortization else s.redemption)) < 1e-9
        assert all(f.coupon >= 0 and f.notional > 0 for f in flows)
        assert all(a.payment_date < b.payment_date for a, b in zip(flows, flows[1:]))
        life = (s.maturity - s.issue_date).days
        for _ in range(3):
            settle = s.issue_date + timedelta(days=int(rng.integers(0, life)))
            try:
                v = eng.view(s.bond_id, settle)
            except SettlementError:
                continue  # final record-date shut period: correctly untradeable
            y = float(rng.uniform(-0.01, 0.35))
            a = eng.from_yield(s.bond_id, settle, y)
            assert a.dirty_price > 0 and a.modified_duration >= 0 and a.convexity >= 0
            assert a.dirty_price - a.accrued_interest == a.clean_price
            back = eng.from_clean_price(s.bond_id, settle, a.clean_price)
            assert abs(back.yield_to_maturity - y) < 1e-11
            assert abs(back.clean_price - a.clean_price) < 1e-9
            assert all(t >= 0 for t in v.times)
            assert list(v.times) == sorted(v.times)
            checked += 1
    assert checked > 1500
