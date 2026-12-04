import math

import numpy as np
import pytest

from bondengine.datagen import synthetic_rfq_history
from bondengine.demand import _normal_quantile, _student_t_quantile, demand_aware_offer, fit_constant_elasticity


def test_quantile_approximations():
    assert _normal_quantile(0.975) == pytest.approx(1.959963984540054, abs=1e-8)
    assert _normal_quantile(0.5) == 0.0
    assert _student_t_quantile(0.975, 10) == pytest.approx(2.228138851986, abs=2e-3)
    assert _student_t_quantile(0.975, 118) == pytest.approx(1.980272249, abs=1e-4)


def test_recovers_true_elasticity():
    p, q = synthetic_rfq_history(2000, 1, true_elasticity=-80.0, fair=101.0, noise=0.2, width=0.01)
    fit = fit_constant_elasticity(p, q)
    assert fit.elasticity == pytest.approx(-80.0, abs=4 * fit.std_error)
    assert fit.ci_low < -80.0 < fit.ci_high


def test_confidence_interval_coverage_is_calibrated():
    """Across 300 independent samples the 95% CI must cover the truth ~95% of the time."""
    hits = 0
    for seed in range(300):
        p, q = synthetic_rfq_history(60, 1000 + seed, true_elasticity=-50.0, fair=100.0, noise=0.3, width=0.01)
        fit = fit_constant_elasticity(p, q)
        hits += fit.ci_low <= -50.0 <= fit.ci_high
    assert 0.90 <= hits / 300 <= 0.99


@pytest.mark.parametrize("p, q", [
    ([100.0] * 10, list(range(1, 11))),          # no price variation
    ([100.0, 101.0], [1.0, 2.0]),                 # too few points
    ([100.0] * 9 + [-1.0], [1.0] * 10),           # non-positive price
    ([100.0 + i for i in range(10)], [1.0] * 9 + [math.nan]),
])
def test_degenerate_inputs_rejected(p, q):
    with pytest.raises(ValueError):
        fit_constant_elasticity(p, q)


def test_price_for_quantity_inverts_quantity():
    p, q = synthetic_rfq_history(200, 2, true_elasticity=-60.0)
    fit = fit_constant_elasticity(p, q)
    for qty in (10.0, 50.0, 200.0):
        assert fit.quantity(fit.price_for_quantity(qty)) == pytest.approx(qty, rel=1e-12)


def test_offer_is_always_inside_risk_band():
    p, q = synthetic_rfq_history(200, 3, true_elasticity=-60.0, fair=100.0)
    fit = fit_constant_elasticity(p, q)
    for target in (0.001, 1.0, 50.0, 1e6):
        o = demand_aware_offer(fit, 100.0, target_quantity=target, max_deviation_pct=0.5)
        assert 99.5 <= o.quote_clean <= 100.5
    lerner = demand_aware_offer(fit, 100.0, inventory_cost=99.9, max_deviation_pct=5.0)
    e = fit.elasticity
    assert lerner.quote_clean == pytest.approx(99.9 * e / (1 + e), rel=1e-12) and not lerner.clipped


def test_inelastic_demand_caps_at_band():
    p, q = synthetic_rfq_history(200, 4, true_elasticity=-0.5, fair=100.0)
    fit = fit_constant_elasticity(p, q)
    o = demand_aware_offer(fit, 100.0, inventory_cost=99.0, max_deviation_pct=1.0)
    assert o.quote_clean == pytest.approx(101.0)


def test_offer_argument_validation():
    p, q = synthetic_rfq_history(50, 5, true_elasticity=-60.0)
    fit = fit_constant_elasticity(p, q)
    with pytest.raises(ValueError):
        demand_aware_offer(fit, 100.0)
    with pytest.raises(ValueError):
        demand_aware_offer(fit, 100.0, target_quantity=1, inventory_cost=1)
