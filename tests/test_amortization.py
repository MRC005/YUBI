import math
from datetime import date

import pytest

from bondengine.daycount import DayCount
from bondengine.instruments import AmortizationStep, BondSpec
from bondengine.pricing import dirty_price, settlement_view
from conftest import make_bond

D = date
AMORT = (AmortizationStep(D(2026, 6, 30), 0.25), AmortizationStep(D(2026, 12, 31), 0.25),
         AmortizationStep(D(2027, 6, 30), 0.25))


def amort_bond(**kw):
    return make_bond(D(2025, 6, 30), D(2028, 6, 30), 0.105, freq=12, dc=DayCount.ACT_365F,
                     amortization=AMORT, **kw)


def test_principal_conserved_exactly():
    _, cf = amort_bond()
    assert math.fsum(f.principal for f in cf) == 100.0


def test_coupons_accrue_on_outstanding_notional():
    _, cf = amort_bond()
    for f in cf:
        assert f.coupon == pytest.approx(f.notional * 0.105 * f.accrual_fraction, rel=1e-15)
    assert {f.notional for f in cf} == {100.0, 75.0, 50.0, 25.0}
    assert cf[-1].principal == 25.0


def test_amortizing_bond_at_coupon_yield_is_par_of_outstanding():
    s, cf = make_bond(D(2025, 1, 15), D(2030, 1, 15), 0.08, freq=2, dc=DayCount.THIRTY_360_US,
                      amortization=(AmortizationStep(D(2027, 1, 15), 0.4),))
    v = settlement_view(s, cf, D(2027, 1, 15))   # after the 40 % repayment
    assert dirty_price(v, 0.08) == pytest.approx(60.0, abs=1e-11)


@pytest.mark.parametrize("steps", [
    (AmortizationStep(D(2026, 6, 15), 0.25),),                                       # not a coupon date
    (AmortizationStep(D(2026, 6, 30), 0.6), AmortizationStep(D(2026, 12, 31), 0.6)),  # > 100 %
    (AmortizationStep(D(2026, 12, 31), 0.2), AmortizationStep(D(2026, 6, 30), 0.2)),  # unsorted
])
def test_invalid_amortization_rejected(steps):
    with pytest.raises(ValueError):
        make_bond(D(2025, 6, 30), D(2028, 6, 30), 0.105, freq=12, dc=DayCount.ACT_365F, amortization=steps)


def test_amortizing_requires_par_redemption():
    with pytest.raises(ValueError):
        BondSpec("X", D(2025, 6, 30), D(2028, 6, 30), 0.1, 12, DayCount.ACT_365F,
                 redemption=101.0, amortization=AMORT)
