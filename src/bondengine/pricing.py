"""Yield <-> price conversion, accrued interest and risk measures.

Everything is quoted per 100 of original face value.

Discounting under the PERIODIC (street / ICMA) convention::

    Dirty = sum_i CF_i * (1 + y/f) ** -t_i
    t_1   = (remaining accrual of the current period) / (full accrual) * L(current)
    t_k   = t_{k-1} + L(period_k)

where ``L`` is the period length in coupon periods: exactly 1 for a regular
period and the day-count fraction times ``f`` for a stub. This reproduces
Excel PRICE/YIELD/DURATION (DSC/E) for 30/360 and ACT/ACT, and guarantees a
bond priced at a yield equal to its coupon is worth exactly par on a coupon
date.

ANNUAL_ACT365 (SEBI XIRR) and CONTINUOUS discount on actual days/365 between
settlement and the (business-day adjusted) payment date.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date

from .cashflows import CashFlow, period_year_fraction
from .instruments import BondSpec, YieldConvention
from .solver import solve_decreasing

YIELD_LOWER_BOUND = -0.99
YIELD_UPPER_BOUND = 10.0


class SettlementError(ValueError):
    pass


@dataclass(frozen=True)
class SettlementView:
    """The cash flows a buyer receives when settling on ``settle``.

    Immutable and independent of yield/price, so it is computed once per
    (bond, settlement date) and reused for every quote on that day.
    """

    spec: BondSpec
    settle: date
    flows: tuple[CashFlow, ...]
    times: tuple[float, ...]     # discount times in compounding periods (or years)
    accrued: float
    ex_coupon: bool
    base: float                  # compounding periods per year (1.0 for annual / continuous)

    @property
    def amounts(self) -> tuple[float, ...]:
        return tuple(cf.amount for cf in self.flows)

    @property
    def times_in_years(self) -> tuple[float, ...]:
        return tuple(t / self.base for t in self.times)


def _period_length(spec: BondSpec, cf: CashFlow) -> float:
    if spec.frequency == 0:
        return spec.periodic_frequency * cf.accrual_fraction
    if cf.period.is_regular:
        return 1.0
    return spec.frequency * cf.accrual_fraction


def settlement_view(spec: BondSpec, cashflows: tuple[CashFlow, ...], settle: date) -> SettlementView:
    if settle < spec.issue_date:
        raise SettlementError(f"{spec.bond_id}: settlement {settle} precedes issue date {spec.issue_date}")
    if settle >= spec.maturity:
        raise SettlementError(f"{spec.bond_id}: settlement {settle} is on/after maturity {spec.maturity}")

    idx = next(i for i, cf in enumerate(cashflows) if cf.accrual_end > settle)
    cur = cashflows[idx]
    ex = spec.ex_coupon_days > 0 and (cur.accrual_end - settle).days <= spec.ex_coupon_days
    if ex and idx == len(cashflows) - 1:
        raise SettlementError(f"{spec.bond_id}: {settle} is inside the final record-date shut period")

    if ex:
        accrued = -cur.notional * spec.coupon_rate * period_year_fraction(spec, cur.period, settle, cur.accrual_end)
    else:
        accrued = cur.notional * spec.coupon_rate * period_year_fraction(spec, cur.period, cur.accrual_start, settle)
    received = cashflows[idx + 1:] if ex else cashflows[idx:]

    conv = spec.yield_convention
    if conv is YieldConvention.PERIODIC:
        full = period_year_fraction(spec, cur.period, cur.accrual_start, cur.accrual_end)
        remaining = period_year_fraction(spec, cur.period, settle, cur.accrual_end)
        if full > 0.0:
            frac = remaining / full
        else:  # degenerate 30/360 stub with zero day-count length: fall back to actual days
            frac = (cur.accrual_end - settle).days / (cur.accrual_end - cur.accrual_start).days
        t = frac * _period_length(spec, cur)
        times = []
        if not ex:
            times.append(t)
        for cf in cashflows[idx + 1:]:
            t += _period_length(spec, cf)
            times.append(t)
        base = float(spec.periodic_frequency)
    else:
        # Actual cash dates. A PRECEDING-adjusted payment can fall on/before
        # settlement while its accrual end is after it; it is then paid "now".
        times = [max(0, (cf.payment_date - settle).days) / 365.0 for cf in received]
        base = 1.0
    return SettlementView(spec, settle, tuple(received), tuple(times), accrued, ex, base)


# --------------------------------------------------------------------------- core math
def pv_with_derivatives(view: SettlementView, y: float) -> tuple[float, float, float]:
    """Return (PV, dPV/dy, d2PV/dy2) of the received cash flows."""
    pv, d1, d2 = [], [], []
    if view.spec.yield_convention is YieldConvention.CONTINUOUS:
        for cf, t in zip(view.flows, view.times):
            v = cf.amount * math.exp(-y * t)
            pv.append(v)
            d1.append(-t * v)
            d2.append(t * t * v)
    else:
        k = view.base
        if y <= -k:
            raise ValueError(f"yield {y} is below the -100% periodic bound")
        # (1 + y/k)^-t evaluated as exp(-t * log1p(y/k)): forming 1 + y/k first
        # rounds away the low bits of y/k, an error that the power then
        # amplifies t-fold (2.3e-14 relative on 330-period bonds vs ~1e-15 here).
        rate = math.log1p(y / k)
        ky = k + y
        for cf, t in zip(view.flows, view.times):
            v = cf.amount * math.exp(-t * rate)
            pv.append(v)
            d1.append(-t * v / ky)
            d2.append(t * (t + 1.0) * v / (ky * ky))
    return math.fsum(pv), math.fsum(d1), math.fsum(d2)


def dirty_price(view: SettlementView, y: float) -> float:
    if not math.isfinite(y):
        raise ValueError("yield must be finite")
    return pv_with_derivatives(view, y)[0]


def clean_price(view: SettlementView, y: float) -> float:
    return dirty_price(view, y) - view.accrued


def yield_from_dirty(view: SettlementView, dirty: float, guess: float | None = None) -> float:
    if not math.isfinite(dirty) or dirty <= 0.0:
        raise ValueError(f"dirty price must be positive and finite, got {dirty}")
    x0 = guess if guess is not None else (view.spec.coupon_rate or 0.05)
    y, _ = solve_decreasing(lambda x: pv_with_derivatives(view, x)[:2], dirty,
                            YIELD_LOWER_BOUND, YIELD_UPPER_BOUND, x0)
    return y


def yield_from_clean(view: SettlementView, clean: float, guess: float | None = None) -> float:
    return yield_from_dirty(view, clean + view.accrued, guess)


# --------------------------------------------------------------------------- analytics
@dataclass(frozen=True)
class BondAnalytics:
    bond_id: str
    settlement_date: str
    yield_to_maturity: float
    clean_price: float
    dirty_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float                    # price change per 100 face for a 1bp yield fall
    yield_elasticity: float        # %dP / %dy  ==  -ModDur * y
    ex_coupon: bool
    remaining_cashflows: int

    def to_dict(self) -> dict:
        return asdict(self)


def analytics(view: SettlementView, y: float) -> BondAnalytics:
    pv, d1, d2 = pv_with_derivatives(view, y)
    mac = math.fsum(t * cf.amount * (dirty_price_factor(view, y, t)) for cf, t in
                    zip(view.flows, view.times_in_years)) / pv
    mod = -d1 / pv
    return BondAnalytics(
        bond_id=view.spec.bond_id,
        settlement_date=view.settle.isoformat(),
        yield_to_maturity=y,
        clean_price=pv - view.accrued,
        dirty_price=pv,
        accrued_interest=view.accrued,
        macaulay_duration=mac,
        modified_duration=mod,
        convexity=d2 / pv,
        dv01=-d1 * 1e-4,
        yield_elasticity=-mod * y,
        ex_coupon=view.ex_coupon,
        remaining_cashflows=len(view.flows),
    )


def dirty_price_factor(view: SettlementView, y: float, t_years: float) -> float:
    """Discount factor for a time expressed in years."""
    if view.spec.yield_convention is YieldConvention.CONTINUOUS:
        return math.exp(-y * t_years)
    k = view.base
    return math.exp(-t_years * k * math.log1p(y / k))
