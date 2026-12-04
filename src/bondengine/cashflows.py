"""Cash-flow construction from a term sheet.

All amounts are expressed per 100 of ORIGINAL face value. Cash flows depend
only on the (immutable) term sheet and calendar, so they are built once and
cached; per-tick pricing never regenerates schedules.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .calendar import HolidayCalendar
from .daycount import AccrualContext, year_fraction
from .instruments import BondSpec
from .schedule import Period, generate_schedule

FACE = 100.0


@dataclass(frozen=True)
class CashFlow:
    period: Period
    notional: float          # outstanding face (per 100 original) during the period
    accrual_fraction: float  # year fraction of the full accrual period
    coupon: float
    principal: float

    @property
    def amount(self) -> float:
        return self.coupon + self.principal

    @property
    def payment_date(self) -> date:
        return self.period.payment_date

    @property
    def accrual_start(self) -> date:
        return self.period.accrual_start

    @property
    def accrual_end(self) -> date:
        return self.period.accrual_end


def accrual_context(spec: BondSpec, period: Period) -> AccrualContext:
    return AccrualContext(
        period_start=period.accrual_start,
        period_end=period.accrual_end,
        frequency=spec.frequency,
        eom=spec.eom,
        stub_at_end=period.stub_at_end,
        maturity=spec.maturity,
        regular=period.is_regular,
    )


def period_year_fraction(spec: BondSpec, period: Period, d1: date, d2: date) -> float:
    return year_fraction(spec.day_count, d1, d2, accrual_context(spec, period))


def build_cashflows(spec: BondSpec, calendar: HolidayCalendar) -> tuple[CashFlow, ...]:
    periods = generate_schedule(
        start=spec.issue_date, maturity=spec.maturity, frequency=spec.frequency,
        calendar=calendar, bdc=spec.business_day_convention, stub=spec.stub,
        eom=spec.eom, first_coupon=spec.first_coupon,
    )
    coupon_dates = {p.accrual_end for p in periods}
    amort = {}
    for step in spec.amortization:
        if step.date not in coupon_dates:
            raise ValueError(f"{spec.bond_id}: amortization date {step.date} is not a coupon date")
        amort[step.date] = step.fraction * FACE

    flows: list[CashFlow] = []
    repaid: list[float] = []
    for p in periods:
        # Outstanding is recomputed from the exact sum of repayments, never by
        # repeated subtraction, so rounding cannot accumulate.
        outstanding = FACE - math.fsum(repaid)
        yf = period_year_fraction(spec, p, p.accrual_start, p.accrual_end)
        coupon = outstanding * spec.coupon_rate * yf
        if p.accrual_end == spec.maturity:
            principal = outstanding if spec.amortization else spec.redemption
        else:
            principal = amort.get(p.accrual_end, 0.0)
        repaid.append(principal)
        flows.append(CashFlow(p, outstanding, yf, coupon, principal))
    return tuple(flows)
