"""Day-count conventions.

Every convention used in Indian (G-Sec, SDL, corporate NCD), US Treasury,
US corporate and Eurobond markets is implemented here as a pure function of
dates. ACT/ACT ICMA needs the coupon period the dates sit in (and, for
irregular "stub" periods, the notional regular periods inside it); that is
passed in through :class:`AccrualContext`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from enum import Enum

from .dates import add_months, is_last_day_of_february, is_leap, is_month_end


class DayCount(str, Enum):
    THIRTY_360_US = "30/360 US"          # SIFMA Bond Basis, Excel basis 0
    THIRTY_E_360 = "30E/360"             # Eurobond basis
    THIRTY_E_360_ISDA = "30E/360 ISDA"   # German
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"                # Indian corporate bonds / T-bills
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"        # US Treasuries, Excel basis 1

    @classmethod
    def parse(cls, text: str) -> "DayCount":
        key = text.strip().upper().replace(" ", "").replace("_", "")
        if key in _ALIASES:
            return _ALIASES[key]
        raise ValueError(f"unknown day-count convention: {text!r}")

    @property
    def is_thirty_360(self) -> bool:
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA)


_ALIASES = {
    "30/360": DayCount.THIRTY_360_US,
    "30/360US": DayCount.THIRTY_360_US,
    "BONDBASIS": DayCount.THIRTY_360_US,
    "30U/360": DayCount.THIRTY_360_US,
    "30E/360": DayCount.THIRTY_E_360,
    "EUROBOND": DayCount.THIRTY_E_360,
    "30E/360ISDA": DayCount.THIRTY_E_360_ISDA,
    "ACT/360": DayCount.ACT_360,
    "A/360": DayCount.ACT_360,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTISMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTISDA": DayCount.ACT_ACT_ISDA,
}


@dataclass(frozen=True)
class AccrualContext:
    """Coupon-period information required by period-aware conventions."""

    period_start: date
    period_end: date
    frequency: int
    eom: bool = True
    stub_at_end: bool = False   # anchor notional periods forward (back stub)
    maturity: date | None = None  # used by 30E/360 ISDA February rule
    regular: bool = True        # a regular period is its own notional period


def days_30_360(dc: DayCount, d1: date, d2: date, *, eom: bool = True,
                maturity: date | None = None) -> int:
    """Day count numerator for the 30/360 family (d1 <= d2)."""
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if dc is DayCount.THIRTY_360_US:
        if eom and is_last_day_of_february(d1):
            if is_last_day_of_february(d2):
                dd2 = 30
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    elif dc is DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    elif dc is DayCount.THIRTY_E_360_ISDA:
        if is_month_end(d1):
            dd1 = 30
        if is_month_end(d2) and not (maturity is not None and d2 == maturity and m2 == 2):
            dd2 = 30
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"{dc} is not a 30/360 convention")
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> float:
    if d1.year == d2.year:
        return (d2 - d1).days / (366.0 if is_leap(d1.year) else 365.0)
    first = (date(d1.year + 1, 1, 1) - d1).days / (366.0 if is_leap(d1.year) else 365.0)
    last = (d2 - date(d2.year, 1, 1)).days / (366.0 if is_leap(d2.year) else 365.0)
    return math.fsum((first, float(d2.year - d1.year - 1), last))


def notional_periods(ctx: AccrualContext) -> list[tuple[date, date]]:
    """Regular (notional) coupon periods that tile an actual coupon period.

    A regular period yields exactly one notional period equal to itself.
    A stub yields the regular periods obtained by rolling from the anchor
    (period end for front stubs, period start for back stubs); the outermost
    notional period extends past the stub boundary.
    """
    if ctx.frequency <= 0 or 12 % ctx.frequency:
        raise ValueError(f"ACT/ACT ICMA needs a coupon frequency dividing 12, got {ctx.frequency}")
    if ctx.regular:
        return [(ctx.period_start, ctx.period_end)]
    step = 12 // ctx.frequency
    bounds: list[date]
    if ctx.stub_at_end:
        bounds = [ctx.period_start]
        k = 0
        while bounds[-1] < ctx.period_end:
            k += 1
            bounds.append(add_months(ctx.period_start, k * step, ctx.eom))
    else:
        bounds = [ctx.period_end]
        k = 0
        while bounds[-1] > ctx.period_start:
            k += 1
            bounds.append(add_months(ctx.period_end, -k * step, ctx.eom))
        bounds.reverse()
    return list(zip(bounds[:-1], bounds[1:]))


def _act_act_icma(d1: date, d2: date, ctx: AccrualContext) -> float:
    parts = []
    for a, b in notional_periods(ctx):
        lo, hi = max(a, d1), min(b, d2)
        if hi > lo:
            parts.append((hi - lo).days / (ctx.frequency * (b - a).days))
    return math.fsum(parts)


def year_fraction(dc: DayCount, d1: date, d2: date, ctx: AccrualContext | None = None) -> float:
    """Year fraction between two dates under ``dc``.

    ``year_fraction(dc, a, b) == -year_fraction(dc, b, a)`` and
    ``year_fraction(dc, a, a) == 0`` hold for every convention.
    """
    if d2 < d1:
        return -year_fraction(dc, d2, d1, ctx)
    if d1 == d2:
        return 0.0
    if dc.is_thirty_360:
        eom = ctx.eom if ctx else True
        maturity = ctx.maturity if ctx else None
        return days_30_360(dc, d1, d2, eom=eom, maturity=maturity) / 360.0
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if ctx is None:
            raise ValueError("ACT/ACT ICMA requires the coupon period (AccrualContext)")
        return _act_act_icma(d1, d2, ctx)
    raise ValueError(f"unsupported day count {dc}")  # pragma: no cover
