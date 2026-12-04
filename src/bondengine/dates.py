"""Calendar arithmetic primitives shared by every other module.

All functions are pure and operate on ``datetime.date`` (no time zones, no
wall-clock access) so that results are fully deterministic.
"""
from __future__ import annotations

import calendar as _calendar
from datetime import date


def is_leap(year: int) -> bool:
    return _calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return _calendar.monthrange(year, month)[1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_last_day_of_february(d: date) -> bool:
    return d.month == 2 and is_month_end(d)


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by a whole number of months.

    The day is clamped to the target month's length (Jan-31 + 1M = Feb-28/29).
    With ``eom=True`` a month-end input always maps to a month-end output
    (Feb-28 + 1M = Mar-31), the ISDA/ICMA end-of-month rule.

    Callers that build schedules must always shift *from a fixed anchor*
    (``add_months(anchor, -k * step)``) rather than iterating
    (``add_months(prev, -step)``); iterating drifts (31 -> 30 -> 30 ...).
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    if not 1 <= year <= 9999:
        raise ValueError(f"date overflow shifting {d} by {months} months")
    last = days_in_month(year, month)
    if eom and is_month_end(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))


def actual_days(d1: date, d2: date) -> int:
    return (d2 - d1).days
