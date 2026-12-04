"""Coupon schedule generation.

Dates are always rolled from a single fixed anchor (maturity for front
stubs, issue/dated date for back stubs) so that month-end clamping never
accumulates drift. Accrual dates stay unadjusted (market standard for
bonds); payment dates are business-day adjusted.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

from .calendar import BusinessDayConvention, HolidayCalendar
from .dates import add_months

VALID_FREQUENCIES = (0, 1, 2, 4, 12)


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"

    @property
    def at_end(self) -> bool:
        return self in (StubType.SHORT_BACK, StubType.LONG_BACK)


@dataclass(frozen=True)
class Period:
    accrual_start: date      # unadjusted
    accrual_end: date        # unadjusted (the "coupon date")
    payment_date: date       # business-day adjusted
    is_regular: bool
    stub_at_end: bool


def _roll_dates(start: date, maturity: date, frequency: int, stub: StubType, eom: bool,
                first_coupon: date | None) -> tuple[list[date], list[bool]]:
    """Return ascending boundary dates and a regular-flag per period."""
    if frequency == 0:
        return [start, maturity], [False]
    step = 12 // frequency
    if stub.at_end:
        if first_coupon is not None:
            raise ValueError("first_coupon is only supported with front stubs")
        dates = [start]
        k = 1
        while (d := add_months(start, k * step, eom)) < maturity:
            dates.append(d)
            k += 1
        dates.append(maturity)
        regular = [True] * (len(dates) - 1)
        regular[-1] = add_months(start, (len(dates) - 1) * step, eom) == maturity
        if stub is StubType.LONG_BACK and not regular[-1] and len(dates) > 2:
            del dates[-2]
            del regular[-1]
            regular[-1] = False
        return dates, regular

    floor = first_coupon if first_coupon is not None else start
    if first_coupon is not None and not start < first_coupon <= maturity:
        raise ValueError("first_coupon must lie in (issue_date, maturity]")
    rev = [maturity]
    k = 1
    while (d := add_months(maturity, -k * step, eom)) > floor:
        rev.append(d)
        k += 1
    if first_coupon is not None:
        if d != first_coupon and first_coupon != maturity:
            raise ValueError(f"first_coupon {first_coupon} is not on the coupon roll from maturity {maturity}")
        if first_coupon != maturity:
            rev.append(first_coupon)
    rev.append(start)
    dates = rev[::-1]
    n = len(dates) - 1
    regular = [True] * n
    regular[0] = add_months(maturity, -n * step, eom) == start
    if stub is StubType.LONG_FRONT and first_coupon is None and not regular[0] and n > 1:
        del dates[1]
        del regular[0]
        regular[0] = False
    return dates, regular


def generate_schedule(*, start: date, maturity: date, frequency: int,
                      calendar: HolidayCalendar, bdc: BusinessDayConvention,
                      stub: StubType = StubType.SHORT_FRONT, eom: bool = True,
                      first_coupon: date | None = None) -> tuple[Period, ...]:
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")
    if maturity <= start:
        raise ValueError(f"maturity {maturity} must be after start {start}")
    dates, regular = _roll_dates(start, maturity, frequency, stub, eom, first_coupon)
    periods = []
    prev_pay: date | None = None
    for (a, b), reg in zip(zip(dates[:-1], dates[1:]), regular):
        pay = calendar.adjust(b, bdc)
        if prev_pay is not None and pay <= prev_pay:
            raise ValueError(f"business-day adjustment collapsed payment dates around {b}")
        prev_pay = pay
        periods.append(Period(a, b, pay, reg, stub.at_end))
    return tuple(periods)
