"""Holiday calendars and business-day adjustment conventions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import Iterable, Mapping


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, text: str) -> "BusinessDayConvention":
        key = text.strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {"MF": "MODIFIED_FOLLOWING", "F": "FOLLOWING", "P": "PRECEDING",
                   "MP": "MODIFIED_PRECEDING", "NONE": "UNADJUSTED"}
        return cls(aliases.get(key, key))


@dataclass(frozen=True)
class HolidayCalendar:
    """A set of non-business days: weekend weekdays plus explicit holidays.

    Immutable, so a single instance is safely shared across threads.
    """

    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})  # Monday == 0

    def __post_init__(self) -> None:
        if len(self.weekend) >= 7 or not self.weekend <= set(range(7)):
            raise ValueError(f"calendar {self.name!r}: weekend must be a strict subset of 0..6")

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        # Terminates: holidays are finite and at least one weekday is a business day.
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if convention is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
            nxt = self._roll(d, 1)
            return nxt if nxt.month == d.month else self._roll(d, -1)
        if convention is BusinessDayConvention.MODIFIED_PRECEDING:
            prv = self._roll(d, -1)
            return prv if prv.month == d.month else self._roll(d, 1)
        raise ValueError(f"unsupported convention {convention}")  # pragma: no cover

    def add_business_days(self, d: date, n: int) -> date:
        if n < 0:
            raise ValueError("n must be >= 0")
        while n > 0:
            d += timedelta(days=1)
            if self.is_business_day(d):
                n -= 1
        return d


WEEKENDS_ONLY = HolidayCalendar("WEEKENDS")


class CalendarRegistry:
    """Name -> calendar lookup used when resolving term sheets."""

    def __init__(self, calendars: Iterable[HolidayCalendar] = ()) -> None:
        self._by_name: dict[str, HolidayCalendar] = {WEEKENDS_ONLY.name: WEEKENDS_ONLY}
        for cal in calendars:
            self._by_name[cal.name.upper()] = cal

    @classmethod
    def from_mapping(cls, data: Mapping[str, Iterable[str]]) -> "CalendarRegistry":
        return cls(HolidayCalendar(name.upper(), frozenset(date.fromisoformat(x) for x in days))
                   for name, days in data.items())

    def get(self, name: str) -> HolidayCalendar:
        try:
            return self._by_name[name.upper()]
        except KeyError:
            raise KeyError(f"unknown holiday calendar {name!r}") from None

    def names(self) -> list[str]:
        return sorted(self._by_name)
