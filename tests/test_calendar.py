from datetime import date

import pytest

from bondengine.calendar import BusinessDayConvention as BDC, CalendarRegistry, HolidayCalendar

CAL = HolidayCalendar("TEST", frozenset({date(2026, 12, 25), date(2027, 1, 1)}))


@pytest.mark.parametrize("d, conv, expected", [
    (date(2026, 12, 5), BDC.FOLLOWING, date(2026, 12, 7)),           # Saturday
    (date(2026, 12, 5), BDC.PRECEDING, date(2026, 12, 4)),
    (date(2026, 12, 25), BDC.FOLLOWING, date(2026, 12, 28)),         # holiday Friday
    (date(2027, 1, 31), BDC.FOLLOWING, date(2027, 2, 1)),            # Sunday month-end
    (date(2027, 1, 31), BDC.MODIFIED_FOLLOWING, date(2027, 1, 29)),  # stays in January
    (date(2027, 5, 1), BDC.MODIFIED_PRECEDING, date(2027, 5, 3)),    # Saturday 1st -> Monday
    (date(2027, 5, 1), BDC.UNADJUSTED, date(2027, 5, 1)),
    (date(2026, 12, 4), BDC.FOLLOWING, date(2026, 12, 4)),           # already business day
])
def test_adjust(d, conv, expected):
    assert CAL.adjust(d, conv) == expected


def test_add_business_days_skips_weekends_and_holidays():
    assert CAL.add_business_days(date(2026, 12, 24), 1) == date(2026, 12, 28)
    assert CAL.add_business_days(date(2026, 12, 31), 1) == date(2027, 1, 4)
    assert CAL.add_business_days(date(2026, 12, 4), 0) == date(2026, 12, 4)
    with pytest.raises(ValueError):
        CAL.add_business_days(date(2026, 12, 4), -1)


def test_all_weekend_calendar_rejected():
    with pytest.raises(ValueError):
        HolidayCalendar("BAD", weekend=frozenset(range(7)))


def test_registry():
    reg = CalendarRegistry.from_mapping({"india": ["2026-12-25"]})
    assert reg.get("INDIA").holidays == frozenset({date(2026, 12, 25)})
    assert reg.get("weekends").name == "WEEKENDS"
    with pytest.raises(KeyError):
        reg.get("MARS")


def test_bdc_parse():
    assert BDC.parse("mf") is BDC.MODIFIED_FOLLOWING
    assert BDC.parse("modified following") is BDC.MODIFIED_FOLLOWING
