from datetime import date, timedelta

import pytest
from hypothesis import given, strategies as st

from bondengine.daycount import AccrualContext, DayCount, days_30_360, year_fraction

D = date


class TestThirty360:
    def test_us_month_end_31(self):
        assert days_30_360(DayCount.THIRTY_360_US, D(2023, 1, 31), D(2023, 3, 31)) == 60

    def test_us_february_end_to_august_end_is_half_year(self):
        assert year_fraction(DayCount.THIRTY_360_US, D(2023, 2, 28), D(2023, 8, 31)) == 0.5

    def test_us_both_february_ends(self):
        assert days_30_360(DayCount.THIRTY_360_US, D(2024, 2, 29), D(2025, 2, 28)) == 360

    def test_us_d2_31_only_adjusted_when_d1_ge_30(self):
        assert days_30_360(DayCount.THIRTY_360_US, D(2023, 1, 15), D(2023, 3, 31)) == 76

    def test_eurobond(self):
        assert days_30_360(DayCount.THIRTY_E_360, D(2023, 1, 31), D(2023, 2, 28)) == 28
        assert days_30_360(DayCount.THIRTY_E_360, D(2023, 1, 15), D(2023, 3, 31)) == 75

    def test_german_isda_february_maturity_exception(self):
        assert days_30_360(DayCount.THIRTY_E_360_ISDA, D(2023, 1, 31), D(2023, 2, 28)) == 30
        assert days_30_360(DayCount.THIRTY_E_360_ISDA, D(2023, 1, 31), D(2023, 2, 28),
                           maturity=D(2023, 2, 28)) == 28


class TestActual:
    # Reference values: ISDA "EMU and market conventions" memo examples.
    def test_act_act_isda_example(self):
        yf = year_fraction(DayCount.ACT_ACT_ISDA, D(2003, 11, 1), D(2004, 5, 1))
        assert yf == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)
        assert yf == pytest.approx(0.49772438056, abs=1e-11)

    def test_icma_regular_period(self):
        ctx = AccrualContext(D(2003, 11, 1), D(2004, 5, 1), 2)
        assert year_fraction(DayCount.ACT_ACT_ICMA, D(2003, 11, 1), D(2004, 5, 1), ctx) == 0.5

    def test_icma_short_first_period(self):
        ctx = AccrualContext(D(1999, 2, 1), D(1999, 7, 1), 1, regular=False)
        yf = year_fraction(DayCount.ACT_ACT_ICMA, D(1999, 2, 1), D(1999, 7, 1), ctx)
        assert yf == pytest.approx(0.41095890411, abs=1e-11)

    def test_icma_long_first_period(self):
        ctx = AccrualContext(D(2002, 8, 15), D(2003, 7, 15), 2, regular=False)
        yf = year_fraction(DayCount.ACT_ACT_ICMA, D(2002, 8, 15), D(2003, 7, 15), ctx)
        assert yf == pytest.approx(0.91576086957, abs=1e-11)

    def test_icma_short_final_period_eom(self):
        ctx = AccrualContext(D(1999, 11, 30), D(2000, 4, 30), 4, eom=True, stub_at_end=True, regular=False)
        yf = year_fraction(DayCount.ACT_ACT_ICMA, D(1999, 11, 30), D(2000, 4, 30), ctx)
        assert yf == pytest.approx(0.41576086957, abs=1e-11)

    def test_icma_requires_context(self):
        with pytest.raises(ValueError):
            year_fraction(DayCount.ACT_ACT_ICMA, D(2020, 1, 1), D(2020, 7, 1))

    def test_simple_actuals(self):
        assert year_fraction(DayCount.ACT_360, D(2024, 1, 1), D(2024, 7, 1)) == 182 / 360
        assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == 366 / 365


def test_parse_aliases():
    assert DayCount.parse("act/365") is DayCount.ACT_365F
    assert DayCount.parse("30/360") is DayCount.THIRTY_360_US
    assert DayCount.parse("ACT/ACT") is DayCount.ACT_ACT_ICMA
    with pytest.raises(ValueError):
        DayCount.parse("ACT/999")


dates = st.dates(min_value=D(1990, 1, 1), max_value=D(2090, 12, 31))
non_icma = st.sampled_from([d for d in DayCount if d is not DayCount.ACT_ACT_ICMA])


@given(non_icma, dates, dates)
def test_antisymmetry_and_zero(dc, a, b):
    assert year_fraction(dc, a, a) == 0.0
    assert year_fraction(dc, a, b) == -year_fraction(dc, b, a)


@given(st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA]), dates, dates, dates)
def test_actual_conventions_are_additive(dc, a, b, c):
    a, b, c = sorted((a, b, c))
    assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == pytest.approx(year_fraction(dc, a, c), abs=1e-12)


@given(dates, st.integers(1, 400), st.sampled_from([1, 2, 4, 12]), st.data())
def test_icma_additive_inside_period_and_whole_regular_period_is_one_over_f(start, length, freq, data):
    from bondengine.dates import add_months
    end = add_months(start, 12 // freq)
    ctx = AccrualContext(start, end, freq)
    assert year_fraction(DayCount.ACT_ACT_ICMA, start, end, ctx) == pytest.approx(1 / freq, abs=1e-15)
    mid = start + timedelta(days=data.draw(st.integers(0, (end - start).days)))
    total = (year_fraction(DayCount.ACT_ACT_ICMA, start, mid, ctx)
             + year_fraction(DayCount.ACT_ACT_ICMA, mid, end, ctx))
    assert total == pytest.approx(1 / freq, abs=1e-14)


@given(st.sampled_from([DayCount.THIRTY_360_US, DayCount.THIRTY_E_360]), dates, dates)
def test_thirty_360_bounded_by_actual(dc, a, b):
    a, b = sorted((a, b))
    # 30/360 day count never differs from actual days by more than ~1.05% + 3 days.
    assert abs(days_30_360(dc, a, b) - (b - a).days) <= 0.0151 * (b - a).days + 3
