"""Shared fixtures. Hypothesis runs derandomised so every CI run is reproducible."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from bondengine.calendar import WEEKENDS_ONLY
from bondengine.cashflows import build_cashflows
from bondengine.daycount import DayCount
from bondengine.instruments import BondSpec

settings.register_profile("ci", derandomize=True, max_examples=150, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("ci")

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def make_bond(issue: date, maturity: date, coupon: float, freq: int = 2,
              dc: DayCount = DayCount.THIRTY_360_US, **kw) -> tuple[BondSpec, tuple]:
    spec = BondSpec("T", issue, maturity, coupon, freq, dc, **kw)
    return spec, build_cashflows(spec, WEEKENDS_ONLY)


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    return SAMPLE_DIR
