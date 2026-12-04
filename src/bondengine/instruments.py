"""Term-sheet model: an immutable, validated description of a bond."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Mapping

from .calendar import BusinessDayConvention
from .daycount import DayCount
from .schedule import VALID_FREQUENCIES, StubType


class YieldConvention(str, Enum):
    """How a yield-to-maturity discounts cash flows.

    PERIODIC   street / ICMA: (1 + y/f)^-t, t in coupon periods (Excel YIELD/PRICE).
    ANNUAL_ACT365  SEBI/XIRR convention for Indian corporate bonds: (1+y)^-(days/365).
    CONTINUOUS exp(-y * days/365).
    """

    PERIODIC = "PERIODIC"
    ANNUAL_ACT365 = "ANNUAL_ACT365"
    CONTINUOUS = "CONTINUOUS"


@dataclass(frozen=True)
class AmortizationStep:
    date: date          # unadjusted coupon date on which principal is repaid
    fraction: float     # fraction of ORIGINAL face repaid on that date


@dataclass(frozen=True)
class BondSpec:
    bond_id: str
    issue_date: date
    maturity: date
    coupon_rate: float                      # decimal, 0.0725 == 7.25 %
    frequency: int                          # coupons per year; 0 == zero-coupon
    day_count: DayCount
    redemption: float = 100.0               # per 100 face, paid at maturity
    calendar: str = "WEEKENDS"
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    settlement_days: int = 1                # T+1 India, T+1 US Treasuries
    eom: bool = True
    stub: StubType = StubType.SHORT_FRONT
    first_coupon: date | None = None
    ex_coupon_days: int = 0                 # calendar days before coupon date (record date)
    yield_convention: YieldConvention = YieldConvention.PERIODIC
    compounding_frequency: int | None = None  # periodic compounding for zero-coupon bonds
    amortization: tuple[AmortizationStep, ...] = field(default_factory=tuple)
    currency: str = "INR"
    issuer: str = ""

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        errs: list[str] = []
        if not self.bond_id:
            errs.append("bond_id is empty")
        if self.maturity <= self.issue_date:
            errs.append("maturity must be after issue_date")
        if self.frequency not in VALID_FREQUENCIES:
            errs.append(f"frequency must be one of {VALID_FREQUENCIES}")
        if not math.isfinite(self.coupon_rate) or not 0.0 <= self.coupon_rate <= 1.0:
            errs.append("coupon_rate must be a finite decimal in [0, 1]")
        if self.frequency == 0 and self.coupon_rate != 0.0:
            errs.append("zero-coupon bond (frequency 0) must have coupon_rate 0")
        if not math.isfinite(self.redemption) or self.redemption <= 0:
            errs.append("redemption must be positive")
        if not 0 <= self.settlement_days <= 30:
            errs.append("settlement_days must be in [0, 30]")
        if self.ex_coupon_days < 0 or self.ex_coupon_days > 60:
            errs.append("ex_coupon_days must be in [0, 60]")
        if self.compounding_frequency is not None and self.compounding_frequency not in (1, 2, 4, 12):
            errs.append("compounding_frequency must be 1, 2, 4 or 12")
        if self.compounding_frequency and self.frequency and self.compounding_frequency != self.frequency:
            errs.append("compounding_frequency of a coupon bond must equal its coupon frequency")
        if self.day_count is DayCount.ACT_ACT_ICMA and self.frequency == 0:
            errs.append("ACT/ACT ICMA is undefined for zero-coupon bonds")
        if self.amortization:
            if self.redemption != 100.0:
                errs.append("amortizing bonds must redeem at par")
            prev = self.issue_date
            for step in self.amortization:
                if not prev < step.date < self.maturity:
                    errs.append(f"amortization dates must be strictly increasing inside (issue, maturity): {step.date}")
                if not math.isfinite(step.fraction) or not 0 < step.fraction < 1:
                    errs.append(f"amortization fraction must be in (0, 1): {step.fraction}")
                prev = step.date
            if math.fsum(s.fraction for s in self.amortization) >= 1.0 - 1e-12:
                errs.append("amortization must leave a positive balance for maturity")
        if errs:
            raise ValueError(f"invalid bond {self.bond_id!r}: " + "; ".join(errs))

    @property
    def periodic_frequency(self) -> int:
        """Compounding frequency used by the PERIODIC yield convention."""
        if self.compounding_frequency:
            return self.compounding_frequency
        return self.frequency if self.frequency else 1

    # ----------------------------------------------------------------- parsing
    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BondSpec":
        def opt_date(key: str) -> date | None:
            return date.fromisoformat(d[key]) if d.get(key) else None

        try:
            amort = tuple(AmortizationStep(date.fromisoformat(a["date"]), float(a["fraction"]))
                          for a in d.get("amortization", ()))
            return cls(
                bond_id=str(d["bond_id"]),
                issue_date=date.fromisoformat(d["issue_date"]),
                maturity=date.fromisoformat(d["maturity"]),
                coupon_rate=float(d.get("coupon_rate", 0.0)),
                frequency=int(d.get("frequency", 2)),
                day_count=DayCount.parse(d.get("day_count", "30/360")),
                redemption=float(d.get("redemption", 100.0)),
                calendar=str(d.get("calendar", "WEEKENDS")),
                business_day_convention=BusinessDayConvention.parse(d.get("business_day_convention", "FOLLOWING")),
                settlement_days=int(d.get("settlement_days", 1)),
                eom=bool(d.get("eom", True)),
                stub=StubType(d.get("stub", "SHORT_FRONT")),
                first_coupon=opt_date("first_coupon"),
                ex_coupon_days=int(d.get("ex_coupon_days", 0)),
                yield_convention=YieldConvention(d.get("yield_convention", "PERIODIC")),
                compounding_frequency=d.get("compounding_frequency"),
                amortization=amort,
                currency=str(d.get("currency", "INR")),
                issuer=str(d.get("issuer", "")),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed term sheet {d.get('bond_id', '?')!r}: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "bond_id": self.bond_id, "issue_date": self.issue_date.isoformat(),
            "maturity": self.maturity.isoformat(), "coupon_rate": self.coupon_rate,
            "frequency": self.frequency, "day_count": self.day_count.value,
            "redemption": self.redemption, "calendar": self.calendar,
            "business_day_convention": self.business_day_convention.value,
            "settlement_days": self.settlement_days, "eom": self.eom, "stub": self.stub.value,
            "first_coupon": self.first_coupon.isoformat() if self.first_coupon else None,
            "ex_coupon_days": self.ex_coupon_days, "yield_convention": self.yield_convention.value,
            "compounding_frequency": self.compounding_frequency,
            "amortization": [{"date": a.date.isoformat(), "fraction": a.fraction} for a in self.amortization],
            "currency": self.currency, "issuer": self.issuer,
        }
