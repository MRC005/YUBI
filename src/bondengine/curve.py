"""Zero-coupon discount curve and Z-spread pricing.

Rates are continuously compounded zero rates on an ACT/365F time axis.
Two interpolation schemes:

* LINEAR_ZERO        linear in r(t)
* LOG_LINEAR_DF      linear in r(t)*t, i.e. piecewise-flat forward rates;
                     guarantees non-negative forwards when the input does.

Flat extrapolation of the zero rate on both ends.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any, Mapping, Sequence

from .pricing import YIELD_LOWER_BOUND, YIELD_UPPER_BOUND, SettlementView
from .solver import solve_decreasing


class Interpolation(str, Enum):
    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"


@dataclass(frozen=True)
class ZeroCurve:
    reference_date: date
    tenors: tuple[float, ...]   # years, strictly increasing, > 0
    rates: tuple[float, ...]    # continuously compounded zero rates
    interpolation: Interpolation = Interpolation.LOG_LINEAR_DF
    name: str = "curve"
    currency: str = "INR"

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.rates) or not self.tenors:
            raise ValueError("curve needs equally many (>0) tenors and rates")
        if any(not math.isfinite(x) for x in (*self.tenors, *self.rates)):
            raise ValueError("curve contains non-finite values")
        if self.tenors[0] <= 0 or any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise ValueError("curve tenors must be positive and strictly increasing")
        if any(not -0.5 < r < 2.0 for r in self.rates):
            raise ValueError("curve zero rates outside the sane range (-50%, 200%)")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ZeroCurve":
        nodes = sorted((float(n["tenor"]), float(n["rate"])) for n in d["nodes"])
        return cls(date.fromisoformat(d["reference_date"]), tuple(t for t, _ in nodes),
                   tuple(r for _, r in nodes), Interpolation(d.get("interpolation", "LOG_LINEAR_DF")),
                   d.get("name", "curve"), d.get("currency", "INR"))

    def applies_to(self, currency: str, settle: date) -> bool:
        """A spread is only meaningful against a same-currency curve, on/after its date."""
        return currency == self.currency and settle >= self.reference_date

    def zero_rate(self, t: float) -> float:
        if t <= self.tenors[0]:
            return self.rates[0]
        if t >= self.tenors[-1]:
            return self.rates[-1]
        i = bisect.bisect_right(self.tenors, t)
        t0, t1 = self.tenors[i - 1], self.tenors[i]
        r0, r1 = self.rates[i - 1], self.rates[i]
        w = (t - t0) / (t1 - t0)
        if self.interpolation is Interpolation.LINEAR_ZERO:
            return r0 + w * (r1 - r0)
        return ((1.0 - w) * r0 * t0 + w * r1 * t1) / t

    def discount(self, t: float) -> float:
        if t < 0:
            raise ValueError("negative time")
        return math.exp(-self.zero_rate(t) * t) if t > 0 else 1.0

    def forward_rate(self, t0: float, t1: float) -> float:
        if t1 <= t0:
            raise ValueError("t1 must exceed t0")
        return math.log(self.discount(t0) / self.discount(t1)) / (t1 - t0)


def _curve_times(view: SettlementView, curve: ZeroCurve) -> list[float]:
    offset = (view.settle - curve.reference_date).days
    if offset < 0:
        raise ValueError(f"settlement {view.settle} precedes curve date {curve.reference_date}")
    return [max(0, (cf.payment_date - curve.reference_date).days) / 365.0 for cf in view.flows]


def curve_dirty_price(view: SettlementView, curve: ZeroCurve, z_spread: float = 0.0) -> float:
    """Dirty price on the settlement date (forward-valued from the curve date)."""
    return _pv_z(view, curve, z_spread)[0]


def _pv_z(view: SettlementView, curve: ZeroCurve, z: float) -> tuple[float, float]:
    times = _curve_times(view, curve)
    t_settle = (view.settle - curve.reference_date).days / 365.0
    df_settle = curve.discount(t_settle) * math.exp(-z * t_settle)
    pv, slope = [], []
    for cf, t in zip(view.flows, times):
        v = cf.amount * curve.discount(t) * math.exp(-z * t)
        pv.append(v)
        slope.append(-(t - t_settle) * v)
    return math.fsum(pv) / df_settle, math.fsum(slope) / df_settle


def z_spread(view: SettlementView, curve: ZeroCurve, dirty: float) -> float:
    """Constant continuously-compounded spread over the curve that reprices ``dirty``."""
    if not math.isfinite(dirty) or dirty <= 0:
        raise ValueError("dirty price must be positive and finite")
    z, _ = solve_decreasing(lambda x: _pv_z(view, curve, x), dirty,
                            YIELD_LOWER_BOUND, YIELD_UPPER_BOUND, 0.0)
    return z


def flat_curve(reference_date: date, rate: float, tenors: Sequence[float] = (0.25, 1, 5, 30)) -> ZeroCurve:
    return ZeroCurve(reference_date, tuple(float(t) for t in tenors), tuple(rate for _ in tenors))
