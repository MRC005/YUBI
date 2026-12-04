"""Vectorised pricing for high-throughput workloads (EOD marks, risk runs).

Settlement views for N bonds are packed into dense (N, M) arrays of cash-flow
amounts and discount times (M = longest remaining schedule, zero-padded).
Price-from-yield is then one fused NumPy expression, and yield-from-price
runs the same safeguarded Newton/bisection as the scalar solver, but in
lock-step across all bonds with per-bond convergence masks.

The scalar path (math.fsum, correctly rounded) is the reference; the batch
path agrees with it to ~1e-12 relative, which the test-suite enforces.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .instruments import YieldConvention
from .pricing import YIELD_LOWER_BOUND, YIELD_UPPER_BOUND, SettlementView


@dataclass(frozen=True)
class BatchBook:
    bond_ids: tuple[str, ...]
    amounts: np.ndarray      # (N, M)
    times: np.ndarray        # (N, M) in compounding periods (or years)
    base: np.ndarray         # (N,)
    continuous: np.ndarray   # (N,) bool
    accrued: np.ndarray      # (N,)
    coupon: np.ndarray       # (N,) initial guess

    @classmethod
    def from_views(cls, views: Sequence[SettlementView]) -> "BatchBook":
        n = len(views)
        m = max((len(v.flows) for v in views), default=0)
        amounts = np.zeros((n, m))
        times = np.zeros((n, m))
        for i, v in enumerate(views):
            k = len(v.flows)
            amounts[i, :k] = v.amounts
            times[i, :k] = v.times
        for arr in (amounts, times):
            arr.flags.writeable = False
        return cls(
            tuple(v.spec.bond_id for v in views), amounts, times,
            np.array([v.base for v in views], dtype=np.float64),
            np.array([v.spec.yield_convention is YieldConvention.CONTINUOUS for v in views]),
            np.array([v.accrued for v in views], dtype=np.float64),
            np.array([v.spec.coupon_rate or 0.05 for v in views], dtype=np.float64),
        )

    def __len__(self) -> int:
        return len(self.bond_ids)

    def _pv_slope(self, y: np.ndarray, rows: np.ndarray | slice = slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """PV and dPV/dy for the selected rows.

        Both conventions reduce to one exp: periodic  (1+y/k)^-t = exp(-t*log1p(y/k)),
        continuous exp(-y*t). ``rate`` is the per-unit-time log discount rate.
        """
        times = self.times[rows]
        amounts = self.amounts[rows]
        base = self.base[rows]
        cont = self.continuous[rows]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rate = np.where(cont, y, np.log1p(y / base))
            # d(rate)/dy: 1 for continuous, 1/(k + y) for periodic
            drate = np.where(cont, 1.0, 1.0 / (base + y))
            cf_df = amounts * np.exp(-times * rate[:, None])
            pv = cf_df.sum(axis=1)
            slope = -(cf_df * times).sum(axis=1) * drate
        return pv, slope

    def dirty_prices(self, yields: np.ndarray) -> np.ndarray:
        y = np.asarray(yields, dtype=np.float64)
        if y.shape != (len(self),):
            raise ValueError("one yield per bond required")
        return self._pv_slope(y)[0]

    def clean_prices(self, yields: np.ndarray) -> np.ndarray:
        return self.dirty_prices(yields) - self.accrued

    def yields_from_clean(self, clean: np.ndarray, *, xtol: float = 1e-15, max_iter: int = 200) -> np.ndarray:
        """Vectorised safeguarded Newton. Unreachable targets come back as NaN."""
        target = np.asarray(clean, dtype=np.float64) + self.accrued
        n = len(self)
        lo = np.full(n, YIELD_LOWER_BOUND)
        hi = np.full(n, YIELD_UPPER_BOUND)
        g_lo = self._pv_slope(lo)[0] - target
        g_hi = self._pv_slope(hi)[0] - target
        feasible = (g_lo >= 0) & (g_hi <= 0) & np.isfinite(target) & (target > 0)
        x = np.clip(self.coupon.copy(), lo + 1e-12, hi - 1e-12)
        active = np.flatnonzero(feasible)
        for _ in range(max_iter):
            if active.size == 0:
                break
            # Only unconverged rows are evaluated, so work shrinks every iteration.
            xa, la, ha, ta = x[active], lo[active], hi[active], target[active]
            v, s = self._pv_slope(xa, active)
            g = v - ta
            la = np.where(g > 0, xa, la)
            ha = np.where(g <= 0, xa, ha)
            with np.errstate(divide="ignore", invalid="ignore"):
                xn = xa - g / s
            bad = ~((xn > la) & (xn < ha)) | ~np.isfinite(xn)
            xn = np.where(bad, 0.5 * (la + ha), xn)
            xn = np.where(g == 0, xa, xn)
            conv = (np.abs(xn - xa) <= xtol * (1 + np.abs(xa))) | (g == 0) | (ha - la <= xtol * (1 + np.abs(xa)))
            x[active], lo[active], hi[active] = xn, la, ha
            active = active[~conv]
        if active.size:
            raise RuntimeError("batch yield solver failed to converge")
        return np.where(feasible, x, np.nan)
