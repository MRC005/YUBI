"""Price elasticity of demand for bond distribution.

A bond desk selling inventory to investors faces a demand curve: quote
richer (higher clean price / lower yield) and less volume clears. We model
constant-elasticity demand

    Q(P) = A * P ** e          ln Q = a + e ln P + noise

estimate ``e`` by OLS on historical RFQ / order data with heteroskedasticity-
robust (White HC1) standard errors, and use the fit to

* find the price that clears a target quantity, and
* find the margin-maximising price for a given inventory cost
  (Lerner rule  P* = c * e / (1 + e), only defined for elastic demand e < -1),

always clipped to a risk band around the fair value from the pricing engine
so demand modelling can never push a quote away from fair value by more
than the desk's limit.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np


def _student_t_quantile(p: float, dof: int) -> float:
    """Cornish-Fisher expansion of the Student-t quantile (accurate to ~1e-3 for dof >= 5)."""
    z = _normal_quantile(p)
    v = float(dof)
    return (z + (z**3 + z) / (4 * v) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * v**3))


def _normal_quantile(p: float) -> float:
    """Acklam's rational approximation (|rel err| < 1.2e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - lo:
        return -_normal_quantile(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


@dataclass(frozen=True)
class ElasticityFit:
    elasticity: float
    intercept: float
    std_error: float
    ci_low: float
    ci_high: float
    r_squared: float
    n_obs: int

    def quantity(self, price: float) -> float:
        return math.exp(self.intercept + self.elasticity * math.log(price))

    def price_for_quantity(self, quantity: float) -> float:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if abs(self.elasticity) < 1e-12:
            raise ValueError("perfectly inelastic demand: no price clears a target quantity")
        return math.exp((math.log(quantity) - self.intercept) / self.elasticity)

    def to_dict(self) -> dict:
        return asdict(self)


def fit_constant_elasticity(prices: Sequence[float], quantities: Sequence[float],
                            confidence: float = 0.95) -> ElasticityFit:
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("prices and quantities must be 1-D and the same length")
    n = p.size
    if n < 8:
        raise ValueError(f"need at least 8 observations, got {n}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("prices and quantities must be finite and strictly positive")
    x = np.log(p)
    y = np.log(q)
    xc = x - x.mean()
    sxx = float(xc @ xc)
    if sxx <= 1e-14 * n:
        raise ValueError("no price variation: elasticity is not identifiable")
    beta = float(xc @ (y - y.mean())) / sxx
    alpha = float(y.mean() - beta * x.mean())
    resid = y - alpha - beta * x
    # White HC1 robust variance of the slope.
    var_hc1 = float(np.sum(xc**2 * resid**2)) / sxx**2 * n / (n - 2)
    se = math.sqrt(var_hc1)
    tq = _student_t_quantile(0.5 + confidence / 2.0, n - 2)
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else 0.0
    return ElasticityFit(beta, alpha, se, beta - tq * se, beta + tq * se, r2, int(n))


@dataclass(frozen=True)
class DemandQuote:
    fair_clean: float
    quote_clean: float
    expected_quantity: float
    clipped: bool
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


def demand_aware_offer(fit: ElasticityFit, fair_clean: float, *, target_quantity: float | None = None,
                       inventory_cost: float | None = None, max_deviation_pct: float = 1.0) -> DemandQuote:
    """Offer price derived from the demand curve, bounded to ``fair * (1 +/- max_deviation_pct%)``."""
    if fair_clean <= 0 or not math.isfinite(fair_clean):
        raise ValueError("fair price must be positive and finite")
    if (target_quantity is None) == (inventory_cost is None):
        raise ValueError("give exactly one of target_quantity or inventory_cost")
    lo = fair_clean * (1 - max_deviation_pct / 100.0)
    hi = fair_clean * (1 + max_deviation_pct / 100.0)
    if target_quantity is not None:
        raw = fit.price_for_quantity(target_quantity)
        why = f"clears target quantity {target_quantity:g}"
    else:
        e = fit.elasticity
        if e < -1.0:
            raw = inventory_cost * e / (1.0 + e)
            why = f"Lerner-optimal markup for elasticity {e:.2f}"
        else:
            raw = hi
            why = f"demand inelastic (e={e:.2f}): margin rises with price, capped at risk band"
    quote = min(max(raw, lo), hi)
    return DemandQuote(fair_clean, quote, fit.quantity(quote), quote != raw, why)
