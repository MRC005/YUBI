"""Safeguarded Newton root finder for monotone pricing functions.

Bond PV is strictly decreasing in yield when all cash flows are positive, so
a bracketing Newton/bisection hybrid is guaranteed to converge: every
iteration shrinks the bracket, Newton steps that would leave it are replaced
by bisection. There is no randomness and the iteration order is fixed, so
identical inputs always produce bit-identical outputs.
"""
from __future__ import annotations

import math
from typing import Callable


class NoSolutionError(ValueError):
    """Target value is outside the range the function can reach in the bracket."""


class ConvergenceError(RuntimeError):
    pass


ValueAndSlope = Callable[[float], tuple[float, float]]


def solve_decreasing(fn: ValueAndSlope, target: float, lo: float, hi: float, x0: float,
                     *, xtol: float = 1e-15, max_iter: int = 200) -> tuple[float, int]:
    """Solve ``fn(x)[0] == target`` for a strictly decreasing ``fn`` on ``[lo, hi]``.

    Returns ``(root, iterations)``.
    """
    if not (math.isfinite(target) and lo < hi):
        raise NoSolutionError(f"invalid target/bracket: target={target}, [{lo}, {hi}]")
    g_lo = fn(lo)[0] - target
    g_hi = fn(hi)[0] - target
    if g_lo < 0.0:
        raise NoSolutionError(f"target {target:.10g} exceeds the maximum reachable value {target + g_lo:.10g}")
    if g_hi > 0.0:
        raise NoSolutionError(f"target {target:.10g} is below the minimum reachable value {target + g_hi:.10g}")
    if g_lo == 0.0:
        return lo, 0
    if g_hi == 0.0:
        return hi, 0

    x = min(max(x0, lo), hi)
    if not lo < x < hi:
        x = 0.5 * (lo + hi)
    for it in range(1, max_iter + 1):
        value, slope = fn(x)
        g = value - target
        if g == 0.0:
            return x, it
        if g > 0.0:
            lo = x
        else:
            hi = x
        x_new = x - g / slope if slope < 0.0 and math.isfinite(slope) else math.nan
        if not lo < x_new < hi:
            x_new = 0.5 * (lo + hi)
        if abs(x_new - x) <= xtol * (1.0 + abs(x)) or hi - lo <= xtol * (1.0 + abs(x)):
            return x_new, it
        x = x_new
    raise ConvergenceError(f"no convergence after {max_iter} iterations (bracket [{lo}, {hi}])")
