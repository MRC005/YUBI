"""Latency / throughput benchmark on a randomly drawn bond universe."""
from __future__ import annotations

import math
import platform
import time
from datetime import date

import numpy as np

from .datagen import random_universe
from .engine import PricingEngine


def _pct(samples: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(samples), p))


def run_benchmark(n_bonds: int = 5000, seed: int = 7, asof: date = date(2026, 12, 4)) -> dict:
    t0 = time.perf_counter()
    specs = random_universe(n_bonds, seed, asof)
    engine = PricingEngine(specs)
    t_build = time.perf_counter() - t0
    settle = asof
    ids = [s.bond_id for s in specs if s.maturity > settle]

    t0 = time.perf_counter()
    views = []
    for b in ids:
        try:
            views.append(engine.view(b, settle))
        except ValueError:
            continue  # e.g. settlement inside a final record-date shut period
    t_views = time.perf_counter() - t0
    ids = [v.spec.bond_id for v in views]
    rng = np.random.default_rng(seed + 1)
    yields = rng.uniform(-0.005, 0.20, len(ids))

    # Scalar path: per-call latency.
    lat_price, lat_yield, cleans = [], [], []
    for b, y in zip(ids, yields):
        s = time.perf_counter_ns()
        a = engine.from_yield(b, settle, float(y))
        lat_price.append((time.perf_counter_ns() - s) / 1e3)
        cleans.append(a.clean_price)
        s = time.perf_counter_ns()
        engine.from_clean_price(b, settle, a.clean_price)
        lat_yield.append((time.perf_counter_ns() - s) / 1e3)

    # Vectorised path.
    book = engine.batch(ids, settle)
    reps = 20
    s = time.perf_counter()
    for _ in range(reps):
        prices = book.clean_prices(yields)
    t_batch_price = (time.perf_counter() - s) / reps
    s = time.perf_counter()
    for _ in range(5):
        solved = book.yields_from_clean(prices)
    t_batch_yield = (time.perf_counter() - s) / 5

    max_price_diff = float(np.max(np.abs(prices - np.asarray(cleans))))
    max_yield_diff = float(np.nanmax(np.abs(solved - yields)))
    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "system": platform.system(),
                        "processor": platform.processor() or "unknown"},
        "universe": {"bonds": len(ids), "seed": seed, "settlement": settle.isoformat(),
                     "total_cashflows": int(sum(len(v.flows) for v in views))},
        "setup_seconds": {"validate_and_build_cashflows": t_build, "settlement_views": t_views},
        "scalar_price_from_yield_us": {"p50": _pct(lat_price, 50), "p99": _pct(lat_price, 99),
                                       "max": max(lat_price)},
        "scalar_yield_from_price_us": {"p50": _pct(lat_yield, 50), "p99": _pct(lat_yield, 99),
                                       "max": max(lat_yield)},
        "batch_price_from_yield": {"seconds": t_batch_price,
                                   "bonds_per_second": len(ids) / t_batch_price},
        "batch_yield_from_price": {"seconds": t_batch_yield,
                                   "bonds_per_second": len(ids) / t_batch_yield},
        "scalar_vs_batch_parity": {"max_abs_clean_price_diff": max_price_diff,
                                   "max_abs_yield_roundtrip_err": max_yield_diff},
        "speedup_batch_vs_scalar_pricing": (sum(lat_price) / 1e6) / t_batch_price if t_batch_price > 0 else math.inf,
    }
