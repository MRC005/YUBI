"""Deterministic synthetic data for stress tests, benchmarks and the demo.

Nothing in the engine depends on this module; it exists so that tests and
benchmarks run against thousands of *randomly drawn* term sheets (every
day-count, frequency, stub, calendar and yield convention combination)
rather than a hand-picked set, which is what guards against over-fitting.
"""
from __future__ import annotations

import csv
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from .calendar import BusinessDayConvention
from .daycount import DayCount
from .instruments import AmortizationStep, BondSpec, YieldConvention
from .schedule import StubType


def random_bond(rng: np.random.Generator, idx: int, asof: date) -> BondSpec:
    freq = int(rng.choice([0, 1, 2, 4, 12], p=[0.1, 0.25, 0.4, 0.15, 0.1]))
    dcs = [d for d in DayCount if not (freq == 0 and d is DayCount.ACT_ACT_ICMA)]
    dc = dcs[int(rng.integers(len(dcs)))]
    issue = asof - timedelta(days=int(rng.integers(1, 3650)))
    tenor_days = int(rng.integers(60, 365 * 30))
    maturity = max(issue + timedelta(days=tenor_days), asof + timedelta(days=int(rng.integers(30, 365 * 30))))
    conv = YieldConvention(rng.choice([c.value for c in YieldConvention], p=[0.6, 0.3, 0.1]))
    coupon = 0.0 if freq == 0 else round(float(rng.uniform(0.0, 0.15)), 4)
    stub = StubType(rng.choice([s.value for s in StubType]))
    amort: tuple[AmortizationStep, ...] = ()
    spec_kwargs = dict(
        bond_id=f"SYN{idx:06d}", issue_date=issue, maturity=maturity, coupon_rate=coupon,
        frequency=freq, day_count=dc, eom=bool(rng.integers(2)), stub=stub,
        business_day_convention=BusinessDayConvention(rng.choice([b.value for b in BusinessDayConvention])),
        ex_coupon_days=int(rng.choice([0, 0, 0, 7, 15])) if freq else 0,
        yield_convention=conv, compounding_frequency=int(rng.choice([1, 2])) if freq == 0 else None,
        redemption=float(rng.choice([100.0, 100.0, 100.0, 101.0])),
    )
    if freq and rng.random() < 0.15:
        # Draft a bond, then pick some of its interior coupon dates for amortisation.
        from .calendar import WEEKENDS_ONLY
        from .cashflows import build_cashflows
        draft = BondSpec(**spec_kwargs)
        dates = [cf.accrual_end for cf in build_cashflows(draft, WEEKENDS_ONLY)][:-1]
        dates = [d for d in dates if d > issue]
        if len(dates) >= 2:
            k = int(rng.integers(1, min(len(dates), 6) + 1))
            chosen = sorted(rng.choice(len(dates), size=k, replace=False))
            frac = round(0.8 / k, 6)
            amort = tuple(AmortizationStep(dates[i], frac) for i in chosen)
            spec_kwargs["redemption"] = 100.0
    spec_kwargs["amortization"] = amort
    return BondSpec(**spec_kwargs)


def random_universe(n: int, seed: int, asof: date) -> list[BondSpec]:
    """Draw ``n`` valid bonds. Draws the engine rightly rejects (e.g. a 1-day
    stub whose adjusted payment date collides with the next one) are redrawn."""
    from .calendar import WEEKENDS_ONLY
    from .cashflows import build_cashflows
    rng = np.random.default_rng(seed)
    out: list[BondSpec] = []
    while len(out) < n:
        try:
            spec = random_bond(rng, len(out), asof)
            build_cashflows(spec, WEEKENDS_ONLY)
        except ValueError:
            continue
        out.append(spec)
    return out


def synthetic_rfq_history(n: int, seed: int, *, true_elasticity: float, fair: float = 100.0,
                          base_qty: float = 50.0, noise: float = 0.25,
                          width: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
    """Draw (price, quantity) pairs from Q = A * P**e * lognormal noise,
    prices uniform in fair * (1 +/- width)."""
    rng = np.random.default_rng(seed)
    prices = fair * (1.0 + rng.uniform(-width, width, n))
    a = math.log(base_qty) - true_elasticity * math.log(fair)
    qty = np.exp(a + true_elasticity * np.log(prices) + rng.normal(0.0, noise, n))
    return prices, qty


def write_sample_quotes(path: Path, marks: dict[str, tuple[str, float]], start: datetime, seed: int) -> None:
    """Quote tape with realistic noise plus deliberately injected bad ticks.

    ``marks`` maps bond_id -> (quote_type, level). Injected faults: crossed
    market, NaN, unknown instrument, fat-finger jump (and a later confirming
    move), out-of-order and stale timestamps.
    """
    rng = np.random.default_rng(seed)
    rows = []
    seq = 0
    t = start
    ids = sorted(marks)
    for step in range(40):
        for bid_id in ids:
            qtype, level = marks[bid_id]
            t += timedelta(seconds=int(rng.integers(5, 90)))
            if qtype == "PRICE":
                mid = level * (1 + rng.normal(0, 0.0008)) + 0.002 * step
                half = abs(rng.normal(0.06, 0.02)) + 0.01
                bid, ask = mid - half, mid + half
            else:
                mid = level + rng.normal(0, 0.0003)
                half = abs(rng.normal(0.0004, 0.0001)) + 0.00005
                bid, ask = mid + half, mid - half
            rows.append([seq, t.isoformat(), bid_id, f"{bid:.6f}", f"{ask:.6f}", qtype, "DEALER"])
            seq += 1
    faults = [
        ("CROSSED", lambda r: [r[0], r[1], r[2], r[4], r[3], r[5], "BAD"]),
        ("NAN", lambda r: [r[0], r[1], r[2], "nan", r[4], r[5], "BAD"]),
        ("UNKNOWN", lambda r: [r[0], r[1], "NO-SUCH-BOND", r[3], r[4], r[5], "BAD"]),
    ]
    for i, (_, f) in enumerate(faults):
        rows[25 + 17 * i] = f(rows[25 + 17 * i])
    # Fat-finger: a single price print 20 % off for the first PRICE bond.
    price_ids = [b for b in ids if marks[b][0] == "PRICE"]
    if price_ids:
        victim = next(r for r in rows[200:] if r[2] == price_ids[0] and r[5] == "PRICE")
        victim[3] = f"{float(victim[3]) * 0.8:.6f}"
        victim[4] = f"{float(victim[4]) * 0.8:.6f}"
        victim[6] = "FATFINGER"
    # Out-of-order (timestamp 10 minutes in the past) and stale (2 days old) ticks.
    last = rows[-1]
    rows.append([len(rows), (t - timedelta(minutes=10)).isoformat(), last[2], last[3], last[4], last[5], "LATE"])
    rows.append([len(rows), (t - timedelta(days=2)).isoformat(), rows[0][2], rows[0][3], rows[0][4], rows[0][5], "STALE"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "timestamp", "bond_id", "bid", "ask", "quote_type", "source"])
        w.writerows(rows)
