# YUBI — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing engine: term-sheet
conventions, day-count fractions, cash-flow schedules, market-data ingestion,
yield/price/risk analytics, curve-relative value (Z-spread), and a
price-elasticity-of-demand model for distribution pricing.

## One command

```bash
make run
```

Creates a venv from the fully pinned `requirements.lock`, runs the 147-test
invariant suite, then runs the end-to-end pipeline on `data/sample/` and the
benchmark. **≈26 s from a clean checkout** (Apple M-series; budget is 3 min).
Outputs land in `out/`.

Container alternative (pinned `python:3.12.8-slim-bookworm` base):

```bash
docker build -t yubi-bondengine . && docker run --rm yubi-bondengine
```

Verified with Docker 29.5 (Colima, arm64): with the base image cached, a no-cache
build takes ≈31 s and the run (147 tests + pipeline) ≈19 s. The first build also
pulls the ~50 MB base image, so it depends on network speed.

**Reproducibility:** repeated runs on one platform are bit-identical, and so are
16 threads sharing one engine. Across operating systems, `exp`/`log1p` in macOS
libm and Linux glibc may round the last bit differently: the container's output
matched a native macOS run byte-for-byte on EOD marks, and within 1.2e-14
relative on 37 of 8 676 quote-level values. The pinned image fixes the math
library, so the container is the reference for bit-exact reproduction.

Other entry points:

```bash
make test                                   # test-suite only
make bench                                  # 20 000-bond benchmark
make serve                                  # JSON HTTP API on :8080
PYTHONPATH=src .venv/bin/python -m bondengine price IN-GSEC-7.18-2033 --settle 2026-12-04 --yield 0.065
PYTHONPATH=src .venv/bin/python -m bondengine cashflows IN-NCD-A-10.50-2028-AMORT
```

## Execution flow (`make run`)

```
data/sample/term_sheets.json ──► BondSpec.validate ──► schedule ──► cash flows   (built once, cached, immutable)
data/sample/holidays.json    ──► HolidayCalendar ─────┘
data/sample/quotes.csv ──► validate_raw ──► settle = T+n (calendar) ──► SettlementView (memoised per bond/day)
                              │                                            │
                              ▼                                            ▼
                     reject: NaN / crossed /                 price⇄yield (safeguarded Newton)
                     unknown / too wide                      accrued, durations, convexity, DV01
                                                             Z-spread vs data/sample/curve.json
                                                                          │
                                         QuoteBook.admit ◄────────────────┘
                                         reject: out-of-order / stale / unconfirmed jump / absurd implied yield
                                                  │
                                                  ▼
                 out/quote_results.csv ─► EOD marks (out/eod_marks.csv) ─► vectorised batch re-valuation
                                                  │                         + invariant self-check
data/sample/rfq_history.csv ─► elasticity fit (OLS, HC1 SE) ─► demand-aware offer clipped to risk band (out/demand.json)
random 5 000-bond universe  ─► latency / throughput benchmark (out/benchmark.json)
```

`out/report.json` aggregates everything; the run exits non-zero if any
invariant check fails.

## Architecture

| Module | Responsibility |
|---|---|
| `dates.py` | month arithmetic with end-of-month rule; always rolls from a fixed anchor (no drift) |
| `daycount.py` | 30/360 US, 30E/360, 30E/360 ISDA, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (with notional periods for stubs) |
| `calendar.py` | holiday calendars; Following / Modified Following / Preceding / Modified Preceding |
| `schedule.py` | coupon schedules: short/long front/back stubs, explicit first coupon, EOM |
| `instruments.py` | immutable, validated `BondSpec` term sheet (fixed, zero, amortising, ex-coupon/record date, redemption premium) |
| `cashflows.py` | coupon/principal flows per 100 original face; outstanding notional for amortisers |
| `pricing.py` | settlement view, accrued (incl. negative ex-coupon accrued), price⇄yield, Macaulay/modified duration, convexity, DV01, yield elasticity |
| `solver.py` | bracketing Newton/bisection hybrid — guaranteed convergence on monotone PV |
| `curve.py` | zero curve (linear-zero / log-linear-DF), forward-valued curve pricing, Z-spread |
| `market_data.py` | quote validation and per-bond mark state (stale, out-of-order, fat-finger filter) |
| `demand.py` | constant-elasticity demand fit with robust CI; target-quantity and Lerner-optimal offers |
| `batch.py` | NumPy-vectorised pricing and lock-step yield solving across thousands of bonds |
| `engine.py` | façade: loading, caching, settlement dates, quote-stream processing |
| `server.py` / `cli.py` | stdlib HTTP API and command-line interface |
| `datagen.py` / `benchmark.py` | deterministic random bond universes, quote tapes, RFQ history; benchmark |

### Yield conventions

| Convention | Formula | Used for |
|---|---|---|
| `PERIODIC` | Σ CF·(1+y/f)^-t, t in coupon periods (DSC/E) | G-Secs/SDLs, US Treasuries, Eurobonds; matches Excel PRICE/YIELD |
| `ANNUAL_ACT365` | Σ CF·(1+y)^-(days/365) on payment dates | SEBI XIRR convention for Indian corporate bonds / NCDs |
| `CONTINUOUS` | Σ CF·e^(-y·days/365) | quant / curve work |

## HTTP API

```bash
curl -s localhost:8080/health
curl -s localhost:8080/bonds/IN-GSEC-7.18-2033/cashflows
curl -s -XPOST localhost:8080/analytics -d '{"bond_id":"IN-GSEC-7.18-2033","trade_date":"2026-12-03","clean_price":103.35}'
```

## Tests (`tests/`)

* **Reference parity** — Microsoft Excel PRICE, YIELD, DURATION, MDURATION examples; ISDA day-count memo examples.
* **Numerical parity** — every price compared with a 50-digit `mpmath` evaluation (worst relative error < 5e-15; yield error < 1e-14).
* **Property tests (Hypothesis, derandomised)** — yield⇄price round-trip, strict monotonicity & convexity, duration = finite difference, accrued bounds, schedule contiguity, day-count antisymmetry/additivity, bit-identical determinism.
* **Adversarial** — NaN/inf/negative/crossed/stale/out-of-order/fat-finger ticks, unreachable prices, solvable-but-absurd prices, settlement before issue / after maturity / in the final shut period, malformed term sheets and curves, bad HTTP requests.
* **Out-of-sample stress** — 2 100 randomly drawn term sheets across every convention combination, random settlement dates and yields.
* **Concurrency** — 16 threads pricing against a cold shared cache must match single-threaded results exactly.
* **Statistics** — elasticity estimator recovers the true value, and its 95 % CI covers it in 90–99 % of 300 simulations.

## Data

`data/sample/` holds 12 illustrative term sheets (G-Sec, SDL, T-bill, AAA/AA/A/BBB NCDs including amortising,
odd-first-coupon and back-stub bonds, UST, US corporate EOM, Eurobond), an illustrative INR zero curve,
illustrative holiday lists, and a quote tape and RFQ history generated by `python -m bondengine gen-sample`
(seeded, reproducible). Market levels are synthetic, not live data.
