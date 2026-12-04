**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Machum Roy Choudhury
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT), Vellore | 23BCE0287
**GitHub Repository Link:** https://github.com/MRC005/YUBI
**Target Commit Hash:** eef744c79c2e742e656561a8e792cf8938bb2ce6

## 1. Problem Definition
Turn term sheets and noisy quotes into exact, reproducible prices, yields and risk across all market conventions (day counts, stubs, holidays, ex-coupon, amortisation), keep bad ticks off the marks, and revalue whole books fast. "Price elasticity of demand" means two sensitivities: of price to yield (duration), and of investor demand to the quoted price (for distributing inventory).

## 2. Solution Approach
1. Load term sheets: validate them, build cash flows once, keep them immutable.
2. Stream price or yield quotes: validate, set T+n settlement on the bond's calendar, convert price⇄yield, filter.
3. Publish per-quote analytics and end-of-day marks: clean/dirty/accrued, YTM, durations, convexity, DV01, Z-spread.
4. Fit demand elasticity from RFQ history and propose an offer (target size or max margin), clipped to a band around fair value.

**Trade-offs:** a Python reference path using `math.fsum`, for verifiability, plus a NumPy batch path for throughput. Implausible prices are rejected, not clamped: fail loudly rather than be silently wrong.

## 3. User Interface
- CLI: `run`, `price`, `cashflows`, `bench`, `serve`.
- JSON HTTP API: `/analytics`, `/bonds`, `/bonds/{id}/cashflows`, `/health`.
- Machine-readable outputs: CSV/JSON in `out/`.

## 4. Architecture & Technical Approach
**Pricing:** Dirty = Σ CFᵢ·(1+y/f)^(−tᵢ). tᵢ starts at the remaining accrual fraction (DSC/E), then adds 1 per regular period and the day-count fraction × f per stub. This reproduces Excel PRICE/YIELD/DURATION/MDURATION to every published digit and gives exact par on coupon dates. SEBI XIRR (ACT/365 annual) and continuous conventions are also supported.

**Data structures:** frozen dataclasses. A `SettlementView` (flows plus discount times) is memoised per (bond, date), so the hot path is pure arithmetic. The batch path packs views into padded N×M arrays.

**Algorithms:** a bracketing Newton/bisection solver, guaranteed to converge because PV falls strictly as yield rises. Discounting uses exp(−t·log1p(y/f)) for precision. Demand is fitted as ln Q = a + e·ln P by OLS with White-HC1 standard errors. Log-linear discount-factor curves keep forwards non-negative.

## 5. Invariants & Edge Conditions
Guaranteed and tested: prices within 5e-15 (relative) of 50-digit arithmetic and yields within 1e-14; yield⇄price round-trips; strict monotonicity and convexity; clean = dirty − accrued exactly; principal conserved exactly; bit-identical output across runs and threads (across macOS/Linux, ≤1.2e-14 from libm last-bit rounding; the pinned container is the reference); no bad tick moves a mark.

Adversarial cases: NaN/inf, crossed, too-wide, stale, out-of-order and unknown-bond ticks; a 20% fat-finger print; a solvable-but-absurd price (1e12 → −62%); settlement before issue, after maturity, on coupon dates and in shut periods; Feb-29/EOM rolls, 1-day stubs, negative yields, malformed inputs, 16-thread cold-cache contention; 2,100 random out-of-sample bonds.

## 6. Benchmarks
Environment: Apple arm64, Python 3.12.12, NumPy 2.1.3, single process. Universe: 5,000 random bonds, 261,375 cash flows, seed 7.

| Metric | Result |
|---|---|
| Scalar price-from-yield p50 / p99 | 23 µs / 208 µs |
| Scalar yield-from-price p50 / p99 | 101 µs / 1.06 ms |
| Batch pricing | 415k bonds/s |
| Batch yield solving | 38k bonds/s (6.3k before active-set solving) |
| Batch vs scalar | ≤1.2e-13 |
| Demand fit (true e = −120) | ê = −111.7, 95% CI [−127.7, −95.7] |
| `make run` from clean | 26 s |
| Docker: no-cache build / run | 31 s / 19 s |

## 7. Trade-Offs & Scalability
- Memoised views trade memory for latency; dense padding trades wasted cells for SIMD throughput.
- 10× bottlenecks (50k bonds, 100k quotes/s): cash-flow construction (~1 ms/bond, pure Python), the GIL-bound scalar quote path (~10k quotes/s per core), and padding (one 30-year monthly bond forces M = 360 for every row).
- Remediation: shard bonds across stateless worker processes; micro-batch ticks into `BatchBook`; bucket rows by schedule length; persist cash flows in a columnar store; move the hot kernel to Numba or Rust, keeping the fsum path as the oracle.

## 8. AI Assistance Audit Log
Tools: Claude Code (Anthropic Claude Opus) for code, tests and docs, all verified by the tests above. AI-introduced flaws that were caught:
1. **Precision bug:** generated `(1+y/f)**-t`. The 50-digit test failed (2.3e-14 relative on 330-period bonds): forming 1+y/f rounds y/f, and the power amplifies that t-fold. Fixed with `exp(-t·log1p(y/f))`; now below 5e-15.
2. **Ordering:** sorted ticks by event time, which silently re-sequenced late ticks so out-of-order detection never fired. Fixed: arrival order with explicit rejection.
3. **Semantics:** computed USD/EUR Z-spreads against the INR curve (−364 bp). Fixed with a currency guard.
4. **Missing bound:** accepted a solvable but absurd price. Fixed with an implied-yield range check.
