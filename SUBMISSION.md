# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** TODO full name
**Institution & Roll Identifier:** TODO college | TODO roll number
**GitHub Repository Link:** https://github.com/NoureenShefeedh/illiquid-valuation
**Target Commit Hash:** TODO (git rev-parse HEAD, before 5 PM Sunday)

## 1. Problem Definition
Illiquid bonds rarely trade, so there is no market print to read. The system must output a price **and** a statement of how far to trust it, and must know when not to answer. Difficulties: sparse, noisy, fat-tailed data; markets that drift or shock; and coverage that must hold inside credit buckets, not only on average.

## 2. Solution Approach with Use Case
A desk asks for a 5-year BBB NBFC bond that last traded 20 days ago.
1. Read the benchmark curve; predict the credit spread from comparables (rating, tenor, sector, liquidity) plus the bond's own shrunk history.
2. Wrap the yield in a conformal interval; map it exactly to a price interval.
3. If the price interval exceeds 3 points, return `ABSTAIN`.
4. As trades print, adaptive conformal inference (ACI) widens or narrows later intervals.

Trade-offs: conformal over Bayesian (no distributional assumption, but guarantees are marginal); yield-space intervals (price is monotone in yield, so coverage transfers exactly); a linear comparables model over boosting (shrinkage stays explainable); the 3-point limit is a business parameter, not a tuned one.

## 3. User Interface Design
CLI: `quote` (one bond: price, interval, verdict), `demo`, `bench`, `run`.

## 4. System Architecture & Technical Approach
Model: spread = x'β + b_i + e; b_i = n/(n+k)·mean residual, k = σ_e²/σ_b² (empirical Bayes), so a thinly traded bond collapses to its peers.
Conformal: score |r|/s(x) with learned difficulty s(x); quantile rank ⌈(n+1)(1−α)⌉; Mondrian groups = rating × liquidity tercile (global fallback if a group is too small).
ACI: α_{t+1} = α_t + γ(α − miss_t), γ = 0.05, 400-observation rolling windows, tuned on held-out seeds 100–109, never on evaluation seeds.
Data: synthetic universe with known truth (300 bonds, 500 days, Student-t(3) heteroskedastic noise, latent drift, optional shock). Splits are time-ordered. Stack: numpy, pandas, scipy.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (all tested): price strictly decreases in yield; interval contains the point estimate; yield and price coverage events are identical; train < calibration < test in time; online intervals depend only on past labels (corrupting future labels leaves earlier intervals bit-identical); fixed seed gives identical output.
Edge cases: calibration set too small returns an infinite quantile and the system refuses; unseen bond equals the peer prediction exactly; empty Mondrian group falls back to global; invalid inputs rejected.
Adversarial: fat tails, a +150 bps benchmark shock with stressed-credit widening, deliberately misspecified models, thin history.

## 6. Empirical Benchmarks & Performance Metrics
Environment: 2-CPU Linux, Python 3.13, numpy 2.5.5; 20 seeds (10 for secondary studies); target coverage 90%.

| Method | Coverage | Worst rating bucket | Width bps |
|---|---|---|---|
| Gaussian band | 0.896 | 0.617 | 62.9 |
| Static split conformal | 0.866 | 0.544 | 55.6 |
| Online ACI | 0.896 | 0.866 | 59.9 |

Shock at day 400: static 0.718, ACI 0.893 at ~296 bps width; ACI recovers within ~17 days. Misspecification: coverage stays 0.90 while error rises 13 to 188 bps. Thin data: coverage 0.896–0.897 from 0 to all trades. Abstention (3-point rule): prices 72.5% calm (error 10.6 vs 17.9 bps abstained), 43.1% under shock (33.9 vs 173.3 bps).
Speed: ~1.4M quotes/s batched (100k bonds, 71 ms); single-bond quote p50 1.07 ms, p99 2.4 ms.

## 7. Trade-Off Analysis & Scalability Limits
Validity is bought with width: after a shock ACI keeps coverage but intervals grow ~5x because the point model does not refit; abstention contains this. Shrinkage helps only from ~10 trades per bond. Results are synthetic.
At 10x: bisection (2.5 µs/bond) becomes Newton with a bisection fallback; pandas per-call overhead (dominant single-quote cost) becomes precomputed numpy quantile lookups; the per-day Python ACI loop is vectorised; add rolling model refit after detected shocks.

## 8. AI Assistance Audit Log
Tool: Claude (Sonnet 5.5) generated most code; results were reproduced independently on my Windows machine (identical numbers).
Flaws found: (1) AI predicted a Gaussian band under-covers; measured it over-covers on average (0.929 vs 0.90) and fails in weak buckets (0.617). (2) Tests with `or True` and a meaningless division could never fail; rewritten to assert real properties. (3) The first cold-start study used the natural test set, where 96% of rows came from well-traded bonds; redesigned by truncating each bond's history. (4) Expected 0.90 coverage on the time split, got 0.866; a random-split control gave exactly 0.900, isolating drift (not a bug). (5) The demo quoted rows it had calibrated on; recalibrated on earlier data only.
