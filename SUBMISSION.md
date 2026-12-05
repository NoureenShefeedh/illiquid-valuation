# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Noureen K Shefeedh
**Institution & Roll Identifier:** VIT Chennai | 23BAI1306
**GitHub Repository Link:** https://github.com/NoureenShefeedh/illiquid-valuation
**Target Commit Hash:** a29d274 for the code (CI green); later commits only edit this file

## 1. Problem Definition

Yubi needs a bond valuation tool. It should help find the price of bonds that are not bought or sold very often, so there is no recent market price to look at. The hard part is not just giving a price. Obviously a price alone is not enough, we also need to say how much to trust it. The data is quite sparse and noisy, and the market can change suddenly.

## 2. Solution Approach with Use Case

Example: a trader asks the price of a 5 year BBB bond that last traded 20 days ago.

1. Estimate the credit spread from similar bonds (rating, tenor, sector, liquidity) plus the bond's own past trades, used less when there are few.
2. Add an interval built from how wrong the model was on recent trades, and turn it into a price interval.
3. If the price interval is wider than 3 points, say ABSTAIN.
4. As new trades come in, the intervals adjust.

Trade-offs: conformal, not average ± standard deviation, because trade errors have heavy tails and the normal band fails for weak ratings. The guarantee is on average, not per bond. The model is linear so every thing about it is easy to explain. The 3 point limit is a business choice, not tuned.

## 3. User Interface Design

Command line: `quote`, `demo`, `bench`, `run`.

## 4. System Architecture & Technical Approach

Model: spread = peers' prediction + bond effect. Bond effect = n/(n+k) × the bond's mean residual, with `k = σ_e²/σ_b²`, so thinly traded bonds fall back to peers.
Conformal: score |r|/s(x), s(x) a learned difficulty scale; quantile rank ⌈(n+1)(1−α)⌉; groups = rating × liquidity tercile.
Online update (ACI): `α_{t+1} = α_t + γ(α − miss_t)`, γ = 0.05, 400-trade windows, chosen on separate seeds.
Price interval = [P(y_high), P(y_low)], exact because price falls as yield rises.
Data: synthetic with known true prices (300 bonds, 500 days, heavy-tailed noise, drift, shock), split by time.

## 5. Invariants, Concurrency & Edge Conditions

Tested: price falls as yield rises; interval contains the estimate; yield and price coverage are identical; train < calibration < test in time; online intervals use only past labels; same seed, same output.
Edge cases: calibration set too small (refuse); unseen bond gets the peer price; tiny group uses the global one; bad inputs rejected. Adversarial: heavy tails, +150 bps shock, wrong models, thin history.

## 6. Empirical Benchmarks & Performance Metrics

Setup: 2-CPU Linux, Python 3.13, 20 seeds, target coverage 90%.
Coverage / worst rating bucket / width (bps): normal band 0.896 / 0.617 / 62.9; static conformal 0.866 / 0.544 / 55.6; online ACI 0.896 / 0.866 / 59.9.
Shock at day 400: static 0.718, ACI 0.893 at about 296 bps width, recovered in about 17 days. Wrong model: coverage stays 0.90 while error goes 13 to 188 bps. Abstention at 3 points prices 72.5% of bonds in calm markets (error 10.6 bps vs 17.9 abstained) and 43.1% in a shock (33.9 vs 173.3).
Speed: about 1.4M quotes/s in batch; one quote p50 1.07 ms, p99 2.4 ms.

## 7. Trade-Off Analysis & Scalability Limits

What I pay is width: after a shock coverage holds but intervals get about 5 times wider, because the price model is not refitted. Obviously a rolling refit would be better. Shrinkage helps only with about 10 or more trades per bond; with 1 or 2 it is slightly worse than ignoring history. All data is synthetic.
At 10 times more bonds I would replace bisection (2.5 µs per bond) with Newton's method, pandas single-quote overhead (about 1 ms) with numpy lookups, and vectorise the online loop.

## 8. AI Assistance Audit Log

Tool: Claude (Sonnet 5.5) wrote most of the code; I ran it on my Windows machine and the numbers matched.
Problems: (1) AI said the normal band under-covers; it actually over-covers on average (0.929) and fails for weak ratings (0.617). (2) Some tests had `or True` and could never fail; rewritten. (3) The first thin-data study was 96% well-traded bonds; redesigned. (4) Time-split coverage was 0.866; a random-split control gave 0.900, so the cause was drift, not a bug. (5) The demo quoted trades it was calibrated on; fixed. (6) The Dockerfile could not import its own package; GitHub Actions caught it.
