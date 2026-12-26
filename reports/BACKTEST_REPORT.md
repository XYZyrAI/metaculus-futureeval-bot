# FutureEval Bot — Offline Backtest Report

> **Generated:** `2026-12-26T19:48:49Z` | **Network Guard:** `HARD-BLOCKED (True)` | **API Spend:** `$0.00` (0 external calls)

> **Dataset Disclaimer:** Offline calibrated historical/synthetic fixtures generated deterministically with strict temporal cutoffs (all mock news published_at <= cutoff_time) and zero lookahead leakage. Not live Metaculus tournament outcomes. Raw model draws simulate empirically documented LLM behaviors (correlated shared-news errors, logit overconfidence ~1.32-1.55x, and narrow numeric spread ~0.56-0.68x).

## 1. Headline Strategy Comparison (All 48 Questions — Bot Production Defaults)

Active production defaults from `src/futureeval_bot/calibration.py`: `extremize_d=0.95`, `base_rate_alpha=0.25`, `cdf_base_tail_mix=0.12`, `mc_temperature_d=0.9`.

| Strategy | Binary Baseline ↑ | Binary Brier ↓ | Binary LogLoss ↓ | Binary ECE ↓ | Num+Disc Log ↑ | Num+Disc CRPS ↓ | 90% Cov (target 90%) | MC Baseline ↑ | MC Brier ↓ | Overall Baseline ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base-Rate Only | +12.47 | 0.2101 | 0.6067 | 0.1800 | +13.71 | 0.1196 | 94.4% | +13.64 | 0.6472 | **+13.08** |
| Single Raw Uncalibrated LLM | +18.92 | 0.1878 | 0.5620 | 0.1359 | -5.00 | 0.1136 | 61.1% | -3.47 | 0.6988 | **+7.15** |
| Naive Simple Avg Ensemble | +13.39 | 0.2028 | 0.6003 | 0.1992 | +16.26 | 0.1064 | 72.2% | +5.02 | 0.7001 | **+13.42** |
| **Upgraded FutureEval Bot** | +17.62 | 0.1941 | 0.5710 | 0.1787 | +25.03 | 0.1006 | 88.9% | +9.39 | 0.6680 | **+19.37** |

## 2. Out-of-Sample Split Check (Train 24 vs Held-Out Test 24 — Production Defaults)

| Split | Base-Rate Only | Single Raw LLM | Naive Simple Avg | Upgraded Bot | Bot Δ vs Naive Avg | Bot Δ vs Raw LLM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train (n=24)** | +21.25 | +6.40 | +9.34 | **+17.29** | +7.95 | +10.89 |
| **Held-Out Test (n=24)** | +4.92 | +7.90 | +17.50 | **+21.45** | +3.94 | +13.54 |

## 3. Sensitivity Sweep Diagnostic (Avoiding Small-Sample Overfitting)

Grid search over `d in [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25]` × `alpha in [0.15, 0.25, 0.35, 0.45]` (selecting best solely on the `n=12` binary train split):

- **Production defaults (`d=0.95`, `alpha=0.25`):** Binary Baseline `+17.62`, Binary ECE `0.1787`, Num+Disc Log `+25.03`, Overall `+19.37`.
- **Train-grid-picked (`d=0.7`, `alpha=0.45`):** Binary Baseline `+16.61`, Binary ECE `0.1995`, Num+Disc Log `+24.11`, Overall `+18.52`.

> Note: Grid-tuning `alpha` on `n=12` binary train flips can over-anchor to train sampling noise; keeping `d` conservative near `0.90–1.05` and `alpha` moderate near `0.25` matches the empirical Metaculus Summer 2026 bot survey finding (`extremizing r = -0.26` negative correlation when naively applied).

## 4. Stress-Test Regimes

| Regime | Raw LLM Baseline ↑ | Naive Avg Baseline ↑ | Upgraded Bot Baseline ↑ | Gain vs Raw LLM | Gain vs Naive Avg |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Standard Empirical LLM** | +7.15 | +13.42 | **+19.37** | +12.21 | +5.95 |
| **Severe Overconfidence** | -1.96 | +8.54 | **+17.42** | +19.38 | +8.89 |
| **Already Well-Calibrated** | +15.61 | +16.43 | **+19.63** | +4.02 | +3.20 |

## 5. Exact Scoring Definitions (Verified vs `docs/template_notes.json`)

- **Binary Baseline Score:** Exact Metaculus formula `100 * (log2(p_outcome) + 1)` (`= 100 * (ln(p_outcome) - ln(0.5)) / ln(2)`).
- **Numeric / Discrete Baseline Score:** Exact Metaculus formula `100 * ln(pmf[b] / baseline) / 2`, where `baseline = 0.05` on open outside buckets and `(1 - 0.05 * open_bounds_count) / (len(cdf) - 1)` inside bounds.
- **CRPS:** Proper Continuous Ranked Probability Score evaluated on the normalized `[0, 1]` CDF grid (lower is better).
- **Multiple-Choice Baseline Score:** Unified proper score `100 * ln(p_winner * K) / ln(K)` (0 at uniform `1/K`, +100 at certainty right; matches binary `K=2`).
- **Expected Calibration Error (ECE):** 10 equal-width probability bins across all binary questions.

## 6. Interactive Dashboard

Open `reports/backtest_dashboard.html` for interactive dark-theme charts, train/test toggle, reliability diagram, sensitivity sweep curves, and searchable per-question score explorer.
