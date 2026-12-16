# ENS × QRT Challenge — Asset Allocation Return Sign Prediction

Modular, leak-free, memory-efficient machine learning pipeline for the [QRT Asset Allocation Performance Prediction Challenge](https://challengedata.ens.fr/participants/challenges/167/).

## Problem Overview

Each row (`ROW_ID`) represents an anonymized `(TS, ALLOCATION)` pair (`527,073` training rows across `2,522` dates `DATE_0001`–`DATE_2522`, and `31,870` strictly future test rows across `120` dates `DATE_2523`–`DATE_2642`, sharing the exact same `278` allocations and `4` `GROUP` clusters):
- **Historical Returns (`RET_1` to `RET_20`):** Past 20 daily returns of the allocation.
- **Signed Volumes (`SIGNED_VOLUME_1` to `SIGNED_VOLUME_20`):** Rolling-rescaled signed trading volumes (`SIGNED_VOLUME_1` is missing in ~73.5% of train / ~75.0% of test rows, handled explicitly via missingness flags).
- **Turnover (`MEDIAN_DAILY_TURNOVER`):** Median daily portfolio rebalancing over the past 20 days.
- **Cluster (`GROUP`):** Anonymized allocation group ID (`1`–`4`).

**Objective:** Predict the **sign** of the next-day return (`1` if `target > 0`, else `0`). Evaluation is strictly binary **Accuracy**. The official public benchmark (LightGBM baseline) achieves **0.5079** on the public leaderboard.

---

## Repository Structure

```text
QRT_challenge/
├── data/
│   ├── X_train.csv / y_train.csv / X_test.csv
│   └── processed/
│       └── purged_folds.npy         # Deterministic 5-fold Purged Temporal CV assignments
├── src/
│   ├── validation.py                # PurgedTemporalKFold (20d gap), WalkForward, 120d Recent Holdout
│   ├── features.py                  # Vectorized float32 feature blocks (8 domain blocks)
│   ├── models.py                    # Unified CV runner (LGBM, CatBoost, XGB, Ridge, LogReg, MLP)
│   ├── train.py                     # CLI for ablations, formulation tests, and full training
│   └── ensemble.py                  # Rank-averaging, Ridge meta-stacking, threshold calibration
├── notebooks/                       # Exploratory analysis, comparisons, and submission notebooks
├── oof/                             # Out-of-fold & test prediction arrays (.npy)
├── results/
│   ├── images/                      # Validation and ablation plots
│   └── submissions/                 # Generated submission CSV files
└── notes/                           # Research notes and model guides
```

---

## Leak-Free Validation Strategy (`src/validation.py`)

Because `X_test` is strictly out-of-time (`DATE_2523`–`DATE_2642`) and each row embeds a 20-day rolling lookback window, random or date-interleaved `GroupKFold` leaks adjacent regimes and overlapping lookbacks. We validate every change on:
1. **`PurgedTemporalKFold(n_splits=5, purge_gap=20)`:** Splits sorted `TS` dates into 5 contiguous chronological blocks and purges a 20-day embargo gap around each validation boundary.
2. **120-Day Recent Holdout (`make_recent_holdout_split`):** Trains up to `DATE_2382` (20-day purge gap) and evaluates on the final `120` training dates (`DATE_2403`–`DATE_2522`), mirroring the exact `120`-day test horizon.
3. **Tracked Metrics:** Overall OOF Accuracy, 120-Day Holdout Accuracy, Top-10% Confidence Accuracy, Daily Win Rate (`Days > 50%`), and Worst-Fold Accuracy.

---

## Quantitative Feature Engineering (`src/features.py`)

All features are computed in `float32` using vectorized NumPy/Pandas operations with explicit garbage collection for 16 GB RAM CPU execution:
- **`base`:** Raw 20-day returns/volumes, explicit missingness flags (`HAS_SIGNED_VOLUME_1`, `HAS_TURNOVER`, `MISSING_RET_COUNT`, `MISSING_VOL_COUNT`), rolling means (`3, 5, 10, 15, 20` days), 20-day volatility, and `TS` cross-sectional means.
- **`risk_shape`:** Local Sharpe (`5, 10, 20` days), downside volatility, Sortino ratio, volatility regime (`STD_PERF_5 / STD_PERF_20`), 20-day max drawdown, skewness, and excess kurtosis.
- **`momentum`:** Multi-horizon spreads (`RET_1` vs. 5d/20d averages), positive-day hit ratios (`5, 20` days), lag-1 return autocorrelation, and recent sign-flip counts.
- **`volume`:** Clean short-term flow (`SIGNED_VOLUME_2..6`), volume surge ratios, volume Sharpe, rolling return–volume correlations (`10, 20` days), `RET_1 * SIGNED_VOLUME_1`, and price–volume divergence.
- **`turnover`:** Return-to-turnover and volume-to-turnover ratios (`RET_1`, 5d/20d returns, 20d volume divided by `MEDIAN_DAILY_TURNOVER`).
- **`cross_sectional`:** Within-`TS` and within-`(TS, GROUP)` z-scores, percentile ranks, market dispersion, and group-vs-market spreads.
- **`allocation`:** Strictly causal expanding per-allocation directional hit ratio, Sharpe, mean/std return, and `RET_1` z-score (`shift(1)` sorted by `TS` — zero future-date leakage).
- **`market_regime`:** Daily cross-sectional market mean, dispersion, skewness, breadth (`MKT_PCT_POS_RET1`), market Sharpe, and allocation-vs-market spreads.

---

## Quickstart CLI (`src/train.py` & `src/ensemble.py`)

```bash
# 1. Feature block ablation on 5-fold Purged Temporal CV + 120d Holdout
python -u src/train.py --mode ablation

# 2. Problem formulation comparison (binary vs. regression vs. |target| sample weighting)
python -u src/train.py --mode formulations

# 3. Train the v3 multi-model suite (causal top-90 features, hl=0, ExtraTrees + LGBM + CatBoost + XGB + LogReg) & ensemble
python -u src/train.py --mode train_v3

# 4. Train the v4 multi-model suite (causal features + idiosyncratic factors)
python -u src/train.py --mode train_v4

# 5. Run standalone ensembling (probability/logit averaging, nested meta-stacking, threshold calibration)
python -u src/ensemble.py
```

Additional training options can be combined with `--weight-mode`, `--ts-decay-halflife`,
`--n-seeds`, and `--prune`. Run `python -u src/train.py --help` for the complete CLI.

---

## Submission Files

Generated predictions are stored in `results/submissions/` and use the challenge format:

```text
ROW_ID,target
527073,0
527074,1
...
```

The file names identify the model or blend version:

- `sub_v4_*`: submissions produced by the v4 pipeline.
- `sub_v5_*`: later blend variants.
- `sub_v6_*`: later blend variants using a 70/20/10 mixture.
- `*_blend_optimal.csv`: probability blend selected as the strongest available blend.
- `*_fullrefit.csv`: predictions from a model refitted on the available training data.
- `*_stack.csv`: predictions from a stacking ensemble.

Before submission, verify that `ROW_ID` matches `X_test.csv`, that the file contains exactly
one binary prediction per test row, and that no missing values remain.
