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
│   ├── features.py                  # Vectorized float32 features (10 selectable blocks)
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

`data/` is ignored by Git and must be populated locally. Training commands generate fold assignments and prediction artifacts under `data/processed/` and `oof/`.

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

---

## Detailed Guide

### Challenge and data

Each row is an allocation observation at one timestamp. The target file contains the continuous next-day return; classification labels are derived as `1` when the target is strictly positive and `0` otherwise. The continuous target is also used by regression experiments and optional sample weighting.

| Field | Role |
|---|---|
| `ROW_ID` | Unique row identifier and submission alignment key |
| `TS` | Date label used for chronology and cross-sectional aggregation |
| `ALLOCATION` | Anonymized allocation identifier |
| `GROUP` | Allocation group, used for group-relative features and as a categorical predictor in supported tree models |
| `RET_1`–`RET_20` | Lagged returns, with `RET_1` the most recent |
| `SIGNED_VOLUME_1`–`SIGNED_VOLUME_20` | Lagged signed-volume history |
| `MEDIAN_DAILY_TURNOVER` | Turnover summary for the allocation |

The test period is strictly later than the training period. Rows on nearby dates have overlapping 20-day input histories, so a random row split can give validation examples information patterns very similar to training examples.

#### Required local files

```text
data/X_train.csv
data/y_train.csv
data/X_test.csv
results/submissions/sample_submission.csv
```

The data is not tracked in Git. The CSVs are read with `ROW_ID` as the index. Keep feature/target rows aligned by that key whenever preparing or filtering data.

### Validation in detail

The splitters and shared metrics are implemented in `src/validation.py`.

#### Purged temporal K-fold

`PurgedTemporalKFold(n_splits=5, purge_gap=20)` sorts the unique dates, partitions them into five contiguous validation blocks, then forms each training set from dates outside the validation block and its 20-date boundary gaps. The splitter returns positional row indices.

This is blocked temporal cross-validation for comparing performance across historical periods. It is not a strictly forward-only simulation: folds whose validation period is earlier can include training dates later than that period. Use the walk-forward splitter when the experiment specifically requires all training data to precede validation.

#### Walk-forward split

`WalkForwardTemporalSplit` starts after a configurable minimum training history and divides later dates into validation blocks. Each training set contains dates before the corresponding validation period, with a purge gap before validation.

#### Recent holdout

`make_recent_holdout_split` selects the last 120 training dates and removes the 20 dates immediately before the holdout from the training set. This creates a final-period check with the same horizon length as the test period.

#### Metrics

The common evaluator reports:

- **Accuracy:** fraction of binary labels classified correctly at the supplied score threshold.
- **Top-10% accuracy:** accuracy among predictions with the largest absolute distance from the threshold.
- **Daily win rate:** share of dates with strictly more than 50% row-level accuracy.
- **Positive share:** fraction of predictions on the positive side of the threshold.
- **Fold accuracy, minimum fold and fold standard deviation:** reported when fold assignments are supplied.

The training runner additionally evaluates the recent holdout. These metrics describe different aspects of performance: CV accuracy summarizes held-out folds, recent holdout focuses on the latest training regime, and daily win rate measures consistency across dates.

### Feature-block reference

`src/features.py` defines ten blocks in `ALL_BLOCKS`; these names are accepted by `--blocks`:

```text
base risk_shape momentum volume turnover cross_sectional
allocation market_regime factor_idio pca_ts
```

| Block | Feature families |
|---|---|
| `base` | Availability flags and missing-value counts; 3/5/10/15/20-day return averages; 20-day volatility; date-level averages |
| `risk_shape` | Local Sharpe and Sortino ratios; downside risk; volatility regime; drawdown; skew and kurtosis; exponentially weighted return, volatility and Sharpe |
| `momentum` | Short- and long-horizon return spreads; positive-day ratios; lag-one autocorrelation; sign flips; short-lag interactions; volatility-scaled returns |
| `volume` | Signed-volume means and volatility; volume Sharpe and surge ratios; return-volume correlations; return/volume interactions; weighted returns; price-volume divergence |
| `turnover` | Recent return and volume measures normalized by turnover |
| `cross_sectional` | Within-date and within-date/group z-scores, percentile ranks, dispersion, group-vs-market spreads |
| `allocation` | Expanding per-allocation statistics and deviations from prior allocation history |
| `market_regime` | Date-level return breadth, average, dispersion, skew and allocation-vs-market measures |
| `factor_idio` | Cross-sectional factor and idiosyncratic return/volume summaries |
| `pca_ts` | Per-date principal-component summaries derived from the available return/volume histories |

The builder returns features in float32 where practical to reduce memory use. Some models support missing values directly; the scikit-learn pipelines use median imputation before scaling.

#### Causal feature construction

The allocation block sorts rows chronologically and shifts expanding statistics by one observation, so the historical allocation summary for a row uses earlier observations rather than the current target. The cross-sectional and market-regime blocks aggregate same-date input features; they do not use labels. When adding a feature, check both its row-level lookback and any group aggregation to ensure it is available at prediction time.

### Models and training flow

Model implementations and the shared CV runner are in `src/models.py`.

| Model identifier | Prediction task | Library |
|---|---|---|
| `lgbm_bin`, `catboost_bin`, `xgb_bin` | Binary direction | LightGBM, CatBoost, XGBoost |
| `lgbm_reg`, `catboost_reg`, `xgb_reg` | Continuous target | LightGBM, CatBoost, XGBoost |
| `logreg` | Binary direction | scikit-learn |
| `ridge` | Continuous target | scikit-learn |
| `mlp_bin`, `mlp_reg` | Binary/continuous | scikit-learn |

Binary model probabilities are centered by subtracting `0.5`, which makes a score threshold of zero correspond to probability 0.5. Regression scores are used directly. Numeric scikit-learn inputs are imputed and scaled; tree inputs are prepared as float32, with categorical `GROUP` support where configured.

For each fold, the runner fits on the training indices, evaluates on the validation indices, and, when test features are provided, predicts the test rows. Multiple seeds are averaged within a fold. The validation predictions are assembled into an OOF array aligned to training row order.

#### v3 and v4 fixed suites

The fixed suites are defined in `src/train.py` and automatically invoke the ensemble pipeline after training:

- **v3:** LightGBM binary, ExtraTrees-style LightGBM, CatBoost binary, XGBoost binary and logistic regression.
- **v4:** two ExtraTrees-style LightGBM configurations, regular LightGBM binary, CatBoost binary, XGBoost binary and logistic regression.
- Both use five purged temporal folds, gain-based feature selection to 90 features, and no sample weighting or temporal decay in their fixed model calls.
- The default feature-block list includes all ten blocks. You may restrict blocks with `--blocks`.

### Sample weighting and time decay

These settings are used by the general `train_all` workflow:

| `--weight-mode` | Weighting behavior |
|---|---|
| `none` | Equal weight for each row |
| `abs_clipped` | Absolute target magnitude scaled by its median and clipped |
| `log_abs` | Log-transformed absolute target magnitude |
| `sqrt_abs` | Square-root-transformed absolute target magnitude |

Weights are normalized to mean one. The implementation uses default clipping bounds of 0.2 and 3.0 for the clipped modes.

`--ts-decay-halflife N` adds exponential time decay based on each row's date position; newer rows receive more weight. A value of `0` disables time decay. The v3 and v4 fixed suites explicitly use no target weighting and no time decay.

### Ensembling and stacking

`src/ensemble.py` discovers paired OOF/test arrays by prefix, evaluates individual models, creates blend candidates, and exports submissions. Candidate methods include equal-weight probability averages, equal-weight logit averages, fixed-weight GBDT blends, nested log-loss weight optimization, logistic-regression stacking and Ridge stacking.

Nested combination methods fit weights or stackers on folds other than the fold being predicted. The ensemble report compares accuracy and also evaluates nested threshold tuning around zero. The best candidate by CV accuracy is exported at threshold zero; a calibrated-threshold file is written only when nested threshold tuning improves the score. A logistic stack submission is also written when that candidate exists.

Running `python -u src/ensemble.py` directly uses the default `v2_` prefix. The v3/v4 training functions pass their own prefix and model tags to the same ensemble pipeline.

### Generated artifacts

| Path | Contents |
|---|---|
| `data/processed/purged_folds.npy` | Per-training-row fold IDs used by the ensemble pipeline |
| `oof/<model>_oof.npy` | Out-of-fold scores aligned to training row order |
| `oof/<model>_test.npy` | Test scores aligned to test row order |
| `oof/v*_metrics_summary.json` | Per-model training metrics |
| `oof/v*_ensemble_summary.json` | Ensemble candidate scores and metadata |
| `results/submissions/*.csv` | Binary challenge-format predictions |
| `results/images/` | Stored visualizations and result plots |

Versioned file names identify experiments but do not alone prove that a file is the best or latest submission. Check the associated metrics and experiment notes.

### Environment setup

The repository does not currently include a dependency manifest. The source imports NumPy, pandas, scikit-learn, SciPy, LightGBM, CatBoost and XGBoost. Notebooks may additionally need Jupyter and plotting packages.

Example setup with a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install numpy pandas scikit-learn scipy lightgbm catboost xgboost
```

Python 3.10 or later is recommended. Early-stopping and categorical-data APIs differ across library releases; if a training API fails, inspect the installed library versions before changing the pipeline.

### Reproducing an experiment

For future comparisons, record the exact command, feature blocks, data revision, split configuration, model parameters, random seeds, weight mode, decay half-life, and dependency versions. Keep the corresponding OOF arrays and JSON metrics with the experiment. Begin with a small subset or a single general-mode model when testing a new environment before running a full multi-model suite.

### Submission checks

Before uploading a CSV:

1. Verify the row count against the test data.
2. Verify `ROW_ID` values and ordering against `sample_submission.csv`.
3. Verify that the prediction column is named `target`.
4. Verify that values are only `0` and `1`.
5. Check for missing values and accidental extra index columns.
6. Keep the validation report and command associated with the submission.

Example structural check:

```bash
python -c "import pandas as pd; p='results/submissions/sub_v4_fullrefit.csv'; s=pd.read_csv(p); print('shape:', s.shape); print(s.head()); print('values:', sorted(s['target'].dropna().unique())); print('missing:', s.isna().sum().to_dict())"
```

### Notebooks and research notes

Use the notebooks for exploration, visual comparisons and result inspection. Treat the current Python modules under `src/` as the source of truth for executable training behavior if a notebook's saved state differs from the code. Research context and experiment notes are stored under `notes/`.
