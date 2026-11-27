# ENS × QRT Challenge - Return Sign Prediction

Modular machine learning pipeline for the [QRT Asset Allocation Performance Prediction Challenge](https://challengedata.ens.fr/participants/challenges/167/).

## Problem Overview

In quantitative and systematic trading, asset allocations are constructed daily from predictive signals, liquidity flows, and historical patterns. Each row in the dataset corresponds to an anonymized `(TS, ALLOCATION)` pair and provides its 20-day historical footprint:
- **Historical Returns (`RET_1` to `RET_20`):** Past daily returns of the allocation over the previous 20 trading sessions.
- **Liquidity Footprint (`SIGNED_VOLUME_1` to `SIGNED_VOLUME_20`):** Rolling-rescaled signed trading volumes measuring market flow alignment.
- **Portfolio Turnover (`MEDIAN_DAILY_TURNOVER`):** Median daily weight rebalancing over the past 20 days.
- **Asset Class / Strategy Cluster (`GROUP`):** Anonymized grouping of allocations sharing similar characteristics.

**Objective:** Predict the **sign** of the next-day return (`1` if `TARGET > 0`, `0` otherwise). Evaluation is strictly based on directional **Accuracy** across all `(TS, ALLOCATION)` pairs in the test set (`31,870` rows, trained on `527,073` rows).

---

## Repository Structure

```text
QRT_challenge/
├── data/                        # Local competition CSVs & generated folds.npy (ignored by Git)
│   └── processed/
│       └── folds.npy            # Fixed GroupKFold split indices shared across all models
├── notebooks/
│   ├── data_analysis.ipynb      # Exploratory data analysis (distributions, missing values, group behavior)
│   ├── features_and_folds.ipynb # Generation of deterministic GroupKFold splits
│   ├── comparisons/             # Controlled ablation studies (feature blocks, models, blending weights)
│   ├── new_models/              # Standalone model pipelines (Ridge, LightGBM, XGBoost, CatBoost, MLP)
│   └── submissions/             # Final inference & submission formatting notebooks
├── notes/                       # Experiment logs, hypotheses, and leaderboard tracking
├── oof/                         # Out-of-fold validation & test predictions (.npy, ignored by Git)
├── results/
│   ├── images/                  # Saved CV comparison plots and feature importance charts
│   └── submissions/             # Generated submission CSV files (ignored by Git)
└── src/
    └── features.py              # Modular feature engineering pipeline (base, ts_rel, volume, momentum)
```

---

## Feature Engineering (`src/features.py`)

Features are organized into modular blocks so their impact can be benchmarked independently:
- **`base`:** Raw 20-day returns, signed volumes, median daily turnover, and basic rolling statistics (mean, volatility, Sharpe-like ratios across short and medium horizons).
- **`ts_rel` (Cross-Sectional Relative Features):** Date-level (`TS`) and `(TS, GROUP)` aggregations (cross-sectional means, standard deviations, and relative ranks) to isolate allocation-specific alpha from broad market-wide daily shocks.
- **`volume` (Liquidity & Flow Dynamics):** Interactions between returns and signed volumes (`RET * SIGNED_VOLUME`), volume z-scores, and return-volume correlations over 5-day and 20-day windows.
- **`momentum` (Regime & Reversal Signals):** Multi-horizon return momentum, positive-day counts, autocorrelation proxies, and turnover-adjusted persistence ratios.

---

## Modeling & Ensembling Strategy

Because financial return data exhibits a low signal-to-noise ratio and heavy tails, we combine diverse model families trained on identical cross-validation folds:
1. **Linear Models (`Ridge`, `LogisticRegression`):** Regularized baselines trained with outlier-resistant scaling (`RobustScaler`) to capture global linear relationships.
2. **Gradient Boosted Decision Trees (`LightGBM`, `XGBoost`, `CatBoost`):** Trained in both regression (`RMSE`) and binary classification (`Logloss`) modes to capture non-linear feature interactions.
3. **Neural Networks (`MLP`):** Multi-layer perceptrons trained on normalized features to provide structural diversity for ensembling.
4. **Post-Processing & Blending (`blend_comparison.ipynb`):** Out-of-fold predictions are combined via rank averaging / weighted blending, alongside cross-sectional timestamp neutralization (`TS` median centering) to stabilize daily directional predictions.

---

## Validation Strategy

- **Leakage-Free Grouping (`GroupKFold` on `TS`):** All allocations observed on the same timestamp `TS` are assigned to the exact same fold. This prevents contemporaneous market shocks from leaking between training and validation sets.
- **Deterministic Folds (`folds.npy`):** Fold assignments are computed once and loaded across every notebook so all feature sets, hyperparameters, and blending weights are compared under identical conditions.
- **Tracked Evaluation Metrics:**
  - **CV Accuracy:** Overall out-of-fold directional accuracy (`pred > 0` vs. `target > 0`).
  - **Top 10% Confidence Accuracy:** Accuracy restricted to the top decile of predictions by magnitude (`|pred|`), verifying whether model confidence correlates with true signal strength.
  - **Daily Win Rate (`Days > 50%`):** Percentage of timestamps `TS` where daily accuracy beats random guessing (`> 50%`), measuring temporal consistency across market regimes.

---

## Quickstart Workflow

1. **Setup Data:** Download `X_train.csv`, `y_train.csv`, and `X_test.csv` from [Challenge Data](https://challengedata.ens.fr/participants/challenges/167/) and place them inside `data/`.
2. **Generate Folds:** Run `notebooks/features_and_folds.ipynb` to create `data/processed/folds.npy`.
3. **Run Ablations & Models:** Execute notebooks in `notebooks/comparisons/` or `notebooks/new_models/` to train models and export OOF/test arrays into `oof/`.
4. **Blend & Submit:** Run `notebooks/comparisons/blend_comparison.ipynb` and `notebooks/submissions/submission.ipynb` to generate the final submission `.csv`.
