# ENS × QRT Challenge — Return Sign Prediction

Modular machine learning pipeline for the QRT quantitative trading challenge, focused on predicting target return direction (`target > 0`) while preventing temporal and cross-asset leakage through strict date-grouped validation (`GroupKFold` on `TS`).

---

## Repository Structure

* `.vscode/` — Editor configuration
* `notebooks/` — Feature/fold setup, individual model training pipelines, and model comparison
* `notes/` — Experiment logs and working notes
* `oof/` — Out-of-fold validation predictions and test predictions saved as `.npy` arrays
* `results/images/` — Saved validation plots and comparison figures
* `src/` — Reusable feature engineering and helper modules
* `submission/` — Submission `.csv` files formatted for evaluation

*(Raw competition CSV files are kept locally and excluded from Git via `.gitignore`. Available here : https://challengedata.ens.fr/participants/challenges/167/)*

---

## Validation Strategy

* **Grouping by Timestamp (`TS`):** All observations sharing the same `TS` belong to the same fold (`GroupKFold`) to avoid cross-asset leakage within a given timestamp.
* **Fixed Folds (`folds.npy`):** Fold assignments are generated once and shared across all models so every model is evaluated on the exact same date splits.
* **Metrics Tracked:**
  * **CV Accuracy:** Out-of-fold directional accuracy (`pred > 0` vs. `target > 0`).
  * **Top 10% Confidence Accuracy:** Accuracy on the highest-confidence decile (`|pred|`).
  * **Daily Win Rate (`Days > 50%`):** Share of timestamps (`TS`) where daily accuracy exceeds 50%.

---

## Baseline Results (Out-Of-Fold)

Current raw comparison across models on the shared feature set and fixed folds:

| Model | CV Acc (%) | Top 10% Conf (%) | Days > 50% (%) |
| :--- | :---: | :---: | :---: |
| **CatBoost** | 52.19% | 55.57% | 60.31% |
| **LightGBM** | 52.18% | 55.74% | 59.79% |
| **XGBoost** | 52.14% | 55.50% | 59.75% |
| **Ridge** | 52.06% | 55.12% | 59.48% |

Validation figures are exported to `results/images/`.

---

## Environment Setup

```bash
conda create -n qrt python=3.10
conda activate qrt
pip install numpy pandas scikit-learn lightgbm xgboost catboost matplotlib