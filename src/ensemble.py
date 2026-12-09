"""OOF ensembling, nested weight/stack optimization, threshold calibration, and submission export."""

from __future__ import annotations

import gc
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from validation import evaluate_predictions


def to_centered_score(arr: np.ndarray, is_prob_centered: bool = True) -> np.ndarray:
    """Convert OOF array to a comparable centered score around 0.0.

    Binary models in v2 already store `prob - 0.5`. Ridge stores raw return predictions.
    """
    if is_prob_centered and arr.min() >= -0.51 and arr.max() <= 0.51:
        # Map (prob - 0.5) to clipped log-odds for cleaner linear/logistic blending
        p = np.clip(arr + 0.5, 1e-4, 1.0 - 1e-4)
        return np.log(p / (1.0 - p)).astype(np.float32)
    std = float(np.std(arr))
    return ((arr - float(np.mean(arr))) / (std + 1e-8)).astype(np.float32)


def rank_normalize(arr: np.ndarray) -> np.ndarray:
    """Map to uniform [-0.5, 0.5] via rank normalization."""
    r = arr.argsort().argsort().astype(np.float32)
    return (r / max(len(r) - 1, 1) - 0.5).astype(np.float32)


def cs_neutralize(preds: np.ndarray, ts: pd.Series) -> np.ndarray:
    """Subtract per-TS median to remove shared daily bias."""
    s = pd.Series(preds, index=ts.index)
    return (s - s.groupby(ts).transform("median")).to_numpy(dtype=np.float32)


def weighted_blend(
    arrays: dict[str, np.ndarray],
    weights: dict[str, float],
    use_logit: bool = True,
) -> np.ndarray:
    """Weighted average of centered probabilities or log-odds."""
    total_w = sum(weights.values())
    if total_w <= 0:
        raise ValueError("Sum of weights must be positive.")
    out = np.zeros(len(next(iter(arrays.values()))), dtype=np.float64)
    for name, w in weights.items():
        if w <= 0 or name not in arrays:
            continue
        arr = arrays[name].astype(np.float64)
        score = to_centered_score(arr) if use_logit else arr
        out += (w / total_w) * score
    return out.astype(np.float32)


def optimize_logloss_weights_nested(
    oofs: dict[str, np.ndarray],
    tests: dict[str, np.ndarray],
    y_bin: np.ndarray,
    folds: np.ndarray,
    candidate_names: list[str],
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Optimize simplex weights by minimizing OOF log-loss inside nested temporal folds."""
    logits_oof = np.column_stack([to_centered_score(oofs[n]) for n in candidate_names]).astype(np.float64)
    logits_test = np.column_stack([to_centered_score(tests[n]) for n in candidate_names]).astype(np.float64)
    n_models = len(candidate_names)
    unique_folds = sorted(f for f in np.unique(folds) if f >= 0)

    nested_oof = np.zeros(len(y_bin), dtype=np.float32)
    test_accum = np.zeros(len(logits_test), dtype=np.float64)
    fold_weights = []

    def _fit_weights(X_sub: np.ndarray, y_sub: np.ndarray) -> np.ndarray:
        def loss_fn(w: np.ndarray) -> float:
            w_norm = w / np.sum(w)
            z = np.clip(X_sub @ w_norm, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(log_loss(y_sub, p))

        init = np.ones(n_models) / n_models
        bounds = [(0.0, 1.0)] * n_models
        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        res = minimize(loss_fn, init, method="SLSQP", bounds=bounds, constraints=cons)
        w_opt = np.maximum(res.x, 0.0)
        return w_opt / np.sum(w_opt)

    for f in unique_folds:
        tr = (folds != f) & (folds >= 0)
        va = folds == f
        w_f = _fit_weights(logits_oof[tr], y_bin[tr])
        fold_weights.append(w_f)
        nested_oof[va] = (logits_oof[va] @ w_f).astype(np.float32)
        test_accum += (logits_test @ w_f) / float(len(unique_folds))

    mean_w = np.mean(fold_weights, axis=0)
    mean_weights_dict = {n: float(round(w, 4)) for n, w in zip(candidate_names, mean_w)}
    return mean_weights_dict, nested_oof, test_accum.astype(np.float32)


def nested_meta_stacking(
    oofs: dict[str, np.ndarray],
    tests: dict[str, np.ndarray],
    y_bin: np.ndarray,
    folds: np.ndarray,
    candidate_names: list[str],
    method: str = "logreg",
    reg: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Train a centered meta-learner (LogReg or Ridge) using nested purged folds."""
    X_meta = np.column_stack([to_centered_score(oofs[n]) for n in candidate_names]).astype(np.float32)
    X_test_meta = np.column_stack([to_centered_score(tests[n]) for n in candidate_names]).astype(np.float32)

    meta_oof = np.zeros(len(y_bin), dtype=np.float32)
    test_accum = np.zeros(len(X_test_meta), dtype=np.float64)
    unique_folds = sorted(f for f in np.unique(folds) if f >= 0)

    for f in unique_folds:
        tr = (folds != f) & (folds >= 0)
        va = folds == f
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_meta[tr])
        X_va_s = scaler.transform(X_meta[va])
        X_te_s = scaler.transform(X_test_meta)

        if method == "logreg":
            clf = LogisticRegression(C=reg, max_iter=500)
            clf.fit(X_tr_s, y_bin[tr])
            meta_oof[va] = (clf.predict_proba(X_va_s)[:, 1] - 0.5).astype(np.float32)
            test_accum += (clf.predict_proba(X_te_s)[:, 1] - 0.5) / float(len(unique_folds))
        else:
            mdl = Ridge(alpha=reg)
            mdl.fit(X_tr_s, y_bin[tr].astype(np.float32) - 0.5)
            meta_oof[va] = mdl.predict(X_va_s).astype(np.float32)
            test_accum += mdl.predict(X_te_s) / float(len(unique_folds))

    return meta_oof, test_accum.astype(np.float32)


def nested_threshold_tuning(
    oof_preds: np.ndarray,
    y_bin: np.ndarray,
    folds: np.ndarray,
    search_range: float = 0.05,
    n_steps: int = 101,
) -> tuple[float, float]:
    """Evaluate threshold tuning in nested CV and return (mean_threshold, nested_acc_pct)."""
    thresholds = np.linspace(-search_range, search_range, n_steps)
    unique_folds = sorted(f for f in np.unique(folds) if f >= 0)
    nested_correct = np.zeros(len(y_bin), dtype=bool)
    chosen_ts = []

    for f in unique_folds:
        tr = (folds != f) & (folds >= 0)
        va = folds == f
        best_t = 0.0
        best_acc = -1.0
        for t in thresholds:
            acc = float(np.mean((oof_preds[tr] > t) == y_bin[tr]))
            if acc > best_acc:
                best_acc = acc
                best_t = float(t)
        chosen_ts.append(best_t)
        nested_correct[va] = (oof_preds[va] > best_t) == y_bin[va]

    valid_mask = folds >= 0
    nested_acc_pct = float(nested_correct[valid_mask].mean() * 100.0)
    return float(np.mean(chosen_ts)), nested_acc_pct


def generate_submission(
    test_preds: np.ndarray,
    threshold: float,
    sample_submission_path: str,
    out_path: str,
    tag: str = "v2",
) -> None:
    """Write a verified submission CSV from centered test predictions."""
    sample = pd.read_csv(sample_submission_path, index_col="ROW_ID")
    assert len(test_preds) == len(sample), (
        f"Length mismatch: {len(test_preds)} preds vs {len(sample)} rows"
    )
    assert not np.isnan(test_preds).any(), "NaN values detected in test predictions"

    sub = pd.DataFrame(
        {"target": (test_preds > threshold).astype(np.int64)},
        index=sample.index,
    )
    pos_share = float(sub["target"].mean() * 100.0)
    sub.to_csv(out_path)
    print(f"[{tag}] Submission saved -> {out_path} | pos_share={pos_share:.2f}%")


def run_ensemble_pipeline(
    oof_dir: str,
    submissions_dir: str,
    y_cont: np.ndarray,
    ts_train: pd.Series,
    sample_submission_path: str,
    tags: list[str] | None = None,
    use_stacking: bool = True,
    prefix: str = "v2_",
) -> dict:
    """Evaluate individual models matching `prefix`, nested blends, meta-stackers, and export best submission."""
    y_bin = (y_cont > 0).astype(np.int8)
    purged_folds_path = os.path.join(PROJECT_ROOT, "data", "processed", "purged_folds.npy")
    folds = np.load(purged_folds_path)

    oofs: dict[str, np.ndarray] = {}
    tests: dict[str, np.ndarray] = {}
    for fname in sorted(os.listdir(oof_dir)):
        if fname.endswith("_oof.npy") and fname.startswith(prefix) and not fname.startswith(f"{prefix}ensemble_"):
            tag = fname[: -len("_oof.npy")]
            if tags and tag not in tags:
                continue
            test_path = os.path.join(oof_dir, fname.replace("_oof.npy", "_test.npy"))
            if os.path.exists(test_path):
                oofs[tag] = np.load(os.path.join(oof_dir, fname)).ravel().astype(np.float32)
                tests[tag] = np.load(test_path).ravel().astype(np.float32)

    print(f"Loaded {len(oofs)} {prefix}* OOF/test pairs: {sorted(oofs.keys())}")

    print(f"\n--- Individual {prefix}* model OOF metrics (threshold=0.0) ---")
    individual_metrics = {}
    for tag in sorted(oofs.keys()):
        m = evaluate_predictions(y_cont, oofs[tag], ts_train, folds=folds, threshold=0.0, name=tag)
        individual_metrics[tag] = m
        print(
            f"  {tag:20s}: CV={m['cv_acc_pct']:.4f}% | Top10={m['top10_acc_pct']:.2f}% "
            f"| Days>50={m['daily_win_rate_pct']:.2f}% | MinFold={m['min_fold_pct']:.2f}% "
            f"| Pos={m['pos_share_pct']:.2f}%"
        )

    # Candidate sets (auto-detect GBDTs and diverse linear models for any prefix)
    top_gbdt = [k for k in sorted(oofs.keys()) if any(g in k for g in ("catboost", "lgbm", "xgb"))]
    top_diverse = top_gbdt + [k for k in sorted(oofs.keys()) if "logreg" in k]
    all_models = sorted(oofs.keys())

    candidates: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}

    # 1. Probability average of top GBDTs (40/40/20 if 3 main GBDTs, or equal probability average)
    if len(top_gbdt) >= 2:
        w_prob = {k: 1.0 for k in top_gbdt}
        candidates["blend_gbdt_prob_equal"] = (
            weighted_blend(oofs, w_prob, use_logit=False),
            weighted_blend(tests, w_prob, use_logit=False),
            w_prob,
        )
        w_eq = {k: 1.0 for k in top_gbdt}
        candidates["blend_gbdt_logit_equal"] = (
            weighted_blend(oofs, w_eq, use_logit=True),
            weighted_blend(tests, w_eq, use_logit=True),
            w_eq,
        )

    if all(f"{prefix}{m}" in oofs for m in ("lgbm_et", "catboost_bin", "lgbm_bin", "xgb_bin")):
        w_et_top4 = {
            f"{prefix}lgbm_et": 0.40,
            f"{prefix}catboost_bin": 0.30,
            f"{prefix}lgbm_bin": 0.20,
            f"{prefix}xgb_bin": 0.10,
        }
        candidates["blend_et_cb_lg_xgb_prob"] = (
            weighted_blend(oofs, w_et_top4, use_logit=False),
            weighted_blend(tests, w_et_top4, use_logit=False),
            w_et_top4,
        )

    if all(f"{prefix}{m}" in oofs for m in ("catboost_bin", "lgbm_bin", "xgb_bin")):
        w_top3 = {f"{prefix}catboost_bin": 0.40, f"{prefix}lgbm_bin": 0.40, f"{prefix}xgb_bin": 0.20}
        candidates["blend_cb_lgb_xgb_prob"] = (
            weighted_blend(oofs, w_top3, use_logit=False),
            weighted_blend(tests, w_top3, use_logit=False),
            w_top3,
        )

    # 2. Equal-weight logit average of GBDTs + LogReg
    if len(top_diverse) > len(top_gbdt):
        w_div = {k: 1.0 for k in top_diverse}
        candidates["blend_gbdt_logreg_equal"] = (
            weighted_blend(oofs, w_div, use_logit=True),
            weighted_blend(tests, w_div, use_logit=True),
            w_div,
        )

    # 3. Nested log-loss optimal weights on top diverse models
    if len(top_diverse) >= 2:
        w_opt, oof_opt, test_opt = optimize_logloss_weights_nested(oofs, tests, y_bin, folds, top_diverse)
        candidates["blend_nested_logloss"] = (oof_opt, test_opt, w_opt)

    # 4. Nested LogisticRegression & Ridge meta-stacking
    if use_stacking and len(all_models) >= 3:
        oof_lr, test_lr = nested_meta_stacking(oofs, tests, y_bin, folds, top_diverse, method="logreg", reg=0.05)
        candidates["stack_logreg_diverse"] = (oof_lr, test_lr, {"method": "logreg", "models": top_diverse})

        oof_rd, test_rd = nested_meta_stacking(oofs, tests, y_bin, folds, all_models, method="ridge", reg=100.0)
        candidates["stack_ridge_all"] = (oof_rd, test_rd, {"method": "ridge", "models": all_models})

    print("\n--- Ensemble & Stacking Results (Purged Temporal CV) ---")
    best_name = None
    best_acc = -1.0
    best_oof = None
    best_test = None
    summary_rows = []

    for cname, (c_oof, c_test, meta_info) in candidates.items():
        m = evaluate_predictions(y_cont, c_oof, ts_train, folds=folds, threshold=0.0, name=cname)
        t_nested, nested_acc = nested_threshold_tuning(c_oof, y_bin, folds, search_range=0.08, n_steps=81)
        m["nested_tuned_acc_pct"] = nested_acc
        m["nested_mean_thresh"] = t_nested
        m["meta"] = meta_info
        summary_rows.append(m)
        print(
            f"  {cname:24s}: CV={m['cv_acc_pct']:.4f}% | NestedThreshCV={nested_acc:.4f}% "
            f"(t={t_nested:+.4f}) | Top10={m['top10_acc_pct']:.2f}% | MinFold={m['min_fold_pct']:.2f}% "
            f"| Pos={m['pos_share_pct']:.2f}%"
        )
        if m["cv_acc_pct"] > best_acc:
            best_acc = m["cv_acc_pct"]
            best_name = cname
            best_oof = c_oof
            best_test = c_test

    # Also evaluate TS median neutralization on the best ensemble
    if best_oof is not None:
        cs_acc = float(accuracy_score(y_bin, (cs_neutralize(best_oof, ts_train) > 0).astype(int)) * 100.0)
        print(f"\nBest ensemble: {best_name} ({best_acc:.4f}% CV) | TS-Neutralized: {cs_acc:.4f}%")

        os.makedirs(submissions_dir, exist_ok=True)
        np.save(os.path.join(oof_dir, f"{prefix}ensemble_best_oof.npy"), best_oof)
        np.save(os.path.join(oof_dir, f"{prefix}ensemble_best_test.npy"), best_test)

        generate_submission(
            best_test,
            0.0,
            sample_submission_path,
            os.path.join(submissions_dir, f"sub_{prefix}blend_optimal.csv"),
            tag=f"{best_name}_t0",
        )

        # Also export tuned-threshold submission only if nested CV improves
        best_row = next(r for r in summary_rows if r["model"] == best_name)
        if best_row["nested_tuned_acc_pct"] > best_acc:
            generate_submission(
                best_test,
                best_row["nested_mean_thresh"],
                sample_submission_path,
                os.path.join(submissions_dir, f"sub_{prefix}blend_calibrated.csv"),
                tag=f"{best_name}_calibrated",
            )

        # Cleanly regenerate stack submission using centered logreg stacker if present
        if "stack_logreg_diverse" in candidates:
            generate_submission(
                candidates["stack_logreg_diverse"][1],
                0.0,
                sample_submission_path,
                os.path.join(submissions_dir, f"sub_{prefix}stack.csv"),
                tag="stack_logreg_diverse",
            )

    summary_path = os.path.join(oof_dir, f"{prefix}ensemble_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"Saved ensemble summary -> {summary_path}")

    gc.collect()
    return {"best_name": best_name, "best_cv_acc_pct": best_acc, "summary": summary_rows}


if __name__ == "__main__":
    y_df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "y_train.csv"), index_col="ROW_ID")
    X_tr_ts = pd.read_csv(
        os.path.join(PROJECT_ROOT, "data", "X_train.csv"),
        index_col="ROW_ID",
        usecols=["ROW_ID", "TS"],
    )
    run_ensemble_pipeline(
        oof_dir=os.path.join(PROJECT_ROOT, "oof"),
        submissions_dir=os.path.join(PROJECT_ROOT, "results", "submissions"),
        y_cont=y_df["target"].to_numpy(dtype=np.float32),
        ts_train=X_tr_ts["TS"],
        sample_submission_path=os.path.join(PROJECT_ROOT, "results", "submissions", "sample_submission.csv"),
    )
