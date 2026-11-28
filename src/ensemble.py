"""
Advanced OOF ensembling, rank-averaging, stacking, threshold calibration,
and cross-sectional neutralization with memory-efficient submission export.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def center_scale(arr: np.ndarray) -> np.ndarray:
    """Center around decision boundary and scale by std → comparable across models."""
    centered = arr - float(np.median(arr))
    std = float(np.std(centered))
    return (centered / (std + 1e-8)).astype(np.float32)


def rank_normalize(arr: np.ndarray) -> np.ndarray:
    """Map to uniform [-0.5, 0.5] via rank normalization (robust to outliers)."""
    r = arr.argsort().argsort().astype(np.float32)
    return (r / (len(r) - 1) - 0.5).astype(np.float32)


def cs_neutralize(preds: np.ndarray, ts: pd.Series) -> np.ndarray:
    """Subtract per-TS median to remove shared daily bias (use only if CV confirms benefit)."""
    s = pd.Series(preds, index=ts.index)
    return (s - s.groupby(ts).transform("median")).to_numpy(dtype=np.float32)


# ---------------------------------------------------------------------------
# Blending
# ---------------------------------------------------------------------------

def rank_average_blend(oofs: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
    """Rank-normalize each OOF then compute weighted average (default: equal weights)."""
    if weights is None:
        weights = {k: 1.0 for k in oofs}
    total_w = sum(weights[k] for k in oofs if k in weights)
    blend = np.zeros(len(next(iter(oofs.values()))), dtype=np.float64)
    for name, arr in oofs.items():
        w = weights.get(name, 1.0)
        blend += (w / total_w) * rank_normalize(arr).astype(np.float64)
    return blend.astype(np.float32)


def eval_blend(
    blend_oof: np.ndarray,
    y_bin: np.ndarray,
    ts: pd.Series,
    folds: np.ndarray,
    name: str = "blend",
) -> dict:
    """Evaluate a blended OOF array on overall, per-fold, top-decile, and daily win rate."""
    pred_bin = (blend_oof > 0).astype(np.int8)
    correct = (y_bin == pred_bin).astype(np.float32)

    acc = float(accuracy_score(y_bin, pred_bin) * 100)
    margin = np.abs(blend_oof)
    top10_mask = margin >= np.quantile(margin, 0.90)
    top10_acc = float(correct[top10_mask].mean() * 100)
    daily_win = float((pd.Series(correct).groupby(ts.to_numpy()).mean() > 0.5).mean() * 100)

    fold_accs = []
    for f in sorted(np.unique(folds)):
        if f < 0:
            continue
        m = folds == f
        fold_accs.append(float(accuracy_score(y_bin[m], pred_bin[m]) * 100))

    return {
        "name": name,
        "cv_acc_pct": acc,
        "top10_acc_pct": top10_acc,
        "daily_win_rate_pct": daily_win,
        "min_fold_pct": float(np.min(fold_accs)),
        "std_fold_pct": float(np.std(fold_accs)),
        "fold_accs_pct": fold_accs,
        "pos_share_pct": float(pred_bin.mean() * 100),
    }


def grid_search_weights(
    oofs: dict[str, np.ndarray],
    y_bin: np.ndarray,
    ts: pd.Series,
    folds: np.ndarray,
    n_steps: int = 11,
) -> tuple[dict[str, float], float]:
    """
    Exhaustive grid search over mixture weights for 2-model blends,
    with equal-weight default for 3+ models as a starting point.
    Returns (best_weights, best_cv_acc_pct).
    """
    names = list(oofs.keys())
    normed = {k: rank_normalize(v).astype(np.float64) for k, v in oofs.items()}
    best_acc = -np.inf
    best_weights: dict[str, float] = {k: 1.0 for k in names}

    if len(names) == 2:
        a, b = names
        for alpha in np.linspace(0.0, 1.0, n_steps):
            blend = alpha * normed[a] + (1.0 - alpha) * normed[b]
            acc = float(accuracy_score(y_bin, blend > 0) * 100)
            if acc > best_acc:
                best_acc = acc
                best_weights = {a: alpha, b: 1.0 - alpha}
    else:
        # Equal weight sweep between best single model and uniform average
        best_single = max(
            {k: float(accuracy_score(y_bin, v > 0) * 100) for k, v in normed.items()}.items(),
            key=lambda x: x[1],
        )
        uniform = np.mean(list(normed.values()), axis=0)
        acc_uniform = float(accuracy_score(y_bin, uniform > 0) * 100)
        if acc_uniform >= best_single[1]:
            best_acc = acc_uniform
            best_weights = {k: 1.0 for k in names}
        else:
            best_acc = best_single[1]
            best_weights = {best_single[0]: 1.0}

    return best_weights, best_acc


# ---------------------------------------------------------------------------
# Meta-stacking
# ---------------------------------------------------------------------------

def ridge_stacking(
    oofs: dict[str, np.ndarray],
    tests: dict[str, np.ndarray],
    y_bin: np.ndarray,
    folds: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Train a Ridge meta-learner on rank-normalized OOF predictions
    using the same purged temporal folds (nested CV to avoid leakage).
    """
    names = sorted(oofs.keys())
    X_meta = np.column_stack([rank_normalize(oofs[n]) for n in names]).astype(np.float32)
    X_test_meta = np.column_stack([rank_normalize(tests[n]) for n in names]).astype(np.float32)
    y_meta = y_bin.astype(np.float32)

    meta_oof = np.zeros(len(y_meta), dtype=np.float32)
    unique_folds = sorted(f for f in np.unique(folds) if f >= 0)

    for f in unique_folds:
        tr = folds != f
        va = folds == f
        # Exclude purged gap rows (fold == -1) from training
        tr = tr & (folds >= 0)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_meta[tr])
        X_va_s = scaler.transform(X_meta[va])
        meta_model = Ridge(alpha=alpha)
        meta_model.fit(X_tr_s, y_meta[tr])
        meta_oof[va] = meta_model.predict(X_va_s).astype(np.float32)

    # Fit final meta-model on all data to get test predictions
    scaler_final = StandardScaler()
    X_all_s = scaler_final.fit_transform(X_meta)
    X_test_s = scaler_final.transform(X_test_meta)
    final_meta = Ridge(alpha=alpha)
    final_meta.fit(X_all_s, y_meta)
    test_meta = final_meta.predict(X_test_s).astype(np.float32)

    return meta_oof, test_meta


# ---------------------------------------------------------------------------
# Threshold calibration
# ---------------------------------------------------------------------------

def calibrate_threshold(oof_preds: np.ndarray, y_bin: np.ndarray, search_range: float = 0.1, n_steps: int = 201) -> float:
    """Find the OOF-optimal decision threshold (should be close to 0.0 for unbiased models)."""
    thresholds = np.linspace(-search_range, search_range, n_steps)
    accs = [float(accuracy_score(y_bin, (oof_preds > t).astype(int))) for t in thresholds]
    best_t = float(thresholds[int(np.argmax(accs))])
    best_acc = float(max(accs) * 100)
    print(f"  Best threshold: {best_t:.4f} → CV Acc {best_acc:.4f}%")
    return best_t


# ---------------------------------------------------------------------------
# Submission generation
# ---------------------------------------------------------------------------

def generate_submission(
    test_preds: np.ndarray,
    threshold: float,
    sample_submission_path: str,
    out_path: str,
    tag: str = "v2",
) -> None:
    """Write a submission CSV from raw test score predictions."""
    sample = pd.read_csv(sample_submission_path, index_col="ROW_ID")
    assert len(test_preds) == len(sample), (
        f"Length mismatch: {len(test_preds)} preds vs {len(sample)} rows"
    )
    assert not np.isnan(test_preds).any(), "NaN values detected in test predictions"

    sub = pd.DataFrame(
        {"target": (test_preds > threshold).astype(np.int8)},
        index=sample.index,
    )
    pos_share = sub["target"].mean() * 100
    sub.to_csv(out_path)
    print(f"[{tag}] Submission saved → {out_path} | pos_share={pos_share:.2f}%")


# ---------------------------------------------------------------------------
# Main ensemble workflow
# ---------------------------------------------------------------------------

def run_ensemble_pipeline(
    oof_dir: str,
    submissions_dir: str,
    y_cont: np.ndarray,
    ts_train: pd.Series,
    sample_submission_path: str,
    tags: list[str] | None = None,
    use_stacking: bool = True,
) -> None:
    """
    Load all OOF/test .npy files, search optimal blend weights,
    optionally fit a Ridge meta-stacker, calibrate threshold, and write submissions.
    """
    y_bin = (y_cont > 0).astype(np.int8)

    # Load purged folds
    purged_folds_path = os.path.join(PROJECT_ROOT, "data", "processed", "purged_folds.npy")
    folds = np.load(purged_folds_path) if os.path.exists(purged_folds_path) else None

    oofs, tests = {}, {}
    for fname in sorted(os.listdir(oof_dir)):
        if fname.endswith("_oof.npy"):
            tag = fname[: -len("_oof.npy")]
            if tags and tag not in tags:
                continue
            test_path = os.path.join(oof_dir, fname.replace("_oof.npy", "_test.npy"))
            oofs[tag] = np.load(os.path.join(oof_dir, fname)).ravel().astype(np.float32)
            if os.path.exists(test_path):
                tests[tag] = np.load(test_path).ravel().astype(np.float32)

    print(f"Loaded {len(oofs)} OOF models: {sorted(oofs.keys())}")

    # 1. Individual model evals
    print("\n--- Individual model OOF accuracy ---")
    for tag, arr in oofs.items():
        acc = float(accuracy_score(y_bin, (arr > 0).astype(int)) * 100)
        print(f"  {tag:25s}: {acc:.4f}%")

    # 2. Optimal blend (rank-averaged)
    if folds is not None:
        best_w, best_blend_acc = grid_search_weights(oofs, y_bin, ts_train, folds)
        print(f"\nBest blend weights: {best_w} → {best_blend_acc:.4f}%")
        blend_oof = rank_average_blend(oofs, best_w)
        blend_test = (
            rank_average_blend(tests, best_w) if set(tests.keys()) == set(oofs.keys()) else None
        )
        metrics = eval_blend(blend_oof, y_bin, ts_train, folds, name="best_blend")
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=2))

        # Threshold calibration
        t_opt = calibrate_threshold(blend_oof, y_bin, search_range=0.05)

        if blend_test is not None:
            os.makedirs(submissions_dir, exist_ok=True)
            generate_submission(
                blend_test, t_opt, sample_submission_path,
                os.path.join(submissions_dir, "sub_v2_blend_optimal.csv"), tag="v2_blend_optimal",
            )
            # Also write unthresholded (t=0) submission
            generate_submission(
                blend_test, 0.0, sample_submission_path,
                os.path.join(submissions_dir, "sub_v2_blend_t0.csv"), tag="v2_blend_t0",
            )

    # 3. Ridge meta-stacking
    if use_stacking and len(oofs) >= 3 and folds is not None:
        print("\n--- Ridge meta-stacking ---")
        stack_oofs = {k: v for k, v in oofs.items() if k in tests}
        stack_tests = {k: tests[k] for k in stack_oofs}
        meta_oof, meta_test = ridge_stacking(stack_oofs, stack_tests, y_bin, folds, alpha=1.0)
        stack_metrics = eval_blend(meta_oof, y_bin, ts_train, folds, name="ridge_stack")
        print(f"  Ridge Stack OOF: {stack_metrics['cv_acc_pct']:.4f}%  min_fold={stack_metrics['min_fold_pct']:.4f}%")

        t_stack = calibrate_threshold(meta_oof, y_bin, search_range=0.05)
        os.makedirs(submissions_dir, exist_ok=True)
        generate_submission(
            meta_test, t_stack, sample_submission_path,
            os.path.join(submissions_dir, "sub_v2_stack.csv"), tag="v2_stack",
        )

    gc.collect()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, SRC_DIR)
    import pandas as _pd, numpy as _np

    _y_cont = _np.load(os.path.join(PROJECT_ROOT, "data", "processed", "y_cont.npy"))
    _X_tr = _pd.read_csv(os.path.join(PROJECT_ROOT, "data", "X_train.csv"), index_col="ROW_ID", usecols=["ROW_ID", "TS"])
    run_ensemble_pipeline(
        oof_dir=os.path.join(PROJECT_ROOT, "oof"),
        submissions_dir=os.path.join(PROJECT_ROOT, "results", "submissions"),
        y_cont=_y_cont,
        ts_train=_X_tr["TS"],
        sample_submission_path=os.path.join(PROJECT_ROOT, "results", "submissions", "sample_submission.csv"),
    )
