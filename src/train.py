"""CLI runner for leak-free feature ablations, formulation tests, and model training."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from features import ALL_BLOCKS, build_features, build_train_test_features
from models import run_cv_experiment
from validation import PurgedTemporalKFold

EXCLUDE_COLS = {"TS", "ALLOCATION"}


def load_raw_data(load_test: bool = False) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame | None]:
    """Load raw CSVs with float32 downcasting for 16 GB RAM safety."""
    data_dir = os.path.join(PROJECT_ROOT, "data")
    X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv"), index_col="ROW_ID")
    y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv"), index_col="ROW_ID")
    y_cont = y_train["target"].to_numpy(dtype=np.float32)
    del y_train

    X_test = (
        pd.read_csv(os.path.join(data_dir, "X_test.csv"), index_col="ROW_ID")
        if load_test
        else None
    )
    gc.collect()
    return X_train, y_cont, X_test


def print_metrics_table(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    cols = [
        "model",
        "n_features",
        "cv_acc_pct",
        "holdout_120d_pct",
        "top10_acc_pct",
        "daily_win_rate_pct",
        "min_fold_pct",
        "std_fold_pct",
        "pos_share_pct",
        "elapsed_s",
    ]
    present = [c for c in cols if c in df.columns]
    print("\n" + df[present].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


def run_ablation() -> None:
    X_raw, y_cont, _ = load_raw_data(load_test=False)
    ts_train = X_raw["TS"]
    splitter = PurgedTemporalKFold(n_splits=5, purge_gap=20)

    configs = [
        ("base", ("base",)),
        ("base+risk_shape", ("base", "risk_shape")),
        ("base+momentum", ("base", "momentum")),
        ("base+volume", ("base", "volume")),
        ("base+turnover", ("base", "turnover")),
        ("base+cross_sectional", ("base", "cross_sectional")),
        ("all_blocks", ALL_BLOCKS),
    ]

    results = []
    for name, blocks in configs:
        t0 = time.perf_counter()
        X_feat = build_features(X_raw, blocks=blocks)
        features = [c for c in X_feat.columns if c not in EXCLUDE_COLS]
        _, _, m = run_cv_experiment(
            model_name="lgbm_bin",
            X_train_df=X_feat,
            y_cont=y_cont,
            ts_train=ts_train,
            features=features,
            splitter=splitter,
            X_test_df=None,
            weight_mode="none",
            use_group_cat=True,
            label=name,
        )
        m["n_features"] = len(features)
        m["elapsed_s"] = time.perf_counter() - t0
        results.append(m)
        print(
            f"[{name:20s}] feats={len(features):3d} | CV={m['cv_acc_pct']:.2f}% "
            f"| 120d_HO={m['holdout_120d_pct']:.2f}% | Top10={m['top10_acc_pct']:.2f}% "
            f"| Days>50={m['daily_win_rate_pct']:.2f}% ({m['elapsed_s']:.1f}s)"
        )
        del X_feat
        gc.collect()

    print_metrics_table(results)


def run_formulations(blocks: tuple[str, ...]) -> None:
    X_raw, y_cont, _ = load_raw_data(load_test=False)
    ts_train = X_raw["TS"]
    splitter = PurgedTemporalKFold(n_splits=5, purge_gap=20)

    X_feat = build_features(X_raw, blocks=blocks)
    features = [c for c in X_feat.columns if c not in EXCLUDE_COLS]
    del X_raw
    gc.collect()

    configs = [
        ("lgbm_bin (unweighted)", "lgbm_bin", "none"),
        ("lgbm_bin (abs_clipped)", "lgbm_bin", "abs_clipped"),
        ("lgbm_bin (log_abs)", "lgbm_bin", "log_abs"),
        ("lgbm_reg (RMSE)", "lgbm_reg", "none"),
        ("lgbm_reg (Huber)", "lgbm_reg", "none"),
    ]

    results = []
    for label, model_name, w_mode in configs:
        t0 = time.perf_counter()
        override = {"objective": "huber", "metric": "huber"} if "Huber" in label else None
        _, _, m = run_cv_experiment(
            model_name=model_name,
            X_train_df=X_feat,
            y_cont=y_cont,
            ts_train=ts_train,
            features=features,
            splitter=splitter,
            X_test_df=None,
            weight_mode=w_mode,
            use_group_cat=True,
            params_override=override,
            label=label,
        )
        m["n_features"] = len(features)
        m["elapsed_s"] = time.perf_counter() - t0
        results.append(m)
        print(
            f"[{label:24s}] CV={m['cv_acc_pct']:.2f}% | 120d_HO={m['holdout_120d_pct']:.2f}% "
            f"| Top10={m['top10_acc_pct']:.2f}% ({m['elapsed_s']:.1f}s)"
        )

    print_metrics_table(results)


def prune_features(
    X_feat: pd.DataFrame,
    y_cont: np.ndarray,
    ts_train: pd.Series,
    exclude_cols: set[str],
    splitter,
    n_keep: int = 80,
    seed: int = 42,
) -> list[str]:
    """Select top `n_keep` features by LightGBM split-gain importance (purged CV average)."""
    import lightgbm as lgbm_mod

    all_features = [c for c in X_feat.columns if c not in exclude_cols]
    if len(all_features) <= n_keep:
        return all_features

    y_bin = (y_cont > 0).astype(np.int8)
    importances = np.zeros(len(all_features), dtype=np.float64)
    splits = list(splitter.split(ts_train))

    for fold, (tr_idx, _) in enumerate(splits):
        X_tr = X_feat.iloc[tr_idx][all_features].fillna(0).astype(np.float32)
        dtrain = lgbm_mod.Dataset(X_tr, label=y_bin[tr_idx])
        params = {
            "objective": "binary", "metric": "binary_logloss", "num_leaves": 25,
            "learning_rate": 0.05, "num_threads": -1, "verbosity": -1, "seed": seed + fold,
        }
        m = lgbm_mod.train(params, dtrain, num_boost_round=200)
        importances += m.feature_importance(importance_type="gain")
        del m, dtrain, X_tr
        gc.collect()

    top_idx = np.argsort(importances)[::-1][:n_keep]
    top_features = [all_features[i] for i in top_idx]
    print(f"  Feature pruning: {len(all_features)} → {len(top_features)} features")
    return top_features


def run_train_all(blocks: tuple[str, ...], weight_mode: str = "none", ts_decay_halflife: int = 0, n_seeds: int = 1, prune: bool = False) -> None:
    X_raw, y_cont, X_test_raw = load_raw_data(load_test=True)
    ts_train = X_raw["TS"]
    splitter = PurgedTemporalKFold(n_splits=5, purge_gap=20)

    print(f"Building features with blocks: {blocks}")
    X_feat, X_test_feat = build_train_test_features(X_raw, X_test_raw, blocks=blocks)
    all_excl = EXCLUDE_COLS | {"ALLOCATION"}
    del X_raw, X_test_raw
    gc.collect()

    if prune:
        features = prune_features(X_feat, y_cont, ts_train, exclude_cols=all_excl, splitter=splitter, n_keep=80)
    else:
        features = [c for c in X_feat.columns if c not in all_excl]

    oof_dir = os.path.join(PROJECT_ROOT, "oof")
    os.makedirs(oof_dir, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "processed"), exist_ok=True)
    np.save(
        os.path.join(PROJECT_ROOT, "data", "processed", "purged_folds.npy"),
        splitter.get_fold_assignments(ts_train),
    )

    # Best formulation: unweighted binary classification (CV=52.50%, 120d_HO=52.92%)
    model_specs = [
        ("v2_lgbm_bin",    "lgbm_bin",     "none"),
        ("v2_lgbm_bin_w",  "lgbm_bin",     "abs_clipped"),  # 120d_HO=53.05%
        ("v2_catboost_bin","catboost_bin",  "none"),
        ("v2_xgb_bin",     "xgb_bin",      "none"),
        ("v2_logreg",      "logreg",        "none"),
        ("v2_ridge",       "ridge",         "none"),
        ("v2_mlp_bin",     "mlp_bin",       "none"),
    ]

    results = []
    for tag, model_name, w_mode in model_specs:
        t0 = time.perf_counter()
        oof, test_preds, m = run_cv_experiment(
            model_name=model_name,
            X_train_df=X_feat,
            y_cont=y_cont,
            ts_train=ts_train,
            features=features,
            splitter=splitter,
            X_test_df=X_test_feat,
            weight_mode=w_mode,
            ts_decay_halflife=ts_decay_halflife,
            use_group_cat=True,
            n_seeds=n_seeds,
            label=tag,
        )
        m["n_features"] = len(features)
        m["elapsed_s"] = time.perf_counter() - t0
        results.append(m)

        np.save(os.path.join(oof_dir, f"{tag}_oof.npy"), oof)
        if test_preds is not None:
            np.save(os.path.join(oof_dir, f"{tag}_test.npy"), test_preds)

        print(
            f"[{tag:20s}] CV={m['cv_acc_pct']:.2f}% | 120d_HO={m['holdout_120d_pct']:.2f}% "
            f"| Top10={m['top10_acc_pct']:.2f}% | Days>50={m['daily_win_rate_pct']:.2f}% ({m['elapsed_s']:.1f}s)"
        )
        del oof, test_preds
        gc.collect()

    print_metrics_table(results)
    metrics_path = os.path.join(oof_dir, "v2_metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics summary to {metrics_path}")

    # Auto-run ensemble after training
    print("\n--- Running ensemble pipeline ---")
    sys.path.insert(0, SRC_DIR)
    from ensemble import run_ensemble_pipeline
    y_df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "y_train.csv"), index_col="ROW_ID")
    ts_s = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "X_train.csv"), index_col="ROW_ID", usecols=["ROW_ID", "TS"])["TS"]
    run_ensemble_pipeline(
        oof_dir=oof_dir,
        submissions_dir=os.path.join(PROJECT_ROOT, "results", "submissions"),
        y_cont=y_df["target"].to_numpy(dtype=np.float32),
        ts_train=ts_s,
        sample_submission_path=os.path.join(PROJECT_ROOT, "results", "submissions", "sample_submission.csv"),
        tags=[t for t, _, _ in model_specs],
        use_stacking=True,
    )


def run_train_v3(blocks: tuple[str, ...], n_keep: int = 90) -> None:
    """Train the leak-free v3 multi-model suite (causal features, hl=0, pruned top-90, ExtraTrees + GBDTs + LogReg)."""
    X_raw, y_cont, X_test_raw = load_raw_data(load_test=True)
    ts_train = X_raw["TS"]
    splitter = PurgedTemporalKFold(n_splits=5, purge_gap=20)

    print(f"[v3] Building strictly causal features with blocks: {blocks}")
    X_feat, X_test_feat = build_train_test_features(X_raw, X_test_raw, blocks=blocks)
    all_excl = EXCLUDE_COLS | {"ALLOCATION"}
    del X_raw, X_test_raw
    gc.collect()

    features = prune_features(X_feat, y_cont, ts_train, exclude_cols=all_excl, splitter=splitter, n_keep=n_keep)

    oof_dir = os.path.join(PROJECT_ROOT, "oof")
    os.makedirs(oof_dir, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "processed"), exist_ok=True)
    np.save(
        os.path.join(PROJECT_ROOT, "data", "processed", "purged_folds.npy"),
        splitter.get_fold_assignments(ts_train),
    )

    v3_specs = [
        ("v3_lgbm_bin", "lgbm_bin", 3, None),
        ("v3_lgbm_et", "lgbm_bin", 3, {"extra_trees": True, "num_leaves": 31, "max_depth": 6, "min_child_samples": 350, "learning_rate": 0.015}),
        ("v3_catboost_bin", "catboost_bin", 2, None),
        ("v3_xgb_bin", "xgb_bin", 2, None),
        ("v3_logreg", "logreg", 1, None),
    ]

    results = []
    for tag, model_name, seeds, override in v3_specs:
        t0 = time.perf_counter()
        oof, test_preds, m = run_cv_experiment(
            model_name=model_name,
            X_train_df=X_feat,
            y_cont=y_cont,
            ts_train=ts_train,
            features=features,
            splitter=splitter,
            X_test_df=X_test_feat,
            weight_mode="none",
            ts_decay_halflife=0,
            use_group_cat=True,
            params_override=override,
            n_seeds=seeds,
            label=tag,
        )
        m["n_features"] = len(features)
        m["elapsed_s"] = time.perf_counter() - t0
        results.append(m)

        np.save(os.path.join(oof_dir, f"{tag}_oof.npy"), oof)
        if test_preds is not None:
            np.save(os.path.join(oof_dir, f"{tag}_test.npy"), test_preds)

        print(
            f"[{tag:18s}] CV={m['cv_acc_pct']:.4f}% | 120d_HO={m['holdout_120d_pct']:.2f}% "
            f"| Top10={m['top10_acc_pct']:.2f}% | MinFold={m['min_fold_pct']:.2f}% "
            f"| Days>50={m['daily_win_rate_pct']:.2f}% ({m['elapsed_s']:.1f}s)"
        )
        del oof, test_preds
        gc.collect()

    print_metrics_table(results)
    metrics_path = os.path.join(oof_dir, "v3_metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved v3 metrics summary to {metrics_path}")

    print("\n--- Running v3 ensemble pipeline ---")
    from ensemble import run_ensemble_pipeline
    run_ensemble_pipeline(
        oof_dir=oof_dir,
        submissions_dir=os.path.join(PROJECT_ROOT, "results", "submissions"),
        y_cont=y_cont,
        ts_train=ts_train,
        sample_submission_path=os.path.join(PROJECT_ROOT, "results", "submissions", "sample_submission.csv"),
        tags=[t for t, _, _, _ in v3_specs],
        use_stacking=True,
        prefix="v3_",
    )


def run_train_v4(blocks: tuple[str, ...], n_keep: int = 90) -> None:
    """Train the leak-free v4 multi-model suite (causal + factor_idio, top-90, hl=0, ET + ET_reg + LGBM + CB + XGB + LogReg)."""
    X_raw, y_cont, X_test_raw = load_raw_data(load_test=True)
    ts_train = X_raw["TS"]
    splitter = PurgedTemporalKFold(n_splits=5, purge_gap=20)

    print(f"[v4] Building strictly causal features with blocks: {blocks}")
    X_feat, X_test_feat = build_train_test_features(X_raw, X_test_raw, blocks=blocks)
    all_excl = EXCLUDE_COLS | {"ALLOCATION"}
    del X_raw, X_test_raw
    gc.collect()

    features = prune_features(X_feat, y_cont, ts_train, exclude_cols=all_excl, splitter=splitter, n_keep=n_keep)

    oof_dir = os.path.join(PROJECT_ROOT, "oof")
    os.makedirs(oof_dir, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "processed"), exist_ok=True)
    np.save(
        os.path.join(PROJECT_ROOT, "data", "processed", "purged_folds.npy"),
        splitter.get_fold_assignments(ts_train),
    )

    v4_specs = [
        ("v4_lgbm_et", "lgbm_bin", 3, {"extra_trees": True, "num_leaves": 31, "max_depth": 6, "min_child_samples": 350, "learning_rate": 0.015}),
        ("v4_lgbm_et_reg", "lgbm_bin", 3, {"extra_trees": True, "num_leaves": 47, "max_depth": 7, "min_child_samples": 500, "colsample_bytree": 0.5, "reg_lambda": 15.0, "reg_alpha": 4.0, "learning_rate": 0.015}),
        ("v4_lgbm_bin", "lgbm_bin", 3, None),
        ("v4_catboost_bin", "catboost_bin", 2, None),
        ("v4_xgb_bin", "xgb_bin", 2, None),
        ("v4_logreg", "logreg", 1, None),
    ]

    results = []
    for tag, model_name, seeds, override in v4_specs:
        t0 = time.perf_counter()
        oof, test_preds, m = run_cv_experiment(
            model_name=model_name,
            X_train_df=X_feat,
            y_cont=y_cont,
            ts_train=ts_train,
            features=features,
            splitter=splitter,
            X_test_df=X_test_feat,
            weight_mode="none",
            ts_decay_halflife=0,
            use_group_cat=True,
            params_override=override,
            n_seeds=seeds,
            label=tag,
        )
        m["n_features"] = len(features)
        m["elapsed_s"] = time.perf_counter() - t0
        results.append(m)

        np.save(os.path.join(oof_dir, f"{tag}_oof.npy"), oof)
        if test_preds is not None:
            np.save(os.path.join(oof_dir, f"{tag}_test.npy"), test_preds)

        print(
            f"[{tag:18s}] CV={m['cv_acc_pct']:.4f}% | 120d_HO={m['holdout_120d_pct']:.2f}% "
            f"| Top10={m['top10_acc_pct']:.2f}% | MinFold={m['min_fold_pct']:.2f}% "
            f"| Days>50={m['daily_win_rate_pct']:.2f}% ({m['elapsed_s']:.1f}s)"
        )
        del oof, test_preds
        gc.collect()

    print_metrics_table(results)
    metrics_path = os.path.join(oof_dir, "v4_metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved v4 metrics summary to {metrics_path}")

    print("\n--- Running v4 ensemble pipeline ---")
    from ensemble import run_ensemble_pipeline
    run_ensemble_pipeline(
        oof_dir=oof_dir,
        submissions_dir=os.path.join(PROJECT_ROOT, "results", "submissions"),
        y_cont=y_cont,
        ts_train=ts_train,
        sample_submission_path=os.path.join(PROJECT_ROOT, "results", "submissions", "sample_submission.csv"),
        tags=[t for t, _, _, _ in v4_specs],
        use_stacking=True,
        prefix="v4_",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="QRT Challenge leak-free training pipeline")
    parser.add_argument("--mode", choices=["ablation", "formulations", "train_all", "train_v3", "train_v4"], required=True)
    parser.add_argument("--blocks", nargs="+", default=list(ALL_BLOCKS))
    parser.add_argument("--weight-mode", default="none", choices=["none", "abs_clipped", "log_abs", "sqrt_abs"])
    parser.add_argument("--ts-decay-halflife", type=int, default=0, help="Exponential time-decay half-life in days (0=off)")
    parser.add_argument("--n-seeds", type=int, default=1, help="Number of random seeds to bag per fold")
    parser.add_argument("--prune", action="store_true", help="Prune features to top-80 by LightGBM gain importance")
    args = parser.parse_args()

    blocks = tuple(args.blocks)
    if args.mode == "ablation":
        run_ablation()
    elif args.mode == "formulations":
        run_formulations(blocks)
    elif args.mode == "train_all":
        run_train_all(
            blocks,
            weight_mode=args.weight_mode,
            ts_decay_halflife=args.ts_decay_halflife,
            n_seeds=args.n_seeds,
            prune=args.prune,
        )
    elif args.mode == "train_v3":
        run_train_v3(blocks, n_keep=90)
    elif args.mode == "train_v4":
        run_train_v4(blocks, n_keep=90)


if __name__ == "__main__":
    main()
