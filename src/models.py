"""Unified, memory-safe model training and cross-validation utilities."""

from __future__ import annotations

import gc
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
import lightgbm as lgbm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from validation import evaluate_predictions, make_recent_holdout_split


def compute_sample_weights(
    y_cont: np.ndarray,
    mode: str = "none",
    clip_min: float = 0.2,
    clip_max: float = 3.0,
    ts_index: np.ndarray | None = None,
    ts_decay_halflife: int = 0,
) -> np.ndarray | None:
    """Compute per-sample weights from |target| magnitude and optional temporal decay.

    Args:
        mode: 'none' | 'abs_clipped' | 'log_abs' | 'sqrt_abs'
        ts_index: integer array of TS position (0 = oldest). If provided and
                  ts_decay_halflife > 0, adds exponential time-decay so recent
                  observations receive higher weight.
        ts_decay_halflife: half-life in days for time-decay (0 = no decay).
    """
    if mode == "none" and ts_decay_halflife == 0:
        return None

    abs_y = np.abs(y_cont).astype(np.float64)
    scale = float(np.median(abs_y[abs_y > 0])) + 1e-8

    if mode == "none":
        w = np.ones(len(y_cont), dtype=np.float64)
    elif mode == "abs_clipped":
        w = np.clip(abs_y / scale, clip_min, clip_max)
    elif mode == "log_abs":
        w = np.clip(np.log1p(abs_y / scale), clip_min, clip_max)
    elif mode == "sqrt_abs":
        w = np.clip(np.sqrt(abs_y / scale), clip_min, clip_max)
    else:
        raise ValueError(f"Unknown sample weight mode: {mode}")

    # Time-decay: w *= exp(lambda * (ts_pos - ts_max)) where lambda = ln(2)/halflife
    if ts_index is not None and ts_decay_halflife > 0:
        lam = np.log(2.0) / ts_decay_halflife
        ts_max = float(ts_index.max())
        decay = np.exp(lam * (ts_index.astype(np.float64) - ts_max))
        w = w * decay

    w = w / (np.mean(w) + 1e-10)
    return w.astype(np.float32)


def _prepare_feature_matrix(
    df: pd.DataFrame,
    features: list[str],
    use_group_cat: bool = False,
) -> pd.DataFrame:
    """Select features in float32 (with optional categorical GROUP)."""
    X = df[features].copy()
    for col in X.columns:
        if col in ("GROUP", "ALLOCATION") and use_group_cat:
            if col == "ALLOCATION" and X[col].dtype == object:
                X[col] = X[col].astype("category")
            else:
                X[col] = X[col].fillna(-1).astype(np.int32).astype("category")
        else:
            X[col] = X[col].astype(np.float32)
    return X


def _fit_predict_fold(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr_cont: np.ndarray,
    y_tr_bin: np.ndarray,
    X_va: pd.DataFrame,
    y_va_cont: np.ndarray,
    y_va_bin: np.ndarray,
    X_te: pd.DataFrame | None,
    w_tr: np.ndarray | None,
    fold: int,
    params_override: dict | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit one fold and return centered validation predictions and optional test predictions."""
    override = params_override or {}

    if model_name in ("lgbm_bin", "lgbm_reg"):
        is_bin = model_name == "lgbm_bin"
        params = {
            "objective": "binary" if is_bin else "regression",
            "metric": "binary_logloss" if is_bin else "rmse",
            "boosting_type": "gbdt",
            "learning_rate": 0.015,
            "max_depth": 5,
            "num_leaves": 25,
            "min_child_samples": 400,
            "min_child_weight": 1e-3,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "colsample_bynode": 0.8,
            "reg_alpha": 3.0,
            "reg_lambda": 8.0,
            "extra_trees": False,
            "path_smooth": 0.1,
            "num_threads": -1,
            "seed": 42 + fold,
            "verbosity": -1,
        }
        params.update(override)
        y_tr = y_tr_bin if is_bin else y_tr_cont
        y_va = y_va_bin if is_bin else y_va_cont

        dtrain = lgbm.Dataset(X_tr, label=y_tr, weight=w_tr)
        dval = lgbm.Dataset(X_va, label=y_va, reference=dtrain)
        model = lgbm.train(
            params,
            dtrain,
            num_boost_round=1500,
            valid_sets=[dval],
            callbacks=[lgbm.early_stopping(stopping_rounds=75, verbose=False)],
        )
        va_pred = model.predict(X_va, num_iteration=model.best_iteration).astype(np.float32)
        te_pred = (
            model.predict(X_te, num_iteration=model.best_iteration).astype(np.float32)
            if X_te is not None
            else None
        )
        if is_bin:
            va_pred = va_pred - 0.5
            if te_pred is not None:
                te_pred = te_pred - 0.5
        del model, dtrain, dval
        return va_pred, te_pred

    if model_name in ("catboost_bin", "catboost_reg"):
        is_bin = model_name == "catboost_bin"
        cb_params = {
            "iterations": 2000,
            "learning_rate": 0.02,
            "depth": 5,
            "l2_leaf_reg": 8.0,
            "bagging_temperature": 0.5,
            "random_strength": 1.5,
            "border_count": 128,
            "min_data_in_leaf": 200,
            "random_seed": 42 + fold,
            "thread_count": -1,
            "verbose": 0,
        }
        cb_params.update(override)
        cat_cols = ["GROUP"] if "GROUP" in X_tr.columns else []
        X_tr_cb = X_tr.copy()
        X_va_cb = X_va.copy()
        X_te_cb = X_te.copy() if X_te is not None else None
        for c in cat_cols:
            X_tr_cb[c] = X_tr_cb[c].astype(np.int32)
            X_va_cb[c] = X_va_cb[c].astype(np.int32)
            if X_te_cb is not None:
                X_te_cb[c] = X_te_cb[c].astype(np.int32)

        y_tr = y_tr_bin if is_bin else y_tr_cont
        y_va = y_va_bin if is_bin else y_va_cont
        if is_bin:
            model = CatBoostClassifier(loss_function="Logloss", eval_metric="Logloss", **cb_params)
        else:
            model = CatBoostRegressor(loss_function="RMSE", eval_metric="RMSE", **cb_params)

        model.fit(
            X_tr_cb,
            y_tr,
            cat_features=cat_cols if cat_cols else None,
            sample_weight=w_tr,
            eval_set=(X_va_cb, y_va),
            early_stopping_rounds=60,
            verbose=False,
        )
        if is_bin:
            va_pred = (model.predict_proba(X_va_cb)[:, 1] - 0.5).astype(np.float32)
            te_pred = (
                (model.predict_proba(X_te_cb)[:, 1] - 0.5).astype(np.float32)
                if X_te_cb is not None
                else None
            )
        else:
            va_pred = model.predict(X_va_cb).astype(np.float32)
            te_pred = model.predict(X_te_cb).astype(np.float32) if X_te_cb is not None else None
        del model, X_tr_cb, X_va_cb, X_te_cb
        return va_pred, te_pred

    if model_name in ("xgb_bin", "xgb_reg"):
        is_bin = model_name == "xgb_bin"
        xgb_params = {
            "n_estimators": 1500,
            "learning_rate": 0.015,
            "max_depth": 4,
            "min_child_weight": 300,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "colsample_bylevel": 0.8,
            "gamma": 0.1,
            "reg_alpha": 3.0,
            "reg_lambda": 7.0,
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": 42 + fold,
            "n_jobs": -1,
            "early_stopping_rounds": 60,
        }
        xgb_params.update(override)
        y_tr = y_tr_bin if is_bin else y_tr_cont
        y_va = y_va_bin if is_bin else y_va_cont
        if is_bin:
            model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", **xgb_params)
        else:
            model = XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **xgb_params)

        model.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        if is_bin:
            va_pred = (model.predict_proba(X_va)[:, 1] - 0.5).astype(np.float32)
            te_pred = (
                (model.predict_proba(X_te)[:, 1] - 0.5).astype(np.float32)
                if X_te is not None
                else None
            )
        else:
            va_pred = model.predict(X_va).astype(np.float32)
            te_pred = model.predict(X_te).astype(np.float32) if X_te is not None else None
        del model
        return va_pred, te_pred

    if model_name in ("ridge", "logreg", "mlp_bin", "mlp_reg"):
        X_tr_num = X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
        X_va_num = X_va.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
        X_te_num = (
            X_te.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
            if X_te is not None
            else None
        )

        if model_name == "ridge":
            alpha = override.get("alpha", 50.0)
            pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                RobustScaler(),
                StandardScaler(),
                Ridge(alpha=alpha),
            )
            pipe.fit(X_tr_num, y_tr_cont, ridge__sample_weight=w_tr)
            va_pred = pipe.predict(X_va_num).astype(np.float32)
            te_pred = pipe.predict(X_te_num).astype(np.float32) if X_te_num is not None else None
        elif model_name == "logreg":
            c_val = override.get("C", 0.02)
            pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                RobustScaler(),
                StandardScaler(),
                LogisticRegression(C=c_val, max_iter=800, solver="lbfgs"),
            )
            pipe.fit(X_tr_num, y_tr_bin, logisticregression__sample_weight=w_tr)
            va_pred = (pipe.predict_proba(X_va_num)[:, 1] - 0.5).astype(np.float32)
            te_pred = (
                (pipe.predict_proba(X_te_num)[:, 1] - 0.5).astype(np.float32)
                if X_te_num is not None
                else None
            )
        elif model_name == "mlp_bin":
            pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                RobustScaler(),
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=override.get("hidden_layer_sizes", (128, 64, 32)),
                    activation="relu",
                    alpha=override.get("alpha", 0.1),
                    batch_size=1024,
                    learning_rate="adaptive",
                    learning_rate_init=5e-4,
                    max_iter=50,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=8,
                    random_state=42 + fold,
                ),
            )
            pipe.fit(X_tr_num, y_tr_bin)
            va_pred = (pipe.predict_proba(X_va_num)[:, 1] - 0.5).astype(np.float32)
            te_pred = (
                (pipe.predict_proba(X_te_num)[:, 1] - 0.5).astype(np.float32)
                if X_te_num is not None
                else None
            )
        else:
            pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                RobustScaler(),
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=override.get("hidden_layer_sizes", (128, 64, 32)),
                    activation="relu",
                    alpha=override.get("alpha", 0.1),
                    batch_size=1024,
                    learning_rate="adaptive",
                    learning_rate_init=5e-4,
                    max_iter=50,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=8,
                    random_state=42 + fold,
                ),
            )
            pipe.fit(X_tr_num, y_tr_cont)
            va_pred = pipe.predict(X_va_num).astype(np.float32)
            te_pred = pipe.predict(X_te_num).astype(np.float32) if X_te_num is not None else None

        del pipe, X_tr_num, X_va_num, X_te_num
        return va_pred, te_pred

    raise ValueError(f"Unknown model_name: {model_name}")


def run_cv_experiment(
    model_name: str,
    X_train_df: pd.DataFrame,
    y_cont: np.ndarray,
    ts_train: pd.Series,
    features: list[str],
    splitter,
    X_test_df: pd.DataFrame | None = None,
    weight_mode: str = "none",
    ts_decay_halflife: int = 0,
    use_group_cat: bool = True,
    params_override: dict | None = None,
    label: str | None = None,
    n_seeds: int = 1,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Run leak-free CV and return (oof_preds, test_preds, metrics_dict).

    Args:
        n_seeds: number of random seeds to average (bagging). Seeds are
                 42+fold*n_seeds+seed_offset. n_seeds=1 means no bagging.
        ts_decay_halflife: exponential time-decay half-life in days (0 = off).
    """
    y_bin = (y_cont > 0).astype(np.int8)

    # Map TS string to integer position for time-decay
    sorted_dates = np.sort(ts_train.unique())
    date_to_pos = {d: i for i, d in enumerate(sorted_dates)}
    ts_pos = ts_train.map(date_to_pos).to_numpy(dtype=np.int32)

    weights = compute_sample_weights(
        y_cont,
        mode=weight_mode,
        ts_index=ts_pos,
        ts_decay_halflife=ts_decay_halflife,
    )

    X_mat = _prepare_feature_matrix(X_train_df, features, use_group_cat=use_group_cat)
    X_te_mat = (
        _prepare_feature_matrix(X_test_df, features, use_group_cat=use_group_cat)
        if X_test_df is not None
        else None
    )

    oof = np.zeros(len(X_mat), dtype=np.float32)
    folds_arr = np.full(len(X_mat), -1, dtype=np.int8)
    test_preds = np.zeros(len(X_te_mat), dtype=np.float32) if X_te_mat is not None else None

    splits = list(splitter.split(ts_train))
    for fold, (tr_idx, va_idx) in enumerate(splits):
        w_tr = weights[tr_idx] if weights is not None else None

        fold_va_pred = np.zeros(len(va_idx), dtype=np.float32)
        fold_te_pred = np.zeros(len(X_te_mat), dtype=np.float32) if X_te_mat is not None else None

        for seed_offset in range(n_seeds):
            seed_override = {"seed": 42 + fold * n_seeds + seed_offset} if model_name.startswith("lgbm") else {}
            if model_name.startswith("catboost"):
                seed_override = {"random_seed": 42 + fold * n_seeds + seed_offset}
            if model_name.startswith("xgb"):
                seed_override = {"random_state": 42 + fold * n_seeds + seed_offset}

            merged_override = {**(params_override or {}), **seed_override}
            va_pred, te_pred = _fit_predict_fold(
                model_name=model_name,
                X_tr=X_mat.iloc[tr_idx],
                y_tr_cont=y_cont[tr_idx],
                y_tr_bin=y_bin[tr_idx],
                X_va=X_mat.iloc[va_idx],
                y_va_cont=y_cont[va_idx],
                y_va_bin=y_bin[va_idx],
                X_te=X_te_mat,
                w_tr=w_tr,
                fold=fold,
                params_override=merged_override,
            )
            fold_va_pred += va_pred / n_seeds
            if fold_te_pred is not None and te_pred is not None:
                fold_te_pred += te_pred / n_seeds

        oof[va_idx] = fold_va_pred
        folds_arr[va_idx] = fold
        if test_preds is not None and fold_te_pred is not None:
            test_preds += fold_te_pred / float(len(splits))
        gc.collect()

    metrics = evaluate_predictions(
        y_true_cont=y_cont,
        y_pred=oof,
        ts=ts_train,
        folds=folds_arr,
        threshold=0.0,
        name=label or f"{model_name} (w={weight_mode})",
    )

    # Also evaluate on final 120-day recent holdout (single split)
    ho_tr, ho_va = make_recent_holdout_split(ts_train, n_holdout_dates=120, purge_gap=20)
    w_ho = weights[ho_tr] if weights is not None else None
    ho_pred, _ = _fit_predict_fold(
        model_name=model_name,
        X_tr=X_mat.iloc[ho_tr],
        y_tr_cont=y_cont[ho_tr],
        y_tr_bin=y_bin[ho_tr],
        X_va=X_mat.iloc[ho_va],
        y_va_cont=y_cont[ho_va],
        y_va_bin=y_bin[ho_va],
        X_te=None,
        w_tr=w_ho,
        fold=99,
        params_override=params_override,
    )
    ho_acc = float(((ho_pred > 0) == (y_bin[ho_va] > 0)).mean() * 100.0)
    metrics["holdout_120d_pct"] = ho_acc

    del X_mat, X_te_mat
    gc.collect()
    return oof, test_preds, metrics
