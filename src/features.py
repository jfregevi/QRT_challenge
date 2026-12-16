"""Memory-efficient, domain-specific quantitative feature engineering for QRT."""

from __future__ import annotations

import gc
import warnings
import numpy as np
import pandas as pd

RET_COLS = [f"RET_{i}" for i in range(1, 21)]
VOL_COLS = [f"SIGNED_VOLUME_{i}" for i in range(1, 21)]
ALL_BLOCKS = ("base", "risk_shape", "momentum", "volume", "turnover", "cross_sectional", "allocation", "market_regime", "factor_idio", "pca_ts")


def _safe_nanmean(arr: np.ndarray, axis: int = 1) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(arr, axis=axis)
    return np.where(np.isnan(out), 0.0, out).astype(np.float32)


def _safe_nanstd(arr: np.ndarray, axis: int = 1) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanstd(arr, axis=axis, ddof=1)
    return np.where(np.isnan(out), 0.0, out).astype(np.float32)


def _rowwise_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Pearson correlation ignoring NaN pairs."""
    valid = (~np.isnan(a)) & (~np.isnan(b))
    cnt = valid.sum(axis=1).astype(np.float32)
    a_clean = np.where(valid, a, 0.0)
    b_clean = np.where(valid, b, 0.0)

    denom_cnt = np.maximum(cnt, 1.0)
    mean_a = a_clean.sum(axis=1) / denom_cnt
    mean_b = b_clean.sum(axis=1) / denom_cnt

    da = np.where(valid, a_clean - mean_a[:, None], 0.0)
    db = np.where(valid, b_clean - mean_b[:, None], 0.0)

    cov = (da * db).sum(axis=1)
    std_ab = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
    corr = np.where((cnt >= 3.0) & (std_ab > 1e-12), cov / (std_ab + 1e-12), 0.0)
    return corr.astype(np.float32)


def _compute_max_drawdown_20d(ret_mat: np.ndarray) -> np.ndarray:
    """Compute 20-day max drawdown from chronological returns (RET_20 -> RET_1)."""
    # RET_20 is oldest, RET_1 is most recent
    chrono = np.where(np.isnan(ret_mat[:, ::-1]), 0.0, ret_mat[:, ::-1]).astype(np.float32)
    cum = np.cumprod(1.0 + np.clip(chrono, -0.99, 10.0), axis=1)
    running_max = np.maximum.accumulate(cum, axis=1)
    dd = (cum - running_max) / np.maximum(running_max, 1e-8)
    return dd.min(axis=1).astype(np.float32)


def _add_base_block(df: pd.DataFrame, ret_mat: np.ndarray, vol_mat: np.ndarray) -> dict[str, np.ndarray]:
    """Baseline rolling means, 20d volatility, missingness flags, and TS means."""
    feats: dict[str, np.ndarray] = {}

    feats["HAS_SIGNED_VOLUME_1"] = (~np.isnan(vol_mat[:, 0])).astype(np.float32)
    feats["HAS_TURNOVER"] = (~df["MEDIAN_DAILY_TURNOVER"].isna()).astype(np.float32)
    feats["MISSING_RET_COUNT"] = np.isnan(ret_mat).sum(axis=1).astype(np.float32)
    feats["MISSING_VOL_COUNT"] = np.isnan(vol_mat).sum(axis=1).astype(np.float32)

    for w in (3, 5, 10, 15, 20):
        avg = _safe_nanmean(ret_mat[:, :w], axis=1)
        feats[f"AVERAGE_PERF_{w}"] = avg
        feats[f"ALLOCATIONS_AVERAGE_PERF_{w}"] = (
            pd.Series(avg, index=df.index).groupby(df["TS"]).transform("mean").to_numpy(dtype=np.float32)
        )

    std_20 = _safe_nanstd(ret_mat, axis=1)
    feats["STD_PERF_20"] = std_20
    feats["ALLOCATIONS_STD_PERF_20"] = (
        pd.Series(std_20, index=df.index).groupby(df["TS"]).transform("mean").to_numpy(dtype=np.float32)
    )
    return feats


def _add_risk_shape_block(ret_mat: np.ndarray, feats: dict[str, np.ndarray]) -> None:
    """Local Sharpe, downside risk, volatility regime, max drawdown, skew, kurtosis."""
    std_5 = _safe_nanstd(ret_mat[:, :5], axis=1)
    std_10 = _safe_nanstd(ret_mat[:, :10], axis=1)
    std_20 = feats.get("STD_PERF_20", _safe_nanstd(ret_mat, axis=1))

    avg_5 = feats.get("AVERAGE_PERF_5", _safe_nanmean(ret_mat[:, :5], axis=1))
    avg_10 = feats.get("AVERAGE_PERF_10", _safe_nanmean(ret_mat[:, :10], axis=1))
    avg_20 = feats.get("AVERAGE_PERF_20", _safe_nanmean(ret_mat, axis=1))

    feats["STD_PERF_5"] = std_5
    feats["VOL_REGIME_5_20"] = (std_5 / (std_20 + 1e-6)).astype(np.float32)
    feats["SHARPE_5"] = (avg_5 / (std_5 + 1e-6)).astype(np.float32)
    feats["SHARPE_10"] = (avg_10 / (std_10 + 1e-6)).astype(np.float32)
    feats["SHARPE_20"] = (avg_20 / (std_20 + 1e-6)).astype(np.float32)

    neg_ret = np.where(np.isnan(ret_mat), 0.0, np.minimum(ret_mat, 0.0))
    downside_std = np.sqrt(np.mean(neg_ret * neg_ret, axis=1)).astype(np.float32)
    feats["DOWNSIDE_STD_20"] = downside_std
    feats["SORTINO_20"] = (avg_20 / (downside_std + 1e-6)).astype(np.float32)
    feats["MAX_DRAWDOWN_20"] = _compute_max_drawdown_20d(ret_mat)

    # Vectorized skewness & excess kurtosis
    valid = ~np.isnan(ret_mat)
    cnt = np.maximum(valid.sum(axis=1), 1).astype(np.float32)
    centered = np.where(valid, ret_mat - avg_20[:, None], 0.0)
    m2 = (centered ** 2).sum(axis=1) / cnt
    m3 = (centered ** 3).sum(axis=1) / cnt
    m4 = (centered ** 4).sum(axis=1) / cnt
    denom_std = np.maximum(np.sqrt(m2), 1e-6)
    feats["SKEW_20"] = np.clip(m3 / (denom_std ** 3), -10.0, 10.0).astype(np.float32)
    feats["KURT_20"] = np.clip(m4 / (denom_std ** 4) - 3.0, -10.0, 30.0).astype(np.float32)

    # Exponentially weighted moving average returns & volatility (RET_1 is index 0)
    lags = np.arange(20, dtype=np.float32)
    for hl in (3, 7):
        w = np.exp(-np.log(2.0) * lags / float(hl)).astype(np.float32)
        w_mat = np.where(valid, w[None, :], 0.0)
        w_sum = np.maximum(w_mat.sum(axis=1), 1e-8)
        ewma_mean = (np.where(valid, ret_mat, 0.0) * w_mat).sum(axis=1) / w_sum
        feats[f"EWMA_PERF_{hl}"] = ewma_mean.astype(np.float32)
        if hl == 7:
            diff2 = np.where(valid, (ret_mat - ewma_mean[:, None]) ** 2, 0.0)
            ewma_std = np.sqrt((diff2 * w_mat).sum(axis=1) / w_sum).astype(np.float32)
            feats["EWMA_STD_7"] = ewma_std
            feats["EWMA_SHARPE_7"] = (ewma_mean / (ewma_std + 1e-6)).astype(np.float32)


def _add_momentum_block(ret_mat: np.ndarray, feats: dict[str, np.ndarray]) -> None:
    """Momentum vs mean-reversion spreads, hit ratios, and return autocorrelation."""
    ret_1 = np.where(np.isnan(ret_mat[:, 0]), 0.0, ret_mat[:, 0]).astype(np.float32)
    avg_3 = feats.get("AVERAGE_PERF_3", _safe_nanmean(ret_mat[:, :3], axis=1))
    avg_5 = feats.get("AVERAGE_PERF_5", _safe_nanmean(ret_mat[:, :5], axis=1))
    avg_20 = feats.get("AVERAGE_PERF_20", _safe_nanmean(ret_mat, axis=1))

    feats["MOM_DIFF_1_5"] = (ret_1 - avg_5).astype(np.float32)
    feats["MOM_DIFF_1_20"] = (ret_1 - avg_20).astype(np.float32)
    feats["MOM_DIFF_3_20"] = (avg_3 - avg_20).astype(np.float32)
    feats["MOM_DIFF_5_20"] = (avg_5 - avg_20).astype(np.float32)

    pos_5 = _safe_nanmean((ret_mat[:, :5] > 0).astype(np.float32), axis=1)
    pos_20 = _safe_nanmean((ret_mat > 0).astype(np.float32), axis=1)
    feats["POS_HIT_RATIO_5"] = pos_5
    feats["POS_HIT_RATIO_20"] = pos_20

    # Lag-1 autocorrelation over 20d window
    feats["RET_AUTOCORR_1"] = _rowwise_corr(ret_mat[:, :-1], ret_mat[:, 1:])

    # Sign flips in recent 5 days
    signs_5 = np.sign(np.where(np.isnan(ret_mat[:, :5]), 0.0, ret_mat[:, :5]))
    flips_5 = (signs_5[:, :-1] * signs_5[:, 1:] < 0).sum(axis=1).astype(np.float32)
    feats["SIGN_FLIPS_5"] = flips_5

    # Short-term reversal/continuation & volatility-normalized returns
    ret_2 = np.where(np.isnan(ret_mat[:, 1]), 0.0, ret_mat[:, 1]).astype(np.float32)
    ret_3 = np.where(np.isnan(ret_mat[:, 2]), 0.0, ret_mat[:, 2]).astype(np.float32)
    std_20 = feats.get("STD_PERF_20", _safe_nanstd(ret_mat, axis=1))
    feats["RET1_X_RET2"] = (ret_1 * ret_2).astype(np.float32)
    feats["RET1_PLUS_RET2"] = (ret_1 + ret_2).astype(np.float32)
    feats["RET1_MINUS_RET2"] = (ret_1 - ret_2).astype(np.float32)
    feats["RET_1_TO_STD20"] = (ret_1 / (std_20 + 1e-6)).astype(np.float32)
    feats["RET_2_TO_STD20"] = (ret_2 / (std_20 + 1e-6)).astype(np.float32)
    feats["RET_3_TO_STD20"] = (ret_3 / (std_20 + 1e-6)).astype(np.float32)


def _add_volume_block(ret_mat: np.ndarray, vol_mat: np.ndarray, feats: dict[str, np.ndarray]) -> None:
    """Signed volume dynamics, clean short-term flow, and return-volume interactions."""
    vol_5 = _safe_nanmean(vol_mat[:, :5], axis=1)
    vol_2_6 = _safe_nanmean(vol_mat[:, 1:6], axis=1)
    vol_20 = _safe_nanmean(vol_mat, axis=1)
    vol_std_20 = _safe_nanstd(vol_mat, axis=1)

    feats["VOL_MEAN_5"] = vol_5
    feats["VOL_MEAN_2_6"] = vol_2_6
    feats["VOL_MEAN_20"] = vol_20
    feats["VOL_STD_20"] = vol_std_20
    feats["VOL_SHARPE_20"] = (vol_20 / (vol_std_20 + 1e-6)).astype(np.float32)
    feats["VOL_SURGE_5_20"] = (vol_5 / (np.abs(vol_20) + 1e-6)).astype(np.float32)
    feats["VOL_SURGE_2_6_20"] = (vol_2_6 / (np.abs(vol_20) + 1e-6)).astype(np.float32)

    feats["RET_VOL_CORR_20"] = _rowwise_corr(ret_mat, vol_mat)
    feats["RET_VOL_CORR_10"] = _rowwise_corr(ret_mat[:, :10], vol_mat[:, :10])

    ret_1 = np.where(np.isnan(ret_mat[:, 0]), 0.0, ret_mat[:, 0]).astype(np.float32)
    vol_1 = np.where(np.isnan(vol_mat[:, 0]), 0.0, vol_mat[:, 0]).astype(np.float32)
    feats["RET1_X_VOL1"] = (ret_1 * vol_1).astype(np.float32)

    avg_5 = feats.get("AVERAGE_PERF_5", _safe_nanmean(ret_mat[:, :5], axis=1))
    std_20 = feats.get("STD_PERF_20", _safe_nanstd(ret_mat, axis=1))
    feats["PV_DIVERGENCE_5"] = (
        (avg_5 / (std_20 + 1e-6)) - (vol_2_6 / (vol_std_20 + 1e-6))
    ).astype(np.float32)

    # Signed-volume-weighted returns
    valid_rv = (~np.isnan(ret_mat)) & (~np.isnan(vol_mat))
    r_clean = np.where(valid_rv, ret_mat, 0.0)
    v_clean = np.where(valid_rv, vol_mat, 0.0)
    feats["VOL_WEIGHTED_RET_20"] = (
        (r_clean * v_clean).sum(axis=1) / (np.abs(v_clean).sum(axis=1) + 1e-6)
    ).astype(np.float32)
    feats["VOL_WEIGHTED_RET_2_6"] = (
        (r_clean[:, 1:6] * v_clean[:, 1:6]).sum(axis=1) / (np.abs(v_clean[:, 1:6]).sum(axis=1) + 1e-6)
    ).astype(np.float32)


def _add_turnover_block(df: pd.DataFrame, ret_mat: np.ndarray, feats: dict[str, np.ndarray]) -> None:
    """Turnover-adjusted return and flow ratios."""
    to = np.where(df["MEDIAN_DAILY_TURNOVER"].isna(), 0.0, df["MEDIAN_DAILY_TURNOVER"].to_numpy(dtype=np.float32))
    denom = np.maximum(np.abs(to), 1e-4)

    ret_1 = np.where(np.isnan(ret_mat[:, 0]), 0.0, ret_mat[:, 0]).astype(np.float32)
    avg_5 = feats.get("AVERAGE_PERF_5", _safe_nanmean(ret_mat[:, :5], axis=1))
    avg_20 = feats.get("AVERAGE_PERF_20", _safe_nanmean(ret_mat, axis=1))

    feats["RET_1_TO_TURNOVER"] = (ret_1 / denom).astype(np.float32)
    feats["PERF_5_TO_TURNOVER"] = (avg_5 / denom).astype(np.float32)
    feats["PERF_20_TO_TURNOVER"] = (avg_20 / denom).astype(np.float32)
    if "VOL_MEAN_20" in feats:
        feats["VOL_20_TO_TURNOVER"] = (feats["VOL_MEAN_20"] / denom).astype(np.float32)


def _add_cross_sectional_block(
    df: pd.DataFrame, feats: dict[str, np.ndarray], include_legacy_ts_rel: bool = False
) -> None:
    """Cross-sectional z-scores, percentile ranks, and group-relative spreads per TS."""
    ts = df["TS"]
    has_group = "GROUP" in df.columns

    ts_cols = ["RET_1", "AVERAGE_PERF_5", "AVERAGE_PERF_20", "STD_PERF_20", "MEDIAN_DAILY_TURNOVER"]
    for optional_col in ("MOM_DIFF_1_20", "VOL_MEAN_2_6", "VOL_MEAN_20", "EWMA_PERF_7"):
        if optional_col in feats:
            ts_cols.append(optional_col)

    if include_legacy_ts_rel:
        ts_cols = ["RET_1", "AVERAGE_PERF_5", "AVERAGE_PERF_20"]

    for col in ts_cols:
        arr = feats[col] if col in feats else df[col].to_numpy(dtype=np.float32)
        s = pd.Series(arr, index=df.index)
        grp = s.groupby(ts)
        ts_mean = grp.transform("mean").to_numpy(dtype=np.float32)
        ts_std = grp.transform("std").replace(0.0, 1e-8).to_numpy(dtype=np.float32)
        feats[f"{col}_TS_ZSCORE"] = ((arr - ts_mean) / (ts_std + 1e-8)).astype(np.float32)
        if not include_legacy_ts_rel:
            feats[f"{col}_TS_PCTRANK"] = grp.rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)
            if col in ("RET_1", "AVERAGE_PERF_5"):
                feats[f"{col}_TS_DISPERSION"] = ts_std

    if not include_legacy_ts_rel and has_group:
        grp_cols = ["RET_1", "AVERAGE_PERF_5", "AVERAGE_PERF_20", "STD_PERF_20"]
        if "VOL_MEAN_2_6" in feats:
            grp_cols.append("VOL_MEAN_2_6")
        ts_group = [df["TS"], df["GROUP"]]
        for col in grp_cols:
            arr = feats[col] if col in feats else df[col].to_numpy(dtype=np.float32)
            s = pd.Series(arr, index=df.index)
            g = s.groupby(ts_group)
            g_mean = g.transform("mean").to_numpy(dtype=np.float32)
            g_std = g.transform("std").replace(0.0, 1e-8).to_numpy(dtype=np.float32)
            ts_mean = s.groupby(ts).transform("mean").to_numpy(dtype=np.float32)

            feats[f"{col}_TS_GROUP_ZSCORE"] = ((arr - g_mean) / (g_std + 1e-8)).astype(np.float32)
            feats[f"{col}_TS_GROUP_PCTRANK"] = g.rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)
            feats[f"{col}_GROUP_VS_MKT"] = (g_mean - ts_mean).astype(np.float32)
            if col in ("RET_1", "AVERAGE_PERF_5"):
                feats[f"{col}_MINUS_GROUP_MEAN"] = (arr - g_mean).astype(np.float32)


def _add_allocation_block(
    df: pd.DataFrame,
    ret_mat: np.ndarray,
    feats: dict[str, np.ndarray],
    oof_fold_assignments: np.ndarray | None = None,
) -> None:
    """Strictly causal expanding per-allocation statistics sorted chronologically by TS.

    At timestamp t, each allocation only uses observations from timestamps < t
    (via shift(1) on chronological order), guaranteeing zero future-date leakage.
    """
    if "ALLOCATION" not in df.columns:
        return

    ret_1 = np.where(np.isnan(ret_mat[:, 0]), np.nan, ret_mat[:, 0]).astype(np.float32)
    avg_20 = feats.get("AVERAGE_PERF_20", _safe_nanmean(ret_mat, axis=1))
    std_20 = feats.get("STD_PERF_20", _safe_nanstd(ret_mat, axis=1))

    work = pd.DataFrame(
        {
            "TS": df["TS"].to_numpy(),
            "ALLOCATION": df["ALLOCATION"].to_numpy(),
            "RET_1": ret_1,
            "AVG_20": avg_20,
            "STD_20": std_20,
            "IS_POS": (ret_1 > 0).astype(np.float32),
        },
        index=df.index,
    )
    work["_orig_pos"] = np.arange(len(work), dtype=np.int32)
    work = work.sort_values(["TS", "_orig_pos"], kind="mergesort")

    g = work.groupby("ALLOCATION", sort=False)
    alloc_mean_ret1 = g["RET_1"].transform(lambda s: s.expanding(min_periods=5).mean().shift(1)).fillna(0.0).to_numpy(dtype=np.float32)
    alloc_std_ret1 = g["RET_1"].transform(lambda s: s.expanding(min_periods=5).std().shift(1)).fillna(1e-3).replace(0.0, 1e-3).to_numpy(dtype=np.float32)
    alloc_mean_avg20 = g["AVG_20"].transform(lambda s: s.expanding(min_periods=5).mean().shift(1)).fillna(0.0).to_numpy(dtype=np.float32)
    alloc_mean_std20 = g["STD_20"].transform(lambda s: s.expanding(min_periods=5).mean().shift(1)).fillna(1e-3).replace(0.0, 1e-3).to_numpy(dtype=np.float32)
    alloc_hit_ratio = g["IS_POS"].transform(lambda s: s.expanding(min_periods=5).mean().shift(1)).fillna(0.5).to_numpy(dtype=np.float32)

    # Restore original row order
    inv_order = np.argsort(work["_orig_pos"].to_numpy())
    alloc_mean_ret1 = alloc_mean_ret1[inv_order]
    alloc_std_ret1 = alloc_std_ret1[inv_order]
    alloc_mean_avg20 = alloc_mean_avg20[inv_order]
    alloc_mean_std20 = alloc_mean_std20[inv_order]
    alloc_hit_ratio = alloc_hit_ratio[inv_order]

    feats["ALLOC_MEAN_RET1"] = alloc_mean_ret1
    feats["ALLOC_STD_RET1"] = alloc_std_ret1
    feats["ALLOC_MEAN_AVG20"] = alloc_mean_avg20
    feats["ALLOC_SHARPE"] = (alloc_mean_avg20 / (alloc_mean_std20 + 1e-6)).astype(np.float32)
    feats["ALLOC_HIT_RATIO"] = alloc_hit_ratio

    ret_1_clean = np.where(np.isnan(ret_1), 0.0, ret_1).astype(np.float32)
    feats["RET1_VS_ALLOC_MEAN"] = (ret_1_clean - alloc_mean_ret1).astype(np.float32)
    feats["RET1_ALLOC_ZSCORE"] = ((ret_1_clean - alloc_mean_ret1) / (alloc_std_ret1 + 1e-6)).astype(np.float32)
    del work
    gc.collect()


def _add_market_regime_block(
    df: pd.DataFrame,
    ret_mat: np.ndarray,
    feats: dict[str, np.ndarray],
) -> None:
    """Daily cross-sectional market-wide regime features grouped by TS."""
    ts = df["TS"]

    avg_20 = feats.get("AVERAGE_PERF_20", _safe_nanmean(ret_mat, axis=1))
    std_20 = feats.get("STD_PERF_20", _safe_nanstd(ret_mat, axis=1))
    ret_1 = np.where(np.isnan(ret_mat[:, 0]), 0.0, ret_mat[:, 0]).astype(np.float32)

    s_ret1 = pd.Series(ret_1, index=df.index)
    s_avg20 = pd.Series(avg_20, index=df.index)
    s_std20 = pd.Series(std_20, index=df.index)

    # Daily market summary stats (how volatile / trending is the whole market today)
    mkt_mean_ret1 = s_ret1.groupby(ts).transform("mean").to_numpy(dtype=np.float32)
    mkt_std_ret1 = s_ret1.groupby(ts).transform("std").replace(0, 1e-8).to_numpy(dtype=np.float32)
    mkt_skew_ret1 = s_ret1.groupby(ts).transform("skew").fillna(0).to_numpy(dtype=np.float32)
    mkt_mean_std20 = s_std20.groupby(ts).transform("mean").to_numpy(dtype=np.float32)
    mkt_pct_pos = s_ret1.gt(0).groupby(ts).transform("mean").to_numpy(dtype=np.float32)
    mkt_avg20_mean = s_avg20.groupby(ts).transform("mean").to_numpy(dtype=np.float32)

    feats["MKT_MEAN_RET1"] = mkt_mean_ret1
    feats["MKT_STD_RET1"] = mkt_std_ret1
    feats["MKT_SKEW_RET1"] = mkt_skew_ret1.astype(np.float32)
    feats["MKT_MEAN_STD20"] = mkt_mean_std20
    feats["MKT_PCT_POS_RET1"] = mkt_pct_pos
    feats["MKT_AVG20_MEAN"] = mkt_avg20_mean

    # Sharpe of the daily market average
    feats["MKT_SHARPE"] = (mkt_avg20_mean / (mkt_mean_std20 + 1e-6)).astype(np.float32)

    # Relative allocation ret1 vs market
    feats["RET1_VS_MKT"] = (ret_1 - mkt_mean_ret1).astype(np.float32)
    feats["RET1_X_MKT_SKEW"] = (ret_1 * mkt_skew_ret1).astype(np.float32)


def _add_factor_idio_block(
    df: pd.DataFrame,
    ret_mat: np.ndarray,
    vol_mat: np.ndarray,
    feats: dict[str, np.ndarray],
) -> None:
    """Within-TS market/group factor decomposition, 20d beta, idiosyncratic alpha, and multi-lag ranks."""
    ts = df["TS"]

    # 1. Market-level 20-day return matrix (within-TS mean of RET_1..RET_20)
    mkt_ret_mat = (
        df[RET_COLS].astype(np.float32).groupby(ts).transform("mean").to_numpy(dtype=np.float32)
    )
    valid = (~np.isnan(ret_mat)) & (~np.isnan(mkt_ret_mat))
    r_c = np.where(valid, ret_mat, 0.0)
    m_c = np.where(valid, mkt_ret_mat, 0.0)
    cnt = np.maximum(valid.sum(axis=1).astype(np.float32), 1.0)
    r_mean = r_c.sum(axis=1) / cnt
    m_mean = m_c.sum(axis=1) / cnt
    dr = np.where(valid, r_c - r_mean[:, None], 0.0)
    dm = np.where(valid, m_c - m_mean[:, None], 0.0)
    m_var = (dm * dm).sum(axis=1) / cnt
    cov_rm = (dr * dm).sum(axis=1) / cnt
    beta_mkt = np.clip(np.where(m_var > 1e-10, cov_rm / (m_var + 1e-10), 1.0), -3.0, 5.0).astype(np.float32)
    feats["BETA_MKT_20"] = beta_mkt

    # Beta-adjusted idiosyncratic return series
    idio_mat = np.where(valid, ret_mat - beta_mkt[:, None] * mkt_ret_mat, np.nan).astype(np.float32)
    idio_1 = np.where(np.isnan(idio_mat[:, 0]), 0.0, idio_mat[:, 0]).astype(np.float32)
    idio_5 = _safe_nanmean(idio_mat[:, :5], axis=1)
    idio_20 = _safe_nanmean(idio_mat, axis=1)
    idio_std20 = _safe_nanstd(idio_mat, axis=1)
    feats["IDIO_RET_1"] = idio_1
    feats["IDIO_PERF_5"] = idio_5
    feats["IDIO_PERF_20"] = idio_20
    feats["IDIO_STD_20"] = idio_std20
    feats["IDIO_SHARPE_20"] = (idio_20 / (idio_std20 + 1e-6)).astype(np.float32)
    feats["IDIO_MOM_1_5"] = (idio_1 - idio_5).astype(np.float32)
    feats["IDIO_MOM_5_20"] = (idio_5 - idio_20).astype(np.float32)

    # 2. Group-level 20-day residual series (within TS, GROUP)
    if "GROUP" in df.columns:
        grp_ret_mat = (
            df[RET_COLS].astype(np.float32).groupby([ts, df["GROUP"]]).transform("mean").to_numpy(dtype=np.float32)
        )
        g_idio = (ret_mat - grp_ret_mat).astype(np.float32)
        g_idio_1 = np.where(np.isnan(g_idio[:, 0]), 0.0, g_idio[:, 0]).astype(np.float32)
        g_idio_5 = _safe_nanmean(g_idio[:, :5], axis=1)
        g_idio_20 = _safe_nanmean(g_idio, axis=1)
        g_idio_std20 = _safe_nanstd(g_idio, axis=1)
        feats["GRP_IDIO_RET_1"] = g_idio_1
        feats["GRP_IDIO_PERF_5"] = g_idio_5
        feats["GRP_IDIO_PERF_20"] = g_idio_20
        feats["GRP_IDIO_SHARPE_20"] = (g_idio_20 / (g_idio_std20 + 1e-6)).astype(np.float32)
        del grp_ret_mat, g_idio

    # 3. Multi-lag cross-sectional ranks & z-scores (RET_2..5, SIGNED_VOLUME_2..3)
    for lag_idx in (1, 2, 3, 4):
        col_name = f"RET_{lag_idx + 1}"
        arr = np.where(np.isnan(ret_mat[:, lag_idx]), 0.0, ret_mat[:, lag_idx]).astype(np.float32)
        s = pd.Series(arr, index=df.index).groupby(ts)
        ts_mean = s.transform("mean").to_numpy(dtype=np.float32)
        ts_std = s.transform("std").replace(0.0, 1e-8).to_numpy(dtype=np.float32)
        feats[f"{col_name}_TS_ZSCORE"] = ((arr - ts_mean) / (ts_std + 1e-8)).astype(np.float32)
        feats[f"{col_name}_TS_PCTRANK"] = s.rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)

    for v_idx in (1, 2):
        col_name = f"SIGNED_VOLUME_{v_idx + 1}"
        arr = np.where(np.isnan(vol_mat[:, v_idx]), 0.0, vol_mat[:, v_idx]).astype(np.float32)
        s = pd.Series(arr, index=df.index).groupby(ts)
        feats[f"{col_name}_TS_PCTRANK"] = s.rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)

    del mkt_ret_mat, idio_mat
    gc.collect()


def _add_pca_ts_block(
    df: pd.DataFrame,
    ret_mat: np.ndarray,
    vol_mat: np.ndarray,
    feats: dict[str, np.ndarray],
) -> None:
    """Within-TS SVD/PCA projections (top-3 latent factors) and idiosyncratic residual norms."""
    ts_codes = pd.Categorical(df["TS"]).codes
    n_rows = len(df)
    r_clean = np.where(np.isnan(ret_mat), 0.0, ret_mat).astype(np.float32)
    v_clean = np.where(np.isnan(vol_mat), 0.0, vol_mat).astype(np.float32)

    ret_pc = np.zeros((n_rows, 3), dtype=np.float32)
    ret_res = np.zeros(n_rows, dtype=np.float32)
    vol_pc = np.zeros((n_rows, 3), dtype=np.float32)

    order = np.argsort(ts_codes, kind="mergesort")
    sorted_ts = ts_codes[order]
    splits = np.flatnonzero(np.diff(sorted_ts)) + 1
    groups = np.split(order, splits)

    for idx in groups:
        if len(idx) < 5:
            continue
        R = r_clean[idx]
        R_c = R - R.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(R_c, full_matrices=False)
        k = min(3, vt.shape[0])
        proj = R_c @ vt[:k].T
        ret_pc[idx, :k] = proj
        recon = proj @ vt[:k]
        ret_res[idx] = np.sqrt(np.mean((R_c - recon) ** 2, axis=1))

        V = v_clean[idx]
        V_c = V - V.mean(axis=0, keepdims=True)
        _, _, vtv = np.linalg.svd(V_c, full_matrices=False)
        kv = min(3, vtv.shape[0])
        vol_pc[idx, :kv] = V_c @ vtv[:kv].T

    for j in range(3):
        feats[f"RET_TS_PC{j+1}"] = ret_pc[:, j]
        feats[f"VOL_TS_PC{j+1}"] = vol_pc[:, j]
    feats["RET_TS_PCA_RESID_NORM"] = ret_res


def build_features(
    df: pd.DataFrame,
    blocks: tuple[str, ...] | list[str] | None = None,
    feature_set: str | None = None,
    block: str | None = None,
    oof_fold_assignments: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build engineered features in float32 with explicit memory management.

    Supports either:
      - `blocks`: explicit iterable from `ALL_BLOCKS`
      - legacy `feature_set` ('v0_base', 'v1_ts_rel', 'v2_full')
      - legacy `block` ('base', 'only_ts_rel', 'only_volume', 'only_momentum')
    """
    out = df.copy()
    for col in RET_COLS + VOL_COLS + ["MEDIAN_DAILY_TURNOVER"]:
        if col in out.columns:
            out[col] = out[col].astype(np.float32)

    ret_mat = out[RET_COLS].to_numpy(dtype=np.float32)
    vol_mat = out[VOL_COLS].to_numpy(dtype=np.float32)

    feats = _add_base_block(out, ret_mat, vol_mat)

    if blocks is not None:
        active = set(blocks)
        unknown = active - set(ALL_BLOCKS)
        if unknown:
            raise ValueError(f"Unknown feature blocks: {sorted(unknown)}")
        if "risk_shape" in active:
            _add_risk_shape_block(ret_mat, feats)
        if "momentum" in active:
            _add_momentum_block(ret_mat, feats)
        if "volume" in active:
            _add_volume_block(ret_mat, vol_mat, feats)
        if "turnover" in active:
            _add_turnover_block(out, ret_mat, feats)
        if "cross_sectional" in active:
            _add_cross_sectional_block(out, feats, include_legacy_ts_rel=False)
        if "allocation" in active:
            _add_allocation_block(out, ret_mat, feats, oof_fold_assignments)
        if "market_regime" in active:
            _add_market_regime_block(out, ret_mat, feats)
        if "factor_idio" in active:
            _add_factor_idio_block(out, ret_mat, vol_mat, feats)
        if "pca_ts" in active:
            _add_pca_ts_block(out, ret_mat, vol_mat, feats)
    elif feature_set is not None:
        if feature_set in ("v1_ts_rel", "v2_full"):
            _add_cross_sectional_block(out, feats, include_legacy_ts_rel=True)
        if feature_set == "v2_full":
            _add_momentum_block(ret_mat, feats)
            _add_volume_block(ret_mat, vol_mat, feats)
    elif block is not None:
        if block == "only_ts_rel":
            _add_cross_sectional_block(out, feats, include_legacy_ts_rel=True)
        elif block == "only_volume":
            _add_volume_block(ret_mat, vol_mat, feats)
        elif block == "only_momentum":
            _add_momentum_block(ret_mat, feats)
        elif block != "base":
            raise ValueError(f"Unknown feature block: {block}")

    feat_df = pd.DataFrame(feats, index=out.index)
    out = pd.concat([out, feat_df], axis=1)

    del ret_mat, vol_mat, feats, feat_df
    gc.collect()
    return out


def build_train_test_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    blocks: tuple[str, ...] | list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal features jointly over [X_train, X_test] so test inherits train history."""
    n_train = len(X_train)
    combined = pd.concat([X_train, X_test], axis=0)
    feat_all = build_features(combined, blocks=blocks)
    del combined
    gc.collect()
    X_tr_feat = feat_all.iloc[:n_train].copy()
    X_te_feat = feat_all.iloc[n_train:].copy()
    del feat_all
    gc.collect()
    return X_tr_feat, X_te_feat
