# src/features.py
def _add_base_features(df):
    """Compute baseline return rolling means, volatility, and TS cross-sectional means."""
    ret_cols = [f"RET_{i}" for i in range(1, 21)]

    for i in [3, 5, 10, 15, 20]:
        df[f"AVERAGE_PERF_{i}"] = df[ret_cols[:i]].mean(axis=1)
        df[f"ALLOCATIONS_AVERAGE_PERF_{i}"] = df.groupby("TS")[f"AVERAGE_PERF_{i}"].transform("mean")

    df["STD_PERF_20"] = df[ret_cols].std(axis=1)
    df["ALLOCATIONS_STD_PERF_20"] = df.groupby("TS")["STD_PERF_20"].transform("mean")
    return df


def _add_ts_rel_features(df):
    """Add cross-sectional z-scores relative to each timestamp TS."""
    for col in ["RET_1", "AVERAGE_PERF_5", "AVERAGE_PERF_20"]:
        ts_mean = df.groupby("TS")[col].transform("mean")
        ts_std = df.groupby("TS")[col].transform("std").replace(0, 1e-8)
        df[f"{col}_TS_ZSCORE"] = (df[col] - ts_mean) / ts_std
    return df


def _add_volume_features(df):
    """Add signed volume aggregations."""
    vol_cols = [f"SIGNED_VOLUME_{i}" for i in range(1, 21)]
    df["VOL_MEAN_5"] = df[vol_cols[:5]].mean(axis=1)
    df["VOL_MEAN_20"] = df[vol_cols].mean(axis=1)
    df["VOL_STD_20"] = df[vol_cols].std(axis=1)
    return df


def _add_momentum_features(df):
    """Add short vs. long performance spread features."""
    df["MOM_DIFF_3_20"] = df["AVERAGE_PERF_3"] - df["AVERAGE_PERF_20"]
    df["MOM_DIFF_5_20"] = df["AVERAGE_PERF_5"] - df["AVERAGE_PERF_20"]
    return df


def build_features(df, feature_set=None, block=None):
    """Build engineered features while supporting both legacy feature_set and isolated blocks."""
    df = df.copy()
    df = _add_base_features(df)

    # Support legacy feature_set calls (v0_base, v1_ts_rel, v2_full)
    if feature_set is not None:
        if feature_set in ("v1_ts_rel", "v2_full"):
            df = _add_ts_rel_features(df)
        if feature_set == "v2_full":
            df = _add_momentum_features(df)
            df = _add_volume_features(df)
        return df

    # Support isolated block comparisons
    if block == "only_ts_rel":
        df = _add_ts_rel_features(df)
    elif block == "only_volume":
        df = _add_volume_features(df)
    elif block == "only_momentum":
        df = _add_momentum_features(df)
    elif block not in (None, "base"):
        raise ValueError(f"Unknown feature block: {block}")

    return df