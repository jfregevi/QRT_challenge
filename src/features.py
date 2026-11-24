def build_features(df, feature_set="v0_base"):
    df = df.copy()
    ret_cols = [f"RET_{i}" for i in range(1, 21)]
    vol_cols = [f"SIGNED_VOLUME_{i}" for i in range(1, 21)]

    # Bloc 0 : benchmark de base
    for i in [3, 5, 10, 15, 20]:
        df[f"AVERAGE_PERF_{i}"] = df[ret_cols[:i]].mean(axis=1)
        df[f"ALLOCATIONS_AVERAGE_PERF_{i}"] = df.groupby("TS")[f"AVERAGE_PERF_{i}"].transform("mean")
    df["STD_PERF_20"] = df[ret_cols].std(axis=1)
    df["ALLOCATIONS_STD_PERF_20"] = df.groupby("TS")["STD_PERF_20"].transform("mean")

    if feature_set in ("v1_ts_rel", "v2_full"):
        # Position relative par rapport au marché au même timestamp TS
        for col in ["RET_1", "AVERAGE_PERF_5", "AVERAGE_PERF_20"]:
            ts_mean = df.groupby("TS")[col].transform("mean")
            ts_std = df.groupby("TS")[col].transform("std").replace(0, 1e-8)
            df[f"{col}_TS_ZSCORE"] = (df[col] - ts_mean) / ts_std

    if feature_set == "v2_full":
        # Momentum court vs long et volume signé
        df["MOM_DIFF_3_20"] = df["AVERAGE_PERF_3"] - df["AVERAGE_PERF_20"]
        df["VOL_MEAN_5"] = df[vol_cols[:5]].mean(axis=1)
        df["VOL_MEAN_20"] = df[vol_cols].mean(axis=1)

    return df