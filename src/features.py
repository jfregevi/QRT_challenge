def build_features(df):
    df = df.copy()
    ret_features = [f"RET_{i}" for i in range(1, 21)]

    for i in [3, 5, 10, 15, 20]:
        df[f"AVERAGE_PERF_{i}"] = df[ret_features[:i]].mean(axis=1)
        df[f"ALLOCATIONS_AVERAGE_PERF_{i}"] = df.groupby("TS")[f"AVERAGE_PERF_{i}"].transform("mean")

    df["STD_PERF_20"] = df[ret_features].std(axis=1)
    df["ALLOCATIONS_STD_PERF_20"] = df.groupby("TS")["STD_PERF_20"].transform("mean")

    return df