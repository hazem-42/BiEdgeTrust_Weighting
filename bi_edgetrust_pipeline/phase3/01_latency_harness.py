"""
phase3/01_latency_harness.py -- Prompt 3 Item 1: Latency harness across three call paths.

Call paths evaluated on the same 100,000 test flows, pinned to CPU core 0, batch size 1:
(a) sklearn-style predict_proba wrapper (NumPy array and DataFrame)
(b) framework's inference wrapper (pipeline call with feature validation / DataFrame row)
(c) Booster.predict directly (C++ API on contiguous array)

Generates:
  outputs/phase3/latency_harness.json
  outputs/phase3/latency_harness.csv
"""
import os
import sys
import time
import json
import warnings
import psutil
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE3_OUT = os.path.join(C.OUTPUT_DIR, "phase3")
os.makedirs(PHASE3_OUT, exist_ok=True)


def main():
    print("=" * 80)
    print("PROMPT 3 ITEM 1: Latency Harness Across Three Inference Call Paths")
    print("=" * 80)

    # 1. Pin to single CPU core
    proc = psutil.Process()
    try:
        proc.cpu_affinity([0])
        pinned = True
        print("[Setup] Successfully pinned process to CPU core 0.")
    except Exception as e:
        pinned = False
        print(f"[Setup] Warning: Could not pin process to CPU core 0: {e}")

    # 2. Load model
    model_path = os.path.join(C.MODELS_DIR, "layer1_lgb.pkl")
    txt_path = os.path.join(C.MODELS_DIR, "layer1_lgb.txt")
    print(f"[Setup] Loading Layer 1 model from: {model_path}")
    lgb_model = joblib.load(model_path)
    booster = lgb.Booster(model_file=txt_path)

    # 3. Load 100,000 test flows
    npy_path = os.path.join(C.OUTPUT_DIR, "phase2", "test_100k_features.npy")
    if os.path.exists(npy_path):
        print(f"[Setup] Loading 100,000 test features from: {npy_path}")
        X_100k_arr = np.load(npy_path, mmap_mode="r")
    else:
        print("[Setup] Generating 100,000 test features from cache...")
        cached = joblib.load(C.CACHE_DATA_PATH)
        top_features = cached["top_features"]
        test_df = cached["test_df"]
        X_100k_arr = test_df[top_features].iloc[:100000].to_numpy().astype(np.float32)

    cached = joblib.load(C.CACHE_DATA_PATH)
    top_features = cached["top_features"]
    test_df = cached["test_df"]
    X_100k_df = test_df[top_features].iloc[:100000].reset_index(drop=True)

    n_flows = 100000
    n_warmup = 1000
    print(f"[Harness] Warmup: {n_warmup} calls | Timed: {n_flows} calls | Batch size: 1")

    # ------------------------------------------------------------------
    # Path (c): Booster.predict directly (C++ API)
    # ------------------------------------------------------------------
    print("\n--- Benchmarking Path (c): Booster.predict directly (C++ API) ---")
    # Warmup
    for i in range(n_warmup):
        _ = float(booster.predict(X_100k_arr[i:i+1])[0])

    times_c_ns = np.zeros(n_flows, dtype=np.int64)
    for i in range(n_flows):
        flow = X_100k_arr[i:i+1]
        t0 = time.perf_counter_ns()
        _ = float(booster.predict(flow)[0])
        t1 = time.perf_counter_ns()
        times_c_ns[i] = t1 - t0

    times_c_ms = times_c_ns / 1_000_000.0

    # ------------------------------------------------------------------
    # Path (a): sklearn-style predict_proba wrapper (NumPy array)
    # ------------------------------------------------------------------
    print("\n--- Benchmarking Path (a): sklearn-style predict_proba wrapper (NumPy array) ---")
    # Suppress sklearn feature names warning during timing to isolate wrapper overhead
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n_warmup):
            _ = float(lgb_model.predict_proba(X_100k_arr[i:i+1])[0, 1])

        times_a_ns = np.zeros(n_flows, dtype=np.int64)
        for i in range(n_flows):
            flow = X_100k_arr[i:i+1]
            t0 = time.perf_counter_ns()
            _ = float(lgb_model.predict_proba(flow)[0, 1])
            t1 = time.perf_counter_ns()
            times_a_ns[i] = t1 - t0

    times_a_ms = times_a_ns / 1_000_000.0

    # ------------------------------------------------------------------
    # Path (b): Framework's inference wrapper (DataFrame row slice as in pipeline)
    # ------------------------------------------------------------------
    print("\n--- Benchmarking Path (b): Framework inference wrapper (DataFrame slice) ---")
    for i in range(n_warmup):
        _ = float(lgb_model.predict_proba(X_100k_df.iloc[i:i+1])[0, 1])

    times_b_ns = np.zeros(n_flows, dtype=np.int64)
    for i in range(n_flows):
        row = X_100k_df.iloc[i:i+1]
        t0 = time.perf_counter_ns()
        _ = float(lgb_model.predict_proba(row)[0, 1])
        t1 = time.perf_counter_ns()
        times_b_ns[i] = t1 - t0

    times_b_ms = times_b_ns / 1_000_000.0

    # Compute summary statistics
    def calc_stats(arr_ms):
        return {
            "mean_ms": round(float(np.mean(arr_ms)), 4),
            "median_ms": round(float(np.median(arr_ms)), 4),
            "p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
            "p99_ms": round(float(np.percentile(arr_ms, 99)), 4),
            "p99_9_ms": round(float(np.percentile(arr_ms, 99.9)), 4),
            "std_ms": round(float(np.std(arr_ms)), 4),
            "min_ms": round(float(np.min(arr_ms)), 4),
            "max_ms": round(float(np.max(arr_ms)), 4),
        }

    stats_a = calc_stats(times_a_ms)
    stats_b = calc_stats(times_b_ms)
    stats_c = calc_stats(times_c_ms)

    results = {
        "metadata": {
            "n_flows": n_flows,
            "n_warmup": n_warmup,
            "cpu_pinned": pinned,
            "model_path": model_path,
        },
        "path_a_sklearn_predict_proba_numpy": stats_a,
        "path_b_framework_inference_dataframe": stats_b,
        "path_c_booster_predict_direct": stats_c,
    }

    out_json = os.path.join(PHASE3_OUT, "latency_harness.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Comparison DataFrame
    records = [
        {"Call_Path": "(a) sklearn-style predict_proba (NumPy array)", **stats_a},
        {"Call_Path": "(b) Framework inference wrapper (DataFrame slice)", **stats_b},
        {"Call_Path": "(c) Booster.predict directly (C++ API)", **stats_c},
    ]
    df_res = pd.DataFrame(records)
    out_csv = os.path.join(PHASE3_OUT, "latency_harness.csv")
    df_res.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("LATENCY HARNESS RESULTS SUMMARY")
    print("=" * 80)
    print(df_res[["Call_Path", "median_ms", "p95_ms", "p99_ms", "p99_9_ms"]].to_string(index=False))
    print(f"\nSaved results to:\n  {out_json}\n  {out_csv}")


if __name__ == "__main__":
    main()
