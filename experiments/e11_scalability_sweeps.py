"""
e11_scalability_sweeps.py -- Experiment 11: Scalability Sweeps across Attributes, Window Size, and Devices.

Sweeps:
  1. Dimension Sweep: m in {4, 8, 14, 28, 46} attributes.
     Measures recomputation latency and memory; fits log-log scaling exponent b (T ~ m^b).
  2. Window Size Sweep: n in {100, 600, 1000, 5000, 20000, 100000} rows.
     Measures batch recompute latency and fits scaling exponent a (T ~ n^a).
  3. Concurrent Devices Sweep: D in {100, 1000, 5000, 10000} devices.
     Evaluates per-device and aggregate memory footprint and throughput for concurrent streaming.

Outputs to results/raw/:
  - e11_scalability_m.csv
  - e11_scalability_n.csv
  - e11_scalability_D.csv
  - e11_scaling_exponents.csv
"""
import os
import sys
import gc
import time
import psutil
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import load_dataset, CONFIG, ROOT_DIR
from weighters.weighters import (
    get_weighter, get_streaming_weighter,
    EntropyWeighter, CriticWeighter, EqualWeighter
)


def fit_log_log_exponent(x_vals, y_vals):
    """Fits y = C * x^b in log-log space: ln(y) = ln(C) + b * ln(x). Returns (b, R^2)."""
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    valid = (x > 0) & (y > 0)
    if np.sum(valid) < 3:
        return 0.0, 0.0
    lx = np.log(x[valid])
    ly = np.log(y[valid])
    slope, intercept, r_val, p_val, std_err = stats.linregress(lx, ly)
    return float(slope), float(r_val ** 2)


def run_e11():
    print("[E11] Running Experiment 11: Scalability Sweeps...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    _, train_df, _, _ = load_dataset()
    schemes = ["entropy", "critic", "equal"]

    # Select up to 46 numerical flow features from train_df
    numeric_cols = [c for c in train_df.select_dtypes(include=[np.number]).columns
                    if c not in ["binary_label", "file_idx"]]
    all_46_features = numeric_cols[:46]
    print(f"  Selected {len(all_46_features)} numeric features for scalability sweep.")

    X_train_raw = train_df[all_46_features].fillna(0.0).to_numpy()
    # Normalize globally for synthetic scaling inputs
    L = np.min(X_train_raw, axis=0)
    U = np.max(X_train_raw, axis=0)
    denom = np.where((U - L) > 1e-12, U - L, 1.0)
    X_train_norm = np.clip((X_train_raw - L) / denom, 0.0, 1.0)

    # =================================================================
    # Sweep 1: Dimension m in {4, 8, 14, 28, 46}
    # =================================================================
    print("  Sweep 1: Attribute dimension m in {4, 8, 14, 28, 46} (n=600)...")
    m_values = [4, 8, 14, 28, 46]
    n_fixed = 600
    m_records = []
    n_reps = 200

    for m_dim in m_values:
        X_sub_m = X_train_norm[:n_fixed, :m_dim]
        for s in schemes:
            weighter = get_weighter(s)
            # Warmup
            for _ in range(20):
                _ = weighter.fit(X_sub_m)

            gc.disable()
            t1 = time.perf_counter_ns()
            for _ in range(n_reps):
                _ = weighter.fit(X_sub_m)
            t2 = time.perf_counter_ns()
            gc.enable()

            mean_lat_us = ((t2 - t1) / n_reps) / 1000.0
            m_records.append({
                "m_attributes": m_dim,
                "window_size_n": n_fixed,
                "scheme": s,
                "recomputation_latency_us": mean_lat_us,
            })

    df_m = pd.DataFrame(m_records)
    df_m.to_csv(os.path.join(out_dir, "e11_scalability_m.csv"), index=False)
    print("  Saved e11_scalability_m.csv")

    # =================================================================
    # Sweep 2: Window size n in {100, 600, 1000, 5000, 20000, 100000}
    # =================================================================
    print("  Sweep 2: Window size n in {100, 600, 1000, 5000, 20000, 100000} (m=14)...")
    n_values = [100, 600, 1000, 5000, 20000, 100000]
    m_fixed = 14
    n_records = []

    for n_win in n_values:
        X_sub_n = X_train_norm[:n_win, :m_fixed]
        reps_n = 200 if n_win <= 5000 else 20

        for s in schemes:
            weighter = get_weighter(s)
            for _ in range(5):
                _ = weighter.fit(X_sub_n)

            gc.disable()
            t1 = time.perf_counter_ns()
            for _ in range(reps_n):
                _ = weighter.fit(X_sub_n)
            t2 = time.perf_counter_ns()
            gc.enable()

            mean_lat_us = ((t2 - t1) / reps_n) / 1000.0
            n_records.append({
                "window_size_n": n_win,
                "m_attributes": m_fixed,
                "scheme": s,
                "recomputation_latency_us": mean_lat_us,
            })

    df_n = pd.DataFrame(n_records)
    df_n.to_csv(os.path.join(out_dir, "e11_scalability_n.csv"), index=False)
    print("  Saved e11_scalability_n.csv")

    # =================================================================
    # Sweep 3: Concurrent Devices D in {100, 1000, 5000, 10000}
    # =================================================================
    print("  Sweep 3: Concurrent Devices D in {100, 1000, 5000, 10000} (Streaming)...")
    d_values = [100, 1000, 5000, 10000]
    d_records = []
    n_win_d = 600

    # Byte size per device streaming state
    bytes_per_dev = {
        "entropy": (n_win_d * 14 * 8) + (14 * 8) + (14 * 8), # ~67.4 KB
        "critic": (n_win_d * 14 * 8) + (14 * 8) + (14 * 14 * 8), # ~68.8 KB
        "equal": 0, # 0 KB
    }

    # Measure batch update latency per device
    sample_obs = X_train_norm[0, :14]

    for D in d_values:
        for s in schemes:
            total_mem_kb = (bytes_per_dev[s] * D) / 1024.0
            total_mem_mb = total_mem_kb / 1024.0

            # Single update latency
            sw = get_streaming_weighter(s, m=14, n=n_win_d)
            sw.initialize_from_batch(X_train_norm[:n_win_d, :14])

            gc.disable()
            t1 = time.perf_counter_ns()
            for _ in range(100):
                sw.push(sample_obs)
                _ = sw.get_weights()
            t2 = time.perf_counter_ns()
            gc.enable()

            single_us = ((t2 - t1) / 100) / 1000.0
            aggregate_epoch_latency_ms = (single_us * D) / 1000.0
            device_throughput_per_sec = 1e6 / single_us if single_us > 0 else 0.0

            d_records.append({
                "n_concurrent_devices": D,
                "scheme": s,
                "per_device_state_kb": bytes_per_dev[s] / 1024.0,
                "aggregate_memory_mb": total_mem_mb,
                "per_device_update_latency_us": single_us,
                "aggregate_fleet_update_latency_ms": aggregate_epoch_latency_ms,
                "single_core_device_throughput_per_sec": device_throughput_per_sec,
            })

    df_d = pd.DataFrame(d_records)
    df_d.to_csv(os.path.join(out_dir, "e11_scalability_D.csv"), index=False)
    print("  Saved e11_scalability_D.csv")

    # =================================================================
    # Fit Scaling Exponents
    # =================================================================
    print("  Fitting empirical scaling exponents (T ~ m^b, T ~ n^a)...")
    exp_records = []
    for s in schemes:
        # Exponent for m:
        sub_m = df_m[df_m["scheme"] == s]
        b_exp, r2_m = fit_log_log_exponent(sub_m["m_attributes"], sub_m["recomputation_latency_us"])

        # Exponent for n:
        sub_n = df_n[df_n["scheme"] == s]
        a_exp, r2_n = fit_log_log_exponent(sub_n["window_size_n"], sub_n["recomputation_latency_us"])

        exp_records.append({
            "scheme": s,
            "scaling_with_m_exponent_b": b_exp,
            "R2_m": r2_m,
            "theoretical_exponent_m": "2.0 (CRITIC)" if s == "critic" else ("1.0" if s == "entropy" else "0.0"),
            "scaling_with_n_exponent_a": a_exp,
            "R2_n": r2_n,
            "theoretical_exponent_n": "1.0 (Linear in n)" if s != "equal" else "0.0",
        })

    df_exp = pd.DataFrame(exp_records)
    df_exp.to_csv(os.path.join(out_dir, "e11_scaling_exponents.csv"), index=False)
    print("  Saved e11_scaling_exponents.csv")
    print("  [E11] Completed successfully.\n")


if __name__ == "__main__":
    run_e11()

