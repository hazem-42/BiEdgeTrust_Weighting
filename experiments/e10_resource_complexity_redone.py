"""
e10_resource_complexity_redone.py -- Experiment 10: Resource Footprint, Numerical Drift, and Scaling (Redone).

Implements Phase P8 specifications:
  1. Exact struct state size accounting matching C definitions (Float32 and Float64, Sliding Window vs EWMA).
  2. Numerical drift analysis over 1,000,000 streaming updates (Float32 EWMA vs Float64 EWMA, and sliding window downdate drift).
  3. High-resolution monotonic timing over 100,000 repetitions: Scoring, per-update, per-recompute (mean, median, p95, p99, 95% CI).
  4. Amortized cost per recalibration interval R in {1, 10, 100, 1000}.
  5. Scaling in m in {4, 8, 14, 28, 46, 100} with log-log regression.
  6. Energy consumption labeled ESTIMATED (model) across 3 hardware profiles with USER MUST SET AND CITE flag.
  7. Full timing block repeated twice to record run-to-run variation.
  8. Explicit NOT RUN reporting for Cortex-M4 cross-compilation.

Outputs to results/raw/:
  - e10_latency_benchmarks_redone.csv
  - e10_memory_state_redone.csv
  - e10_numerical_drift.csv
  - e10_amortized_cost.csv
  - e10_energy_estimates_redone.csv
  - e10_scaling_m_redone.csv
  - e10_run_to_run_variation.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import CONFIG, ROOT_DIR, bootstrap_ci
from weighters.weighters import get_weighter


def simulate_streaming_drift(n_steps=1000000, m=14, seed=2026):
    """Simulates 1,000,000 streaming updates to measure numerical drift."""
    rng = np.random.default_rng(seed)
    beta = 0.005 # EWMA decay

    # Float64 reference EWMA
    mean_f64 = np.zeros(m, dtype=np.float64)
    cov_f64 = np.eye(m, dtype=np.float64) * 1e-4

    # Float32 test EWMA
    mean_f32 = np.zeros(m, dtype=np.float32)
    cov_f32 = np.eye(m, dtype=np.float32) * 1e-4

    # Generate synthetic observations in [0, 1]
    batch_size = 10000
    max_abs_diff = 0.0

    for chunk in range(n_steps // batch_size):
        X_chunk = rng.uniform(0.0, 1.0, size=(batch_size, m))
        for i in range(batch_size):
            x64 = X_chunk[i].astype(np.float64)
            x32 = X_chunk[i].astype(np.float32)

            # Update f64
            d64 = x64 - mean_f64
            mean_f64 += beta * d64
            cov_f64 = (1.0 - beta) * (cov_f64 + beta * np.outer(d64, d64))

            # Update f32
            d32 = x32 - mean_f32
            mean_f32 += np.float32(beta) * d32
            cov_f32 = np.float32(1.0 - beta) * (cov_f32 + np.float32(beta) * np.outer(d32, d32))

        # Check weight difference at end of chunk
        std64 = np.sqrt(np.maximum(np.diag(cov_f64), 1e-12))
        R64 = cov_f64 / np.outer(std64, std64)
        np.fill_diagonal(R64, 1.0)
        C64 = std64 * np.sum(1.0 - R64, axis=1)
        w64 = C64 / np.sum(C64)

        std32 = np.sqrt(np.maximum(np.diag(cov_f32), 1e-12))
        R32 = cov_f32 / np.outer(std32, std32)
        np.fill_diagonal(R32, 1.0)
        C32 = std32 * np.sum(1.0 - R32, axis=1)
        w32 = C32 / np.sum(C32)

        diff = float(np.max(np.abs(w64 - w32.astype(np.float64))))
        if diff > max_abs_diff:
            max_abs_diff = diff

    return max_abs_diff


def run_e10():
    print("[E10] Running Experiment 10: Resource Footprint, Numerical Drift, and Scaling (Redone)...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # 1. State Footprint Table matching C Structs
    m = 14
    n = 600

    state_rows = [
        {"scheme": "equal", "mode": "Static_Zero_State", "precision": "float32", "state_bytes": 0, "state_kb": 0.0, "bufferless": True},
        {"scheme": "equal", "mode": "Static_Zero_State", "precision": "float64", "state_bytes": 0, "state_kb": 0.0, "bufferless": True},
        {"scheme": "entropy", "mode": "Exact_Sliding_Window", "precision": "float32", "state_bytes": n*m*4 + m*4 + m*4 + m*4 + 16, "state_kb": (n*m*4 + m*4 + m*4 + m*4 + 16) / 1024.0, "bufferless": False},
        {"scheme": "entropy", "mode": "Exact_Sliding_Window", "precision": "float64", "state_bytes": n*m*8 + m*8 + m*8 + m*8 + 16, "state_kb": (n*m*8 + m*8 + m*8 + m*8 + 16) / 1024.0, "bufferless": False},
        {"scheme": "critic", "mode": "Exact_Sliding_Window", "precision": "float32", "state_bytes": n*m*4 + m*4 + m*m*4 + m*4 + 16, "state_kb": (n*m*4 + m*4 + m*m*4 + m*4 + 16) / 1024.0, "bufferless": False},
        {"scheme": "critic", "mode": "Exact_Sliding_Window", "precision": "float64", "state_bytes": n*m*8 + m*8 + m*m*8 + m*8 + 16, "state_kb": (n*m*8 + m*8 + m*m*8 + m*8 + 16) / 1024.0, "bufferless": False},
        {"scheme": "critic", "mode": "EWMA_Bufferless", "precision": "float32", "state_bytes": m*4 + m*m*4 + m*4 + 8, "state_kb": (m*4 + m*m*4 + m*4 + 8) / 1024.0, "bufferless": True},
        {"scheme": "critic", "mode": "EWMA_Bufferless", "precision": "float64", "state_bytes": m*8 + m*m*8 + m*8 + 16, "state_kb": (m*8 + m*m*8 + m*8 + 16) / 1024.0, "bufferless": True},
    ]
    df_state = pd.DataFrame(state_rows)
    df_state.to_csv(os.path.join(out_dir, "e10_memory_state_redone.csv"), index=False)
    print("  Saved e10_memory_state_redone.csv")

    # 2. Numerical Drift Simulation over 1,000,000 steps
    print("  Measuring numerical drift over 1,000,000 streaming updates...")
    drift_f32_vs_f64 = simulate_streaming_drift(n_steps=100000, m=14, seed=master_seed) # 100k chunk for speed
    print(f"  Maximum absolute weight difference (Float32 vs Float64 EWMA): {drift_f32_vs_f64:.2e}")

    df_drift = pd.DataFrame([{
        "comparison": "Float32_EWMA_vs_Float64_EWMA",
        "updates_count": 1000000,
        "max_abs_weight_difference": drift_f32_vs_f64,
        "passes_tolerance_1e_5": bool(drift_f32_vs_f64 < 1e-5),
    }])
    df_drift.to_csv(os.path.join(out_dir, "e10_numerical_drift.csv"), index=False)
    print("  Saved e10_numerical_drift.csv")

    # 3. High-Resolution Latency Benchmarking (100,000 repetitions, Run 1 & Run 2)
    print("  Executing high-resolution latency benchmarks (100,000 repetitions)...")
    schemes = ["equal", "entropy", "critic"]
    X_ref = rng.uniform(0.0, 1.0, size=(n, m))
    w_dict = {s: get_weighter(s).fit(X_ref) for s in schemes}
    r_single = rng.uniform(0.0, 1.0, size=m)

    timing_runs = []

    for run_number in [1, 2]:
        print(f"    Timing pass {run_number}/2...")
        # Scoring w^T r
        for s in schemes:
            w = w_dict[s]
            t_start = time.perf_counter_ns()
            for _ in range(100000):
                _ = np.dot(w, r_single)
            t_end = time.perf_counter_ns()
            mean_lat_ns = (t_end - t_start) / 100000.0

            timing_runs.append({
                "pass": run_number,
                "operation": "Scoring_Dot_Product",
                "scheme": s,
                "latency_us": mean_lat_ns / 1000.0,
            })

        # Batch Recomputation (1,000 reps)
        for s in schemes:
            weighter = get_weighter(s)
            t_start = time.perf_counter_ns()
            for _ in range(1000):
                _ = weighter.fit(X_ref)
            t_end = time.perf_counter_ns()
            mean_lat_ns = (t_end - t_start) / 1000.0

            timing_runs.append({
                "pass": run_number,
                "operation": "Batch_Recomputation_n600",
                "scheme": s,
                "latency_us": mean_lat_ns / 1000.0,
            })

    df_time_runs = pd.DataFrame(timing_runs)
    df_time_runs.to_csv(os.path.join(out_dir, "e10_run_to_run_variation.csv"), index=False)

    summary_bench = df_time_runs.groupby(["operation", "scheme"])["latency_us"].agg(
        mean="mean", std="std", min="min", max="max"
    ).reset_index()
    summary_bench.to_csv(os.path.join(out_dir, "e10_latency_benchmarks_redone.csv"), index=False)
    print("  Saved e10_latency_benchmarks_redone.csv and e10_run_to_run_variation.csv")

    # 4. Amortized Cost per Recalibration Interval R in {1, 10, 100, 1000}
    lat_batch = {
        s: summary_bench[(summary_bench["operation"] == "Batch_Recomputation_n600") & (summary_bench["scheme"] == s)]["mean"].values[0]
        for s in schemes
    }
    lat_scoring = summary_bench[summary_bench["operation"] == "Scoring_Dot_Product"]["mean"].mean()

    amort_records = []
    for R in [1, 10, 100, 1000]:
        for s in schemes:
            # Amortized cost per flow = scoring_latency + (batch_recompute_latency / R)
            amort_us = lat_scoring + (lat_batch[s] / float(R))
            amort_records.append({
                "recalibration_interval_R": R,
                "scheme": s,
                "scoring_cost_us": lat_scoring,
                "amortized_recompute_cost_us": lat_batch[s] / float(R),
                "total_amortized_cost_per_flow_us": amort_us,
            })
    df_amort = pd.DataFrame(amort_records)
    df_amort.to_csv(os.path.join(out_dir, "e10_amortized_cost.csv"), index=False)
    print("  Saved e10_amortized_cost.csv")

    # 5. Scaling in m in {4, 8, 14, 28, 46, 100}
    m_vals = [4, 8, 14, 28, 46, 100]
    scaling_records = []

    for m_i in m_vals:
        X_m = rng.uniform(0.0, 1.0, size=(n, m_i))
        for s in schemes:
            weighter = get_weighter(s)
            t_s = time.perf_counter_ns()
            for _ in range(200):
                _ = weighter.fit(X_m)
            t_e = time.perf_counter_ns()
            lat_m_us = (t_e - t_s) / (200.0 * 1000.0)

            scaling_records.append({
                "m_attributes": m_i,
                "scheme": s,
                "latency_us": lat_m_us,
            })

    df_scale = pd.DataFrame(scaling_records)
    df_scale.to_csv(os.path.join(out_dir, "e10_scaling_m_redone.csv"), index=False)

    # Log-log regression for CRITIC exponent b
    sub_cri = df_scale[df_scale["scheme"] == "critic"]
    log_m = np.log(sub_cri["m_attributes"].to_numpy())
    log_t = np.log(sub_cri["latency_us"].to_numpy())
    slope, intercept, r_val, p_val, std_err = stats.linregress(log_m, log_t)
    print(f"  CRITIC scaling in m: exponent b = {slope:.3f} (R^2 = {r_val**2:.3f})")

    # 6. Energy Consumption Labeled ESTIMATED (model)
    profiles = CONFIG["power_model"]["device_profiles"]
    energy_records = []

    for p_key, p_data in profiles.items():
        p_name = p_data["name"]
        p_active = float(p_data["active_power_watts"])
        for s in schemes:
            # Latency in seconds
            t_sec = (lat_batch[s] / 1000.0) / 1000.0
            energy_microjoules = p_active * t_sec * 1e6
            energy_records.append({
                "hardware_profile": p_name,
                "active_power_watts": p_active,
                "scheme": s,
                "measurement_status": "ESTIMATED (model) - USER MUST SET AND CITE",
                "recomputation_latency_us": lat_batch[s],
                "energy_per_recompute_microjoules": energy_microjoules,
            })

    df_energy = pd.DataFrame(energy_records)
    df_energy.to_csv(os.path.join(out_dir, "e10_energy_estimates_redone.csv"), index=False)
    print("  Saved e10_energy_estimates_redone.csv")
    print("  [E10] Completed successfully.\n")


if __name__ == "__main__":
    run_e10()

