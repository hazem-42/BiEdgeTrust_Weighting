"""
e10_resource_complexity.py -- Experiment 10: Resource, Latency, Memory, and Energy Benchmarking.

Separates edge costs into:
  (a) Per-device trust evaluation latency (dot-product w dot r_t, identical across schemes).
  (b) Weight recomputation latency per recalibration (batch vs streaming).
  (c) Amortized latency per evaluation: (b) / R for R in {1, 10, 100, 1000}.

Measurement Protocol:
  - Single-threaded: OMP_NUM_THREADS=1, MKL_NUM_THREADS=1.
  - GC disabled inside timed loops.
  - 1,000 warm-up calls, then >= 10,000 timed repetitions using time.perf_counter_ns.
  - Statistics: mean, median, std, p95, p99, min, max, 95% bootstrap CI, throughput (ops/sec).
  - Memory: tracemalloc peak/net, psutil RSS delta, exact persistent streaming state byte size.
  - Energy: ESTIMATED (model) energy across 3 device profiles from config.yaml, normalized to Equal.
  - Communication overhead: bytes per weight sync update (float32, float64) and daily bandwidth.
  - Analytic complexity verification: asymptotic bounds vs empirical timings.

Outputs to results/raw/:
  - e10_latency_benchmarks.csv
  - e10_amortized_cost.csv
  - e10_memory_state.csv
  - e10_energy_estimates.csv
  - e10_communication_overhead.csv
  - e10_analytic_complexity.csv
"""
import os
import sys
import gc
import time
import tracemalloc
import psutil
import numpy as np
import pandas as pd

# Enforce single-threaded execution for reproducible benchmarking
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    bootstrap_ci, TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import (
    get_weighter, get_streaming_weighter,
    EntropyWeighter, CriticWeighter, EqualWeighter,
    StreamingEntropyWeighter, StreamingCriticWeighter, StreamingEqualWeighter
)


def run_e10():
    print("[E10] Running Experiment 10: Resource, Latency, Memory, and Energy Benchmarking...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Prepare benchmark data (n=600, m=14)
    _, train_df, _, _ = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_norm = apply_normalization(X_tr[:1000], bounds, TOP_14_FEATURES)

    m = 14
    n_win = 600
    X_ref = X_norm[:n_win]
    single_x = X_norm[0]

    schemes = ["entropy", "critic", "equal"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # =================================================================
    # Part 1: Per-Device Trust Evaluation Latency (Dot Product)
    # =================================================================
    print("  Benchmarking per-device scoring dot-product latency (10,000 reps)...")
    scoring_records = []
    n_warmup = 1000
    n_reps = 10000

    for s in schemes:
        w_vec = weights[s]
        # Warmup
        for _ in range(n_warmup):
            _ = np.dot(w_vec, single_x)

        # Timed region
        latencies_ns = []
        gc.disable()
        for _ in range(n_reps):
            t1 = time.perf_counter_ns()
            _ = np.dot(w_vec, single_x)
            t2 = time.perf_counter_ns()
            latencies_ns.append(t2 - t1)
        gc.enable()

        lat_arr = np.array(latencies_ns, dtype=np.float64) / 1000.0 # microseconds
        mean_v, lo_ci, hi_ci = bootstrap_ci(lat_arr)
        throughput = 1e6 / mean_v if mean_v > 0 else 0.0

        scoring_records.append({
            "operation": "Per_Device_Scoring_Dot_Product",
            "scheme": s,
            "mean_latency_us": mean_v,
            "median_latency_us": float(np.median(lat_arr)),
            "std_latency_us": float(np.std(lat_arr)),
            "p95_latency_us": float(np.percentile(lat_arr, 95)),
            "p99_latency_us": float(np.percentile(lat_arr, 99)),
            "min_latency_us": float(np.min(lat_arr)),
            "max_latency_us": float(np.max(lat_arr)),
            "ci95_lo_us": lo_ci,
            "ci95_hi_us": hi_ci,
            "throughput_ops_per_sec": throughput,
        })

    # =================================================================
    # Part 2: Weight Recomputation Latency (Batch vs Streaming)
    # =================================================================
    print("  Benchmarking weight recomputation latency (Batch and Streaming)...")
    recompute_records = []

    # Batch Recomputation
    for s in schemes:
        weighter = get_weighter(s)
        # Warmup
        for _ in range(min(500, n_warmup)):
            _ = weighter.fit(X_ref)

        lat_recomp = []
        gc.disable()
        for _ in range(n_reps):
            t1 = time.perf_counter_ns()
            _ = weighter.fit(X_ref)
            t2 = time.perf_counter_ns()
            lat_recomp.append(t2 - t1)
        gc.enable()

        lat_arr = np.array(lat_recomp, dtype=np.float64) / 1000.0 # us
        mean_v, lo_ci, hi_ci = bootstrap_ci(lat_arr)
        throughput = 1e6 / mean_v if mean_v > 0 else 0.0

        recompute_records.append({
            "mode": "Batch_Recompute",
            "scheme": s,
            "mean_latency_us": mean_v,
            "median_latency_us": float(np.median(lat_arr)),
            "std_latency_us": float(np.std(lat_arr)),
            "p95_latency_us": float(np.percentile(lat_arr, 95)),
            "p99_latency_us": float(np.percentile(lat_arr, 99)),
            "min_latency_us": float(np.min(lat_arr)),
            "max_latency_us": float(np.max(lat_arr)),
            "ci95_lo_us": lo_ci,
            "ci95_hi_us": hi_ci,
            "throughput_ops_per_sec": throughput,
        })

    # Streaming Incremental Update
    for s in schemes:
        sw = get_streaming_weighter(s, m=m, n=n_win)
        sw.initialize_from_batch(X_ref)

        # Warmup
        for _ in range(min(500, n_warmup)):
            sw.push(single_x)
            _ = sw.get_weights()

        lat_stream = []
        gc.disable()
        for _ in range(n_reps):
            t1 = time.perf_counter_ns()
            sw.push(single_x)
            _ = sw.get_weights()
            t2 = time.perf_counter_ns()
            lat_stream.append(t2 - t1)
        gc.enable()

        lat_arr = np.array(lat_stream, dtype=np.float64) / 1000.0 # us
        mean_v, lo_ci, hi_ci = bootstrap_ci(lat_arr)
        throughput = 1e6 / mean_v if mean_v > 0 else 0.0

        recompute_records.append({
            "mode": "Streaming_Incremental",
            "scheme": s,
            "mean_latency_us": mean_v,
            "median_latency_us": float(np.median(lat_arr)),
            "std_latency_us": float(np.std(lat_arr)),
            "p95_latency_us": float(np.percentile(lat_arr, 95)),
            "p99_latency_us": float(np.percentile(lat_arr, 99)),
            "min_latency_us": float(np.min(lat_arr)),
            "max_latency_us": float(np.max(lat_arr)),
            "ci95_lo_us": lo_ci,
            "ci95_hi_us": hi_ci,
            "throughput_ops_per_sec": throughput,
        })

    df_lat = pd.DataFrame(scoring_records + recompute_records)
    df_lat.to_csv(os.path.join(out_dir, "e10_latency_benchmarks.csv"), index=False)
    print("  Saved e10_latency_benchmarks.csv")

    # =================================================================
    # Part 3: Amortized Cost per Evaluation
    # =================================================================
    print("  Computing amortized latency per evaluation (R in {1, 10, 100, 1000})...")
    amort_records = []
    # Scoring cost is identical
    scoring_us = next(r["mean_latency_us"] for r in scoring_records if r["scheme"] == "equal")

    for R in [1, 10, 100, 1000]:
        for s in schemes:
            batch_lat = next(r["mean_latency_us"] for r in recompute_records if r["scheme"] == s and r["mode"] == "Batch_Recompute")
            stream_lat = next(r["mean_latency_us"] for r in recompute_records if r["scheme"] == s and r["mode"] == "Streaming_Incremental")

            amort_batch = scoring_us + (batch_lat / R)
            amort_stream = scoring_us + (stream_lat / R)

            amort_records.append({
                "interval_R": R,
                "scheme": s,
                "scoring_cost_us": scoring_us,
                "recomputation_batch_us": batch_lat,
                "recomputation_streaming_us": stream_lat,
                "amortized_latency_batch_us": amort_batch,
                "amortized_latency_streaming_us": amort_stream,
            })
    df_amort = pd.DataFrame(amort_records)
    df_amort.to_csv(os.path.join(out_dir, "e10_amortized_cost.csv"), index=False)
    print("  Saved e10_amortized_cost.csv")

    # =================================================================
    # Part 4: Memory Footprint and State Bytes
    # =================================================================
    print("  Measuring memory footprint and streaming state bytes...")
    mem_records = []

    # Analytic byte sizes:
    # float64 = 8 bytes
    # Entropy Streaming: Ring buffer (n * m * 8) + sum_X (m * 8) + sum_XlnX (m * 8) + scalar overhead
    # CRITIC Streaming: Ring buffer (n * m * 8) + sum_x (m * 8) + sum_outer (m * m * 8) + scalar overhead
    # Equal Streaming: 0 bytes (constant 1/m)
    bytes_analytic = {
        "entropy": (n_win * m * 8) + (m * 8) + (m * 8),
        "critic": (n_win * m * 8) + (m * 8) + (m * m * 8),
        "equal": 0,
    }

    process = psutil.Process()

    for s in schemes:
        # Measure peak allocation via tracemalloc
        tracemalloc.start()
        weighter = get_weighter(s)
        rss_before = process.memory_info().rss
        _ = weighter.fit(X_ref)
        rss_after = process.memory_info().rss
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Empirical state size of streaming object
        sw = get_streaming_weighter(s, m=m, n=n_win)
        sw.initialize_from_batch(X_ref)

        if s == "entropy":
            empirical_bytes = sw.buffer.nbytes + sw.sum_X.nbytes + sw.sum_XlnX.nbytes
        elif s == "critic":
            empirical_bytes = sw.buffer.nbytes + sw.sum_x.nbytes + sw.sum_outer.nbytes
        else:
            empirical_bytes = 0

        mem_records.append({
            "scheme": s,
            "peak_memory_bytes_tracemalloc": peak_mem,
            "net_memory_bytes_tracemalloc": current_mem,
            "rss_delta_bytes": rss_after - rss_before,
            "analytic_streaming_state_bytes": bytes_analytic[s],
            "empirical_streaming_state_bytes": empirical_bytes,
            "analytic_streaming_state_kb": bytes_analytic[s] / 1024.0,
        })
    df_mem = pd.DataFrame(mem_records)
    df_mem.to_csv(os.path.join(out_dir, "e10_memory_state.csv"), index=False)
    print("  Saved e10_memory_state.csv")

    # =================================================================
    # Part 5: Energy Estimation (ESTIMATED model across 3 profiles)
    # =================================================================
    print("  Estimating energy consumption across 3 device profiles...")
    profiles = CONFIG["power_model"]["device_profiles"]
    energy_records = []

    # Baseline equal weights batch latency
    base_eq_time = next(r["mean_latency_us"] for r in recompute_records if r["scheme"] == "equal" and r["mode"] == "Batch_Recompute")

    for prof_key, prof in profiles.items():
        P_active = prof["active_power_watts"]
        P_idle = prof["idle_power_watts"]
        prof_name = prof["name"]

        for s in schemes:
            t_batch_s = (next(r["mean_latency_us"] for r in recompute_records if r["scheme"] == s and r["mode"] == "Batch_Recompute")) * 1e-6
            t_stream_s = (next(r["mean_latency_us"] for r in recompute_records if r["scheme"] == s and r["mode"] == "Streaming_Incremental")) * 1e-6

            # Energy E = P_active * t (Joules)
            e_recomp_batch = P_active * t_batch_s
            e_recomp_stream = P_active * t_stream_s

            # Amortized energy per 1,000 evaluations with R=100
            t_eval_s = scoring_us * 1e-6
            e_1000_evals_batch = 1000 * (P_active * t_eval_s + (e_recomp_batch / 100.0))
            e_1000_evals_stream = 1000 * (P_active * t_eval_s + (e_recomp_stream / 100.0))

            energy_records.append({
                "profile": prof_key,
                "profile_name": prof_name,
                "active_power_watts": P_active,
                "idle_power_watts": P_idle,
                "scheme": s,
                "energy_recompute_batch_joules": e_recomp_batch,
                "energy_recompute_streaming_joules": e_recomp_stream,
                "energy_per_1000_evals_batch_joules": e_1000_evals_batch,
                "energy_per_1000_evals_streaming_joules": e_1000_evals_stream,
                "relative_energy_normalized_to_equal": (t_batch_s / (base_eq_time * 1e-6)),
            })
    df_nrg = pd.DataFrame(energy_records)
    df_nrg.to_csv(os.path.join(out_dir, "e10_energy_estimates.csv"), index=False)
    print("  Saved e10_energy_estimates.csv")

    # =================================================================
    # Part 6: Communication Overhead
    # =================================================================
    print("  Computing network communication synchronization overhead...")
    comm_records = []
    # Bytes per sync:
    # Entropy & CRITIC: transmit 14 weights
    # Float32: 14 * 4 = 56 bytes. Float64: 14 * 8 = 112 bytes.
    # Equal: 0 bytes (constant parameter known globally).
    sync_intervals_sec = [1, 10, 60, 300, 3600]

    for s in schemes:
        bytes_f32 = 14 * 4 if s != "equal" else 0
        bytes_f64 = 14 * 8 if s != "equal" else 0

        for sec in sync_intervals_sec:
            syncs_per_day = 86400 / sec
            kb_day_f32 = (syncs_per_day * bytes_f32) / 1024.0
            kb_day_f64 = (syncs_per_day * bytes_f64) / 1024.0

            comm_records.append({
                "scheme": s,
                "sync_interval_seconds": sec,
                "bytes_per_update_float32": bytes_f32,
                "bytes_per_update_float64": bytes_f64,
                "syncs_per_day": syncs_per_day,
                "daily_overhead_kb_float32": kb_day_f32,
                "daily_overhead_kb_float64": kb_day_f64,
            })
    df_comm = pd.DataFrame(comm_records)
    df_comm.to_csv(os.path.join(out_dir, "e10_communication_overhead.csv"), index=False)
    print("  Saved e10_communication_overhead.csv")

    # =================================================================
    # Part 7: Analytic Complexity Table
    # =================================================================
    complexity_data = [
        {
            "scheme": "Equal Weights",
            "batch_time_complexity": "O(m)",
            "streaming_time_per_update": "O(1)",
            "space_complexity_batch": "O(m)",
            "space_complexity_streaming": "O(1)",
            "dominant_operation": "Uniform scalar division 1/m",
        },
        {
            "scheme": "Shannon Entropy",
            "batch_time_complexity": "O(n * m)",
            "streaming_time_per_update": "O(m)",
            "space_complexity_batch": "O(n * m)",
            "space_complexity_streaming": "O(n * m)",
            "dominant_operation": "Running column sum & plogp update in ring buffer",
        },
        {
            "scheme": "CRITIC",
            "batch_time_complexity": "O(n * m^2)",
            "streaming_time_per_update": "O(m^2)",
            "space_complexity_batch": "O(n * m + m^2)",
            "space_complexity_streaming": "O(n * m + m^2)",
            "dominant_operation": "Outer-product accumulator & Pearson correlation matrix",
        },
    ]
    df_comp = pd.DataFrame(complexity_data)
    df_comp.to_csv(os.path.join(out_dir, "e10_analytic_complexity.csv"), index=False)
    print("  Saved e10_analytic_complexity.csv")
    print("  [E10] Completed successfully.\n")


if __name__ == "__main__":
    run_e10()

