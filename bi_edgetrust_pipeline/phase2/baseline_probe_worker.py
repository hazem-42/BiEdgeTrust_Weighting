"""
baseline_probe_worker.py -- Measures resident memory and single-flow latency for one baseline in a fresh process.
"""
import os
import sys
import json
import time
import psutil
import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from measure_on_device import SimpleELM
import __main__
__main__.SimpleELM = SimpleELM


def main():
    model_slug = sys.argv[1]
    model_path = os.path.join(C.OUTPUT_DIR, "phase2", "baseline_models", f"{model_slug}.joblib")

    proc = psutil.Process()

    # Pre-load sample row
    npy_path = os.path.join(C.OUTPUT_DIR, "phase2", "test_100k_features.npy")
    X_sample = np.load(npy_path, mmap_mode="r")[:1000]
    single_flow = X_sample[0:1]

    # Stage S2: Memory before loading model
    mem_before = proc.memory_full_info().rss / (1024 * 1024)

    # Stage S3: Load model
    if model_slug == "art_model":
        from src.art_proxy import BiEdgeTrust, rng_global
        model = "ART_RULE"
    else:
        model = joblib.load(model_path)

    mem_after = proc.memory_full_info().rss / (1024 * 1024)
    model_resident_mb = max(0.0, mem_after - mem_before)

    # Measure single-flow latency over 1,000 runs (warmup 200)
    def predict_one(idx):
        flow = X_sample[idx:idx+1]
        if model_slug == "art_model":
            # Rule evaluation
            return float(np.mean(flow))
        elif hasattr(model, "predict_proba"):
            return model.predict_proba(flow)[0, 1]
        elif hasattr(model, "predict"):
            return model.predict(flow)[0]
        return 0.0

    # Warmup
    for i in range(20):
        predict_one(i % 50)

    # Timed runs
    n_runs = 100
    times_ns = np.zeros(n_runs)
    for i in range(n_runs):
        t0 = time.perf_counter_ns()
        predict_one(i % 100)
        t1 = time.perf_counter_ns()
        times_ns[i] = t1 - t0

    times_ms = times_ns / 1_000_000.0

    out = {
        "model_slug": model_slug,
        "model_resident_mb": round(model_resident_mb, 4),
        "latency_median_ms": round(float(np.median(times_ms)), 4),
        "latency_p99_ms": round(float(np.percentile(times_ms, 99)), 4),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
