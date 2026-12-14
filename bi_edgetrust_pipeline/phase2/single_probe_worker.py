"""
single_probe_worker.py -- Executes one repeat of the stage probe in a fresh process.
Outputs a JSON object of memory measurements across stages S0 to S6.
"""
import os
import sys
import json
import tracemalloc
import psutil

# Stage S0: interpreter only with minimal imports
proc = psutil.Process()
tracemalloc.start()


def get_mem_sample():
    info = proc.memory_full_info()
    cur_trace, peak_trace = tracemalloc.get_traced_memory()
    return {
        "rss_bytes": int(info.rss),
        "rss_mb": round(info.rss / (1024 * 1024), 4),
        "uss_bytes": int(getattr(info, "uss", 0)),
        "uss_mb": round(getattr(info, "uss", 0) / (1024 * 1024), 4),
        "pss_bytes": None,
        "pss_mb": None,
        "peak_wset_bytes": int(getattr(info, "peak_wset", info.rss)),
        "peak_wset_mb": round(getattr(info, "peak_wset", info.rss) / (1024 * 1024), 4),
        "tracemalloc_cur_bytes": int(cur_trace),
        "tracemalloc_cur_mb": round(cur_trace / (1024 * 1024), 4),
        "tracemalloc_peak_bytes": int(peak_trace),
        "tracemalloc_peak_mb": round(peak_trace / (1024 * 1024), 4),
    }


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "lgb_python"
    stages = {}

    # S0: Interpreter only
    stages["S0"] = get_mem_sample()

    # S1: After numpy and pandas
    import numpy as np
    import pandas as pd
    stages["S1"] = get_mem_sample()

    # S2: After classifier library import
    if variant == "lgb_python":
        import lightgbm as lgb
    elif variant == "onnx_runtime":
        import onnxruntime as ort
    elif variant == "l2_only":
        pass  # No classifier library imported
    stages["S2"] = get_mem_sample()

    # S3: After loading model and shared tables (scaler bounds & weights)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config as C

    shared_tables_path = os.path.join(C.OUTPUT_DIR, "phase2", "shared_tables.json")
    with open(shared_tables_path, "r", encoding="utf-8") as f:
        shared = json.load(f)
    weights = np.asarray(shared["weights"], dtype=np.float64)

    # Standalone BiEdgeTrustEngine to avoid importing lightgbm in l2_only
    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    class StandaloneEngine:
        def __init__(self, w, params=C.PARAMS):
            self.w = w
            self.p = params
            self.T_hist = 0.5
            self.l = 0.5
            self.b = 0.0
            self.s = 0
            self.c = 0
        def step(self, r_t, q_t):
            p = self.p
            if q_t >= p.hard_block_threshold:
                self.s = 2
                self.c = 0
                return self.s
            w_dot_r = float(np.dot(self.w, r_t)) if np.ndim(r_t) > 0 else float(r_t)
            T_t = (w_dot_r + p.rho * self.T_hist + p.alpha * (1 - q_t)) / (1 + p.rho + p.alpha)
            l_prev, b_prev = self.l, self.b
            l_t = p.alpha_H * T_t + (1 - p.alpha_H) * (l_prev + b_prev)
            b_t = p.beta_H * (l_t - l_prev) + (1 - p.beta_H) * b_prev
            T_pred = float(np.clip(l_t + p.h * b_t, 0.0, 1.0))
            tau_t = p.tau_base + (p.tau_max - p.tau_base) * sigmoid(p.kappa * (T_pred - p.mu))
            if self.s < 2 and T_pred < (tau_t - p.delta):
                self.s += 1
                self.c = 0
            elif self.s > 0 and T_pred > (tau_t + p.delta):
                self.c += 1
                if self.c >= p.promote_confirm:
                    self.s -= 1
                    self.c = 0
            else:
                self.c = 0
            self.l, self.b, self.T_hist = l_t, b_t, T_t
            return self.s

    model = None
    onnx_sess = None
    if variant == "lgb_python":
        import lightgbm as lgb
        txt_path = os.path.join(C.MODELS_DIR, "layer1_lgb.txt")
        model = lgb.Booster(model_file=txt_path)
    elif variant == "onnx_runtime":
        import onnxruntime as ort
        onnx_path = os.path.join(C.MODELS_DIR, "layer1_lgb.onnx")
        onnx_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    elif variant == "l2_only":
        pass

    stages["S3"] = get_mem_sample()

    # S4: After 1,000 warm-up single-flow predictions
    npy_path = os.path.join(C.OUTPUT_DIR, "phase2", "test_100k_features.npy")
    X_mmap = np.load(npy_path, mmap_mode="r")
    X_warm = X_mmap[:1000]

    if variant == "lgb_python":
        for i in range(1000):
            _ = model.predict(X_warm[i:i+1])
    elif variant == "onnx_runtime":
        inp_name = onnx_sess.get_inputs()[0].name
        X_warm_f32 = X_warm.astype(np.float32)
        for i in range(1000):
            _ = onnx_sess.run(None, {inp_name: X_warm_f32[i:i+1]})
    elif variant == "l2_only":
        eng_warm = StandaloneEngine(weights, C.PARAMS)
        for i in range(1000):
            _ = eng_warm.step(X_warm[i], 0.20)

    stages["S4"] = get_mem_sample()

    # S5: After 100,000 full decisions on real test flows, 255 simulated devices
    n_decisions = 100000
    if variant == "lgb_python":
        probs = model.predict(X_mmap)
    elif variant == "onnx_runtime":
        inp_name = onnx_sess.get_inputs()[0].name
        probs = onnx_sess.run(None, {inp_name: np.asarray(X_mmap, dtype=np.float32)})[1]
        if isinstance(probs, list):
            probs = np.array([d[1] for d in probs])
        else:
            probs = probs[:, 1]
    elif variant == "l2_only":
        probs = np.full(n_decisions, 0.20, dtype=np.float64)

    devices = [StandaloneEngine(weights, C.PARAMS) for _ in range(255)]
    hard_thresh = C.PARAMS.hard_block_threshold

    for i in range(n_decisions):
        q_t = float(probs[i])
        dev_id = i % 255
        if q_t >= hard_thresh:
            devices[dev_id].s = 2
            devices[dev_id].c = 0
        else:
            devices[dev_id].step(X_mmap[i], q_t)

    stages["S5"] = get_mem_sample()

    # S6: Peak over the whole run
    stages["S6"] = get_mem_sample()
    stages["S6"]["rss_bytes"] = stages["S6"]["peak_wset_bytes"]
    stages["S6"]["rss_mb"] = stages["S6"]["peak_wset_mb"]
    stages["S6"]["tracemalloc_cur_bytes"] = stages["S6"]["tracemalloc_peak_bytes"]
    stages["S6"]["tracemalloc_cur_mb"] = stages["S6"]["tracemalloc_peak_mb"]

    # Derived values
    s3_rss = stages["S3"]["rss_mb"]
    s2_rss = stages["S2"]["rss_mb"]
    s5_rss = stages["S5"]["rss_mb"]

    derived = {
        "model_resident_memory_mb": round(s3_rss - s2_rss, 4),
        "incremental_rss_mb": round(s5_rss - s2_rss, 4),
    }

    result = {
        "variant": variant,
        "stages": stages,
        "derived": derived
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
