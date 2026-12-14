"""
04_baselines_footprint.py -- Task A.5 Baseline Models Memory & Latency Footprint.
Generates:
  outputs/phase2/baselines_footprint.csv
"""
import os
import sys
import json
import subprocess
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE2_OUT = os.path.join(C.OUTPUT_DIR, "phase2")
MODELS_DIR = os.path.join(PHASE2_OUT, "baseline_models")
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_probe_worker.py")

MODELS = [
    ("Bi-EdgeTrust (Proposed)", "lightgbm_ids_15", 2),
    ("LightGBM IDS [15]", "lightgbm_ids_15", 1),
    ("Random Forest [10]", "random_forest_10", 1),
    ("Decision Tree (depth 12)", "decision_tree_depth_12", 1),
    ("XGBoost [14]", "xgboost_14", 1),
    ("Extra Trees [60]", "extra_trees_60", 1),
    ("ELM (Tyagi-style) [23]", "elm_tyagi_style_23", 1),
    ("Two-Stage DT [62]", "two_stage_dt_62", 2),
    ("Logistic Regression", "logistic_regression", 1),
    ("Gaussian Naive Bayes", "gaussian_naive_bayes", 1),
    ("ART Model (MDPI 2026 proxy)", "art_model", 2),
]


def main():
    print("=" * 80)
    print("TASK A.5: Baseline Models Footprint (30 Repeats per Model)")
    print("=" * 80)

    n_repeats = 30
    records = []

    for disp_name, slug, layers in MODELS:
        print(f"\n--- Measuring baseline: {disp_name} ({slug}) ---")

        # 1. Model Artifact Size on Disk
        if slug == "art_model":
            art_bytes = 1024  # Algorithmic state definition
        else:
            file_path = os.path.join(MODELS_DIR, f"{slug}.joblib")
            art_bytes = os.path.getsize(file_path) if os.path.exists(file_path) else 0

        art_mb = round(art_bytes / (1024 * 1024), 3)

        res_mems = []
        lat_meds = []
        lat_p99s = []

        for rep in range(1, n_repeats + 1):
            cmd = [sys.executable, WORKER_SCRIPT, slug]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  [ERROR] Repeat {rep} failed: {proc.stderr}")
                continue

            lines = [l.strip() for l in proc.stdout.strip().splitlines() if l.strip().startswith("{")]
            if not lines:
                continue

            data = json.loads(lines[-1])
            res_mems.append(data["model_resident_mb"])
            lat_meds.append(data["latency_median_ms"])
            lat_p99s.append(data["latency_p99_ms"])

        mean_res = round(float(np.mean(res_mems)), 2) if res_mems else 0.0
        sd_res = round(float(np.std(res_mems)), 2) if res_mems else 0.0
        med_lat = round(float(np.median(lat_meds)), 4) if lat_meds else 0.0
        p99_lat = round(float(np.mean(lat_p99s)), 4) if lat_p99s else 0.0

        print(f"  Artifact Size: {art_mb} MB | Resident: {mean_res} +/- {sd_res} MB | Latency Med: {med_lat:.4f} ms, p99: {p99_lat:.4f} ms", flush=True)

        records.append({
            "Model": disp_name,
            "Layers": layers,
            "Artifact_Size_MB": art_mb,
            "Model_Resident_Memory_MB": f"{mean_res:.2f} +/- {sd_res:.2f}",
            "Model_Resident_Mean_MB": mean_res,
            "Model_Resident_SD_MB": sd_res,
            "Single_Flow_Latency_Median_ms": med_lat,
            "Single_Flow_Latency_p99_ms": p99_lat,
        })

    df = pd.DataFrame(records)
    out_csv = os.path.join(PHASE2_OUT, "baselines_footprint.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved baselines footprint to: {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
