"""
02_stage_probe.py -- Automates 30 repeats per variant in fresh subprocesses.
Generates:
  outputs/phase2/memory_stages.csv
  outputs/phase2/memory_summary.json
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
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "single_probe_worker.py")


def main():
    print("=" * 80)
    print("TASK A.2: Fresh-Process Memory Stage Probe (30 Repeats per Variant)")
    print("=" * 80)

    variants = ["lgb_python", "onnx_runtime", "l2_only"]
    n_repeats = 30

    records = []
    summary = {}

    for var in variants:
        print(f"\n--- Running 30 repeats for variant: {var} ---")
        var_records = []
        for rep in range(1, n_repeats + 1):
            cmd = [sys.executable, WORKER_SCRIPT, var]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  [ERROR] Repeat {rep} failed with return code {proc.returncode}: {proc.stderr}")
                continue

            # Parse the last line of stdout which contains the JSON
            lines = [l.strip() for l in proc.stdout.strip().splitlines() if l.strip().startswith("{")]
            if not lines:
                print(f"  [ERROR] Repeat {rep} produced no JSON output.")
                continue

            data = json.loads(lines[-1])
            stages = data["stages"]
            derived = data["derived"]

            row = {
                "variant": var,
                "repeat": rep,
                "S0_rss_mb": stages["S0"]["rss_mb"],
                "S0_uss_mb": stages["S0"]["uss_mb"],
                "S1_rss_mb": stages["S1"]["rss_mb"],
                "S1_uss_mb": stages["S1"]["uss_mb"],
                "S2_rss_mb": stages["S2"]["rss_mb"],
                "S2_uss_mb": stages["S2"]["uss_mb"],
                "S3_rss_mb": stages["S3"]["rss_mb"],
                "S3_uss_mb": stages["S3"]["uss_mb"],
                "S4_rss_mb": stages["S4"]["rss_mb"],
                "S4_uss_mb": stages["S4"]["uss_mb"],
                "S5_rss_mb": stages["S5"]["rss_mb"],
                "S5_uss_mb": stages["S5"]["uss_mb"],
                "S6_peak_rss_mb": stages["S6"]["rss_mb"],
                "S6_peak_tracemalloc_mb": stages["S6"]["tracemalloc_peak_mb"],
                "model_resident_memory_mb": derived["model_resident_memory_mb"],
                "incremental_rss_mb": derived["incremental_rss_mb"],
            }
            records.append(row)
            var_records.append(row)
            if rep % 5 == 0 or rep == n_repeats:
                print(f"  ...completed repeat {rep}/{n_repeats} (S3-S2: {derived['model_resident_memory_mb']:.2f} MB, S5-S2: {derived['incremental_rss_mb']:.2f} MB)")

        # Compute summary for this variant
        df_var = pd.DataFrame(var_records)
        num_cols = [c for c in df_var.columns if c not in ["variant", "repeat"]]
        summary[var] = {}
        for col in num_cols:
            vals = df_var[col].to_numpy()
            summary[var][col] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }

    # Add unmeasured variants explicitly per Section 3.2 & Rule 2
    unmeasured_variants = {
        "lleaves": "NOT MEASURED: lleaves compilation incompatible with llvmlite 0.50 (PassManagerBuilder removed in modern LLVM)",
        "treelite": "NOT MEASURED: treelite 4.7 requires standalone C compiler (gcc/cl) to build shared library; no C compiler on Windows host",
        "m2cgen": "NOT MEASURED: C source generated but requires gcc/cl to compile into shared library; no C compiler on Windows host",
    }
    summary["unmeasured_compiled_variants"] = unmeasured_variants

    # Write memory_stages.csv
    df_all = pd.DataFrame(records)
    csv_path = os.path.join(PHASE2_OUT, "memory_stages.csv")
    df_all.to_csv(csv_path, index=False)
    print(f"\nSaved all {len(records)} repeat records to: {csv_path}")

    # Write memory_summary.json
    json_path = os.path.join(PHASE2_OUT, "memory_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved memory summary to: {json_path}")

    print("\n--- Summary: Model Resident Memory (S3 - S2) & Incremental RSS (S5 - S2) ---")
    for var in variants:
        m_res = summary[var]["model_resident_memory_mb"]
        inc = summary[var]["incremental_rss_mb"]
        print(f"  {var:15s}: Model Resident = {m_res['mean']:.2f} +/- {m_res['sd']:.2f} MB | Incremental RSS = {inc['mean']:.2f} +/- {inc['sd']:.2f} MB")


if __name__ == "__main__":
    main()
