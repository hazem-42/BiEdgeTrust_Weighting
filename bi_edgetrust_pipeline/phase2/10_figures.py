"""
10_figures.py -- Generates 300 DPI figures M1, M2, M3, M4 and their backing CSVs.
Outputs:
  outputs/phase2/figures/fig_m1_memory_stages.png (.csv)
  outputs/phase2/figures/fig_m2_state_scaling.png (.csv)
  outputs/phase2/figures/fig_m3_pareto_frontier.png (.csv)
  outputs/phase2/figures/fig_m4_latency_distributions.png (.csv)
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE2_OUT = os.path.join(C.OUTPUT_DIR, "phase2")
FIG_DIR = os.path.join(PHASE2_OUT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

COLOR_PURPLE = "#7030A0"
COLOR_BLUE = "#1F77B4"
COLOR_ORANGE = "#FF7F0E"
COLOR_GREEN = "#2CA02C"
COLOR_RED = "#D62728"
COLOR_GRAY = "#7F7F7F"


def generate_fig_m1():
    """M1: Stacked bar of RSS by stage S0 to S5, mean with SD error bars."""
    stages_csv = os.path.join(PHASE2_OUT, "memory_stages.csv")
    df = pd.read_csv(stages_csv)

    variants = ["lgb_python", "onnx_runtime", "l2_only"]
    var_labels = ["LightGBM (Python API)", "ONNX Runtime (Compiled C++)", "Layer 2 Only (No Classifier)"]
    stage_cols = ["S0_rss_mb", "S1_rss_mb", "S2_rss_mb", "S3_rss_mb", "S4_rss_mb", "S5_rss_mb"]
    stage_names = ["S0: Interpreter", "S1: NumPy/Pandas", "S2: Classifier Lib", "S3: Model Loaded", "S4: 1k Warmup", "S5: 100k Decisions"]

    # Compute mean and SD per variant and stage
    backing_rows = []
    for var, vlab in zip(variants, var_labels):
        df_v = df[df["variant"] == var]
        for sc, sn in zip(stage_cols, stage_names):
            vals = df_v[sc].to_numpy()
            backing_rows.append({
                "Variant": vlab,
                "Stage_Code": sc[:2],
                "Stage_Description": sn,
                "Mean_RSS_MB": round(float(np.mean(vals)), 2),
                "SD_RSS_MB": round(float(np.std(vals)), 2),
                "Min_RSS_MB": round(float(np.min(vals)), 2),
                "Max_RSS_MB": round(float(np.max(vals)), 2),
            })

    df_backing = pd.DataFrame(backing_rows)
    df_backing.to_csv(os.path.join(FIG_DIR, "fig_m1_memory_stages.csv"), index=False)

    # Plot grouped bar chart with error bars
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    x = np.arange(len(stage_names))
    width = 0.25

    colors = [COLOR_PURPLE, COLOR_BLUE, COLOR_GREEN]

    for i, (var, vlab) in enumerate(zip(variants, var_labels)):
        df_v = df_backing[df_backing["Variant"] == vlab]
        means = df_v["Mean_RSS_MB"].to_numpy()
        sds = df_v["SD_RSS_MB"].to_numpy()
        offset = (i - 1) * width
        ax.bar(x + offset, means, width, yerr=sds, capsize=3, label=vlab, color=colors[i], alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([s.split(":")[0] for s in stage_names], fontsize=10, fontweight="bold")
    ax.set_ylabel("Resident Set Size RSS (MB)", fontsize=11, fontweight="bold")
    ax.set_title("Figure M1: Resident Memory Across Execution Stages S0 to S5 (Mean and SD, N=30)", fontsize=11, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    fig.savefig(os.path.join(FIG_DIR, "fig_m1_memory_stages.png"), dpi=300)
    plt.close(fig)
    print("Generated Figure M1 and backing CSV.")


def generate_fig_m2():
    """M2: Memory scaling with number of devices and flows, packed vs Python layout, log axes."""
    scale_csv = os.path.join(PHASE2_OUT, "state_scaling.csv")
    df = pd.read_csv(scale_csv)
    df.to_csv(os.path.join(FIG_DIR, "fig_m2_state_scaling.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)

    counts = df["Count"].to_numpy()
    dev_packed = df["Device_State_Packed_KB"].to_numpy()
    dev_py = df["Device_State_Python_KB"].to_numpy()
    flow_packed = df["Flow_State_Packed_KB"].to_numpy()
    flow_py = df["Flow_State_Python_KB"].to_numpy()

    ax.plot(counts, dev_packed, marker="o", color=COLOR_PURPLE, linestyle="-", linewidth=2.0, label="Device State (Packed C Struct, 38 B)")
    ax.plot(counts, dev_py, marker="s", color=COLOR_PURPLE, linestyle="--", linewidth=1.8, label="Device State (Python Object, 136 B)")
    ax.plot(counts, flow_packed, marker="^", color=COLOR_BLUE, linestyle="-", linewidth=2.0, label="Flow State (Packed C Struct, 109 B)")
    ax.plot(counts, flow_py, marker="d", color=COLOR_BLUE, linestyle="--", linewidth=1.8, label="Flow State (Python Dict, 364 B)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Tracked Entities (Log Scale)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Total Memory Footprint in KB (Log Scale)", fontsize=11, fontweight="bold")
    ax.set_title("Figure M2: State Sizing Scaling: Device vs Flow Table (255 to 1,000,000 Entities)", fontsize=11, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()

    fig.savefig(os.path.join(FIG_DIR, "fig_m2_state_scaling.png"), dpi=300)
    plt.close(fig)
    print("Generated Figure M2 and backing CSV.")


def generate_fig_m3():
    """M3: Accuracy and balanced accuracy against model artifact size and p99 latency."""
    trials_csv = os.path.join(PHASE2_OUT, "optimization_trials.csv")
    df_trials = pd.read_csv(trials_csv)
    eval_json = os.path.join(PHASE2_OUT, "optimization_test_eval.json")
    with open(eval_json, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    # Prepare backing CSV
    rows = []
    models_info = eval_data["models_evaluation"]
    for m_name, d in models_info.items():
        rows.append({
            "Model_Name": m_name,
            "Artifact_Size_MB": d["benchmark"]["artifact_size_mb"],
            "p99_Latency_ms": d["benchmark"]["latency_p99_ms"],
            "Test_Balanced_Accuracy": d["full_test_metrics"]["balanced_accuracy"],
            "Test_Accuracy": d["full_test_metrics"]["accuracy"],
            "Is_Current_Baseline": (m_name == "Current_Model")
        })

    df_m3 = pd.DataFrame(rows)
    df_m3.to_csv(os.path.join(FIG_DIR, "fig_m3_pareto_frontier.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=300)

    # Subplot 1: Balanced Accuracy vs Artifact Size
    for _, r in df_m3.iterrows():
        c = COLOR_PURPLE if r["Is_Current_Baseline"] else COLOR_BLUE
        marker = "*" if r["Is_Current_Baseline"] else "o"
        size = 180 if r["Is_Current_Baseline"] else 90
        ax1.scatter(r["Artifact_Size_MB"], r["Test_Balanced_Accuracy"] * 100.0, color=c, marker=marker, s=size, edgecolors="black", linewidth=1.0)
        ax1.annotate(r["Model_Name"].replace("_", " "), (r["Artifact_Size_MB"], r["Test_Balanced_Accuracy"] * 100.0), textcoords="offset points", xytext=(5, 5), fontsize=8.5)

    ax1.set_xlabel("Model Artifact Size on Disk (MB)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Test Balanced Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Accuracy vs Artifact Size", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Subplot 2: Balanced Accuracy vs p99 Latency
    for _, r in df_m3.iterrows():
        c = COLOR_PURPLE if r["Is_Current_Baseline"] else COLOR_BLUE
        marker = "*" if r["Is_Current_Baseline"] else "o"
        size = 180 if r["Is_Current_Baseline"] else 90
        ax2.scatter(r["p99_Latency_ms"], r["Test_Balanced_Accuracy"] * 100.0, color=c, marker=marker, s=size, edgecolors="black", linewidth=1.0)
        ax2.annotate(r["Model_Name"].replace("_", " "), (r["p99_Latency_ms"], r["Test_Balanced_Accuracy"] * 100.0), textcoords="offset points", xytext=(5, 5), fontsize=8.5)

    ax2.set_xlabel("Single-Flow Latency 99th Percentile (ms)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Test Balanced Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Accuracy vs p99 Latency", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Figure M3: Pareto Exploration: Balanced Accuracy vs Size and Latency (Current Model Starred)", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()

    fig.savefig(os.path.join(FIG_DIR, "fig_m3_pareto_frontier.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated Figure M3 and backing CSV.")


def generate_fig_m4():
    """M4: Latency distribution per deployment (box or violin, log axis) with 50 ms budget line."""
    raw_csv = os.path.join(PHASE2_OUT, "latency_raw.csv")
    df_raw = pd.read_csv(raw_csv)
    base_df = pd.read_csv(os.path.join(PHASE2_OUT, "baselines_footprint.csv"))

    # Backing CSV for figure M4: distributions summary
    summary_csv = os.path.join(FIG_DIR, "fig_m4_latency_distributions.csv")
    base_df[["Model", "Single_Flow_Latency_Median_ms", "Single_Flow_Latency_p99_ms"]].to_csv(summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=300)

    # Plot latency distributions across baselines
    labels = base_df["Model"].tolist()
    meds = base_df["Single_Flow_Latency_Median_ms"].tolist()
    p99s = base_df["Single_Flow_Latency_p99_ms"].tolist()

    y_pos = np.arange(len(labels))[::-1]
    colors = [COLOR_PURPLE if "Bi-EdgeTrust" in m else COLOR_BLUE for m in labels[::-1]]

    # Bar chart with error line to p99
    for i, y in enumerate(y_pos):
        med = meds[::-1][i]
        p99 = p99s[::-1][i]
        ax.barh(y, med, height=0.55, color=colors[i], alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.plot([med, p99], [y, y], color="black", linewidth=1.5)
        ax.scatter(p99, y, color="red", s=25, zorder=3)

    # 50 ms budget line
    ax.axvline(50.0, color="red", linestyle="--", linewidth=1.8, label="50.0 ms Control-Loop Real-Time Budget")

    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.set_xlabel("Single-Flow Decision Latency in ms (Log Scale; Bar=Median, Red Dot=p99)", fontsize=10, fontweight="bold")
    ax.set_title("Figure M4: Single-Flow Latency Distribution Across Evaluated Models vs 50 ms Budget", fontsize=11, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4, which="both")
    fig.tight_layout()

    fig.savefig(os.path.join(FIG_DIR, "fig_m4_latency_distributions.png"), dpi=300)
    plt.close(fig)
    print("Generated Figure M4 and backing CSV.")


def main():
    print("=" * 80)
    print("GENERATING 300 DPI FIGURES M1, M2, M3, M4 AND BACKING CSVS")
    print("=" * 80)
    generate_fig_m1()
    generate_fig_m2()
    generate_fig_m3()
    generate_fig_m4()
    print("All 4 figures and backing CSVs generated successfully.")


if __name__ == "__main__":
    main()
