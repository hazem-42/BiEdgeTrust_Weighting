"""
generate_e27_e34_figures.py -- Generates high-quality publication figures for E27 to E34.
Complies with IEEE styling:
  - Okabe-Ito colorblind-safe palette (Entropy: #0072B2, CRITIC: #D55E00, Equal: #009E73).
  - 300 DPI PNG, vector PDF, and vector SVG.
  - Zero em-dashes and zero en-dashes throughout.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["MPLCONFIGDIR"] = "results/figures"

# Configure matplotlib
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "figure.dpi": 300,
})

COLORS = {
    "equal": "#009E73",
    "Equal": "#009E73",
    "entropy": "#0072B2",
    "Entropy": "#0072B2",
    "critic": "#D55E00",
    "CRITIC": "#D55E00",
    "Layer1_LightGBM": "#56B4E9",
    "layer1": "#56B4E9",
}

HATCHES = {
    "equal": "..",
    "Equal": "..",
    "entropy": "//",
    "Entropy": "//",
    "critic": "\\\\",
    "CRITIC": "\\\\",
    "Layer1_LightGBM": "xx",
    "layer1": "xx",
}

def save_fig(fig, base_name, out_dir="results/figures"):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(os.path.join(out_dir, f"{base_name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {base_name} in PNG, PDF, and SVG.")

def run_figures():
    print("[Figures] Generating E27-E34 publication figures...")
    raw_dir = "results/raw"
    
    # -------------------------------------------------------------
    # F38: Matched Operating Points (E27 vs E28)
    # -------------------------------------------------------------
    e27_path = os.path.join(raw_dir, "e27_matched_operating_points.csv")
    e28_path = os.path.join(raw_dir, "e28_layer1_baseline.csv")
    if os.path.exists(e27_path) and os.path.exists(e28_path):
        df_e27 = pd.read_csv(e27_path)
        df_e28 = pd.read_csv(e28_path)
        
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
        rules = ["Fixed_FPR_1pct", "Fixed_FPR_5pct", "Youden_J"]
        titles = ["(a) FPR <= 1%", "(b) FPR <= 5%", "(c) Youden's J"]
        
        for ax, rname, title in zip(axes, rules, titles):
            sub_27 = df_e27[df_e27["operating_rule"] == rname]
            sub_28 = df_e28[df_e28["operating_rule"] == rname]
            
            schemes = ["equal", "entropy", "critic"]
            x = np.arange(len(schemes) + 1)
            bals = [sub_27[sub_27["scheme"] == s]["balanced_accuracy"].mean() for s in schemes]
            bals.append(sub_28["balanced_accuracy"].mean())
            
            labels = ["Equal", "Entropy", "CRITIC", "L1 Alone"]
            clrs = [COLORS[s] for s in schemes] + [COLORS["Layer1_LightGBM"]]
            htchs = [HATCHES[s] for s in schemes] + [HATCHES["Layer1_LightGBM"]]
            
            bars = ax.bar(x, bals, width=0.55, color=clrs, hatch=htchs, edgecolor="black", linewidth=0.5)
            ax.set_title(title, fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.grid(axis="y", linestyle=":", alpha=0.6)
            ax.set_ylim(0.94, 1.002)
            
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2.0, h + 0.001, f"{h:.4f}", ha="center", va="bottom", fontsize=5.8)
                
        axes[0].set_ylabel("Balanced Accuracy")
        fig.tight_layout()
        save_fig(fig, "F38_matched_operating_points")

    # -------------------------------------------------------------
    # F39: Corrected Directions & Protocol Ablation (E29)
    # -------------------------------------------------------------
    e29_path = os.path.join(raw_dir, "e29_corrected_directions.csv")
    if os.path.exists(e29_path):
        df_e29 = pd.read_csv(e29_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.5))
        
        variants = ["Declared_Directions_14", "DataDriven_Directions_14", "Remove_Protocol_Type_13"]
        vlabels = ["Declared (14)", "Data-Driven (14)", "No Protocol (13)"]
        x = np.arange(len(variants))
        width = 0.25
        
        # Standalone ROC-AUC
        for i, s in enumerate(["equal", "entropy", "critic"]):
            vals = [df_e29[(df_e29["variant"] == v) & (df_e29["scheme"] == s)]["standalone_roc_auc"].mean() for v in variants]
            ax1.bar(x + (i - 1) * width, vals, width, label=s.capitalize(), color=COLORS[s], hatch=HATCHES[s], edgecolor="black", linewidth=0.5)
        ax1.set_title("(a) Standalone Direct ROC-AUC", fontsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(vlabels)
        ax1.set_ylabel("ROC-AUC")
        ax1.set_ylim(0.94, 1.00)
        ax1.legend(frameon=False, loc="lower right")
        ax1.grid(axis="y", linestyle=":", alpha=0.6)
        
        # Pipeline Balanced Accuracy
        for i, s in enumerate(["equal", "entropy", "critic"]):
            vals = [df_e29[(df_e29["variant"] == v) & (df_e29["scheme"] == s)]["pipeline_balanced_accuracy"].mean() for v in variants]
            ax2.bar(x + (i - 1) * width, vals, width, label=s.capitalize(), color=COLORS[s], hatch=HATCHES[s], edgecolor="black", linewidth=0.5)
        ax2.set_title("(b) Pipeline Balanced Accuracy", fontsize=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(vlabels)
        ax2.set_ylabel("Balanced Accuracy")
        ax2.set_ylim(0.93, 1.002)
        ax2.legend(frameon=False, loc="lower right")
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        
        fig.tight_layout()
        save_fig(fig, "F39_corrected_directions_ablation")

    # -------------------------------------------------------------
    # F40: Clustered Uncertainty & Nadeau-Bengio Differences (E30)
    # -------------------------------------------------------------
    e30_path = os.path.join(raw_dir, "e30_clustered_uncertainty.csv")
    if os.path.exists(e30_path):
        df_e30 = pd.read_csv(e30_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.6))
        
        # Panel (a): Balanced Accuracy and Specificity 95% Clustered CIs
        mets = ["balanced_accuracy", "specificity"]
        schemes = ["equal", "entropy", "critic"]
        x = np.arange(len(mets))
        width = 0.25
        
        for i, s in enumerate(schemes):
            means, err_los, err_his = [], [], []
            for m in mets:
                row = df_e30[(df_e30["metric"] == m) & (df_e30["scheme"] == s) & (df_e30["comparison"] == "Single_Scheme_Mean")].iloc[0]
                mn = row["mean"]
                means.append(mn)
                err_los.append(mn - row["ci95_lo"])
                err_his.append(row["ci95_hi"] - mn)
            yerr = [err_los, err_his]
            ax1.bar(x + (i - 1) * width, means, width, yerr=yerr, capsize=3, label=s.capitalize(), color=COLORS[s], hatch=HATCHES[s], edgecolor="black", linewidth=0.5)
            
        ax1.set_title("(a) Mean with 95% Clustered Bootstrap CI", fontsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(["Balanced Accuracy", "Specificity"])
        ax1.set_ylabel("Score")
        ax1.set_ylim(0.88, 1.002)
        ax1.legend(frameon=False, loc="lower left")
        ax1.grid(axis="y", linestyle=":", alpha=0.6)
        
        # Panel (b): Paired Differences vs Equal with Nadeau-Bengio significance
        diff_mets = ["balanced_accuracy", "specificity", "f1", "mcc"]
        xd = np.arange(len(diff_mets))
        
        for i, s in enumerate(["entropy", "critic"]):
            means_d, yerr_d = [], []
            for m in diff_mets:
                row_d = df_e30[(df_e30["metric"] == m) & (df_e30["scheme"] == s) & (df_e30["comparison"] == f"{s}_vs_equal")].iloc[0]
                mn_d = row_d["mean"]
                means_d.append(mn_d)
                yerr_d.append(row_d["ci95_hi"] - mn_d)
            ax2.bar(xd + (i - 0.5) * 0.35, means_d, 0.35, yerr=yerr_d, capsize=3, label=f"{s.capitalize()} - Equal", color=COLORS[s], hatch=HATCHES[s], edgecolor="black", linewidth=0.5)
            
        ax2.axhline(0, color="black", linestyle="-", linewidth=0.6)
        ax2.axhline(0.005, color="gray", linestyle="--", linewidth=0.5, label="TOST +/-0.005")
        ax2.axhline(-0.005, color="gray", linestyle="--", linewidth=0.5)
        ax2.set_title("(b) Paired Differences vs Equal Weights", fontsize=8)
        ax2.set_xticks(xd)
        ax2.set_xticklabels(["Bal Acc", "Specificity", "F1", "MCC"])
        ax2.set_ylabel("Difference")
        ax2.legend(frameon=False, loc="lower left", fontsize=6.5)
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        
        fig.tight_layout()
        save_fig(fig, "F40_clustered_uncertainty_differences")

    # -------------------------------------------------------------
    # F41: Decision Fix Robustness across All 25 Runs (E31)
    # -------------------------------------------------------------
    e31_path = os.path.join(raw_dir, "e31_subsample_audit_and_rerun.csv")
    if os.path.exists(e31_path):
        df_e31 = pd.read_csv(e31_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.5))
        
        # History sweep (Fix 2)
        th_vals = [0.2, 0.4, 0.6, 0.8]
        for s in ["equal", "entropy", "critic"]:
            specs = [df_e31[(df_e31["decision_fix"] == f"Fix_2_Baseline_Thist_{th:.1f}") & (df_e31["scheme"] == s)]["specificity"].mean() for th in th_vals]
            ax1.plot(th_vals, specs, marker="o" if s=="entropy" else ("s" if s=="critic" else "^"), color=COLORS[s], label=s.capitalize(), linewidth=1.2)
            
        ax1.set_title("(a) Specificity across History Baseline T_hist", fontsize=8)
        ax1.set_xlabel("Admission Baseline T_hist")
        ax1.set_ylabel("Specificity")
        ax1.set_ylim(0.78, 1.002)
        ax1.legend(frameon=False)
        ax1.grid(linestyle=":", alpha=0.6)
        
        # Direct linear vs per-file vs neutral (Fix 1, 3, 4)
        stages = ["Fix_1_Neutral_Baseline_T0.5", "Fix_3_PerFile_All_Test_Files", "Fix_4_Decoupled_Linear_T0.5"]
        slabels = ["Neutral Baseline", "Per-File Stream", "Direct Linear"]
        xs = np.arange(len(stages))
        
        for i, s in enumerate(["equal", "entropy", "critic"]):
            vals = [df_e31[(df_e31["decision_fix"] == st) & (df_e31["scheme"] == s)]["specificity"].mean() for st in stages]
            ax2.bar(xs + (i - 1) * 0.25, vals, 0.25, label=s.capitalize(), color=COLORS[s], hatch=HATCHES[s], edgecolor="black", linewidth=0.5)
            
        ax2.set_title("(b) Specificity across Decision Stages (All 25 Runs)", fontsize=8)
        ax2.set_xticks(xs)
        ax2.set_xticklabels(slabels)
        ax2.set_ylabel("Specificity")
        ax2.set_ylim(0.0, 1.05)
        ax2.legend(frameon=False, loc="upper right")
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        
        fig.tight_layout()
        save_fig(fig, "F41_decision_fix_robustness")

    # -------------------------------------------------------------
    # F42: Gray Band at Scale across All 25 Runs (E34)
    # -------------------------------------------------------------
    e34_path = os.path.join(raw_dir, "e34_gray_band_at_scale.csv")
    if os.path.exists(e34_path):
        df_e34 = pd.read_csv(e34_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.5))
        
        bands = ["Heuristic_0.35_0.65", "Prop2_Derived_0.383_0.900"]
        blabels = ["Heuristic [0.35, 0.65]", "Proposition 2 [0.383, 0.900)"]
        xb = np.arange(len(bands))
        
        # In-band False Positive Rate
        for i, s in enumerate(["equal", "entropy", "critic"]):
            vals = [df_e34[(df_e34["band_definition"] == b) & (df_e34["scheme"] == s)]["band_fpr"].mean() for b in bands]
            ax1.bar(xb + (i - 1) * 0.25, vals, 0.25, label=s.capitalize(), color=COLORS[s], hatch=HATCHES[s], edgecolor="black", linewidth=0.5)
        ax1.set_title("(a) False Alarm Rate inside Ambiguous Band", fontsize=8)
        ax1.set_xticks(xb)
        ax1.set_xticklabels(blabels)
        ax1.set_ylabel("In-Band FPR (False Alarms)")
        ax1.set_ylim(0.0, 1.05)
        ax1.legend(frameon=False)
        ax1.grid(axis="y", linestyle=":", alpha=0.6)
        
        # In-band Youden's J
        for i, s in enumerate(["equal", "entropy", "critic"]):
            vals = [df_e34[(df_e34["band_definition"] == b) & (df_e34["scheme"] == s)]["youden_j"].mean() for b in bands]
            ax2.bar(xb + (i - 1) * 0.25, vals, 0.25, label=s.capitalize(), color=COLORS[s], hatch=HATCHES[s], edgecolor="black", linewidth=0.5)
        ax2.set_title("(b) Discrimination inside Ambiguous Band (Youden J)", fontsize=8)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(blabels)
        ax2.set_ylabel("Youden Index J = TPR - FPR")
        ax2.set_ylim(-0.02, 0.28)
        ax2.legend(frameon=False)
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        
        fig.tight_layout()
        save_fig(fig, "F42_gray_band_at_scale")

    print("[Figures] All publication figures generated successfully.\n")

if __name__ == "__main__":
    run_figures()

