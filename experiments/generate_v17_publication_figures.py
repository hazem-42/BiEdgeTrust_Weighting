"""
Generate clean, colorful, colorblind-safe (Okabe-Ito) publication figures (PNG 300 DPI + Vector PDF)
directly from verified v17/canonical CSVs on disk. Zero overlapping legends/titles.
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "paper_assets", "tables")
OUT = os.path.join(ROOT, "paper_assets", "v17_figures")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})

COL = {
    "equal": "#009E73",     # bluish green
    "entropy": "#0072B2",   # blue
    "critic": "#D55E00",    # vermilion
    "layer1": "#56B4E9",    # sky blue
    "rst_count": "#CC79A7", # reddish purple
}
HATCH = {
    "equal": "..",
    "entropy": "//",
    "critic": "\\\\",
    "layer1": "xx",
    "rst_count": "--",
}
LABEL = {
    "equal": "Equal Weights",
    "entropy": "Shannon Entropy",
    "critic": "CRITIC",
    "layer1": "Layer 1 Alone (q)",
    "rst_count": "Univariate rst_count",
}


def save_both(fig, stem):
    png_p = os.path.join(OUT, f"{stem}.png")
    pdf_p = os.path.join(OUT, f"{stem}.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  Saved {stem}.png and {stem}.pdf")


def fig1_weights_and_alignment():
    w = pd.read_csv(os.path.join(RAW, "e01_weights.csv"))
    al = pd.read_csv(os.path.join(RAW, "e17_alignment_metrics.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    x = np.arange(len(w))
    bw = 0.27
    ax1.axhline(1.0 / 14.0, color="#666666", ls="--", lw=1.2, label="Uniform (1/14 = 0.0714)", zorder=1)
    ax1.bar(x - bw, w["entropy_weight_win600"], bw, color=COL["entropy"], hatch=HATCH["entropy"], edgecolor="black", lw=0.6, label=LABEL["entropy"], zorder=3)
    ax1.bar(x, w["critic_weight_win600"], bw, color=COL["critic"], hatch=HATCH["critic"], edgecolor="black", lw=0.6, label=LABEL["critic"], zorder=3)
    ax1.bar(x + bw, w["equal_weight_win600"], bw, color=COL["equal"], hatch=HATCH["equal"], edgecolor="black", lw=0.6, label=LABEL["equal"], zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(w["attribute"], rotation=38, ha="right")
    ax1.set_ylim(0, 0.285)
    ax1.set_ylabel("Normalized Weight (n=600 Window)")
    ax1.set_title("(a) 14-Attribute Weights by Scheme", pad=26)
    ax1.grid(axis="y", ls=":", alpha=0.5, zorder=0)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=8.0)

    refs = ["LightGBM_Gain", "Permutation_Importance", "Mutual_Information", "ANOVA_F_Statistic", "Univariate_AUC_Dispersion"]
    ref_lbl = ["LightGBM\nGain", "Permutation\nImp.", "Mutual\nInfo.", "ANOVA\nF-Stat", "Univariate\nAUC (Circ.)"]
    rx = np.arange(len(refs))
    bw2 = 0.34
    ent_rho = [float(al[(al["supervised_reference"] == r) & (al["scheme"] == "entropy")]["spearman_rho"].iloc[0]) for r in refs]
    cri_rho = [float(al[(al["supervised_reference"] == r) & (al["scheme"] == "critic")]["spearman_rho"].iloc[0]) for r in refs]

    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.axhline(0.532, color="#888888", ls="--", lw=1.1, label="p<0.05 cutoff (|rho|=0.532)")
    ax2.axhline(-0.532, color="#888888", ls="--", lw=1.1)
    ax2.bar(rx - bw2 / 2, ent_rho, bw2, color=COL["entropy"], hatch=HATCH["entropy"], edgecolor="black", lw=0.6, label="Entropy", zorder=3)
    ax2.bar(rx + bw2 / 2, cri_rho, bw2, color=COL["critic"], hatch=HATCH["critic"], edgecolor="black", lw=0.6, label="CRITIC", zorder=3)
    for i, (ev, cv) in enumerate(zip(ent_rho, cri_rho)):
        ax2.text(i - bw2 / 2, ev + (0.025 if ev >= 0 else -0.055), f"{ev:.2f}", ha="center", fontsize=7.5)
        ax2.text(i + bw2 / 2, cv + (0.025 if cv >= 0 else -0.055), f"{cv:.2f}", ha="center", fontsize=7.5)
    ax2.set_xticks(rx)
    ax2.set_xticklabels(ref_lbl, fontsize=8.0)
    ax2.set_ylim(-0.66, 1.02)
    ax2.set_ylabel("Spearman Rank Correlation (rho)")
    ax2.set_title("(b) Alignment with Supervised References", pad=26)
    ax2.grid(axis="y", ls=":", alpha=0.5, zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=7.8)

    save_both(fig, "F01_v17_weights_and_alignment")


def fig2_operating_points():
    m = pd.read_csv(os.path.join(RAW, "v17_reconciled_means.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    fig.subplots_adjust(wspace=0.26)

    ops_a = ["framework_adaptive_tau", "plain_cut_050_hb", "matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"]
    lbl_a = ["Adaptive\nTau", "Plain\n0.50 Cut", "Matched\n1% FPR", "Matched\n5% FPR", "Youden\nOptimum"]
    schemes = ["layer1", "entropy", "equal", "critic"]
    bw = 0.19
    x = np.arange(len(ops_a))

    def get_v(ps, op, sc, col):
        return float(m[(m["param_set"] == ps) & (m["operating_point"] == op) & (m["scheme"] == sc)][col].iloc[0])

    # Panel a: Table 2 balanced_accuracy
    for idx, sc in enumerate(schemes):
        vals = [get_v("alpha05_rho03", op, sc, "balanced_accuracy") for op in ops_a]
        pos = x + (idx - 1.5) * bw
        bars = axes[0].bar(pos, vals, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, label=LABEL[sc], zorder=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbl_a, fontsize=8.0)
    axes[0].set_ylim(0.50, 1.015)
    axes[0].set_ylabel("Balanced Accuracy")
    axes[0].set_title("(a) Table 2 (rho=0.3, a=0.5) Bal. Acc.", pad=10)
    axes[0].grid(axis="y", ls=":", alpha=0.5)

    # Panel b: Matched 1% FPR & Youden zoom (Table 2 vs Harness)
    ops_b = [("alpha05_rho03", "matched_1pct_fpr", "T2 1% FPR"),
             ("alpha05_rho03", "youden_optimum", "T2 Youden"),
             ("alpha10_rho05", "matched_1pct_fpr", "Har 1% FPR"),
             ("alpha10_rho05", "youden_optimum", "Har Youden")]
    xb = np.arange(len(ops_b))
    for idx, sc in enumerate(schemes):
        vals = [get_v(ps, op, sc, "balanced_accuracy") for ps, op, _ in ops_b]
        pos = xb + (idx - 1.5) * bw
        bars = axes[1].bar(pos, vals, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, zorder=3)
        for p, v in zip(pos, vals):
            if v >= 0.975:
                axes[1].text(p, v + 0.0005, f"{v:.4f}", rotation=90, ha="center", va="bottom", fontsize=6.6)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([l for _, _, l in ops_b], fontsize=8.0)
    axes[1].set_ylim(0.972, 1.003)
    axes[1].set_ylabel("Balanced Accuracy (Zoom)")
    axes[1].set_title("(b) Matched-FPR & Youden Ranking", pad=10)
    axes[1].grid(axis="y", ls=":", alpha=0.5)

    # Panel c: MCC across Matched 1% & 5% FPR & Framework under Table 2
    ops_c = [("framework_adaptive_tau", "Adaptive\nTau"),
             ("matched_1pct_fpr", "Matched\n1% FPR"),
             ("matched_5pct_fpr", "Matched\n5% FPR"),
             ("youden_optimum", "Youden\nOptimum")]
    xc = np.arange(len(ops_c))
    for idx, sc in enumerate(schemes):
        vals = [get_v("alpha05_rho03", op, sc, "mcc") for op, _ in ops_c]
        pos = xc + (idx - 1.5) * bw
        axes[2].bar(pos, vals, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, zorder=3)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([l for _, l in ops_c], fontsize=8.0)
    axes[2].set_ylim(0.55, 0.96)
    axes[2].set_ylabel("Matthews Correlation Coefficient (MCC)")
    axes[2].set_title("(c) Table 2 MCC Across Thresholds", pad=10)
    axes[2].grid(axis="y", ls=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=9.0)
    save_both(fig, "F02_v17_operating_points_comparison")


def fig3_clustered_uncertainty():
    cb = pd.read_csv(os.path.join(RAW, "v17_true_file_clustered_bootstrap.csv"))

    def gr(des, ps, op, cmp, met):
        return cb[(cb["design"] == des) & (cb["param_set"] == ps) & (cb["operating_point"] == op) & (cb["comparison"] == cmp) & (cb["metric"] == met)].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.3))
    fig.subplots_adjust(wspace=0.25)

    groups = [
        ("Framework\nSpecificity", "alpha05_rho03", "framework_adaptive_tau", "specificity"),
        ("Framework\nBal. Acc.", "alpha05_rho03", "framework_adaptive_tau", "balanced_accuracy"),
        ("1% FPR\nBal. Acc.", "alpha05_rho03", "matched_1pct_fpr", "balanced_accuracy"),
        ("Youden\nBal. Acc.", "alpha05_rho03", "youden_optimum", "balanced_accuracy"),
    ]
    x = np.arange(len(groups))
    bw = 0.20
    schemes = ["equal", "entropy", "critic", "layer1"]
    for idx, sc in enumerate(schemes):
        pos_list, means, lo_e, hi_e = [], [], [], []
        for g_i, (_, ps, op, met) in enumerate(groups):
            if sc == "layer1" and op == "framework_adaptive_tau":
                continue
            pps = "layer1_common" if sc == "layer1" else ps
            r = gr("P2_60_20_20_5rep_cluster", pps, op, sc, met)
            obs = float(r["observed_pooled"])
            pos_list.append(g_i + (idx - 1.5) * bw)
            means.append(obs)
            lo_e.append(obs - float(r["ci95_low"]))
            hi_e.append(float(r["ci95_high"]) - obs)
        ax1.bar(pos_list, means, bw, yerr=[lo_e, hi_e], capsize=3,
                color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, label=LABEL[sc], zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax1.set_ylim(0.87, 1.005)
    ax1.set_ylabel("Pooled Score & 95% Cluster CI")
    ax1.set_title("(a) 169-Cluster Bootstrap Pooled Estimates (Table 2)", pad=10)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Panel b: paired differences vs TOST margin +/-0.005
    p_items = [
        ("FW Spec\n(T2)", "alpha05_rho03", "framework_adaptive_tau", "specificity"),
        ("FW BalAcc\n(T2)", "alpha05_rho03", "framework_adaptive_tau", "balanced_accuracy"),
        ("1% FPR BA\n(T2)", "alpha05_rho03", "matched_1pct_fpr", "balanced_accuracy"),
        ("1% FPR MCC\n(T2)", "alpha05_rho03", "matched_1pct_fpr", "mcc"),
        ("Youden BA\n(T2)", "alpha05_rho03", "youden_optimum", "balanced_accuracy"),
    ]
    xp = np.arange(len(p_items))
    cmps = [("entropy_minus_equal", "Entropy - Equal", COL["entropy"], HATCH["entropy"]),
            ("critic_minus_equal", "CRITIC - Equal", COL["critic"], HATCH["critic"])]
    bw2 = 0.34
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.axhspan(-0.005, 0.005, color="#DDDDDD", alpha=0.6, label="Equivalence margin +-0.005", zorder=1)
    for idx, (cmp, lbl, c, ht) in enumerate(cmps):
        vals, lo_e, hi_e = [], [], []
        for _, ps, op, met in p_items:
            if cmp == "critic_minus_equal" and op == "matched_1pct_fpr" and met == "mcc":
                # show clipped note
                pass
            r = gr("P2_60_20_20_5rep_cluster", ps, op, cmp, met)
            obs = float(r["observed_pooled"])
            vals.append(obs)
            lo_e.append(obs - float(r["ci95_low"]))
            hi_e.append(float(r["ci95_high"]) - obs)
        pos = xp + (idx - 0.5) * bw2
        ax2.bar(pos, vals, bw2, yerr=[lo_e, hi_e], capsize=3, color=c, hatch=ht, edgecolor="black", lw=0.6, label=lbl, zorder=3)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p[0] for p in p_items], fontsize=8.0)
    ax2.set_ylabel("Paired Difference vs Equal (95% Cluster CI)")
    ax2.set_title("(b) Paired Cluster Differences & +-0.005 Band", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False, fontsize=8.2)
    save_both(fig, "F03_v17_clustered_ci_and_pairs")


def fig4_shrinkage_sweep():
    sh = pd.read_csv(os.path.join(RAW, "v17_shrinkage_sweep_summary.csv"))
    s05_e = sh[(sh["param_set"] == "alpha05_rho03") & (sh["base_scheme"] == "entropy")].sort_values("lambda")
    s05_c = sh[(sh["param_set"] == "alpha05_rho03") & (sh["base_scheme"] == "critic")].sort_values("lambda")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.3))
    fig.subplots_adjust(wspace=0.42)
    lam = s05_e["lambda"].to_numpy()

    ax1.plot(lam, s05_e["matched_1pct_bal_acc"], "o-", color=COL["entropy"], lw=2.0, label="Entropy Shrink: Matched 1% BalAcc")
    ax1.plot(lam, s05_c["matched_1pct_bal_acc"], "s-", color=COL["critic"], lw=2.0, label="CRITIC Shrink: Matched 1% BalAcc")
    ax1.axhline(float(s05_e[np.isclose(s05_e["lambda"], 1.0)]["matched_1pct_bal_acc"].iloc[0]), color=COL["equal"], ls="--", lw=1.4, label="Equal Baseline (lambda=1.0)")
    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(lam, s05_e["framework_mcc"], "^--", color=COL["entropy"], alpha=0.75, lw=1.6, label="Entropy Shrink: FW MCC (right)")
    ax1b.plot(lam, s05_c["framework_mcc"], "d--", color=COL["critic"], alpha=0.75, lw=1.6, label="CRITIC Shrink: FW MCC (right)")
    ax1.set_xlabel("Shrinkage Toward Equal Weights (lambda)")
    ax1.set_ylabel("Matched 1% FPR Balanced Accuracy")
    ax1b.set_ylabel("Framework Adaptive-Tau MCC")
    ax1.set_title("(a) Table 2 Accuracy & MCC vs Shrinkage lambda", pad=10)
    ax1.grid(True, ls=":", alpha=0.5)

    ax2.plot(lam, s05_e["framework_spec"], "o-", color=COL["entropy"], lw=2.0, label="Entropy Shrink: FW Specificity (left)")
    ax2.plot(lam, s05_c["framework_spec"], "s-", color=COL["critic"], lw=2.0, label="CRITIC Shrink: FW Specificity (left)")
    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(lam, s05_e["tampering_bound"], "o:", color="#004D80", lw=1.8, label="Entropy Prop.5 Bound (right)")
    ax2b.plot(lam, s05_c["tampering_bound"], "s:", color="#8C3B00", lw=1.8, label="CRITIC Prop.5 Bound (right)")
    ax2.set_xlabel("Shrinkage Toward Equal Weights (lambda)")
    ax2.set_ylabel("Framework Adaptive-Tau Specificity")
    ax2b.set_ylabel("Prop. 5 Tampering Bound |Delta T|")
    ax2.set_title("(b) Specificity Gain & Tampering Bound vs lambda", pad=10)
    ax2.grid(True, ls=":", alpha=0.5)

    h1, l1 = ax1.get_legend_handles_labels()
    h1b, l1b = ax1b.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    h2b, l2b = ax2b.get_legend_handles_labels()
    fig.legend(h1 + h1b + h2b, l1 + l1b + l2b, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=False, fontsize=7.8)
    save_both(fig, "F04_v17_shrinkage_tradeoff")


def fig5_gray_zones():
    gb = pd.read_csv(os.path.join(RAW, "v17_gray_bands_summary.csv"))
    bands = [
        ("alpha05_rho03", "Heuristic_0.35_0.65", "T2 Heuristic\n(0.35, 0.65)"),
        ("alpha05_rho03", "OneStep_T05_0.1893_0.900", "T2 OneStep\n[0.1893, 0.90)"),
        ("alpha05_rho03", "Prop2_Steady_0.0744_0.900", "T2 Prop.2\n[0.0744, 0.90)"),
        ("alpha10_rho05", "Prop2_Steady_0.3829_0.900", "Har Prop.2\n[0.3829, 0.90)"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.3))
    fig.subplots_adjust(wspace=0.26)
    x = np.arange(len(bands))
    bw = 0.27
    for idx, sc in enumerate(["equal", "entropy", "critic"]):
        fprs = [float(gb[(gb["param_set"] == ps) & (gb["band"] == b) & (gb["scheme"] == sc)]["band_fpr"].iloc[0]) for ps, b, _ in bands]
        jays = [float(gb[(gb["param_set"] == ps) & (gb["band"] == b) & (gb["scheme"] == sc)]["youden_j"].iloc[0]) for ps, b, _ in bands]
        pos = x + (idx - 1.0) * bw
        ax1.bar(pos, fprs, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, label=LABEL[sc], zorder=3)
        ax2.bar(pos, jays, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, zorder=3)
        for p, fv, jv in zip(pos, fprs, jays):
            ax1.text(p, fv + 0.015, f"{fv:.2f}", ha="center", fontsize=6.6)
            ax2.text(p, jv + 0.008, f"{jv:.3f}", ha="center", fontsize=6.2, rotation=45 if idx == 0 else 0, va="bottom")

    ax1.set_xticks(x); ax1.set_xticklabels([l for _, _, l in bands], fontsize=8.2)
    ax2.set_xticks(x); ax2.set_xticklabels([l for _, _, l in bands], fontsize=8.2)
    ax1.set_ylim(0, 0.98); ax2.set_ylim(0, 0.56)
    ax1.set_ylabel("In-Band False Positive Rate (FPR)")
    ax2.set_ylabel("In-Band Youden's J (TPR - FPR)")
    ax1.set_title("(a) Reconciled Ambiguous-Band False Alarms", pad=10)
    ax2.set_title("(b) Reconciled Ambiguous-Band Discrimination (J)", pad=10)
    ax1.grid(axis="y", ls=":", alpha=0.5); ax2.grid(axis="y", ls=":", alpha=0.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False, fontsize=9.0)
    save_both(fig, "F05_v17_gray_zones_reconciled")


def fig6_coldstart():
    cs = pd.read_csv(os.path.join(RAW, "v17_cold_start_means.csv"))
    cs_w = cs[cs["cold_mode"] == "WindowOnly_ColdStart"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.3))
    fig.subplots_adjust(wspace=0.26)
    schemes = ["equal", "entropy", "critic", "rst_count"]

    mets_a = [("roc_auc", "matched_1pct_fpr", "ROC-AUC"),
              ("roc_tpr_at_1pct_fpr", "matched_1pct_fpr", "TPR @ 1% FPR"),
              ("balanced_accuracy", "matched_1pct_fpr", "1% FPR\nBal. Acc."),
              ("balanced_accuracy", "youden_optimum", "Youden\nBal. Acc.")]
    xa = np.arange(len(mets_a))
    bw = 0.19
    for idx, sc in enumerate(schemes):
        vals = [float(cs_w[(cs_w["operating_point"] == op) & (cs_w["scheme"] == sc)][col].iloc[0]) for col, op, _ in mets_a]
        pos = xa + (idx - 1.5) * bw
        ax1.bar(pos, vals, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, label=LABEL[sc], zorder=3)
    ax1.set_xticks(xa); ax1.set_xticklabels([l for _, _, l in mets_a], fontsize=8.2)
    ax1.set_ylim(0.75, 1.02)
    ax1.set_ylabel("Score (Zero Training Flows)")
    ax1.set_title("(a) Window-Only Cold-Start Ranking & 1% FPR", pad=10)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    mets_b = [("specificity", "uncoupled_sigmoid_a0_r03", "Uncoupled\nSigmoid\nSpec."),
              ("recall", "uncoupled_sigmoid_a0_r03", "Uncoupled\nSigmoid\nRecall"),
              ("balanced_accuracy", "uncoupled_sigmoid_a0_r03", "Uncoupled\nSigmoid\nBal. Acc."),
              ("mcc", "matched_1pct_fpr", "Matched\n1% FPR\nMCC")]
    xb = np.arange(len(mets_b))
    for idx, sc in enumerate(schemes):
        vals = [float(cs_w[(cs_w["operating_point"] == op) & (cs_w["scheme"] == sc)][col].iloc[0]) for col, op, _ in mets_b]
        pos = xb + (idx - 1.5) * bw
        ax2.bar(pos, vals, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, zorder=3)
        for p, v in zip(pos, vals):
            ax2.text(p, v + 0.015, f"{v:.2f}", rotation=90, ha="center", va="bottom", fontsize=6.8)
    ax2.set_xticks(xb); ax2.set_xticklabels([l for _, _, l in mets_b], fontsize=8.0)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Score")
    ax2.set_title("(b) Cold-Start Threshold Calibration Sensitivity", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=8.8)
    save_both(fig, "F06_v17_coldstart_without_layer1")


def fig7_e32_and_prevalence():
    e32 = pd.read_csv(os.path.join(RAW, "v17_e32_empirical_consequences.csv"))
    e22 = pd.read_csv(os.path.join(TAB, "table_T25_prevalence_reweighting.csv"))

    sub = e32[(e32["param_set"] == "alpha05_rho03") & (np.isclose(e32["attacker_fraction_f"], 0.20))]
    strats = ["Variance_Suppression", "Correlation_Injection", "Distribution_Flattening", "Distribution_Concentration", "WhiteBox_Optimization"]
    slbl = ["Var.\nSupp.", "Corr.\nInject.", "Dist.\nFlatten", "Dist.\nConc.", "White\nBox"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.3))
    fig.subplots_adjust(wspace=0.26)
    x = np.arange(len(strats))
    bw = 0.25
    ax1.axhline(0.0, color="black", lw=0.8)
    for idx, sc in enumerate(["equal", "entropy", "critic"]):
        dtpr = [float(sub[(sub["strategy"] == st) & (sub["scheme"] == sc)]["delta_standalone_tpr_1pct"].iloc[0]) for st in strats]
        dfws = [float(sub[(sub["strategy"] == st) & (sub["scheme"] == sc)]["delta_framework_spec"].iloc[0]) for st in strats]
        pos = x + (idx - 1.0) * bw
        ax1.bar(pos, dtpr, bw, color=COL[sc], hatch=HATCH[sc], edgecolor="black", lw=0.6, label=f"{LABEL[sc]} (dTPR@1%FPR)", zorder=3)
    ax1.set_xticks(x); ax1.set_xticklabels(slbl, fontsize=8.2)
    ax1.set_ylim(-0.22, 0.32)
    ax1.set_ylabel("Empirical Delta Standalone TPR@1%FPR (f=0.20)")
    ax1.set_title("(a) Empirical Poisoning Impact on Ranking (E32 f=0.20)", pad=10)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Panel b: Prevalence reweighting pipeline MCC
    prevs = [0.5, 0.9, 0.99]
    px = np.array([50, 90, 99])
    for sc, marker in [("equal", "^-"), ("entropy", "o-"), ("critic", "s-")]:
        vals = [float(e22[(np.isclose(e22["benign_prevalence"], p)) & (e22["scheme"] == sc) & (e22["metric"] == "pipeline_mcc")]["mean"].iloc[0]) for p in prevs]
        ax2.plot(px, vals, marker, color=COL[sc], lw=2.0, ms=7, label=f"{LABEL[sc]} (FW MCC)")
    ax2.set_xticks(px); ax2.set_xticklabels(["50%", "90%", "99%"])
    ax2.set_ylim(0.20, 1.02)
    ax2.set_xlabel("Benign Traffic Prevalence (%)")
    ax2.set_ylabel("Pipeline Matthews Correlation Coefficient (MCC)")
    ax2.set_title("(b) Pipeline MCC Across Benign Prevalence Regimes", pad=10)
    ax2.grid(True, ls=":", alpha=0.5)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, [LABEL[s] for s in ["equal", "entropy", "critic"]], loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False, fontsize=9.0)
    save_both(fig, "F07_v17_empirical_e32_and_prevalence")


def main():
    print("Generating v17 publication-grade figures into", OUT)
    fig1_weights_and_alignment()
    fig2_operating_points()
    fig3_clustered_uncertainty()
    fig4_shrinkage_sweep()
    fig5_gray_zones()
    fig6_coldstart()
    fig7_e32_and_prevalence()
    print("Done generating 7 reconciled v17 figures (PNG + PDF).")


if __name__ == "__main__":
    main()
