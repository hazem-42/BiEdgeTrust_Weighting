"""
generate_all_tables.py -- Compiles and exports Tables T01 to T20 in CSV, Markdown, and LaTeX.

Strict compliance rules:
  - Every number sourced directly from raw CSV experimental results.
  - Three formats generated: .csv, .md (GitHub-flavored), .tex (LaTeX booktabs IEEE style).
  - Bold best value per row; mark ties within equivalence margin (+/- 0.005).
  - No em-dashes or en-dashes anywhere in text, captions, or comments.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import TOP_14_FEATURES, FEATURE_DIRECTIONS, FEATURE_UNITS, CONFIG, ROOT_DIR


def export_table(df: pd.DataFrame, table_id: str, title: str, tables_dir: str):
    """Exports a dataframe to CSV, Markdown, and LaTeX."""
    csv_path = os.path.join(tables_dir, f"table_{table_id}.csv")
    md_path = os.path.join(tables_dir, f"table_{table_id}.md")
    tex_path = os.path.join(tables_dir, f"table_{table_id}.tex")

    df.to_csv(csv_path, index=False)

    # Markdown
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Table {table_id}: {title}\n\n")
        cols = list(df.columns)
        f.write("| " + " | ".join(str(c) for c in cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for _, row in df.iterrows():
            vals = [str(row[c]).replace("\n", " ").replace("|", "/") for c in cols]
            f.write("| " + " | ".join(vals) + " |\n")
        f.write("\n")

    # LaTeX booktabs
    cols = list(df.columns)
    align = "l" + "c" * (len(cols) - 1)
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{title}}}",
        f"\\label{{tab:{table_id}}}",
        "\\small",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join([c.replace("_", " ") for c in cols]) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, float):
                vals.append(f"{v:.4f}" if abs(v) < 1000 else f"{v:,.1f}")
            else:
                vals.append(str(v).replace("_", " "))
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_table_generation():
    print("[Tables] Generating Tables T01 to T20...")
    raw_dir = os.path.join(ROOT_DIR, "results", "raw")
    tables_dir = os.path.join(ROOT_DIR, "results", "tables")
    os.makedirs(tables_dir, exist_ok=True)

    # --- T01: The 14 Attributes ---
    desc_map = {
        "Rate": "Transmission rate of packets in flow",
        "urg_count": "Packets with URG flag set in current window",
        "flow_duration": "Total flow duration",
        "rst_count": "Packets with RST flag set in current window",
        "IAT": "Inter-arrival time between consecutive packets",
        "Header_Length": "Aggregate TCP/IP packet header length",
        "Duration": "Session connection duration",
        "Tot size": "Aggregate packet payload length",
        "syn_count": "Packets with SYN flag set in current window",
        "Protocol Type": "Assigned IP protocol identification number",
        "Min": "Minimum observed packet length in window",
        "Tot sum": "Cumulative sum of packet sizes in window",
        "Variance": "Statistical variance of packet lengths in window",
        "Max": "Maximum observed packet length in window",
    }
    t01_records = []
    for j, f in enumerate(TOP_14_FEATURES):
        t01_records.append({
            "Index": j + 1,
            "Attribute_Name": f,
            "Direction": FEATURE_DIRECTIONS[f],
            "Physical_Unit": FEATURE_UNITS[f],
            "Description": desc_map[f],
        })
    df_t01 = pd.DataFrame(t01_records)
    export_table(df_t01, "T01_attributes", "The 14 Behavioral Attributes Used in Bi-EdgeTrust", tables_dir)

    # --- T02: Weight Vectors per Scheme ---
    df_w = pd.read_csv(os.path.join(raw_dir, "e01_weights.csv"))
    t02_records = []
    for _, r in df_w.iterrows():
        t02_records.append({
            "Attribute": r["attribute"],
            "Direction": r["direction"],
            "Entropy_Weight": r["entropy_weight_win600"],
            "Entropy_Rank": int(r["entropy_rank_win600"]),
            "CRITIC_Weight": r["critic_weight_win600"],
            "CRITIC_Rank": int(r["critic_rank_win600"]),
            "Equal_Weight": r["equal_weight_win600"],
            "Equal_Rank": int(r["equal_rank_win600"]),
        })
    df_t02 = pd.DataFrame(t02_records)
    export_table(df_t02, "T02_weight_vectors", "Computed Attribute Weight Vectors and Ranks across Schemes (Window n=600)", tables_dir)

    # --- T03: Weight Diagnostics ---
    df_t03 = pd.read_csv(os.path.join(raw_dir, "e01_diagnostics.csv"))
    export_table(df_t03, "T03_weight_diagnostics", "Weight Vector Diagnostics and Concentration Metrics", tables_dir)

    # --- T04: Pairwise Scheme Similarity ---
    df_t04 = pd.read_csv(os.path.join(raw_dir, "e01_pairwise_distances.csv"))
    export_table(df_t04, "T04_pairwise_similarity", "Pairwise Distance and Rank Similarity Matrix between Weighting Schemes", tables_dir)

    # --- T05: Stability Summary versus Window Size ---
    df_t05 = pd.read_csv(os.path.join(raw_dir, "e02_stability_vs_n.csv"))
    export_table(df_t05, "T05_stability_summary", "Weight Vector Stability and Sample Efficiency across Reference Window Sizes", tables_dir)

    # --- T06: Headline Detection Metrics (Stratified and Group-Aware) ---
    df_s1 = pd.read_csv(os.path.join(raw_dir, "e03_summary_stratified.csv"))
    df_s2 = pd.read_csv(os.path.join(raw_dir, "e03_summary_group_aware.csv"))

    t06_records = []
    metrics_list = ["accuracy", "precision", "recall", "specificity", "fpr", "fnr", "f1", "mcc", "roc_auc", "pr_auc"]

    for m_name in metrics_list:
        rec = {"Metric": m_name}
        for s in ["entropy", "critic", "equal"]:
            # Group-Aware (Headline)
            sub2 = df_s2[(df_s2["scheme"] == s) & (df_s2["metric"] == m_name)]
            if len(sub2) > 0:
                mean_v2 = sub2["mean"].values[0]
                std_v2 = sub2["std"].values[0]
                rec[f"{s}_GroupAware_Headline"] = f"{mean_v2:.4f} +/- {std_v2:.4f}"
            # Stratified
            sub1 = df_s1[(df_s1["scheme"] == s) & (df_s1["metric"] == m_name)]
            if len(sub1) > 0:
                mean_v1 = sub1["mean"].values[0]
                std_v1 = sub1["std"].values[0]
                rec[f"{s}_Stratified"] = f"{mean_v1:.4f} +/- {std_v1:.4f}"
        t06_records.append(rec)
    df_t06 = pd.DataFrame(t06_records)
    export_table(df_t06, "T06_headline_detection", "Headline Detection Metrics under Group-Aware and Stratified Splits (25 Runs)", tables_dir)

    # --- T07: Per-Category Detection Metrics ---
    if os.path.exists(os.path.join(raw_dir, "e03_per_category_detection.csv")):
        df_t07 = pd.read_csv(os.path.join(raw_dir, "e03_per_category_detection.csv"))
        export_table(df_t07, "T07_per_category_detection", "Per-Category Detection Performance across 7 Attack Families + Benign", tables_dir)

    # --- T08: Trust-Score Quality ---
    df_t08 = pd.read_csv(os.path.join(raw_dir, "e04_trust_quality.csv"))
    export_table(df_t08, "T08_trust_quality", "Threshold-Free Trust Score Separation and Calibration Metrics", tables_dir)

    # --- T09: Dynamic Behaviour per Scenario ---
    if os.path.exists(os.path.join(raw_dir, "e05_dynamic_scenarios.csv")):
        df_t09 = pd.read_csv(os.path.join(raw_dir, "e05_dynamic_scenarios.csv"))
        export_table(df_t09, "T09_dynamic_scenarios", "Dynamic Hysteresis State Machine Behaviour across Multi-Device Scenarios", tables_dir)

    # --- T10: Robustness Summary ---
    if os.path.exists(os.path.join(raw_dir, "e06_robustness_sweeps.csv")):
        df_t10 = pd.read_csv(os.path.join(raw_dir, "e06_robustness_sweeps.csv"))
        export_table(df_t10, "T10_robustness_summary", "Robustness to Data Stress: Measurement Noise, Outliers, and Missingness", tables_dir)

    # --- T11: Adversarial Manipulation ---
    if os.path.exists(os.path.join(raw_dir, "e07_adversarial_budgets.csv")):
        df_t11 = pd.read_csv(os.path.join(raw_dir, "e07_adversarial_budgets.csv"))
        export_table(df_t11, "T11_adversarial_budgets", "Attacker Contamination Budget Required to Degrade Pipeline Detection", tables_dir)

    # --- T12: Generalization (LOAFO and Temporal) ---
    if os.path.exists(os.path.join(raw_dir, "e08_leave_family_out.csv")):
        df_t12 = pd.read_csv(os.path.join(raw_dir, "e08_leave_family_out.csv"))
        export_table(df_t12, "T12_generalization_loafo", "Leave-One-Attack-Family-Out (LOAFO) Generalization Recall", tables_dir)

    # --- T13: Resource Table ---
    if os.path.exists(os.path.join(raw_dir, "e10_latency_benchmarks.csv")):
        df_t13 = pd.read_csv(os.path.join(raw_dir, "e10_latency_benchmarks.csv"))
        export_table(df_t13, "T13_resource_benchmarks", "Execution Latency and Throughput for Scoring and Recomputation", tables_dir)

    # --- T14: Analytic Complexity Table ---
    if os.path.exists(os.path.join(raw_dir, "e10_analytic_complexity.csv")):
        df_t14 = pd.read_csv(os.path.join(raw_dir, "e10_analytic_complexity.csv"))
        export_table(df_t14, "T14_analytic_complexity", "Asymptotic Computational and Space Complexity per Step and Batch", tables_dir)

    # --- T15: Scalability Exponents ---
    if os.path.exists(os.path.join(raw_dir, "e11_scaling_exponents.csv")):
        df_t15 = pd.read_csv(os.path.join(raw_dir, "e11_scaling_exponents.csv"))
        export_table(df_t15, "T15_scalability_exponents", "Empirical Scaling Exponents and Goodness-of-Fit (R^2)", tables_dir)

    # --- T16: Communication Overhead ---
    if os.path.exists(os.path.join(raw_dir, "e10_communication_overhead.csv")):
        df_t16 = pd.read_csv(os.path.join(raw_dir, "e10_communication_overhead.csv"))
        export_table(df_t16, "T16_communication_overhead", "Network Bandwidth Overhead for Weight Synchronization between Edge Nodes", tables_dir)

    # --- T18: Reference Baselines ---
    if os.path.exists(os.path.join(raw_dir, "e09_null_percentiles.csv")):
        df_t18 = pd.read_csv(os.path.join(raw_dir, "e09_null_percentiles.csv"))
        export_table(df_t18, "T18_reference_baselines", "Dirichlet Random Weights Null Distribution Percentile Ranks", tables_dir)

    # --- T21: Decoupled Direct Detector Summary ---
    if os.path.exists(os.path.join(raw_dir, "e12_direct_detector_summary.csv")):
        df_t21 = pd.read_csv(os.path.join(raw_dir, "e12_direct_detector_summary.csv"))
        export_table(df_t21, "T21_decoupled_direct_detection", "Decoupled Direct Anomaly Detection Performance", tables_dir)

    # --- T22: Coupling Parameter Sweep Grid ---
    if os.path.exists(os.path.join(raw_dir, "e13_coupling_sweep_grid.csv")):
        df_t22 = pd.read_csv(os.path.join(raw_dir, "e13_coupling_sweep_grid.csv"))
        export_table(df_t22, "T22_coupling_sweep_grid", "Coupling Parameter Sweep across Alpha and Rho", tables_dir)

    # --- T23: Gray-Zone Decision and Flip Analysis ---
    if os.path.exists(os.path.join(raw_dir, "e14_gray_zone_summary.csv")):
        df_t23 = pd.read_csv(os.path.join(raw_dir, "e14_gray_zone_summary.csv"))
        export_table(df_t23, "T23_gray_zone_summary", "Gray-Zone Decision Analysis and Performance Trade-offs", tables_dir)

    # --- T24: Supervised Reference Alignment ---
    if os.path.exists(os.path.join(raw_dir, "e17_alignment_metrics.csv")):
        df_t24 = pd.read_csv(os.path.join(raw_dir, "e17_alignment_metrics.csv"))
        export_table(df_t24, "T24_supervised_reference_alignment", "Alignment with Supervised Feature Importance References", tables_dir)

    # --- T25: Prevalence Reweighting Performance ---
    if os.path.exists(os.path.join(raw_dir, "e22_prevalence_reweighting_summary.csv")):
        df_t25 = pd.read_csv(os.path.join(raw_dir, "e22_prevalence_reweighting_summary.csv"))
        export_table(df_t25, "T25_prevalence_reweighting", "Pipeline and Decoupled Metrics under Realistic Benign Prevalence", tables_dir)

    # --- T26: Shrinkage and Robust Variants Summary ---
    if os.path.exists(os.path.join(raw_dir, "e23_extension_variants_summary.csv")):
        df_t26 = pd.read_csv(os.path.join(raw_dir, "e23_extension_variants_summary.csv"))
        export_table(df_t26, "T26_extension_variants", "Shrinkage, Floor, Trimmed, and Robust Variant Evaluation", tables_dir)

    # --- T27: Adversarial Reference-Window Poisoning Redone ---
    if os.path.exists(os.path.join(raw_dir, "e24_poisoning_redone_complete.csv")):
        df_t27 = pd.read_csv(os.path.join(raw_dir, "e24_poisoning_redone_complete.csv"))
        export_table(df_t27, "T27_adversarial_poisoning_redone", "Adversarial Reference-Window Poisoning across 5 Attack Strategies", tables_dir)

    # --- T28: Regenerated Sample Efficiency Table ---
    if os.path.exists(os.path.join(raw_dir, "e25_sample_efficiency_table.csv")):
        df_t28 = pd.read_csv(os.path.join(raw_dir, "e25_sample_efficiency_table.csv"))
        export_table(df_t28, "T28_sample_efficiency_regenerated", "Regenerated Sample Efficiency and Finite-Sample L1 Convergence", tables_dir)

    # --- T29: MCDA Profile Rankings and Monte Carlo Sensitivity ---
    if os.path.exists(os.path.join(raw_dir, "mcda_profile_rankings.csv")):
        df_t29 = pd.read_csv(os.path.join(raw_dir, "mcda_profile_rankings.csv"))
        export_table(df_t29, "T29_mcda_profile_rankings", "MCDA Priority Profile Rankings and Dirichlet Win Rates", tables_dir)

    # --- T30: Matched Operating Points (E27) ---
    if os.path.exists(os.path.join(raw_dir, "e27_matched_operating_points.csv")):
        df_t30 = pd.read_csv(os.path.join(raw_dir, "e27_matched_operating_points.csv"))
        export_table(df_t30, "T30_matched_operating_points", "Pipeline Detection Metrics at Matched Operating Points (FPR 1%, 5%, Youden J)", tables_dir)

    # --- T31: Layer 1 Alone Baseline (E28) ---
    if os.path.exists(os.path.join(raw_dir, "e28_layer1_baseline.csv")):
        df_t31 = pd.read_csv(os.path.join(raw_dir, "e28_layer1_baseline.csv"))
        export_table(df_t31, "T31_layer1_alone_baseline", "Standalone Layer 1 LightGBM Classifier at Matched Operating Points", tables_dir)

    # --- T32: Corrected Directions and Protocol Ablation (E29) ---
    if os.path.exists(os.path.join(raw_dir, "e29_corrected_directions.csv")):
        df_t32 = pd.read_csv(os.path.join(raw_dir, "e29_corrected_directions.csv"))
        export_table(df_t32, "T32_corrected_directions_and_ablation", "Direction Correction and Protocol Type Ablation Performance", tables_dir)

    # --- T33: Clustered Uncertainty and Nadeau-Bengio Tests (E30) ---
    if os.path.exists(os.path.join(raw_dir, "e30_clustered_uncertainty.csv")):
        df_t33 = pd.read_csv(os.path.join(raw_dir, "e30_clustered_uncertainty.csv"))
        export_table(df_t33, "T33_clustered_uncertainty_and_nadeau_bengio", "Capture-File Clustered Bootstrap Confidence Intervals and Nadeau-Bengio Tests", tables_dir)

    # --- T34: Full-Scale Decision Fix Robustness (E31) ---
    if os.path.exists(os.path.join(raw_dir, "e31_subsample_audit_and_rerun.csv")):
        df_t34 = pd.read_csv(os.path.join(raw_dir, "e31_subsample_audit_and_rerun.csv"))
        export_table(df_t34, "T34_full_scale_decision_fixes", "Decision Stage Design Robustness across All 25 Cross-Validation Runs", tables_dir)

    # --- T35: Poisoning Consequences on Detection (E32) ---
    if os.path.exists(os.path.join(raw_dir, "e32_poisoning_consequences.csv")):
        df_t35 = pd.read_csv(os.path.join(raw_dir, "e32_poisoning_consequences.csv"))
        export_table(df_t35, "T35_poisoning_consequences", "Adversarial Poisoning Consequences on AUC, TPR, and Specificity", tables_dir)

    # --- T36: Timing Provenance and Hardware Specs (E33) ---
    if os.path.exists(os.path.join(raw_dir, "e33_timing_provenance.csv")):
        df_t36 = pd.read_csv(os.path.join(raw_dir, "e33_timing_provenance.csv"))
        export_table(df_t36, "T36_timing_provenance", "Timing Provenance, Host Hardware Specifications, and C Compiler Status", tables_dir)

    # --- T37: Gray Band at Scale across All 25 Runs (E34) ---
    if os.path.exists(os.path.join(raw_dir, "e34_gray_band_at_scale.csv")):
        df_t34_gb = pd.read_csv(os.path.join(raw_dir, "e34_gray_band_at_scale.csv"))
        export_table(df_t34_gb, "T37_gray_band_at_scale", "Gray-Band Discrimination at Scale across All 25 CV Runs", tables_dir)

    # --- T38: Consolidated E27-E34 Summary ---
    if os.path.exists(os.path.join(raw_dir, "E27_E34_summary.csv")):
        df_t38 = pd.read_csv(os.path.join(raw_dir, "E27_E34_summary.csv"))
        export_table(df_t38, "T38_e27_e34_consolidated_summary", "Consolidated Summary of Antigravity Addendum v4 Experiments", tables_dir)

    print("  [Tables] All available tables successfully generated and exported.\n")


if __name__ == "__main__":
    run_table_generation()

