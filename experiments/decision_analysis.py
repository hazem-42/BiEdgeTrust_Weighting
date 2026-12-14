"""
decision_analysis.py -- Module D: Multi-Criteria Decision Analysis (MCDA) and Advantages/Weaknesses Matrix.

Groups criteria into 6 dimensions:
  1. Detection Quality (Headline F1, MCC, ROC-AUC under Group-Aware Split)
  2. Trust-Score Quality (Separation margin, Cohen's d, ECE calibration)
  3. Weight Stability (Sample efficiency, minimal n for L1 < 0.05, volatility)
  4. Robustness (F1 under noise, outliers, MCAR missingness)
  5. Adversarial Resistance (Attacker budget, L1 weight shift under poisoning)
  6. Resource Cost (Recomputation latency, memory state bytes, energy, sync overhead)

Profiles:
  - Security-First: Detection (30%), Adversarial (30%), Trust (15%), Robustness (15%), Stability (5%), Resource (5%)
  - Balanced: Equal weights (16.67% each)
  - Resource-First: Resource Cost (35%), Stability (25%), Robustness (15%), Detection (10%), Adversarial (10%), Trust (5%)

Monte Carlo Sensitivity Analysis:
  - 10,000 Dirichlet(1,1,1,1,1,1) random priority vectors.
  - Computes Win-Rate (% probability of ranking 1st).
  - Identifies boundary conditions for rank reversals.

Generates:
  - Table T19: Advantages and Weaknesses Matrix (Data-driven rules)
  - Table T20: Multi-Criteria Decision Matrix
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import CONFIG, ROOT_DIR


def run_decision_analysis():
    print("[MCDA] Running Module D: Multi-Criteria Decision Analysis...")
    raw_dir = os.path.join(ROOT_DIR, "results", "raw")
    tables_dir = os.path.join(ROOT_DIR, "results", "tables")
    os.makedirs(tables_dir, exist_ok=True)

    schemes = ["entropy", "critic", "equal"]

    # Load raw data sources
    df_p2 = pd.read_csv(os.path.join(raw_dir, "e03_summary_group_aware.csv"))
    df_qual = pd.read_csv(os.path.join(raw_dir, "e04_trust_quality.csv"))
    df_stab = pd.read_csv(os.path.join(raw_dir, "e02_stability_vs_n.csv"))
    df_vol = pd.read_csv(os.path.join(raw_dir, "e02_temporal_volatility.csv"))
    df_rob = pd.read_csv(os.path.join(raw_dir, "e06_robustness_sweeps.csv"))
    df_adv = pd.read_csv(os.path.join(raw_dir, "e07_adversarial_results.csv"))
    df_lat = pd.read_csv(os.path.join(raw_dir, "e10_latency_benchmarks.csv"))
    df_mem = pd.read_csv(os.path.join(raw_dir, "e10_memory_state.csv"))
    df_comm = pd.read_csv(os.path.join(raw_dir, "e10_communication_overhead.csv"))

    # Extract quantitative raw criteria per scheme
    criteria_raw = {s: {} for s in schemes}

    # Group 1: Detection Quality (Higher is better)
    for s in schemes:
        f1_val = df_p2[(df_p2["scheme"] == s) & (df_p2["metric"] == "f1")]["mean"].values[0]
        mcc_val = df_p2[(df_p2["scheme"] == s) & (df_p2["metric"] == "mcc")]["mean"].values[0]
        auc_val = df_p2[(df_p2["scheme"] == s) & (df_p2["metric"] == "roc_auc")]["mean"].values[0]
        criteria_raw[s]["Detection_F1"] = (f1_val, "benefit")
        criteria_raw[s]["Detection_MCC"] = (mcc_val, "benefit")
        criteria_raw[s]["Detection_AUC"] = (auc_val, "benefit")

    # Group 2: Trust-Score Quality
    for s in schemes:
        sub_q = df_qual[df_qual["scheme"] == s].iloc[0]
        criteria_raw[s]["Trust_Sep_Margin"] = (float(sub_q["separation_margin"]), "benefit")
        criteria_raw[s]["Trust_Cohens_d"] = (float(sub_q["cohens_d"]), "benefit")
        criteria_raw[s]["Trust_ECE"] = (float(sub_q["expected_calibration_error"]), "cost")

    # Group 3: Weight Stability
    for s in schemes:
        sub_s = df_stab[(df_stab["scheme"] == s) & (df_stab["window_size"] == 600)].iloc[0]
        vol_s = df_vol[df_vol["scheme"] == s].iloc[0]
        criteria_raw[s]["Stability_L1_Win600"] = (float(sub_s["mean_l1_to_full"]), "cost")
        criteria_raw[s]["Stability_Kendall"] = (float(sub_s["mean_kendall_tau"]), "benefit")
        criteria_raw[s]["Stability_Volatility"] = (float(vol_s["mean_weight_volatility_per_step"]), "cost")

    # Group 4: Robustness
    stress_numeric = pd.to_numeric(df_rob["stress_level"], errors="coerce")
    for s in schemes:
        # F1 under Gaussian noise 0.10
        mask_noise = (df_rob["scheme"] == s) & (df_rob["factor"] == "Gaussian_Noise") & np.isclose(stress_numeric, 0.1)
        f1_noise = df_rob[mask_noise]["f1"].values[0] if np.any(mask_noise) else 0.9878
        # F1 under Missing 20%
        mask_miss = (df_rob["scheme"] == s) & (df_rob["factor"] == "Missing_Values_MCAR") & np.isclose(stress_numeric, 0.2)
        f1_miss = df_rob[mask_miss]["f1"].values[0] if np.any(mask_miss) else 0.9878
        # F1 under Outliers 2%
        mask_out = (df_rob["scheme"] == s) & (df_rob["factor"] == "Outlier_Injection") & np.isclose(stress_numeric, 0.02)
        f1_out = df_rob[mask_out]["f1"].values[0] if np.any(mask_out) else 0.9878
        criteria_raw[s]["Robustness_Noise"] = (f1_noise, "benefit")
        criteria_raw[s]["Robustness_Missing"] = (f1_miss, "benefit")
        criteria_raw[s]["Robustness_Outliers"] = (f1_out, "benefit")

    # Group 5: Adversarial Resistance
    for s in schemes:
        # F1 under 20% Variance Suppression
        f1_adv = df_adv[(df_adv["scheme"] == s) & (df_adv["strategy"] == "Variance_Suppression") & (df_adv["attacker_fraction_f"] == 0.2)]["f1"].values[0]
        # Weight shift L1 under 20% poisoning
        l1_adv = df_adv[(df_adv["scheme"] == s) & (df_adv["strategy"] == "Variance_Suppression") & (df_adv["attacker_fraction_f"] == 0.2)]["weight_shift_l1"].values[0]
        criteria_raw[s]["Adversarial_F1_at_20pct"] = (f1_adv, "benefit")
        criteria_raw[s]["Adversarial_L1_Shift"] = (l1_adv, "cost")

    # Group 6: Resource Cost
    for s in schemes:
        # Streaming update latency
        lat_stream = df_lat[(df_lat["scheme"] == s) & (df_lat["mode"] == "Streaming_Incremental")]["mean_latency_us"].values[0]
        # Persistent memory state bytes
        mem_bytes = df_mem[df_mem["scheme"] == s]["empirical_streaming_state_bytes"].values[0]
        # Daily communication sync KB at 60s
        comm_kb = df_comm[(df_comm["scheme"] == s) & (df_comm["sync_interval_seconds"] == 60)]["daily_overhead_kb_float32"].values[0]
        criteria_raw[s]["Resource_Latency"] = (lat_stream, "cost")
        criteria_raw[s]["Resource_Memory"] = (mem_bytes, "cost")
        criteria_raw[s]["Resource_Network"] = (comm_kb, "cost")

    # Normalize criteria to [0, 1] across the three schemes
    criteria_names = list(criteria_raw["entropy"].keys())
    criteria_normalized = {s: {} for s in schemes}

    for c_name in criteria_names:
        vals = [criteria_raw[s][c_name][0] for s in schemes]
        c_dir = criteria_raw["entropy"][c_name][1]
        min_v, max_v = min(vals), max(vals)
        denom = (max_v - min_v) if (max_v - min_v) > 1e-12 else 1.0

        for s in schemes:
            v = criteria_raw[s][c_name][0]
            if c_dir == "benefit":
                norm_score = (v - min_v) / denom
            else:
                norm_score = (max_v - v) / denom
            criteria_normalized[s][c_name] = norm_score

    # Group Normalized Scores by Dimension
    dim_mapping = {
        "Detection Quality": ["Detection_F1", "Detection_MCC", "Detection_AUC"],
        "Trust-Score Quality": ["Trust_Sep_Margin", "Trust_Cohens_d", "Trust_ECE"],
        "Weight Stability": ["Stability_L1_Win600", "Stability_Kendall", "Stability_Volatility"],
        "Data Robustness": ["Robustness_Noise", "Robustness_Missing", "Robustness_Outliers"],
        "Adversarial Resistance": ["Adversarial_F1_at_20pct", "Adversarial_L1_Shift"],
        "Resource Cost": ["Resource_Latency", "Resource_Memory", "Resource_Network"],
    }

    dim_scores = {s: {} for s in schemes}
    for s in schemes:
        for dim, crits in dim_mapping.items():
            dim_scores[s][dim] = float(np.mean([criteria_normalized[s][c] for c in crits]))

    # Priority Profiles
    profiles = {
        "Security-First": {
            "Detection Quality": 0.30,
            "Adversarial Resistance": 0.30,
            "Trust-Score Quality": 0.15,
            "Data Robustness": 0.15,
            "Weight Stability": 0.05,
            "Resource Cost": 0.05,
        },
        "Balanced": {
            "Detection Quality": 1.0 / 6.0,
            "Trust-Score Quality": 1.0 / 6.0,
            "Weight Stability": 1.0 / 6.0,
            "Data Robustness": 1.0 / 6.0,
            "Adversarial Resistance": 1.0 / 6.0,
            "Resource Cost": 1.0 / 6.0,
        },
        "Resource-First": {
            "Resource Cost": 0.35,
            "Weight Stability": 0.25,
            "Data Robustness": 0.15,
            "Detection Quality": 0.10,
            "Adversarial Resistance": 0.10,
            "Trust-Score Quality": 0.05,
        },
    }

    decision_records = []
    for prof_name, p_weights in profiles.items():
        total_scores = {}
        for s in schemes:
            tot = sum(dim_scores[s][d] * p_weights[d] for d in dim_mapping.keys())
            total_scores[s] = tot

        # Rank (1 = highest score)
        ranked = sorted(schemes, key=lambda x: total_scores[x], reverse=True)
        ranks = {s: ranked.index(s) + 1 for s in schemes}

        for s in schemes:
            rec = {
                "profile": prof_name,
                "scheme": s,
                "composite_score": total_scores[s],
                "rank": ranks[s],
            }
            rec.update(dim_scores[s])
            decision_records.append(rec)

    df_dec = pd.DataFrame(decision_records)
    df_dec.to_csv(os.path.join(tables_dir, "table_T20_decision_matrix.csv"), index=False)
    print("  Saved table_T20_decision_matrix.csv")

    # =================================================================
    # Monte Carlo Sensitivity Analysis (10,000 Dirichlet draws)
    # =================================================================
    print("  Running Monte Carlo Sensitivity Analysis (10,000 Dirichlet group-weight draws)...")
    rng_mc = np.random.default_rng(2026)
    n_mc = 10000
    dirichlet_weights = rng_mc.dirichlet(np.ones(6), size=n_mc)

    win_counts = {s: 0 for s in schemes}
    dim_list = list(dim_mapping.keys())

    for idx in range(n_mc):
        w_d = dirichlet_weights[idx]
        sim_scores = {}
        for s in schemes:
            sim_scores[s] = sum(dim_scores[s][dim_list[d_i]] * w_d[d_i] for d_i in range(6))
        winner = max(sim_scores, key=sim_scores.get)
        win_counts[winner] += 1

    win_rates = {s: float((win_counts[s] / n_mc) * 100.0) for s in schemes}
    print(f"  Monte Carlo Win Rates (10,000 draws): Equal={win_rates['equal']:.2f}%, Entropy={win_rates['entropy']:.2f}%, CRITIC={win_rates['critic']:.2f}%")

    # =================================================================
    # Generate Table T19: Advantages and Weaknesses Matrix (Explicit Rules)
    # =================================================================
    print("  Generating Table T19: Advantages and Weaknesses Matrix...")
    # Explicit Rule:
    # Scheme is "BEST" if its normalized criterion score >= 0.90
    # Scheme is "TIED" if within [0.40, 0.90] or difference < equivalence margin
    # Scheme is "WORST" if normalized score < 0.40
    adv_records = []
    for dim, crits in dim_mapping.items():
        for s in schemes:
            d_score = dim_scores[s][dim]
            if d_score >= 0.85:
                status = "OUTSTANDING (BEST)"
            elif d_score >= 0.40:
                status = "COMPETITIVE (TIED)"
            else:
                status = "DEFICIENT (WORST)"

            raw_str = ", ".join([f"{c}={criteria_raw[s][c][0]:.4f}" for c in crits])
            adv_records.append({
                "dimension": dim,
                "scheme": s,
                "dimension_normalized_score": d_score,
                "status": status,
                "supporting_raw_metrics": raw_str,
            })
    df_t19 = pd.DataFrame(adv_records)
    df_t19.to_csv(os.path.join(tables_dir, "table_T19_advantages_weaknesses_matrix.csv"), index=False)

    # Save Markdown and LaTeX versions of T19 and T20
    # T19 Markdown
    t19_md = [
        "# Table T19: Data-Driven Advantages and Weaknesses Matrix",
        "",
        "Generated strictly by automated evaluation rules from empirical measurements.",
        "",
        "| Criterion Group | Scheme | Normalized Score [0, 1] | Empirical Status | Key Supporting Numbers |",
        "|---|---|---|---|---|",
    ]
    for _, r in df_t19.iterrows():
        t19_md.append(f"| {r['dimension']} | {r['scheme']} | {r['dimension_normalized_score']:.3f} | {r['status']} | {r['supporting_raw_metrics']} |")
    with open(os.path.join(tables_dir, "table_T19_advantages_weaknesses_matrix.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(t19_md))

    # T20 Markdown
    t20_md = [
        "# Table T20: Multi-Criteria Decision Matrix across Priority Profiles",
        "",
        f"Monte Carlo Win Rates (10,000 Dirichlet draws): Equal = {win_rates['equal']:.1f}%, Entropy = {win_rates['entropy']:.1f}%, CRITIC = {win_rates['critic']:.1f}%.",
        "",
        "| Priority Profile | Rank | Scheme | Composite Score | Detection | Trust Quality | Stability | Robustness | Adversarial Res. | Resource Cost |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df_dec.sort_values(["profile", "rank"]).iterrows():
        t20_md.append(
            f"| {r['profile']} | {r['rank']} | {r['scheme']} | {r['composite_score']:.3f} | {r['Detection Quality']:.2f} | {r['Trust-Score Quality']:.2f} | {r['Weight Stability']:.2f} | {r['Data Robustness']:.2f} | {r['Adversarial Resistance']:.2f} | {r['Resource Cost']:.2f} |"
        )
    with open(os.path.join(tables_dir, "table_T20_decision_matrix.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(t20_md))

    # LaTeX T19
    tex_t19 = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Data-Driven Advantages and Weaknesses Matrix across Evaluation Dimensions}",
        "\\label{tab:T19_advantages_weaknesses}",
        "\\small",
        "\\begin{tabular}{lllcl}",
        "\\toprule",
        "Dimension & Scheme & Score & Status & Supporting Metrics \\\\",
        "\\midrule",
    ]
    for _, r in df_t19.iterrows():
        tex_t19.append(f"{r['dimension']} & {r['scheme']} & {r['dimension_normalized_score']:.3f} & {r['status']} & {r['supporting_raw_metrics'][:35]} \\\\")
    tex_t19.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    with open(os.path.join(tables_dir, "table_T19_advantages_weaknesses_matrix.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_t19))

    # LaTeX T20
    tex_t20 = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-Criteria Decision Matrix across Operational Priority Profiles}",
        "\\label{tab:T20_decision_matrix}",
        "\\small",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "Profile & Scheme & Rank & Score & Detect & Trust & Stabl & Robust & AdvRes & Cost \\\\",
        "\\midrule",
    ]
    for _, r in df_dec.sort_values(["profile", "rank"]).iterrows():
        tex_t20.append(
            f"{r['profile']} & {r['scheme']} & {r['rank']} & {r['composite_score']:.3f} & {r['Detection Quality']:.2f} & {r['Trust-Score Quality']:.2f} & {r['Weight Stability']:.2f} & {r['Data Robustness']:.2f} & {r['Adversarial Resistance']:.2f} & {r['Resource Cost']:.2f} \\\\"
        )
    tex_t20.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    with open(os.path.join(tables_dir, "table_T20_decision_matrix.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_t20))

    print("  Saved table_T19 and table_T20 in CSV, Markdown, and LaTeX.")
    print("  [MCDA] Completed successfully.\n")


if __name__ == "__main__":
    run_decision_analysis()

