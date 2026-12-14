"""
Phase P10: Multi-Criteria Decision Analysis (MCDA), Pareto Dominance, and Borda Ranking Redone.
Incorporates:
  1. Pipeline Criteria (e03) vs Decoupled Criteria (e12).
  2. Linear Min-Max and Vector Normalization (TOPSIS-style).
  3. Pareto Dominance Analysis across all criteria.
  4. Borda Count Ranking.
  5. Monte Carlo Dirichlet Sensitivity Analysis (10,000 draws).
  6. Zero em-dashes and zero en-dashes.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from experiments.common import ROOT_DIR

def run_mcda_redone():
    print("[MCDA Redone] Running Multi-Criteria Decision and Pareto Dominance Analysis...")
    raw_dir = os.path.join(ROOT_DIR, "results", "raw")
    tables_dir = os.path.join(ROOT_DIR, "results", "tables")
    os.makedirs(tables_dir, exist_ok=True)

    schemes = ["equal", "entropy", "critic"]

    # 1. Load data sources
    df_p2 = pd.read_csv(os.path.join(raw_dir, "e03_headline_detection_group_aware.csv"))
    df_e12 = pd.read_csv(os.path.join(raw_dir, "e12_direct_detector_summary.csv"))
    df_lat = pd.read_csv(os.path.join(raw_dir, "e10_latency_benchmarks_redone.csv"))
    df_mem = pd.read_csv(os.path.join(raw_dir, "e10_memory_state_redone.csv"))
    df_poi = pd.read_csv(os.path.join(raw_dir, "e24_poisoning_redone_complete.csv"))
    df_stab = pd.read_csv(os.path.join(raw_dir, "e25_sample_efficiency_table.csv"))

    # Extract criteria dictionary
    # Criterion: (direction: 'benefit' or 'cost', category, {scheme: value})
    criteria = {}

    # Category 1: Pipeline Performance (e03)
    for m, name, d in [("balanced_accuracy", "Pipeline_Bal_Acc", "benefit"),
                       ("specificity", "Pipeline_Specificity", "benefit"),
                       ("mcc", "Pipeline_MCC", "benefit"),
                       ("f1", "Pipeline_F1", "benefit")]:
        vals = {}
        for s in schemes:
            vals[s] = float(df_p2[df_p2["scheme"] == s][m].mean())
        criteria[name] = {"direction": d, "category": "Pipeline_Performance", "values": vals}

    # Category 2: Decoupled Direct Performance (e12)
    for m, name, d in [("roc_auc", "Decoupled_ROC_AUC", "benefit"),
                       ("tpr_at_fpr_1pct", "Decoupled_TPR_1pct_FPR", "benefit"),
                       ("balanced_accuracy", "Decoupled_Bal_Acc", "benefit")]:
        vals = {}
        for s in schemes:
            vals[s] = float(df_e12[(df_e12["scheme"] == s) & (df_e12["metric"] == m)]["mean"].values[0])
        criteria[name] = {"direction": d, "category": "Decoupled_Performance", "values": vals}

    # Category 3: Resource Efficiency (e10)
    # Recomputation latency at n=600 (cost)
    lat_vals = {}
    for s in schemes:
        lat_vals[s] = float(df_lat[(df_lat["operation"] == "Batch_Recomputation_n600") & (df_lat["scheme"] == s)]["mean"].values[0])
    criteria["Batch_Recomp_Latency_us"] = {"direction": "cost", "category": "Resource_Efficiency", "values": lat_vals}

    # Memory state bytes Float32 exact window (cost)
    mem_vals = {}
    for s in schemes:
        row = df_mem[(df_mem["scheme"] == s) & (df_mem["precision"] == "float32")]
        if not row.empty:
            mem_vals[s] = float(row["state_bytes"].values[0])
        else:
            mem_vals[s] = 0.0
    criteria["Memory_State_Bytes"] = {"direction": "cost", "category": "Resource_Efficiency", "values": mem_vals}

    # Category 4: Stability & Sample Efficiency (e25)
    # Mean L1 distance at n=600 (cost)
    l1_vals = {}
    for s in schemes:
        l1_vals[s] = float(df_stab[(df_stab["window_size_n"] == 600) & (df_stab["scheme"] == s)]["mean_l1_to_full"].values[0])
    criteria["Sample_Efficiency_L1_n600"] = {"direction": "cost", "category": "Stability", "values": l1_vals}

    # Category 5: Adversarial Poisoning Invariance (e24)
    # Weight shift under WhiteBox optimizer at attacker_fraction_f=0.10 (cost)
    poi_vals = {}
    for s in schemes:
        sub = df_poi[(df_poi["strategy"] == "WhiteBox_Optimization") & (df_poi["attacker_fraction_f"] == 0.10) & (df_poi["scheme"] == s)]
        poi_vals[s] = float(sub["weight_shift_l1"].values[0])
    criteria["Poisoning_L1_Shift_f010"] = {"direction": "cost", "category": "Adversarial_Resistance", "values": poi_vals}

    crit_names = list(criteria.keys())
    m_crit = len(crit_names)

    # 2. Build Raw Decision Matrix
    raw_matrix = np.zeros((3, m_crit))
    for j, cname in enumerate(crit_names):
        for i, s in enumerate(schemes):
            raw_matrix[i, j] = criteria[cname]["values"][s]

    df_raw_matrix = pd.DataFrame(raw_matrix, index=schemes, columns=crit_names)
    df_raw_matrix.to_csv(os.path.join(raw_dir, "mcda_raw_criteria_matrix.csv"))

    # 3. Normalization Schemes
    # Linear Min-Max:
    # Benefit: (x - min) / (max - min)
    # Cost: (max - x) / (max - min)
    norm_minmax = np.zeros((3, m_crit))
    for j, cname in enumerate(crit_names):
        col = raw_matrix[:, j]
        d = criteria[cname]["direction"]
        c_min, c_max = np.min(col), np.max(col)
        diff = c_max - c_min
        if diff == 0:
            norm_minmax[:, j] = 1.0
        else:
            if d == "benefit":
                norm_minmax[:, j] = (col - c_min) / diff
            else:
                norm_minmax[:, j] = (c_max - col) / diff

    # Vector Normalization:
    # r_ij = x_ij / sqrt(sum_k x_kj^2)
    # Benefit: r_ij
    # Cost: 1 - r_ij (or inverted before norm)
    norm_vector = np.zeros((3, m_crit))
    for j, cname in enumerate(crit_names):
        col = raw_matrix[:, j]
        d = criteria[cname]["direction"]
        sq_sum = np.sqrt(np.sum(col**2))
        if sq_sum == 0:
            norm_vector[:, j] = 1.0 / np.sqrt(3)
        else:
            r = col / sq_sum
            if d == "benefit":
                norm_vector[:, j] = r
            else:
                norm_vector[:, j] = 1.0 - r
    # Rescale vector norm to sum to 1 per column for fair weighting
    norm_vector = norm_vector / np.sum(norm_vector, axis=0, keepdims=True)

    # 4. Pareto Dominance Analysis
    pareto_records = []
    for i, s1 in enumerate(schemes):
        for k, s2 in enumerate(schemes):
            if i == k:
                continue
            # s1 dominates s2 if for all criteria, s1 is at least as good as s2, and strictly better in at least one
            better_count = 0
            worse_count = 0
            equal_count = 0
            for j, cname in enumerate(crit_names):
                v1 = raw_matrix[i, j]
                v2 = raw_matrix[k, j]
                d = criteria[cname]["direction"]
                if d == "benefit":
                    if v1 > v2 + 1e-9:
                        better_count += 1
                    elif v1 < v2 - 1e-9:
                        worse_count += 1
                    else:
                        equal_count += 1
                else: # cost
                    if v1 < v2 - 1e-9:
                        better_count += 1
                    elif v1 > v2 + 1e-9:
                        worse_count += 1
                    else:
                        equal_count += 1
            dominates = (better_count > 0) and (worse_count == 0)
            pareto_records.append({
                "candidate": s1,
                "opponent": s2,
                "better_criteria_count": better_count,
                "worse_criteria_count": worse_count,
                "equal_criteria_count": equal_count,
                "dominates": dominates,
            })
    df_pareto = pd.DataFrame(pareto_records)
    df_pareto.to_csv(os.path.join(raw_dir, "mcda_pareto_dominance.csv"), index=False)

    # 5. Borda Count Ranking
    borda_points = {s: 0 for s in schemes}
    borda_breakdown = []
    for j, cname in enumerate(crit_names):
        col = raw_matrix[:, j]
        d = criteria[cname]["direction"]
        # Rank: highest is best for benefit, lowest is best for cost
        if d == "benefit":
            order = np.argsort(-col)
        else:
            order = np.argsort(col)
        # 1st gets 2 points, 2nd gets 1 point, 3rd gets 0 points
        pts = {schemes[order[0]]: 2, schemes[order[1]]: 1, schemes[order[2]]: 0}
        for s in schemes:
            borda_points[s] += pts[s]
        borda_breakdown.append({
            "criterion": cname,
            "category": criteria[cname]["category"],
            "rank_1st": schemes[order[0]],
            "rank_2nd": schemes[order[1]],
            "rank_3rd": schemes[order[2]],
        })
    df_borda = pd.DataFrame(borda_breakdown)
    df_borda.to_csv(os.path.join(raw_dir, "mcda_borda_breakdown.csv"), index=False)

    # 6. Profile Weights & Monte Carlo Dirichlet Sensitivity Analysis
    profiles = {
        "Balanced_All_Criteria": np.ones(m_crit) / m_crit,
        "Security_Pipeline_Focused": np.array([0.20, 0.20, 0.20, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.025, 0.025]),
        "Decoupled_Detector_Focused": np.array([0.05, 0.05, 0.05, 0.05, 0.30, 0.30, 0.10, 0.025, 0.025, 0.025, 0.025]),
        "Resource_and_Stability_Focused": np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.25, 0.20, 0.15, 0.05]),
    }
    # Ensure profile weights sum to 1
    for p in profiles:
        profiles[p] = profiles[p] / np.sum(profiles[p])

    profile_scores = []
    for p_name, w_vec in profiles.items():
        score_mm = norm_minmax @ w_vec
        score_vec = norm_vector @ w_vec
        for i, s in enumerate(schemes):
            profile_scores.append({
                "profile": p_name,
                "scheme": s,
                "score_minmax": float(score_mm[i]),
                "score_vector_norm": float(score_vec[i]),
                "rank_minmax": int(np.argsort(-score_mm).tolist().index(i) + 1),
                "rank_vector_norm": int(np.argsort(-score_vec).tolist().index(i) + 1),
            })
    df_prof = pd.DataFrame(profile_scores)
    df_prof.to_csv(os.path.join(raw_dir, "mcda_profile_rankings.csv"), index=False)

    # Monte Carlo Dirichlet 10,000 draws
    rng = np.random.default_rng(2026)
    n_sims = 10000
    dirichlet_weights = rng.dirichlet(np.ones(m_crit), size=n_sims)

    # Min-Max MC
    scores_mm = dirichlet_weights @ norm_minmax.T # (10000, 3)
    winners_mm = np.argmax(scores_mm, axis=1)
    ranks_mm = np.argsort(-scores_mm, axis=1) # col 0 is 1st, col 1 is 2nd, col 2 is 3rd

    # Vector Norm MC
    scores_vn = dirichlet_weights @ norm_vector.T
    winners_vn = np.argmax(scores_vn, axis=1)

    mc_summary = []
    for i, s in enumerate(schemes):
        win_rate_mm = float(np.mean(winners_mm == i))
        win_rate_vn = float(np.mean(winners_vn == i))
        p_rank1 = float(np.mean(ranks_mm[:, 0] == i))
        p_rank2 = float(np.mean(ranks_mm[:, 1] == i))
        p_rank3 = float(np.mean(ranks_mm[:, 2] == i))
        mc_summary.append({
            "scheme": s,
            "borda_points": borda_points[s],
            "win_rate_minmax": win_rate_mm,
            "win_rate_vector_norm": win_rate_vn,
            "prob_rank_1st": p_rank1,
            "prob_rank_2nd": p_rank2,
            "prob_rank_3rd": p_rank3,
        })
    df_mc = pd.DataFrame(mc_summary)
    df_mc.to_csv(os.path.join(raw_dir, "mcda_monte_carlo_sensitivity.csv"), index=False)

    print("  Saved mcda_raw_criteria_matrix.csv, mcda_pareto_dominance.csv, mcda_borda_breakdown.csv,")
    print("        mcda_profile_rankings.csv, and mcda_monte_carlo_sensitivity.csv.")
    print("  Borda Totals:", borda_points)
    print("  Dirichlet Win Rates (Min-Max):", {schemes[i]: float(np.mean(winners_mm == i)) for i in range(3)})
    print("  Dirichlet Win Rates (Vector):", {schemes[i]: float(np.mean(winners_vn == i)) for i in range(3)})
    print("[MCDA Redone] Completed successfully.")

if __name__ == "__main__":
    run_mcda_redone()
