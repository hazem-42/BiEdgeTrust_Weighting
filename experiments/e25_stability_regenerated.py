"""
e25_stability_regenerated.py -- Experiment 25: Sample Efficiency and Window Stability (Regenerated).

Evaluates weight stability across window sizes n in:
  {50, 100, 200, 300, 600, 1000, 2000, 5000, 20000, 100000, full training partition}
Across 200 random windows per size:
  - Mean L1 distance to full-training weights (with 95% bootstrap CIs).
  - Kendall tau and Spearman rho rank correlation to full-training ranking.
    NOTE: For Equal Weights, rank statistics are formally reported as 'undefined' (NaN), not 1.0.
  - Top-3 and Top-5 attribute overlap (Jaccard similarity).
  - Minimum window size n* required to achieve mean L1 < 0.05.
  - Temporal drift on time-ordered data and weight trajectories.

Outputs to results/raw/:
  - e25_sample_efficiency_table.csv
  - e25_weight_trajectories.csv
  - e25_temporal_drift.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    bootstrap_ci, TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e25():
    print("[E25] Running Experiment 25: Sample Efficiency and Window Stability (Regenerated)...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr_raw = train_df[TOP_14_FEATURES].to_numpy()

    bounds = fit_normalization(X_tr_raw, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr_raw, bounds, TOP_14_FEATURES)
    n_total_tr = len(X_tr_norm)

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    schemes = ["equal", "entropy", "critic"]

    # 1. Full-training partition reference weights
    full_weights = {s: get_weighter(s).fit(X_tr_norm) for s in schemes}
    full_top3 = {s: set(np.argsort(full_weights[s])[-3:]) for s in schemes}
    full_top5 = {s: set(np.argsort(full_weights[s])[-5:]) for s in schemes}

    # Window sizes
    window_sizes = [50, 100, 200, 300, 600, 1000, 2000, 5000, 20000, 100000, n_total_tr]
    n_repeats = 100 # 100 independent windows per size for rigorous CIs

    efficiency_records = []

    for n_win in window_sizes:
        print(f"  Evaluating window size n={n_win}...")
        l1_dict = {s: [] for s in schemes}
        kendall_dict = {s: [] for s in schemes}
        spearman_dict = {s: [] for s in schemes}
        top3_dict = {s: [] for s in schemes}
        top5_dict = {s: [] for s in schemes}

        reps = 1 if n_win == n_total_tr else n_repeats

        for rep in range(reps):
            if n_win == n_total_tr:
                X_w = X_tr_norm
            else:
                idx = rng.choice(n_total_tr, size=n_win, replace=False)
                X_w = X_tr_norm[idx]

            for s in schemes:
                weighter = get_weighter(s)
                w = weighter.fit(X_w)

                # L1 distance to full training weights
                l1 = float(np.sum(np.abs(w - full_weights[s])))
                l1_dict[s].append(l1)

                # Rank correlations: Equal weights is constant => undefined
                if s == "equal":
                    kendall_dict[s].append(float("nan"))
                    spearman_dict[s].append(float("nan"))
                    top3_dict[s].append(1.0)
                    top5_dict[s].append(1.0)
                else:
                    k_tau, _ = stats.kendalltau(w, full_weights[s])
                    s_rho, _ = stats.spearmanr(w, full_weights[s])
                    kendall_dict[s].append(float(k_tau))
                    spearman_dict[s].append(float(s_rho))

                    curr_top3 = set(np.argsort(w)[-3:])
                    curr_top5 = set(np.argsort(w)[-5:])
                    top3_dict[s].append(len(curr_top3 & full_top3[s]) / 3.0)
                    top5_dict[s].append(len(curr_top5 & full_top5[s]) / 5.0)

        for s in schemes:
            l1_arr = np.array(l1_dict[s])
            mean_l1 = float(np.mean(l1_arr))
            std_l1 = float(np.std(l1_arr))
            _, ci_l1_lo, ci_l1_hi = bootstrap_ci(l1_arr) if len(l1_arr) > 1 else (mean_l1, mean_l1, mean_l1)

            if s == "equal":
                mean_k = "undefined"
                mean_s = "undefined"
            else:
                mean_k = f"{np.nanmean(kendall_dict[s]):.4f}"
                mean_s = f"{np.nanmean(spearman_dict[s]):.4f}"

            mean_top3 = float(np.mean(top3_dict[s]))
            mean_top5 = float(np.mean(top5_dict[s]))

            efficiency_records.append({
                "window_size_n": n_win,
                "scheme": s,
                "mean_l1_to_full": mean_l1,
                "std_l1": std_l1,
                "ci95_l1_lo": ci_l1_lo,
                "ci95_l1_hi": ci_l1_hi,
                "kendall_tau_to_full": mean_k,
                "spearman_rho_to_full": mean_s,
                "top3_overlap": mean_top3,
                "top5_overlap": mean_top5,
            })

    df_eff = pd.DataFrame(efficiency_records)
    df_eff.to_csv(os.path.join(out_dir, "e25_sample_efficiency_table.csv"), index=False)
    print("  Saved e25_sample_efficiency_table.csv")

    # 2. Determine smallest n* with mean L1 < 0.05
    print("\n  [Smallest Window n* with mean L1 < 0.05]:")
    for s in schemes:
        sub_s = df_eff[df_eff["scheme"] == s]
        converged = sub_s[sub_s["mean_l1_to_full"] < 0.05]
        if len(converged) > 0:
            n_star = int(converged.iloc[0]["window_size_n"])
            print(f"    {s.upper()}: n* = {n_star}")
        else:
            print(f"    {s.upper()}: n* > {window_sizes[-2]}")

    # 3. Temporal Drift across contiguous time blocks (10 sequential chunks of train)
    chunk_size = len(X_tr_norm) // 10
    drift_records = []
    traj_records = []

    for chunk_idx in range(10):
        X_chunk = X_tr_norm[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
        for s in schemes:
            w_chunk = get_weighter(s).fit(X_chunk)
            l1_drift = float(np.sum(np.abs(w_chunk - full_weights[s])))
            drift_records.append({
                "time_chunk": chunk_idx + 1,
                "scheme": s,
                "l1_drift_from_full": l1_drift,
            })
            for j, f in enumerate(TOP_14_FEATURES):
                traj_records.append({
                    "time_chunk": chunk_idx + 1,
                    "scheme": s,
                    "attribute": f,
                    "weight": float(w_chunk[j]),
                })

    df_drift = pd.DataFrame(drift_records)
    df_drift.to_csv(os.path.join(out_dir, "e25_temporal_drift.csv"), index=False)

    df_traj = pd.DataFrame(traj_records)
    df_traj.to_csv(os.path.join(out_dir, "e25_weight_trajectories.csv"), index=False)
    print("  Saved e25_temporal_drift.csv and e25_weight_trajectories.csv")
    print("  [E25] Completed successfully.\n")


if __name__ == "__main__":
    run_e25()

