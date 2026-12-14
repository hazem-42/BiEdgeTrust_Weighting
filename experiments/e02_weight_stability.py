"""
e02_weight_stability.py -- Experiment 2: Weight Stability and Sample Efficiency.

Sweeps:
  - Window sizes n in {50, 100, 200, 300, 600, 1000, 2000, 5000, all}.
  - 200 random windows drawn per n from the training partition.
  - Metrics: mean pairwise L1, mean L1 to full data, Kendall tau rank stability,
             top-3 stability, per-attribute std and CV.
  - Temporal drift / volatility over sliding windows.

Outputs to results/raw/:
  - e02_stability_vs_n.csv
  - e02_per_attribute_spread.csv
  - e02_temporal_volatility.csv
  - e02_weight_trajectories.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter, get_streaming_weighter


def run_e02():
    print("[E2] Running Experiment 2: Weight Stability and Sample Efficiency...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load dataset
    _, train_df, _, _ = load_dataset()
    X_train_raw = train_df[TOP_14_FEATURES].to_numpy()

    bounds = fit_normalization(X_train_raw, TOP_14_FEATURES)
    X_train_norm = apply_normalization(X_train_raw, bounds, TOP_14_FEATURES)

    N_train, m = X_train_norm.shape
    schemes = ["entropy", "critic", "equal"]

    # Compute reference ground-truth weights on full training set
    w_full = {}
    top3_full = {}
    for s in schemes:
        weighter = get_weighter(s)
        w_full[s] = weighter.fit(X_train_norm)
        top3_full[s] = set(np.argsort(w_full[s])[-3:])

    # Window size sweep
    window_sizes = [50, 100, 200, 300, 600, 1000, 2000, 5000]
    n_windows = 200
    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    stability_records = []
    spread_records = []

    for n in window_sizes:
        print(f"  Evaluating window size n = {n} ({n_windows} draws)...")
        # Draw 200 random windows of size n
        window_weights = {s: np.zeros((n_windows, m), dtype=np.float64) for s in schemes}

        for w_idx in range(n_windows):
            sample_indices = rng.integers(0, N_train, size=n)
            X_win = X_train_norm[sample_indices]
            for s in schemes:
                weighter = get_weighter(s)
                window_weights[s][w_idx] = weighter.fit(X_win)

        for s in schemes:
            weights_mat = window_weights[s] # shape (200, m)
            w_true = w_full[s]

            # 1. L1 distance to full data weights
            l1_to_full = np.sum(np.abs(weights_mat - w_true), axis=1) # shape (200,)
            mean_l1_full = float(np.mean(l1_to_full))
            std_l1_full = float(np.std(l1_to_full))
            ci_lo_l1_full = float(np.percentile(l1_to_full, 2.5))
            ci_hi_l1_full = float(np.percentile(l1_to_full, 97.5))

            # 2. Mean pairwise L1 distance between windows (sampled 500 pairs)
            idx_pairs_1 = rng.integers(0, n_windows, size=500)
            idx_pairs_2 = rng.integers(0, n_windows, size=500)
            pairwise_l1 = np.sum(np.abs(weights_mat[idx_pairs_1] - weights_mat[idx_pairs_2]), axis=1)
            mean_pairwise_l1 = float(np.mean(pairwise_l1))

            # 3. Mean Kendall tau rank correlation between windows
            kendall_taus = []
            for p in range(200):
                i1, i2 = idx_pairs_1[p], idx_pairs_2[p]
                if s == "equal":
                    tau_val = 1.0
                else:
                    t_val, _ = stats.kendalltau(weights_mat[i1], weights_mat[i2])
                    tau_val = float(t_val) if not np.isnan(t_val) else 1.0
                kendall_taus.append(tau_val)
            mean_kendall_tau = float(np.mean(kendall_taus))

            # 4. Top-3 membership stability
            top3_stabs = []
            full_set = top3_full[s]
            for w_idx in range(n_windows):
                win_top3 = set(np.argsort(weights_mat[w_idx])[-3:])
                overlap = len(win_top3.intersection(full_set)) / 3.0
                top3_stabs.append(overlap)
            mean_top3_stab = float(np.mean(top3_stabs))

            # Record aggregate stability
            stability_records.append({
                "window_size": n,
                "scheme": s,
                "mean_l1_to_full": mean_l1_full,
                "std_l1_to_full": std_l1_full,
                "ci95_lo_l1_to_full": ci_lo_l1_full,
                "ci95_hi_l1_to_full": ci_hi_l1_full,
                "mean_pairwise_l1": mean_pairwise_l1,
                "mean_kendall_tau": mean_kendall_tau,
                "top3_stability": mean_top3_stab,
                "l1_below_005": bool(mean_l1_full < 0.05),
            })

            # Per-attribute spread records for n in {100, 600}
            if n in [100, 600]:
                for j, feat in enumerate(TOP_14_FEATURES):
                    col_w = weights_mat[:, j]
                    spread_records.append({
                        "window_size": n,
                        "scheme": s,
                        "attribute": feat,
                        "mean_weight": float(np.mean(col_w)),
                        "std_weight": float(np.std(col_w)),
                        "ci95_lo": float(np.percentile(col_w, 2.5)),
                        "ci95_hi": float(np.percentile(col_w, 97.5)),
                        "cv": float(np.std(col_w) / np.mean(col_w)) if np.mean(col_w) > 1e-6 else 0.0,
                    })

    # Add n='all'
    for s in schemes:
        stability_records.append({
            "window_size": N_train,
            "scheme": s,
            "mean_l1_to_full": 0.0,
            "std_l1_to_full": 0.0,
            "ci95_lo_l1_to_full": 0.0,
            "ci95_hi_l1_to_full": 0.0,
            "mean_pairwise_l1": 0.0,
            "mean_kendall_tau": 1.0,
            "top3_stability": 1.0,
            "l1_below_005": True,
        })

    df_stab = pd.DataFrame(stability_records)
    df_stab.to_csv(os.path.join(out_dir, "e02_stability_vs_n.csv"), index=False)
    print("  Saved e02_stability_vs_n.csv")

    df_spread = pd.DataFrame(spread_records)
    df_spread.to_csv(os.path.join(out_dir, "e02_per_attribute_spread.csv"), index=False)
    print("  Saved e02_per_attribute_spread.csv")

    # Find smallest n where mean L1 < 0.05
    for s in schemes:
        sub = df_stab[(df_stab["scheme"] == s) & (df_stab["l1_below_005"] == True)]
        min_n = int(sub["window_size"].min()) if len(sub) > 0 else "None"
        print(f"  Smallest n for L1 < 0.05 ({s}): {min_n}")

    # --- Temporal Drift over Sliding Windows ---
    print("  Simulating temporal drift over 1,000 sliding window steps...")
    stream_len = 1600
    win_n = 600
    sub_stream = X_train_norm[:stream_len]

    trajectories = {s: [] for s in schemes}
    volatilities = {s: [] for s in schemes}

    # Initialize streaming weighters
    stream_weighters = {s: get_streaming_weighter(s, m=m, n=win_n) for s in schemes}
    for s in schemes:
        stream_weighters[s].initialize_from_batch(sub_stream[:win_n])

    prev_w = {s: stream_weighters[s].get_weights().copy() for s in schemes}
    for s in schemes:
        trajectories[s].append(prev_w[s].copy())

    # Slide window 1,000 steps
    n_steps = stream_len - win_n
    step_records = []
    for step in range(n_steps):
        t = win_n + step
        x_curr = sub_stream[t]
        for s in schemes:
            stream_weighters[s].push(x_curr)
            w_curr = stream_weighters[s].get_weights()
            trajectories[s].append(w_curr.copy())
            abs_change = float(np.sum(np.abs(w_curr - prev_w[s])))
            volatilities[s].append(abs_change)
            prev_w[s] = w_curr.copy()

    volatility_summary = []
    for s in schemes:
        v_arr = np.array(volatilities[s])
        volatility_summary.append({
            "scheme": s,
            "mean_weight_volatility_per_step": float(np.mean(v_arr)),
            "std_weight_volatility": float(np.std(v_arr)),
            "max_step_volatility": float(np.max(v_arr)),
            "p95_step_volatility": float(np.percentile(v_arr, 95)),
        })
    df_vol = pd.DataFrame(volatility_summary)
    df_vol.to_csv(os.path.join(out_dir, "e02_temporal_volatility.csv"), index=False)
    print("  Saved e02_temporal_volatility.csv")

    # Save trajectories sample (every 10 steps)
    traj_records = []
    for step_idx in range(0, n_steps + 1, 10):
        for s in schemes:
            w_vec = trajectories[s][step_idx]
            for j, feat in enumerate(TOP_14_FEATURES):
                traj_records.append({
                    "step": step_idx,
                    "scheme": s,
                    "attribute": feat,
                    "weight": float(w_vec[j]),
                })
    df_traj = pd.DataFrame(traj_records)
    df_traj.to_csv(os.path.join(out_dir, "e02_weight_trajectories.csv"), index=False)
    print("  Saved e02_weight_trajectories.csv")
    print("  [E2] Completed successfully.\n")


if __name__ == "__main__":
    run_e02()

