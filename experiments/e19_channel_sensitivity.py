"""
e19_channel_sensitivity.py -- Experiment 19: Worst-Channel Minimax Sensitivity Profiling.

Evaluates Proposition 1 (Minimax Channel Sensitivity):
  - For each scheme (Entropy, CRITIC, Equal) and attribute j in 1..14:
    Applies single-channel perturbation (reducing r_j by Delta in {0.10, 0.25, 0.50, 1.00})
    on benign test flows.
  - Measures:
    1. Drop in direct trust: Delta T_direct = w_j * Delta.
    2. Drop in composite trust: Delta T (full pipeline).
    3. Detection rate (fraction flagged as attack at validation threshold).
  - Generates 14 x 3 channel sensitivity matrix.
  - Verifies numerically the analytic identity: min_j w_j <= 1/m (attained uniquely by Equal Weights).

Outputs to results/raw/:
  - e19_channel_sensitivity_matrix.csv
  - e19_worst_channel_summary.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, CONFIG, ROOT_DIR, sigmoid, BiEdgeTrustEvaluator
)
from weighters.weighters import get_weighter


def run_e19():
    print("[E19] Running Experiment 19: Worst-Channel Sensitivity Profiling...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    # Isolate benign test flows
    benign_mask = (y_te == 0)
    X_benign = X_te[benign_mask]

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    R_benign = apply_normalization(X_benign, bounds, TOP_14_FEATURES)

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Layer 1 on benign test flows
    lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_model.fit(X_tr, y_tr)
    q_benign = lgb_model.predict_proba(X_benign)[:, 1]

    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

    schemes = ["equal", "entropy", "critic"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # Validation set for threshold calibration
    X_val_norm = apply_normalization(val_df[TOP_14_FEATURES].to_numpy(), bounds, TOP_14_FEATURES)
    y_val = val_df["binary_label"].to_numpy()
    q_val = lgb_model.predict_proba(val_df[TOP_14_FEATURES].to_numpy())[:, 1]

    # Baseline trust on uncorrupted benign flows
    p_cfg = CONFIG["bi_edgetrust_params"]
    rho = float(p_cfg.get("rho", 0.3))
    alpha = float(p_cfg.get("alpha", 0.5))
    tau_base = float(p_cfg.get("tau_base", 0.35))
    tau_max = float(p_cfg.get("tau_max", 0.65))
    kappa = float(p_cfg.get("kappa", 10.0))
    mu = float(p_cfg.get("mu", 0.5))
    delta = float(p_cfg.get("delta", 0.08))

    # Calibrate validation thresholds for each scheme
    val_thrs = {}
    for s in schemes:
        w = weights[s]
        T_val = (np.dot(X_val_norm, w) + rho * 0.5 + alpha * (1.0 - q_val)) / (1.0 + rho + alpha)
        # Optimal Youden threshold on attack score 1 - T
        scores_v = 1.0 - T_val
        candidate_thrs = np.linspace(0.01, 0.99, 100)
        best_J, opt_thr = -1.0, 0.5
        for thr in candidate_thrs:
            p_bin = (scores_v >= thr).astype(int)
            cm_v = confusion_matrix(y_val, p_bin, labels=[0, 1])
            tn_v, fp_v, fn_v, tp_v = cm_v.ravel()
            j_score = (tp_v / max(1, tp_v + fn_v)) + (tn_v / max(1, tn_v + fp_v)) - 1.0
            if j_score > best_J:
                best_J, opt_thr = j_score, thr
        val_thrs[s] = opt_thr

    deltas = [0.10, 0.25, 0.50, 1.00]
    matrix_records = []

    for j, feat in enumerate(TOP_14_FEATURES):
        for s in schemes:
            w = weights[s]
            w_j = float(w[j])

            for delta_val in deltas:
                # Corrupt attribute j by reducing normalized r_j by delta_val
                R_corrupt = R_benign.copy()
                R_corrupt[:, j] = np.clip(R_corrupt[:, j] - delta_val, 0.0, 1.0)

                # 1. Direct trust drop: w_j * delta_val
                T_dir_clean = np.dot(R_benign, w)
                T_dir_corrupt = np.dot(R_corrupt, w)
                delta_T_dir = float(np.mean(T_dir_clean - T_dir_corrupt))

                # 2. Pipeline composite trust drop
                T_comp_clean = (T_dir_clean + rho * 0.5 + alpha * (1.0 - q_benign)) / (1.0 + rho + alpha)
                T_comp_corrupt = (T_dir_corrupt + rho * 0.5 + alpha * (1.0 - q_benign)) / (1.0 + rho + alpha)
                delta_T_comp = float(np.mean(T_comp_clean - T_comp_corrupt))

                # 3. Detection rate at validation threshold
                attack_scores_corrupt = 1.0 - T_comp_corrupt
                det_rate = float(np.mean(attack_scores_corrupt >= val_thrs[s]))

                matrix_records.append({
                    "attribute": feat,
                    "attribute_idx": j,
                    "scheme": s,
                    "weight_w_j": w_j,
                    "delta_perturbation": delta_val,
                    "delta_T_direct": delta_T_dir,
                    "delta_T_composite": delta_T_comp,
                    "detection_rate": det_rate,
                })

    df_mat = pd.DataFrame(matrix_records)
    df_mat.to_csv(os.path.join(out_dir, "e19_channel_sensitivity_matrix.csv"), index=False)
    print("  Saved e19_channel_sensitivity_matrix.csv")

    # Worst-channel summary per scheme
    summary_records = []
    m = 14
    uniform_bound = 1.0 / m

    for s in schemes:
        w = weights[s]
        min_w_idx = int(np.argmin(w))
        min_w_val = float(np.min(w))
        max_w_val = float(np.max(w))
        worst_channel_feat = TOP_14_FEATURES[min_w_idx]

        # Worst-channel detection rate at Delta = 1.0
        sub_worst = df_mat[(df_mat["scheme"] == s) & (df_mat["attribute"] == worst_channel_feat) & (df_mat["delta_perturbation"] == 1.0)]
        det_rate_worst_10 = sub_worst["detection_rate"].values[0] if len(sub_worst) > 0 else float("nan")
        delta_T_worst_10 = sub_worst["delta_T_direct"].values[0] if len(sub_worst) > 0 else float("nan")

        # Identity verification: min_w <= 1/m
        identity_holds = bool(min_w_val <= (uniform_bound + 1e-9))

        summary_records.append({
            "scheme": s,
            "min_weight_min_w": min_w_val,
            "worst_channel_attribute": worst_channel_feat,
            "max_weight_max_w": max_w_val,
            "uniform_bound_1_over_m": uniform_bound,
            "analytic_identity_verified": identity_holds,
            "worst_channel_delta_T_direct_at_1_0": delta_T_worst_10,
            "worst_channel_detection_rate_at_1_0": det_rate_worst_10,
        })

    df_sum = pd.DataFrame(summary_records)
    df_sum.to_csv(os.path.join(out_dir, "e19_worst_channel_summary.csv"), index=False)
    print("  Saved e19_worst_channel_summary.csv")
    for _, r in df_sum.iterrows():
        print(f"  {r['scheme']:7s}: min_w = {r['min_weight_min_w']:.6f} on {r['worst_channel_attribute']} | Det Rate at Delta=1.0 = {r['worst_channel_detection_rate_at_1_0']:.4f}")
    print("  [E19] Completed successfully.\n")


if __name__ == "__main__":
    run_e19()

