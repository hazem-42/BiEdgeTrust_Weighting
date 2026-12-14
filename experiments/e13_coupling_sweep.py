"""
e13_coupling_sweep.py -- Experiment 13: Layer 1 Coupling and History Sweep.

Sweeps:
  - alpha in {0.0, 0.25, 0.5, 1.0}
  - rho in {0.0, 0.5}
Across 25 runs (Protocol P2) for Equal, Entropy, and CRITIC:
  - Decision metrics: MCC, Balanced Accuracy, TPR at 1% FPR, F1-score, Specificity.
  - Paired difference to Equal Weights with 95% bootstrap CI.
  - Demonstrates how much of the weighting effect is masked by Layer 1 coupling.

Outputs to results/raw/:
  - e13_coupling_sweep_grid.csv
  - e13_coupling_sweep_runs.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, f1_score, recall_score, balanced_accuracy_score, matthews_corrcoef
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    bootstrap_ci, TOP_14_FEATURES, CONFIG, ROOT_DIR, sigmoid
)
from weighters.weighters import get_weighter
import lightgbm as lgb


def run_e13():
    print("[E13] Running Experiment 13: Layer 1 Coupling and History Sweep...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, _, _, _ = load_dataset()
    X_full = full_df[TOP_14_FEATURES].to_numpy()
    y_full = full_df["binary_label"].to_numpy()
    file_idx_full = full_df["file_idx"].to_numpy()

    schemes = ["equal", "entropy", "critic"]
    alphas = [0.0, 0.25, 0.5, 1.0]
    rhos = [0.0, 0.5]

    cv_seeds = CONFIG["seeds"]["cv_seeds"]
    n_folds = CONFIG["seeds"]["n_folds"]
    unique_files = np.unique(file_idx_full)

    p_cfg = CONFIG["bi_edgetrust_params"]
    tau_base = float(p_cfg.get("tau_base", 0.35))
    tau_max = float(p_cfg.get("tau_max", 0.65))
    kappa = float(p_cfg.get("kappa", 10.0))
    mu = float(p_cfg.get("mu", 0.5))
    delta = float(p_cfg.get("delta", 0.08))
    hard_block = float(p_cfg.get("hard_block_threshold", 0.90))

    runs_records = []

    # Run across 25 group-aware splits
    for rep, sd in enumerate(cv_seeds):
        rng = np.random.default_rng(sd)
        shuffled_files = rng.permutation(unique_files)
        file_folds = np.array_split(shuffled_files, n_folds)

        for fold in range(n_folds):
            test_files = set(file_folds[fold])
            train_files = set(unique_files) - test_files

            train_mask = np.isin(file_idx_full, list(train_files))
            test_mask = np.isin(file_idx_full, list(test_files))

            X_tr, y_tr = X_full[train_mask], y_full[train_mask]
            X_te, y_te = X_full[test_mask], y_full[test_mask]

            # Fit Layer 1
            lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=sd, verbosity=-1, n_jobs=-1)
            lgb_model.fit(X_tr, y_tr)
            q_test = lgb_model.predict_proba(X_te)[:, 1]

            bounds = fit_normalization(X_tr, TOP_14_FEATURES)
            X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

            ref_rng = np.random.default_rng(sd + fold)
            ref_idx = ref_rng.choice(len(X_tr), size=min(600, len(X_tr)), replace=False)
            X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

            weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

            for alpha in alphas:
                for rho in rhos:
                    for s in schemes:
                        w = weights[s]
                        w_dot_r = np.dot(X_te_norm, w)
                        denom = 1.0 + rho + alpha

                        # When alpha = 0, Layer 1 attack probability is completely decoupled
                        # Hard-block gate only active if alpha > 0
                        if alpha == 0.0:
                            T_t = (w_dot_r + rho * 0.5) / (1.0 + rho)
                            tau_t = tau_base + (tau_max - tau_base) * sigmoid(kappa * (T_t - mu))
                            pred_attack = (T_t < (tau_t - delta)).astype(int)
                        else:
                            T_t = (w_dot_r + rho * 0.5 + alpha * (1.0 - q_test)) / denom
                            tau_t = tau_base + (tau_max - tau_base) * sigmoid(kappa * (T_t - mu))
                            pred_attack = ((T_t < (tau_t - delta)) | (q_test >= hard_block)).astype(int)

                        cm = confusion_matrix(y_te, pred_attack, labels=[0, 1])
                        tn, fp, fn, tp = cm.ravel()
                        spec = tn / max(1, tn + fp)
                        rec = tp / max(1, tp + fn)
                        bal_acc = (spec + rec) / 2.0
                        f1 = f1_score(y_te, pred_attack, zero_division=0)
                        mcc = matthews_corrcoef(y_te, pred_attack) if len(np.unique(pred_attack)) > 1 else 0.0

                        # Attack scores for TPR @ 1% FPR
                        attack_scores = 1.0 - T_t
                        benign_scores = attack_scores[y_te == 0]
                        thr_1pct = float(np.percentile(benign_scores, 99.0))
                        tpr_1pct = float(np.sum((attack_scores >= thr_1pct) & (y_te == 1)) / max(1, np.sum(y_te == 1)))

                        runs_records.append({
                            "alpha": alpha,
                            "rho": rho,
                            "scheme": s,
                            "rep": rep + 1,
                            "fold": fold + 1,
                            "mcc": mcc,
                            "balanced_accuracy": bal_acc,
                            "specificity": spec,
                            "recall": rec,
                            "f1": f1,
                            "tpr_at_1pct_fpr": tpr_1pct,
                        })

    df_runs = pd.DataFrame(runs_records)
    df_runs.to_csv(os.path.join(out_dir, "e13_coupling_sweep_runs.csv"), index=False)

    # -----------------------------------------------------------------
    # Grid Aggregation and Paired Differences vs Equal Weights
    # -----------------------------------------------------------------
    grid_rows = []
    for alpha in alphas:
        for rho in rhos:
            sub_cell = df_runs[(df_runs["alpha"] == alpha) & (df_runs["rho"] == rho)]
            equ_sub = sub_cell[sub_cell["scheme"] == "equal"]

            for s in schemes:
                s_sub = sub_cell[sub_cell["scheme"] == s]
                mcc_m = float(np.mean(s_sub["mcc"]))
                bal_m = float(np.mean(s_sub["balanced_accuracy"]))
                tpr1_m = float(np.mean(s_sub["tpr_at_1pct_fpr"]))
                f1_m = float(np.mean(s_sub["f1"]))

                # Paired differences vs Equal weights
                diff_mcc = s_sub["mcc"].to_numpy() - equ_sub["mcc"].to_numpy()
                diff_bal = s_sub["balanced_accuracy"].to_numpy() - equ_sub["balanced_accuracy"].to_numpy()
                diff_f1 = s_sub["f1"].to_numpy() - equ_sub["f1"].to_numpy()

                _, ci_mcc_lo, ci_mcc_hi = bootstrap_ci(diff_mcc)
                _, ci_bal_lo, ci_bal_hi = bootstrap_ci(diff_bal)
                _, ci_f1_lo, ci_f1_hi = bootstrap_ci(diff_f1)

                grid_rows.append({
                    "alpha": alpha,
                    "rho": rho,
                    "scheme": s,
                    "mean_mcc": mcc_m,
                    "mean_bal_acc": bal_m,
                    "mean_tpr_at_1pct_fpr": tpr1_m,
                    "mean_f1": f1_m,
                    "diff_mcc_vs_equal": float(np.mean(diff_mcc)),
                    "diff_mcc_ci95_lo": ci_mcc_lo,
                    "diff_mcc_ci95_hi": ci_mcc_hi,
                    "diff_bal_vs_equal": float(np.mean(diff_bal)),
                    "diff_bal_ci95_lo": ci_bal_lo,
                    "diff_bal_ci95_hi": ci_bal_hi,
                    "diff_f1_vs_equal": float(np.mean(diff_f1)),
                    "diff_f1_ci95_lo": ci_f1_lo,
                    "diff_f1_ci95_hi": ci_f1_hi,
                })

    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(os.path.join(out_dir, "e13_coupling_sweep_grid.csv"), index=False)
    print("  Saved e13_coupling_sweep_grid.csv")
    print("  [E13] Completed successfully.\n")


if __name__ == "__main__":
    run_e13()

