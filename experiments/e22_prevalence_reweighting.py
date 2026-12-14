"""
e22_prevalence_reweighting.py -- Experiment 22: Performance Under Realistic Benign-Heavy Class Prevalence.

Simulates deployment in realistic IoT environments where benign traffic dominates:
  - Benign share reweighted to: 50% (balanced), 90% (operational benign-dominant), 99% (extreme zero-trust edge).
  - Evaluates via stratified bootstrap resampling of the test partition across 200 resamples.
  - Metrics reported: PR-AUC, MCC, Balanced Accuracy, TPR at 1% FPR, and F1-score for Equal, Entropy, CRITIC.
  - Reports across E3 (Full Pipeline) and E12 (Decoupled Direct Detector).

Outputs to results/raw/:
  - e22_prevalence_reweighting_summary.csv
  - e22_prevalence_reweighting_runs.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve, auc, confusion_matrix, f1_score, matthews_corrcoef, balanced_accuracy_score
)
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    bootstrap_ci, TOP_14_FEATURES, CONFIG, ROOT_DIR, BiEdgeTrustEvaluator
)
from weighters.weighters import get_weighter


def run_e22():
    print("[E22] Running Experiment 22: Prevalence Reweighting (50%, 90%, 99% Benign)...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)
    X_val_norm = apply_normalization(val_df[TOP_14_FEATURES].to_numpy(), bounds, TOP_14_FEATURES)
    y_val = val_df["binary_label"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Train Layer 1
    lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_model.fit(X_tr, y_tr)
    q_test = lgb_model.predict_proba(X_te)[:, 1]
    q_val = lgb_model.predict_proba(val_df[TOP_14_FEATURES].to_numpy())[:, 1]

    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

    schemes = ["equal", "entropy", "critic"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # Separate benign and attack test indices
    benign_indices = np.where(y_te == 0)[0]
    attack_indices = np.where(y_te == 1)[0]
    n_benign_avail = len(benign_indices)

    target_benign_shares = [0.50, 0.90, 0.99]
    n_bootstrap = 50
    sample_size = 20000

    runs_records = []

    for p_ben in target_benign_shares:
        n_b = int(round(sample_size * p_ben))
        n_a = sample_size - n_b

        for b_idx in range(n_bootstrap):
            b_sample = rng.choice(benign_indices, size=n_b, replace=True)
            a_sample = rng.choice(attack_indices, size=n_a, replace=True)
            idx_sample = np.concatenate([b_sample, a_sample])
            rng.shuffle(idx_sample)

            X_eval = X_te_norm[idx_sample]
            y_eval = y_te[idx_sample]
            q_eval = q_test[idx_sample]

            for s in schemes:
                w = weights[s]

                # 1. Pipeline Evaluation (E3 mode)
                evaluator = BiEdgeTrustEvaluator(weights=w)
                res_pipe = evaluator.evaluate_flows(X_eval, q_eval)
                pred_pipe = res_pipe["predicted_attack"]
                scores_pipe = res_pipe["attack_scores"]

                p_c, r_c, _ = precision_recall_curve(y_eval, scores_pipe)
                pr_auc_pipe = float(auc(r_c, p_c))
                mcc_pipe = float(matthews_corrcoef(y_eval, pred_pipe)) if len(np.unique(pred_pipe)) > 1 else 0.0
                f1_pipe = float(f1_score(y_eval, pred_pipe, zero_division=0))
                bal_acc_pipe = float(balanced_accuracy_score(y_eval, pred_pipe))

                # TPR at 1% FPR
                ben_scores_p = scores_pipe[y_eval == 0]
                thr_1_p = float(np.percentile(ben_scores_p, 99.0))
                tpr1_pipe = float(np.sum((scores_pipe >= thr_1_p) & (y_eval == 1)) / max(1, np.sum(y_eval == 1)))

                # 2. Decoupled E12 Evaluation
                scores_e12 = 1.0 - np.dot(X_eval, w)
                p_c12, r_c12, _ = precision_recall_curve(y_eval, scores_e12)
                pr_auc_e12 = float(auc(r_c12, p_c12))

                ben_scores_12 = scores_e12[y_eval == 0]
                thr_1_12 = float(np.percentile(ben_scores_12, 99.0))
                tpr1_e12 = float(np.sum((scores_e12 >= thr_1_12) & (y_eval == 1)) / max(1, np.sum(y_eval == 1)))

                runs_records.append({
                    "benign_prevalence": p_ben,
                    "bootstrap_rep": b_idx + 1,
                    "scheme": s,
                    "pipeline_pr_auc": pr_auc_pipe,
                    "pipeline_mcc": mcc_pipe,
                    "pipeline_f1": f1_pipe,
                    "pipeline_balanced_accuracy": bal_acc_pipe,
                    "pipeline_tpr_at_1pct_fpr": tpr1_pipe,
                    "decoupled_pr_auc": pr_auc_e12,
                    "decoupled_tpr_at_1pct_fpr": tpr1_e12,
                })

    df_runs = pd.DataFrame(runs_records)
    df_runs.to_csv(os.path.join(out_dir, "e22_prevalence_reweighting_runs.csv"), index=False)

    # Summary table with CIs
    sum_rows = []
    metrics = ["pipeline_pr_auc", "pipeline_mcc", "pipeline_f1", "pipeline_balanced_accuracy",
               "pipeline_tpr_at_1pct_fpr", "decoupled_pr_auc", "decoupled_tpr_at_1pct_fpr"]

    for p_ben in target_benign_shares:
        for s in schemes:
            sub = df_runs[(df_runs["benign_prevalence"] == p_ben) & (df_runs["scheme"] == s)]
            for m in metrics:
                vals = sub[m].to_numpy()
                _, ci_lo, ci_hi = bootstrap_ci(vals)
                sum_rows.append({
                    "benign_prevalence": p_ben,
                    "scheme": s,
                    "metric": m,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                })

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(out_dir, "e22_prevalence_reweighting_summary.csv"), index=False)
    print("  Saved e22_prevalence_reweighting_summary.csv")
    print("  [E22] Completed successfully.\n")


if __name__ == "__main__":
    run_e22()

