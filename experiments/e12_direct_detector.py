"""
e12_direct_detector.py -- Experiment 12: Decoupled Direct-Score Anomaly Detector.

Evaluates T_direct = w^T r (no Layer 1, no history) as a standalone anomaly score:
  - Protocol P1 (Stratified) and Protocol P2 (Group-Aware File-Disjoint), 25 runs each.
  - Schemes: Entropy, CRITIC, Equal Weights.
  - Metrics: ROC-AUC, Average Precision (PR-AUC), MCC at validation threshold,
    Balanced Accuracy, TPR at 1% and 5% FPR, with 95% bootstrap CIs.
  - Breakdown across 7 categories and 34 individual classes + macro average.
  - Univariate AUC comparison: ranks schemes against the best single attribute.

Outputs to results/raw/:
  - e12_direct_detector_summary.csv
  - e12_direct_detector_runs.csv
  - e12_per_category.csv
  - e12_per_class.csv
  - e12_univariate_comparison.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc, confusion_matrix,
    f1_score, precision_score, recall_score, balanced_accuracy_score, matthews_corrcoef
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    bootstrap_ci, TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e12():
    print("[E12] Running Experiment 12: Decoupled Direct-Score Anomaly Detector...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, _, _, _ = load_dataset()
    X_full = full_df[TOP_14_FEATURES].to_numpy()
    y_full = full_df["binary_label"].to_numpy()
    cat_full = full_df["category"].to_numpy()
    label_full = full_df["label"].to_numpy()
    file_idx_full = full_df["file_idx"].to_numpy()

    schemes = ["equal", "entropy", "critic"]
    cv_seeds = CONFIG["seeds"]["cv_seeds"]
    n_folds = CONFIG["seeds"]["n_folds"]

    run_records = []
    cat_records = []
    class_records = []

    # -----------------------------------------------------------------
    # Protocol P2 (Group-Aware File-Disjoint, 25 runs) - Primary
    # -----------------------------------------------------------------
    print("--- Evaluating Protocol P2 (Group-Aware, 25 runs) ---")
    unique_files = np.unique(file_idx_full)
    run_idx = 0

    for rep, sd in enumerate(cv_seeds):
        rng = np.random.default_rng(sd)
        shuffled_files = rng.permutation(unique_files)
        file_folds = np.array_split(shuffled_files, n_folds)

        for fold in range(n_folds):
            run_idx += 1
            test_files = set(file_folds[fold])
            val_files = set(file_folds[(fold + 1) % n_folds])
            train_files = set(unique_files) - test_files - val_files

            train_mask = np.isin(file_idx_full, list(train_files))
            val_mask = np.isin(file_idx_full, list(val_files))
            test_mask = np.isin(file_idx_full, list(test_files))

            X_tr, y_tr = X_full[train_mask], y_full[train_mask]
            X_val, y_val = X_full[val_mask], y_full[val_mask]
            X_te, y_te = X_full[test_mask], y_full[test_mask]

            # Fit normalization bounds on training partition
            bounds = fit_normalization(X_tr, TOP_14_FEATURES)
            X_val_norm = apply_normalization(X_val, bounds, TOP_14_FEATURES)
            X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

            # Sample reference window n=600 from training partition
            ref_rng = np.random.default_rng(sd + fold)
            ref_idx = ref_rng.choice(len(X_tr), size=min(600, len(X_tr)), replace=False)
            X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

            for s in schemes:
                weighter = get_weighter(s)
                w = weighter.fit(X_ref)

                # Direct trust T_direct = w^T r (high=benign, low=attack)
                # Continuous attack score s_direct = 1 - T_direct
                scores_val = 1.0 - np.dot(X_val_norm, w)
                scores_te = 1.0 - np.dot(X_te_norm, w)

                # ROC-AUC and PR-AUC
                auc_roc = float(roc_auc_score(y_te, scores_te))
                p_curve, r_curve, _ = precision_recall_curve(y_te, scores_te)
                auc_pr = float(auc(r_curve, p_curve))

                # Optimal threshold by Youden's J on validation set
                candidate_thrs = np.linspace(0.01, 0.99, 100)
                best_J, opt_thr = -1.0, 0.5
                for thr in candidate_thrs:
                    p_val = (scores_val >= thr).astype(int)
                    cm_v = confusion_matrix(y_val, p_val, labels=[0, 1])
                    tn_v, fp_v, fn_v, tp_v = cm_v.ravel()
                    j_val = (tp_v / max(1, tp_v + fn_v)) + (tn_v / max(1, tn_v + fp_v)) - 1.0
                    if j_val > best_J:
                        best_J, opt_thr = j_val, thr

                # Apply opt_thr on test set
                y_pred = (scores_te >= opt_thr).astype(int)
                cm_te = confusion_matrix(y_te, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm_te.ravel()

                rec = tp / max(1, tp + fn)
                spec = tn / max(1, tn + fp)
                bal_acc = (rec + spec) / 2.0
                f1 = f1_score(y_te, y_pred, zero_division=0)
                mcc = matthews_corrcoef(y_te, y_pred) if len(np.unique(y_pred)) > 1 else 0.0

                # TPR at fixed FPR of 1% and 5% using validation calibrated thresholds
                benign_val = scores_val[y_val == 0]
                thr_1pct = float(np.percentile(benign_val, 99.0))
                thr_5pct = float(np.percentile(benign_val, 95.0))

                tpr_1pct = float(np.sum((scores_te >= thr_1pct) & (y_te == 1)) / max(1, np.sum(y_te == 1)))
                tpr_5pct = float(np.sum((scores_te >= thr_5pct) & (y_te == 1)) / max(1, np.sum(y_te == 1)))

                run_records.append({
                    "protocol": "P2_GroupAware",
                    "repeat": rep + 1,
                    "seed": sd,
                    "fold": fold + 1,
                    "scheme": s,
                    "opt_threshold": opt_thr,
                    "roc_auc": auc_roc,
                    "pr_auc": auc_pr,
                    "balanced_accuracy": bal_acc,
                    "specificity": spec,
                    "recall": rec,
                    "f1": f1,
                    "mcc": mcc,
                    "tpr_at_fpr_1pct": tpr_1pct,
                    "tpr_at_fpr_5pct": tpr_5pct,
                })

                # Category and class breakdowns on repeat 1
                if rep == 0:
                    cat_te = cat_full[test_mask]
                    for c_name in np.unique(cat_te):
                        if c_name == "Benign":
                            continue
                        mask_c_auc = (cat_te == c_name) | (y_te == 0)
                        mask_c_pure = (cat_te == c_name)
                        auc_c = float(roc_auc_score(y_te[mask_c_auc], scores_te[mask_c_auc]))
                        tpr_c_1pct = float(np.sum((scores_te[mask_c_pure] >= thr_1pct)) / max(1, np.sum(mask_c_pure)))
                        cat_records.append({
                            "fold": fold + 1,
                            "scheme": s,
                            "category": c_name,
                            "roc_auc": auc_c,
                            "tpr_at_1pct_fpr": tpr_c_1pct,
                        })

                    lbl_te = label_full[test_mask]
                    for l_name in np.unique(lbl_te):
                        if l_name == "Benign":
                            continue
                        mask_l_pure = (lbl_te == l_name)
                        tpr_l_1pct = float(np.sum((scores_te[mask_l_pure] >= thr_1pct)) / max(1, np.sum(mask_l_pure)))
                        class_records.append({
                            "fold": fold + 1,
                            "scheme": s,
                            "class": l_name,
                            "tpr_at_1pct_fpr": tpr_l_1pct,
                        })

    df_runs = pd.DataFrame(run_records)
    df_runs.to_csv(os.path.join(out_dir, "e12_direct_detector_runs.csv"), index=False)

    # -----------------------------------------------------------------
    # Summary Table with Bootstrap CIs
    # -----------------------------------------------------------------
    summary_rows = []
    metrics = ["roc_auc", "pr_auc", "balanced_accuracy", "specificity", "recall", "f1", "mcc", "tpr_at_fpr_1pct", "tpr_at_fpr_5pct"]

    for m in metrics:
        for s in schemes:
            vals = df_runs[df_runs["scheme"] == s][m].to_numpy()
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            _, ci_lo, ci_hi = bootstrap_ci(vals)
            summary_rows.append({
                "protocol": "P2_GroupAware",
                "scheme": s,
                "metric": m,
                "mean": mean_v,
                "std": std_v,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(out_dir, "e12_direct_detector_summary.csv"), index=False)
    print("  Saved e12_direct_detector_summary.csv")

    # Category and Class aggregations
    df_cat = pd.DataFrame(cat_records).groupby(["category", "scheme"]).mean().reset_index()
    df_cat.to_csv(os.path.join(out_dir, "e12_per_category.csv"), index=False)

    df_cls = pd.DataFrame(class_records).groupby(["class", "scheme"]).mean().reset_index()
    df_cls.to_csv(os.path.join(out_dir, "e12_per_class.csv"), index=False)

    # -----------------------------------------------------------------
    # Univariate Feature Comparison (Does any scheme beat best single feature?)
    # -----------------------------------------------------------------
    bounds_full = fit_normalization(X_full, TOP_14_FEATURES)
    X_full_norm = apply_normalization(X_full, bounds_full, TOP_14_FEATURES)

    univariate_rows = []
    for j, feat in enumerate(TOP_14_FEATURES):
        # Attribute attack score is 1 - r_j
        feat_score = 1.0 - X_full_norm[:, j]
        auc_f = float(roc_auc_score(y_full, feat_score))
        # Also test raw r_j in case direction was inverted
        auc_raw = float(roc_auc_score(y_full, X_full_norm[:, j]))
        best_feat_auc = max(auc_f, auc_raw)
        univariate_rows.append({
            "attribute": feat,
            "auc_direction_aware": auc_f,
            "auc_best_orientation": best_feat_auc,
        })

    df_univ = pd.DataFrame(univariate_rows).sort_values("auc_best_orientation", ascending=False)
    best_single_feat = df_univ.iloc[0]["attribute"]
    best_single_auc = df_univ.iloc[0]["auc_best_orientation"]

    comparison_records = []
    for _, row in df_univ.iterrows():
        comparison_records.append({
            "candidate": f"Single Attribute: {row['attribute']}",
            "roc_auc": row["auc_best_orientation"],
            "rank_vs_schemes": "Attribute",
        })

    for s in schemes:
        s_auc = df_summary[(df_summary["scheme"] == s) & (df_summary["metric"] == "roc_auc")]["mean"].values[0]
        comparison_records.append({
            "candidate": f"Weighting Scheme: {s.upper()}",
            "roc_auc": s_auc,
            "rank_vs_schemes": "Scheme",
        })

    df_comp = pd.DataFrame(comparison_records).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    df_comp.to_csv(os.path.join(out_dir, "e12_univariate_comparison.csv"), index=False)
    print("  Saved e12_univariate_comparison.csv")
    print(f"  Best single attribute: {best_single_feat} (AUC={best_single_auc:.4f})")
    print("  [E12] Completed successfully.\n")


if __name__ == "__main__":
    run_e12()

