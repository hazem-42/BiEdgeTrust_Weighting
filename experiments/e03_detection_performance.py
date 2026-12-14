"""
e03_detection_performance.py -- Experiment 3: Headline Detection Performance inside Bi-EdgeTrust.

Evaluates:
  - 25 runs per scheme: 5 repeats x 5 folds under Stratified K-Fold (Protocol P1).
  - 25 runs per scheme: 5 repeats x 5 folds under Group-Aware File-Disjoint Split (Protocol P2).
  - Headline metrics (mean, std, 95% bootstrap CI):
      Accuracy, Balanced Acc, Precision, Recall, Specificity, FPR, FNR,
      F1-Score, MCC, Cohen's Kappa, ROC-AUC, PR-AUC, TPR@1% FPR, TPR@5% FPR.
  - Multi-class breakdown across 7 attack categories + Benign, and 34 individual sub-attacks.
  - Identification of the worst 5 classes per scheme.
  - Summed and normalized confusion matrices across all folds.

Outputs to results/raw/:
  - e03_headline_detection_stratified.csv
  - e03_headline_detection_group_aware.csv
  - e03_summary_stratified.csv
  - e03_summary_group_aware.csv
  - e03_per_category_detection.csv
  - e03_per_class_detection.csv
  - e03_confusion_matrices.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    BiEdgeTrustEvaluator, compute_binary_metrics, bootstrap_ci,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e03():
    print("[E3] Running Experiment 3: Headline Detection Performance inside Bi-EdgeTrust...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, _, _, _ = load_dataset()
    X_full = full_df[TOP_14_FEATURES].to_numpy()
    y_full = full_df["binary_label"].to_numpy()
    cat_full = full_df["category"].to_numpy()
    label_full = full_df["label"].to_numpy()
    file_idx_full = full_df["file_idx"].to_numpy()

    schemes = ["entropy", "critic", "equal"]
    cv_seeds = CONFIG["seeds"]["cv_seeds"] # [11, 23, 37, 41, 59]
    n_repeats = len(cv_seeds)
    n_folds = CONFIG["seeds"]["n_folds"] # 5

    # Storage for run-by-run records
    records_p1 = []
    records_p2 = []

    # Category and sub-class aggregators
    categories = sorted(list(np.unique(cat_full)))
    classes = sorted(list(np.unique(label_full)))

    cat_metrics_records = []
    class_metrics_records = []

    # Confusion matrices sum: scheme -> dict(cm_p1=..., cm_p2=...)
    cm_accum = {
        s: {
            "p1": np.zeros((2, 2), dtype=np.int64),
            "p2": np.zeros((2, 2), dtype=np.int64),
        } for s in schemes
    }

    # =================================================================
    # Protocol P1: Stratified Random K-Fold (5 repeats x 5 folds = 25 runs)
    # =================================================================
    print("\n--- Protocol P1: Stratified 5x5 Cross-Validation (25 runs) ---")
    run_idx = 0
    t0_p1 = time.time()

    for rep, sd in enumerate(cv_seeds):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=sd)
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_full, y_full)):
            run_idx += 1
            t_start = time.time()
            print(f"  [P1] Repeat {rep+1}/5 (Seed {sd}), Fold {fold+1}/5 (Run {run_idx}/25)...", end="", flush=True)

            X_tr, y_tr = X_full[train_idx], y_full[train_idx]
            X_te, y_te = X_full[test_idx], y_full[test_idx]

            # Fit LightGBM Layer 1 on training fold
            lgb_model = lgb.LGBMClassifier(
                n_estimators=100, max_depth=6, random_state=sd, verbosity=-1, n_jobs=-1
            )
            lgb_model.fit(X_tr, y_tr)
            q_test = lgb_model.predict_proba(X_te)[:, 1]

            # Normalization bounds fitted strictly on training fold
            bounds = fit_normalization(X_tr, TOP_14_FEATURES)
            X_tr_norm = apply_normalization(X_tr, bounds, TOP_14_FEATURES)
            X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

            # Reference window drawn strictly from training fold (label-free)
            rng_ref = np.random.default_rng(sd + fold)
            ref_idx = rng_ref.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
            X_ref = X_tr_norm[ref_idx]

            # Evaluate all three schemes under identical conditions
            for s in schemes:
                weighter = get_weighter(s)
                w = weighter.fit(X_ref)

                evaluator = BiEdgeTrustEvaluator(weights=w)
                res = evaluator.evaluate_flows(X_te_norm, q_test)

                # Detection decision: demotion under Eq. (6) or hard-block q_t >= 0.90
                y_pred = res["predicted_attack"]
                attack_scores = res["attack_scores"]

                # Binary metrics with mandatory sanity gate
                met = compute_binary_metrics(y_te, y_pred, scores=attack_scores,
                                             protocol="P1_Stratified", scheme=s)
                met.update({
                    "protocol": "P1_Stratified",
                    "repeat": rep + 1,
                    "seed": sd,
                    "fold": fold + 1,
                    "run_idx": run_idx,
                    "scheme": s,
                })
                records_p1.append(met)

                # Accumulate confusion matrix
                cm_accum[s]["p1"] += confusion_matrix(y_te, y_pred, labels=[0, 1])

                # Multi-class and category breakdown (collected on repeat 1 for full audit)
                if rep == 0:
                    cat_te = cat_full[test_idx]
                    for cat in categories:
                        mask_c = (cat_te == cat)
                        if np.sum(mask_c) > 0:
                            f1_c = f1_score(y_te[mask_c], y_pred[mask_c], zero_division=0)
                            rec_c = recall_score(y_te[mask_c], y_pred[mask_c], zero_division=0)
                            prec_c = precision_score(y_te[mask_c], y_pred[mask_c], zero_division=0)
                            cat_metrics_records.append({
                                "protocol": "P1",
                                "fold": fold + 1,
                                "scheme": s,
                                "category": cat,
                                "count": int(np.sum(mask_c)),
                                "precision": float(prec_c),
                                "recall": float(rec_c),
                                "f1": float(f1_c),
                            })

                    lbl_te = label_full[test_idx]
                    for cls_name in classes:
                        mask_l = (lbl_te == cls_name)
                        if np.sum(mask_l) > 0:
                            rec_l = recall_score(y_te[mask_l], y_pred[mask_l], zero_division=0)
                            f1_l = f1_score(y_te[mask_l], y_pred[mask_l], zero_division=0)
                            class_metrics_records.append({
                                "protocol": "P1",
                                "fold": fold + 1,
                                "scheme": s,
                                "class": cls_name,
                                "count": int(np.sum(mask_l)),
                                "recall": float(rec_l),
                                "f1": float(f1_l),
                            })

            print(f" done in {time.time() - t_start:.1f}s")

    print(f"P1 completed in {time.time() - t0_p1:.1f}s")
    df_p1 = pd.DataFrame(records_p1)
    df_p1.to_csv(os.path.join(out_dir, "e03_headline_detection_stratified.csv"), index=False)

    # =================================================================
    # Protocol P2: Group-Aware File-Disjoint Split (25 runs) - HEADLINE
    # =================================================================
    print("\n--- Protocol P2: Group-Aware File-Disjoint Cross-Validation (25 runs) [HEADLINE] ---")
    unique_files = np.unique(file_idx_full)
    run_idx = 0
    t0_p2 = time.time()

    for rep, sd in enumerate(cv_seeds):
        rng_p2 = np.random.default_rng(sd)
        shuffled_files = rng_p2.permutation(unique_files)
        # Split 169 files into 5 folds
        file_folds = np.array_split(shuffled_files, n_folds)

        for fold in range(n_folds):
            run_idx += 1
            t_start = time.time()
            print(f"  [P2] Repeat {rep+1}/5 (Seed {sd}), Fold {fold+1}/5 (Run {run_idx}/25)...", end="", flush=True)

            test_files = set(file_folds[fold])
            test_mask = np.isin(file_idx_full, list(test_files))
            train_mask = ~test_mask

            X_tr, y_tr = X_full[train_mask], y_full[train_mask]
            X_te, y_te = X_full[test_mask], y_full[test_mask]

            lgb_model = lgb.LGBMClassifier(
                n_estimators=100, max_depth=6, random_state=sd, verbosity=-1, n_jobs=-1
            )
            lgb_model.fit(X_tr, y_tr)
            q_test = lgb_model.predict_proba(X_te)[:, 1]

            bounds = fit_normalization(X_tr, TOP_14_FEATURES)
            X_tr_norm = apply_normalization(X_tr, bounds, TOP_14_FEATURES)
            X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

            rng_ref = np.random.default_rng(sd + fold)
            ref_idx = rng_ref.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
            X_ref = X_tr_norm[ref_idx]

            for s in schemes:
                weighter = get_weighter(s)
                w = weighter.fit(X_ref)

                evaluator = BiEdgeTrustEvaluator(weights=w)
                res = evaluator.evaluate_flows(X_te_norm, q_test)

                y_pred = res["predicted_attack"]
                attack_scores = res["attack_scores"]

                met = compute_binary_metrics(y_te, y_pred, scores=attack_scores,
                                             protocol="P2_GroupAware", scheme=s)
                met.update({
                    "protocol": "P2_GroupAware",
                    "repeat": rep + 1,
                    "seed": sd,
                    "fold": fold + 1,
                    "run_idx": run_idx,
                    "scheme": s,
                })
                records_p2.append(met)

                cm_accum[s]["p2"] += confusion_matrix(y_te, y_pred, labels=[0, 1])

            print(f" done in {time.time() - t_start:.1f}s")

    print(f"P2 completed in {time.time() - t0_p2:.1f}s")
    df_p2 = pd.DataFrame(records_p2)
    df_p2.to_csv(os.path.join(out_dir, "e03_headline_detection_group_aware.csv"), index=False)

    # --- Compute Summaries with Mean, Std, and 95% Bootstrap CI ---
    metric_cols = [
        "accuracy", "balanced_accuracy", "precision", "recall",
        "specificity", "fpr", "fnr", "f1", "mcc", "cohen_kappa",
        "roc_auc", "pr_auc", "tpr_at_fpr_1pct", "tpr_at_fpr_5pct"
    ]

    def build_summary(df_in, proto_name):
        summary_records = []
        for s in schemes:
            sub = df_in[df_in["scheme"] == s]
            for col in metric_cols:
                arr = sub[col].dropna().to_numpy()
                mean_v, ci_lo, ci_hi = bootstrap_ci(arr, n_boot=10000)
                summary_records.append({
                    "protocol": proto_name,
                    "scheme": s,
                    "metric": col,
                    "mean": mean_v,
                    "std": float(np.std(arr)),
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                })
        return pd.DataFrame(summary_records)

    df_sum_p1 = build_summary(df_p1, "P1_Stratified")
    df_sum_p1.to_csv(os.path.join(out_dir, "e03_summary_stratified.csv"), index=False)

    df_sum_p2 = build_summary(df_p2, "P2_GroupAware")
    df_sum_p2.to_csv(os.path.join(out_dir, "e03_summary_group_aware.csv"), index=False)
    print("  Saved e03_summary_stratified.csv and e03_summary_group_aware.csv")

    # --- Multi-class Category & Per-Class Summaries ---
    df_cat = pd.DataFrame(cat_metrics_records)
    if len(df_cat) > 0:
        cat_summary = df_cat.groupby(["scheme", "category"]).agg(
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
            mean_recall=("recall", "mean"),
            mean_precision=("precision", "mean"),
            total_count=("count", "sum"),
        ).reset_index()
        cat_summary.to_csv(os.path.join(out_dir, "e03_per_category_detection.csv"), index=False)
        print("  Saved e03_per_category_detection.csv")

    df_cls = pd.DataFrame(class_metrics_records)
    if len(df_cls) > 0:
        cls_summary = df_cls.groupby(["scheme", "class"]).agg(
            mean_f1=("f1", "mean"),
            mean_recall=("recall", "mean"),
            total_count=("count", "sum"),
        ).reset_index()

        # Identify worst 5 classes per scheme based on recall
        cls_summary["worst5_recall_flag"] = False
        for s in schemes:
            sub = cls_summary[cls_summary["scheme"] == s]
            worst5_indices = sub.nsmallest(5, "mean_recall").index
            cls_summary.loc[worst5_indices, "worst5_recall_flag"] = True

        cls_summary.to_csv(os.path.join(out_dir, "e03_per_class_detection.csv"), index=False)
        print("  Saved e03_per_class_detection.csv")

    # --- Confusion Matrices Output ---
    cm_records = []
    for s in schemes:
        for proto in ["p1", "p2"]:
            cm = cm_accum[s][proto]
            tn, fp, fn, tp = cm.ravel()
            total_test = tn + fp + fn + tp
            cm_records.append({
                "scheme": s,
                "protocol": "P1_Stratified" if proto == "p1" else "P2_GroupAware",
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "total_flows": int(total_test),
                "norm_TN": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
                "norm_FP": float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0,
                "norm_FN": float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0,
                "norm_TP": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
            })
    df_cm = pd.DataFrame(cm_records)
    df_cm.to_csv(os.path.join(out_dir, "e03_confusion_matrices.csv"), index=False)
    print("  Saved e03_confusion_matrices.csv")
    print("  [E3] Completed successfully.\n")


if __name__ == "__main__":
    run_e03()

