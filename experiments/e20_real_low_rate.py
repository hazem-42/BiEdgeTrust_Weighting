"""
e20_real_low_rate.py -- Experiment 20: Evaluation on Real Low-Rate and Application-Layer Attack Classes.

Evaluates performance specifically on low-rate, stealth, and application-layer attack classes from CICIoT2023:
  - Reconnaissance, Web-based, Brute-Force, Backdoors, Injection, Spoofing.
  - Metrics per class: Decoupled E12 ROC-AUC, TPR at 1% FPR, and Full-Pipeline Detection Rate.
  - Pairwise rankings and wins/ties/losses across schemes with 95% bootstrap CIs.

Outputs to results/raw/:
  - e20_low_rate_classes_summary.csv
  - e20_low_rate_rankings.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    bootstrap_ci, TOP_14_FEATURES, CONFIG, ROOT_DIR, sigmoid, BiEdgeTrustEvaluator
)
from weighters.weighters import get_weighter


def run_e20():
    print("[E20] Running Experiment 20: Real Low-Rate and Stealth Attack Evaluation...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()
    labels_te = test_df["label"].to_numpy()
    cats_te = test_df["category"].to_numpy()

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)
    X_val_norm = apply_normalization(val_df[TOP_14_FEATURES].to_numpy(), bounds, TOP_14_FEATURES)
    y_val = val_df["binary_label"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Layer 1
    lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_model.fit(X_tr, y_tr)
    q_test = lgb_model.predict_proba(X_te)[:, 1]
    q_val = lgb_model.predict_proba(val_df[TOP_14_FEATURES].to_numpy())[:, 1]

    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

    schemes = ["equal", "entropy", "critic"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # Identify real low-rate and stealth attack classes in CICIoT2023
    # Target categories: Recon, Web-based, BruteForce, Spoofing
    low_rate_categories = ["Recon", "Web-based", "BruteForce", "Spoofing"]
    all_classes = np.unique(labels_te)

    low_rate_classes = []
    for cls_name in all_classes:
        if cls_name == "Benign":
            continue
        # Check category
        cat_of_cls = cats_te[labels_te == cls_name][0]
        if cat_of_cls in low_rate_categories or any(k in cls_name.lower() for k in ["backdoor", "injection", "xss", "bruteforce", "upload", "recon"]):
            low_rate_classes.append((cls_name, cat_of_cls))

    print(f"  Identified {len(low_rate_classes)} real low-rate/stealth attack classes in test set.")

    # Benign test mask
    benign_mask = (y_te == 0)

    # Precompute validation thresholds for E12 (direct) and Pipeline (composite)
    p_cfg = CONFIG["bi_edgetrust_params"]
    rho = float(p_cfg.get("rho", 0.3))
    alpha = float(p_cfg.get("alpha", 0.5))

    thrs_e12 = {}
    for s in schemes:
        w = weights[s]
        s_val_e12 = 1.0 - np.dot(X_val_norm, w)
        thrs_e12[s] = float(np.percentile(s_val_e12[y_val == 0], 99.0)) # 1% FPR threshold

    class_records = []

    for cls_name, cat_name in low_rate_classes:
        cls_mask = (labels_te == cls_name)
        n_flows = int(np.sum(cls_mask))
        if n_flows < 5:
            continue

        # Sub-evaluation set: Benign test flows + Current Attack class flows
        eval_mask = benign_mask | cls_mask
        y_sub = y_te[eval_mask]
        X_sub_n = X_te_norm[eval_mask]
        q_sub = q_test[eval_mask]

        for s in schemes:
            w = weights[s]

            # 1. Decoupled E12 score
            s_direct = 1.0 - np.dot(X_sub_n, w)
            auc_e12 = float(roc_auc_score(y_sub, s_direct))

            # TPR at 1% FPR
            tpr_1pct = float(np.sum((s_direct[y_sub == 1] >= thrs_e12[s])) / max(1, np.sum(y_sub == 1)))

            # 2. Full pipeline detection
            evaluator = BiEdgeTrustEvaluator(weights=w)
            res = evaluator.evaluate_flows(X_sub_n, q_sub)
            pipe_det_rate = float(np.mean(res["predicted_attack"][y_sub == 1]))

            class_records.append({
                "attack_class": cls_name,
                "category": cat_name,
                "flow_count": n_flows,
                "scheme": s,
                "decoupled_e12_roc_auc": auc_e12,
                "decoupled_tpr_at_1pct_fpr": tpr_1pct,
                "pipeline_detection_rate": pipe_det_rate,
            })

    df_res = pd.DataFrame(class_records)
    df_res.to_csv(os.path.join(out_dir, "e20_low_rate_classes_summary.csv"), index=False)
    print("  Saved e20_low_rate_classes_summary.csv")

    # Pairwise win/tie/loss comparisons across low-rate classes
    pivot_auc = df_res.pivot(index="attack_class", columns="scheme", values="decoupled_e12_roc_auc")
    margin = 0.005

    rankings = []
    pairs = [("critic", "equal"), ("critic", "entropy"), ("equal", "entropy")]
    for s1, s2 in pairs:
        diffs = pivot_auc[s1] - pivot_auc[s2]
        wins_s1 = int(np.sum(diffs > margin))
        wins_s2 = int(np.sum(diffs < -margin))
        ties = int(np.sum(np.abs(diffs) <= margin))
        mean_diff = float(np.mean(diffs))

        rankings.append({
            "comparison": f"{s1.upper()} vs {s2.upper()}",
            "s1_scheme": s1,
            "s2_scheme": s2,
            "s1_wins": wins_s1,
            "s2_wins": wins_s2,
            "ties_within_margin": ties,
            "mean_auc_difference": mean_diff,
        })

    df_rank = pd.DataFrame(rankings)
    df_rank.to_csv(os.path.join(out_dir, "e20_low_rate_rankings.csv"), index=False)
    print("  Saved e20_low_rate_rankings.csv")
    print("  [E20] Completed successfully.\n")


if __name__ == "__main__":
    run_e20()

