"""
e18_dirichlet_null.py -- Experiment 18: Dirichlet Null Distribution and Weight Space Profiling.

Samples 1,000 random weight vectors uniformly on the unit probability simplex (Dirichlet(alpha=[1]*14)):
  - Evaluates decoupled E12 ROC-AUC and TPR at 1% FPR for every random weight vector.
  - Profiles the distribution of min_j w_j across the null distribution.
  - Computes the exact empirical percentile of Equal Weights, Shannon Entropy, and CRITIC
    relative to the uninformative Dirichlet null.

Outputs to results/raw/:
  - e18_dirichlet_null_distribution.csv
  - e18_scheme_percentiles.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e18():
    print("[E18] Running Experiment 18: Dirichlet Null Distribution on Simplex...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # 1. Evaluate Schemes
    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

    schemes = ["equal", "entropy", "critic"]
    scheme_weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # Evaluate validation threshold for TPR @ 1% FPR
    X_val_norm = apply_normalization(val_df[TOP_14_FEATURES].to_numpy(), bounds, TOP_14_FEATURES)
    y_val = val_df["binary_label"].to_numpy()

    scheme_metrics = {}
    for s in schemes:
        w = scheme_weights[s]
        scores_te = 1.0 - np.dot(X_te_norm, w)
        scores_val = 1.0 - np.dot(X_val_norm, w)

        auc_v = float(roc_auc_score(y_te, scores_te))
        thr_1pct = float(np.percentile(scores_val[y_val == 0], 99.0))
        tpr_1pct = float(np.sum((scores_te >= thr_1pct) & (y_te == 1)) / max(1, np.sum(y_te == 1)))
        min_w = float(np.min(w))

        scheme_metrics[s] = {
            "roc_auc": auc_v,
            "tpr_at_1pct_fpr": tpr_1pct,
            "min_weight": min_w,
        }

    # 2. Sample 1,000 Dirichlet Random Weights
    n_samples = 1000
    alpha_vec = np.ones(14)
    dirichlet_weights = rng.dirichlet(alpha_vec, size=n_samples)

    null_records = []
    # Subsample test set for fast evaluation across 1,000 draws
    sub_te_idx = rng.choice(len(X_te_norm), size=min(20000, len(X_te_norm)), replace=False)
    X_sub = X_te_norm[sub_te_idx]
    y_sub = y_te[sub_te_idx]

    sub_val_idx = rng.choice(len(X_val_norm), size=min(10000, len(X_val_norm)), replace=False)
    X_val_sub = X_val_norm[sub_val_idx]
    y_val_sub = y_val[sub_val_idx]

    for i in range(n_samples):
        w_rand = dirichlet_weights[i]
        scores_sub = 1.0 - np.dot(X_sub, w_rand)
        scores_v = 1.0 - np.dot(X_val_sub, w_rand)

        auc_r = float(roc_auc_score(y_sub, scores_sub))
        thr_1 = float(np.percentile(scores_v[y_val_sub == 0], 99.0))
        tpr_1 = float(np.sum((scores_sub >= thr_1) & (y_sub == 1)) / max(1, np.sum(y_sub == 1)))
        min_w_r = float(np.min(w_rand))

        null_records.append({
            "sample_id": i + 1,
            "roc_auc": auc_r,
            "tpr_at_1pct_fpr": tpr_1,
            "min_weight": min_w_r,
        })

    df_null = pd.DataFrame(null_records)
    df_null.to_csv(os.path.join(out_dir, "e18_dirichlet_null_distribution.csv"), index=False)
    print("  Saved e18_dirichlet_null_distribution.csv")

    # 3. Percentiles of Schemes vs Null Distribution
    null_aucs = df_null["roc_auc"].to_numpy()
    null_tprs = df_null["tpr_at_1pct_fpr"].to_numpy()
    null_mins = df_null["min_weight"].to_numpy()

    pct_records = []
    for s in schemes:
        s_auc = scheme_metrics[s]["roc_auc"]
        s_tpr = scheme_metrics[s]["tpr_at_1pct_fpr"]
        s_min = scheme_metrics[s]["min_weight"]

        auc_pct = float(np.mean(null_aucs <= s_auc) * 100.0)
        tpr_pct = float(np.mean(null_tprs <= s_tpr) * 100.0)
        min_pct = float(np.mean(null_mins <= s_min) * 100.0)

        pct_records.append({
            "scheme": s,
            "scheme_roc_auc": s_auc,
            "percentile_in_null_auc": auc_pct,
            "scheme_tpr_at_1pct_fpr": s_tpr,
            "percentile_in_null_tpr": tpr_pct,
            "scheme_min_weight": s_min,
            "percentile_in_null_min_weight": min_pct,
        })

    df_pct = pd.DataFrame(pct_records)
    df_pct.to_csv(os.path.join(out_dir, "e18_scheme_percentiles.csv"), index=False)
    print("  Saved e18_scheme_percentiles.csv")
    print("  [E18] Completed successfully.\n")


if __name__ == "__main__":
    run_e18()

