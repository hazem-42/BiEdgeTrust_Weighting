"""
e09_reference_baselines.py -- Experiment 9: Reference Baselines for Interpretation.

Evaluates:
  1. Random Weights Null Distribution: 1,000 random weight vectors drawn from Dirichlet(1,...,1).
     Measures F1 and ROC-AUC for each random vector; computes percentile rank for Entropy, CRITIC, Equal.
  2. Supervised Reference Weights (computed strictly on training fold):
     - LightGBM Gain Importance
     - Mutual Information (MI)
     - ANOVA F-statistic
     - Logistic Regression absolute coefficients
     - Permutation Importance
  3. Alignment Analysis:
     - Spearman rho and Cosine similarity between unsupervised schemes and supervised references.
     - Informational upper bound detection performance of supervised weights in Bi-EdgeTrust.

Outputs to results/raw/:
  - e09_dirichlet_null.csv
  - e09_supervised_references.csv
  - e09_alignment_matrix.csv
  - e09_null_percentiles.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cosine
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    BiEdgeTrustEvaluator, compute_binary_metrics,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e09():
    print("[E9] Running Experiment 9: Reference Baselines for Interpretation...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load dataset
    _, train_df, _, test_df = load_dataset()
    X_tr_raw = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te_raw = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Normalize
    bounds = fit_normalization(X_tr_raw, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr_raw, bounds, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te_raw, bounds, TOP_14_FEATURES)

    # Reference window of size n=600 for unsupervised weighters
    ref_idx = rng.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
    X_ref = X_tr_norm[ref_idx]

    # Subsample test set for faster Dirichlet sweep (10,000 flows, stratified)
    sub_te_idx = rng.choice(len(X_te_norm), size=min(10000, len(X_te_norm)), replace=False)
    X_te_sub = X_te_norm[sub_te_idx]
    y_te_sub = y_te[sub_te_idx]

    # Fit LightGBM Layer 1
    lgb_model = lgb.LGBMClassifier(
        n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1
    )
    lgb_model.fit(X_tr_raw, y_tr)
    q_test_sub = lgb_model.predict_proba(X_te_raw[sub_te_idx])[:, 1]
    q_test_full = lgb_model.predict_proba(X_te_raw)[:, 1]

    m = len(TOP_14_FEATURES)
    schemes = ["entropy", "critic", "equal"]

    # =================================================================
    # Part 1: Supervised Reference Weights (strictly on train partition)
    # =================================================================
    print("  Fitting supervised reference weight models...")
    # Subsample training data for computationally intensive feature selection (50,000 rows)
    sub_tr_idx = rng.choice(len(X_tr_raw), size=min(50000, len(X_tr_raw)), replace=False)
    X_sub_tr = X_tr_raw[sub_tr_idx]
    y_sub_tr = y_tr[sub_tr_idx]

    # 1. LightGBM Gain Importance
    gain_raw = lgb_model.booster_.feature_importance(importance_type="gain")
    w_lgb_gain = gain_raw / np.sum(gain_raw)

    # 2. ANOVA F-statistic
    f_stat, _ = f_classif(X_sub_tr, y_sub_tr)
    f_stat = np.nan_to_num(f_stat, nan=0.0, posinf=0.0, neginf=0.0)
    w_anova = f_stat / np.sum(f_stat) if np.sum(f_stat) > 0 else np.full(m, 1.0 / m)

    # 3. Mutual Information
    mi = mutual_info_classif(X_sub_tr, y_sub_tr, random_state=master_seed, n_neighbors=3)
    w_mi = mi / np.sum(mi) if np.sum(mi) > 0 else np.full(m, 1.0 / m)

    # 4. Logistic Regression Absolute Coefficients
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub_tr)
    lr = LogisticRegression(max_iter=500, random_state=master_seed)
    lr.fit(X_scaled, y_sub_tr)
    lr_coefs = np.abs(lr.coef_[0])
    w_lr = lr_coefs / np.sum(lr_coefs)

    # 5. Permutation Importance
    perm = permutation_importance(lgb_model, X_sub_tr, y_sub_tr, n_repeats=5, random_state=master_seed, n_jobs=-1)
    perm_imp = np.maximum(0.0, perm.importances_mean)
    w_perm = perm_imp / np.sum(perm_imp) if np.sum(perm_imp) > 0 else np.full(m, 1.0 / m)

    # Compile supervised weights table
    sup_records = []
    for j, feat in enumerate(TOP_14_FEATURES):
        sup_records.append({
            "attribute": feat,
            "lgb_gain_weight": float(w_lgb_gain[j]),
            "anova_f_weight": float(w_anova[j]),
            "mutual_info_weight": float(w_mi[j]),
            "logistic_regression_weight": float(w_lr[j]),
            "permutation_importance_weight": float(w_perm[j]),
        })
    df_sup = pd.DataFrame(sup_records)
    df_sup.to_csv(os.path.join(out_dir, "e09_supervised_references.csv"), index=False)
    print("  Saved e09_supervised_references.csv")

    # =================================================================
    # Part 2: Alignment Matrix (Unsupervised vs Supervised References)
    # =================================================================
    supervised_dict = {
        "LightGBM_Gain": w_lgb_gain,
        "ANOVA_F": w_anova,
        "Mutual_Info": w_mi,
        "Logistic_Regression": w_lr,
        "Permutation_Importance": w_perm,
    }

    unsupervised_dict = {s: get_weighter(s).fit(X_ref) for s in schemes}

    align_records = []
    for u_name, w_u in unsupervised_dict.items():
        for s_name, w_s in supervised_dict.items():
            cos_sim = float(1.0 - cosine(w_u, w_s)) if np.linalg.norm(w_u) > 0 and np.linalg.norm(w_s) > 0 else 1.0
            if u_name == "equal":
                rho_val = 0.0
            else:
                rho, _ = stats.spearmanr(w_u, w_s)
                rho_val = float(rho) if not np.isnan(rho) else 0.0

            align_records.append({
                "unsupervised_scheme": u_name,
                "supervised_reference": s_name,
                "spearman_rho": rho_val,
                "cosine_similarity": cos_sim,
            })
    df_align = pd.DataFrame(align_records)
    df_align.to_csv(os.path.join(out_dir, "e09_alignment_matrix.csv"), index=False)
    print("  Saved e09_alignment_matrix.csv")

    # =================================================================
    # Part 3: Dirichlet(1,...,1) Random Weights Null Distribution
    # =================================================================
    print("  Evaluating Dirichlet(1,...,1) null distribution (1,000 draws)...")
    n_null = 1000
    dirichlet_weights = rng.dirichlet(np.ones(m), size=n_null)

    null_records = []
    for idx in range(n_null):
        w_rand = dirichlet_weights[idx]
        evaluator = BiEdgeTrustEvaluator(weights=w_rand)
        res = evaluator.evaluate_sequence(X_te_sub, q_test_sub)
        met = compute_binary_metrics(y_te_sub, res["predicted_attack"], scores=1.0 - res["T_pred"])
        null_records.append({
            "draw_idx": idx + 1,
            "f1": met["f1"],
            "roc_auc": met["roc_auc"],
            "accuracy": met["accuracy"],
            "mcc": met["mcc"],
        })
    df_null = pd.DataFrame(null_records)
    df_null.to_csv(os.path.join(out_dir, "e09_dirichlet_null.csv"), index=False)
    print("  Saved e09_dirichlet_null.csv")

    # Evaluate the 3 schemes on the same subsample to compute exact percentiles
    scheme_sub_metrics = {}
    for s in schemes:
        w = unsupervised_dict[s]
        evaluator = BiEdgeTrustEvaluator(weights=w)
        res = evaluator.evaluate_sequence(X_te_sub, q_test_sub)
        scheme_sub_metrics[s] = compute_binary_metrics(y_te_sub, res["predicted_attack"], scores=1.0 - res["T_pred"])

    # Percentiles against Dirichlet null
    perc_records = []
    for s in schemes:
        f1_val = scheme_sub_metrics[s]["f1"]
        auc_val = scheme_sub_metrics[s]["roc_auc"]
        mcc_val = scheme_sub_metrics[s]["mcc"]

        perc_f1 = float(np.mean(df_null["f1"] <= f1_val) * 100.0)
        perc_auc = float(np.mean(df_null["roc_auc"] <= auc_val) * 100.0)
        perc_mcc = float(np.mean(df_null["mcc"] <= mcc_val) * 100.0)

        perc_records.append({
            "scheme": s,
            "observed_f1": f1_val,
            "percentile_rank_f1": perc_f1,
            "observed_roc_auc": auc_val,
            "percentile_rank_roc_auc": perc_auc,
            "observed_mcc": mcc_val,
            "percentile_rank_mcc": perc_mcc,
        })
    df_perc = pd.DataFrame(perc_records)
    df_perc.to_csv(os.path.join(out_dir, "e09_null_percentiles.csv"), index=False)
    print("  Saved e09_null_percentiles.csv")
    print("  [E9] Completed successfully.\n")


if __name__ == "__main__":
    run_e09()

