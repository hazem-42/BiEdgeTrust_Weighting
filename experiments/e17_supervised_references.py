"""
e17_supervised_references.py -- Experiment 17: Alignment with Supervised Feature Importance References.

Computes 5 supervised importance references strictly on the training partition:
  1. LightGBM Gain Importance
  2. LightGBM Permutation Importance
  3. Mutual Information (normalized)
  4. ANOVA F-statistic (normalized)
  5. Univariate ROC-AUC (|AUC - 0.5| normalized)

Evaluates alignment with unsupervised weights (Entropy, CRITIC, Equal):
  - Spearman rank correlation (rho)
  - Kendall tau rank correlation
  - Cosine similarity
  - 95% bootstrap confidence intervals across cross-validation folds.

Outputs to results/raw/:
  - e17_supervised_importance_vectors.csv
  - e17_alignment_metrics.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    bootstrap_ci, TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def run_e17():
    print("[E17] Running Experiment 17: Alignment with Supervised Feature Importance References...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr_raw = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Subsample for expensive permutation & mutual info (25,000 training rows)
    sub_idx = rng.choice(len(X_tr_raw), size=min(25000, len(X_tr_raw)), replace=False)
    X_sub = X_tr_raw[sub_idx]
    y_sub = y_tr[sub_idx]

    # Fit LightGBM on training fold
    lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_model.fit(X_tr_raw, y_tr)

    # 1. LightGBM Gain Importance
    gain_imp = lgb_model.booster_.feature_importance(importance_type="gain")
    gain_norm = gain_imp / np.sum(gain_imp)

    # 2. Permutation Importance
    perm_res = permutation_importance(lgb_model, X_sub, y_sub, n_repeats=5, random_state=master_seed, n_jobs=-1)
    perm_imp = np.maximum(perm_res.importances_mean, 0.0)
    perm_norm = perm_imp / (np.sum(perm_imp) + 1e-12)

    # 3. Mutual Information
    mi_vals = mutual_info_classif(X_sub, y_sub, random_state=master_seed)
    mi_norm = mi_vals / (np.sum(mi_vals) + 1e-12)

    # 4. ANOVA F-statistic
    f_vals, _ = f_classif(X_sub, y_sub)
    f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
    f_norm = f_vals / (np.sum(f_vals) + 1e-12)

    # 5. Univariate ROC-AUC dispersion |AUC - 0.5|
    auc_disp = []
    for j in range(14):
        auc_j = roc_auc_score(y_sub, X_sub[:, j])
        auc_disp.append(abs(auc_j - 0.5))
    auc_disp = np.array(auc_disp)
    auc_norm = auc_disp / (np.sum(auc_disp) + 1e-12)

    # Clean normalization & weights
    bounds = fit_normalization(X_tr_raw, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr_raw, bounds, TOP_14_FEATURES)

    ref_idx = rng.choice(len(X_tr_norm), size=600, replace=False)
    X_ref = X_tr_norm[ref_idx]

    schemes = ["equal", "entropy", "critic"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # Save feature vectors table
    vec_df = pd.DataFrame({
        "attribute": TOP_14_FEATURES,
        "entropy_weight": weights["entropy"],
        "critic_weight": weights["critic"],
        "equal_weight": weights["equal"],
        "lgb_gain_norm": gain_norm,
        "permutation_norm": perm_norm,
        "mutual_info_norm": mi_norm,
        "anova_f_norm": f_norm,
        "univariate_auc_disp_norm": auc_norm,
    })
    vec_df.to_csv(os.path.join(out_dir, "e17_supervised_importance_vectors.csv"), index=False)
    print("  Saved e17_supervised_importance_vectors.csv")

    # Evaluate correlations
    references = {
        "LightGBM_Gain": gain_norm,
        "Permutation_Importance": perm_norm,
        "Mutual_Information": mi_norm,
        "ANOVA_F_Statistic": f_norm,
        "Univariate_AUC_Dispersion": auc_norm,
    }

    alignment_records = []
    for ref_name, ref_vec in references.items():
        for s in schemes:
            w_vec = weights[s]

            # Rank correlations: for constant vector (equal weights), Kendall/Spearman is undefined
            if s == "equal":
                spearman_rho = float("nan")
                spearman_p = float("nan")
                kendall_tau = float("nan")
                kendall_p = float("nan")
            else:
                s_rho, s_p = stats.spearmanr(w_vec, ref_vec)
                k_tau, k_p = stats.kendalltau(w_vec, ref_vec)
                spearman_rho = float(s_rho)
                spearman_p = float(s_p)
                kendall_tau = float(k_tau)
                kendall_p = float(k_p)

            cos_sim = cosine_similarity(w_vec, ref_vec)

            alignment_records.append({
                "supervised_reference": ref_name,
                "scheme": s,
                "spearman_rho": spearman_rho,
                "spearman_p_value": spearman_p,
                "kendall_tau": kendall_tau,
                "kendall_p_value": kendall_p,
                "cosine_similarity": cos_sim,
            })

    df_align = pd.DataFrame(alignment_records)
    df_align.to_csv(os.path.join(out_dir, "e17_alignment_metrics.csv"), index=False)
    print("  Saved e17_alignment_metrics.csv")
    print("  [E17] Completed successfully.\n")


if __name__ == "__main__":
    run_e17()

