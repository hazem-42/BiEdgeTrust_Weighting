"""
e23_shrinkage_robust_variants.py -- Phase P5 Extension: Shrinkage, Bounding, and Robust Variants.

NOTE: Clearly labeled EXTENSION. Not part of the baseline three-way comparison.

Evaluates 4 families of defensive weight engineering extensions:
  1. Linear Shrinkage toward Uniform:
     w_lambda = (1 - lambda) * w_data + lambda * (1 / m), for lambda in {0.0, 0.25, 0.50, 0.75, 1.0}
  2. Minimum Floor Bounding:
     w_floor = clip(w, w_min, 1.0) followed by simplex renormalization, for w_min in {0.005, 0.01, 0.02}
  3. Robust CRITIC (MAD-Spearman):
     Median Absolute Deviation (MAD) replaces standard deviation, and Spearman correlation replaces Pearson.
  4. Trimmed Windowing:
     Drops top and bottom 5% and 10% extreme rows per attribute before computing weights.

Outputs to results/raw/:
  - e23_extension_variants_summary.csv
  - e23_extension_pareto_front.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def compute_robust_critic_weights(X_ref: np.ndarray) -> np.ndarray:
    """Robust CRITIC: MAD instead of std, Spearman rank correlation instead of Pearson."""
    n, m = X_ref.shape
    # 1. Median Absolute Deviation (MAD)
    med = np.median(X_ref, axis=0)
    mad = np.median(np.abs(X_ref - med), axis=0)
    mad = np.where(mad < 1e-9, 1e-9, mad)

    # 2. Spearman rank correlation matrix
    spearman_mat, _ = stats.spearmanr(X_ref)
    if np.ndim(spearman_mat) == 0:
        spearman_mat = np.eye(m)

    # Replace any NaNs
    spearman_mat = np.nan_to_num(spearman_mat, nan=0.0)

    # 3. Conflict measure C_j = MAD_j * sum(1 - R_jk)
    conflict = np.sum(1.0 - spearman_mat, axis=1)
    C = mad * conflict
    C = np.where(C < 1e-12, 1e-12, C)
    return C / np.sum(C)


def run_e23():
    print("[E23 - EXTENSION] Running Phase P5: Shrinkage and Robust Extensions...")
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

    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

    m = 14
    w_unif = np.full(m, 1.0 / m)

    # Base weights
    w_ent = get_weighter("entropy").fit(X_ref)
    w_cri = get_weighter("critic").fit(X_ref)

    variants_dict = {}

    # 1. Base schemes
    variants_dict["Base_Equal"] = ("Base", "equal", w_unif)
    variants_dict["Base_Entropy"] = ("Base", "entropy", w_ent)
    variants_dict["Base_CRITIC"] = ("Base", "critic", w_cri)

    # 2. Shrinkage toward Uniform
    lambdas = [0.25, 0.50, 0.75]
    for lam in lambdas:
        variants_dict[f"Shrinkage_Entropy_lam{lam:.2f}"] = ("Shrinkage", "entropy", (1.0 - lam) * w_ent + lam * w_unif)
        variants_dict[f"Shrinkage_CRITIC_lam{lam:.2f}"] = ("Shrinkage", "critic", (1.0 - lam) * w_cri + lam * w_unif)

    # 3. Floor Bounding
    floors = [0.005, 0.01, 0.02]
    for fl in floors:
        w_ent_fl = np.maximum(w_ent, fl)
        w_ent_fl = w_ent_fl / np.sum(w_ent_fl)
        variants_dict[f"Floor_Entropy_min{fl:.3f}"] = ("Floor", "entropy", w_ent_fl)

        w_cri_fl = np.maximum(w_cri, fl)
        w_cri_fl = w_cri_fl / np.sum(w_cri_fl)
        variants_dict[f"Floor_CRITIC_min{fl:.3f}"] = ("Floor", "critic", w_cri_fl)

    # 4. Robust CRITIC (MAD-Spearman)
    w_rob_cri = compute_robust_critic_weights(X_ref)
    variants_dict["Robust_CRITIC_MAD_Spearman"] = ("Robust", "critic", w_rob_cri)

    # 5. Trimmed Windowing
    for trim_pct in [0.05, 0.10]:
        X_ref_trimmed = X_ref.copy()
        for j in range(m):
            col = X_ref_trimmed[:, j]
            lo = np.percentile(col, trim_pct * 100.0)
            hi = np.percentile(col, (1.0 - trim_pct) * 100.0)
            X_ref_trimmed[:, j] = np.clip(col, lo, hi)

        w_ent_trim = get_weighter("entropy").fit(X_ref_trimmed)
        w_cri_trim = get_weighter("critic").fit(X_ref_trimmed)
        variants_dict[f"Trimmed_Entropy_{int(trim_pct*100)}pct"] = ("Trimmed", "entropy", w_ent_trim)
        variants_dict[f"Trimmed_CRITIC_{int(trim_pct*100)}pct"] = ("Trimmed", "critic", w_cri_trim)

    # Evaluate each variant
    results = []
    scores_equ = 1.0 - np.dot(X_te_norm, w_unif)

    for var_name, (family, base_type, w_vec) in variants_dict.items():
        min_w = float(np.min(w_vec))
        max_w = float(np.max(w_vec))

        scores_te = 1.0 - np.dot(X_te_norm, w_vec)
        scores_val = 1.0 - np.dot(X_val_norm, w_vec)

        auc_te = float(roc_auc_score(y_te, scores_te))

        # TPR at 1% FPR
        thr_1 = float(np.percentile(scores_val[y_val == 0], 99.0))
        tpr_1 = float(np.sum((scores_te >= thr_1) & (y_te == 1)) / max(1, np.sum(y_te == 1)))

        # Decisions flip vs Equal Weights on test set
        pred_var = (scores_te >= thr_1).astype(int)
        thr_equ_1 = float(np.percentile((1.0 - np.dot(X_val_norm, w_unif))[y_val == 0], 99.0))
        pred_equ = (scores_equ >= thr_equ_1).astype(int)
        flips_vs_equal = int(np.sum(pred_var != pred_equ))
        flips_pct = (flips_vs_equal / len(y_te)) * 100.0

        results.append({
            "variant_name": var_name,
            "extension_family": family,
            "base_scheme": base_type,
            "min_weight": min_w,
            "max_weight": max_w,
            "decoupled_e12_roc_auc": auc_te,
            "tpr_at_1pct_fpr": tpr_1,
            "flips_count_vs_equal": flips_vs_equal,
            "flips_pct_vs_equal": flips_pct,
        })

    df_out = pd.DataFrame(results)
    df_out.to_csv(os.path.join(out_dir, "e23_extension_variants_summary.csv"), index=False)
    print("  Saved e23_extension_variants_summary.csv")

    # Pareto Front analysis: min_weight (worst-channel sensitivity) vs decoupled ROC-AUC
    pareto_rows = []
    for i, r1 in df_out.iterrows():
        # r1 is dominated if there exists r2 with min_weight >= r1 and auc >= r1 (strictly greater in at least one)
        dominated = False
        for j, r2 in df_out.iterrows():
            if (r2["min_weight"] >= r1["min_weight"] and r2["decoupled_e12_roc_auc"] >= r1["decoupled_e12_roc_auc"]):
                if (r2["min_weight"] > r1["min_weight"] or r2["decoupled_e12_roc_auc"] > r1["decoupled_e12_roc_auc"]):
                    dominated = True
                    break
        pareto_rows.append({
            "variant_name": r1["variant_name"],
            "min_weight": r1["min_weight"],
            "decoupled_e12_roc_auc": r1["decoupled_e12_roc_auc"],
            "tpr_at_1pct_fpr": r1["tpr_at_1pct_fpr"],
            "is_pareto_optimal": (not dominated),
        })

    df_pareto = pd.DataFrame(pareto_rows)
    df_pareto.to_csv(os.path.join(out_dir, "e23_extension_pareto_front.csv"), index=False)
    print("  Saved e23_extension_pareto_front.csv")
    print("  [E23 - EXTENSION] Completed successfully.\n")


if __name__ == "__main__":
    run_e23()

