"""
e01_weight_characterization.py -- Experiment 1: Weight Characterization and Diagnostics.

Evaluates:
  - 14-dim weight vectors across schemes (full data and n=600 default window).
  - Diagnostics: max, min, range, N_eff, Gini, entropy of weights, near-zero count, dominant count.
  - Pairwise similarity and distance matrices (L1, L2, Cosine, JSD, Spearman rho, Kendall tau, top-k overlap).
  - 14x14 correlation matrices (Pearson and Spearman) and mean absolute off-diagonal correlation.
  - Per-attribute dispersion statistics (std, CV, skewness, boundary fraction) and rank correlation with weights.

Outputs to results/raw/:
  - e01_weights.csv
  - e01_diagnostics.csv
  - e01_pairwise_distances.csv
  - e01_correlation_matrix.csv
  - e01_dispersion.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon, cosine

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, FEATURE_DIRECTIONS, FEATURE_UNITS, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def gini_coefficient(w: np.ndarray) -> float:
    """Computes Gini coefficient of a weight vector."""
    w = np.sort(np.asarray(w, dtype=float))
    n = len(w)
    if n == 0 or np.sum(w) == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * w)) / (n * np.sum(w)) - (n + 1.0) / n)


def weight_entropy(w: np.ndarray, eps: float = 1e-12) -> float:
    """Computes Shannon entropy of the weight distribution: H(w) = -sum(w * ln(w))."""
    w = np.asarray(w, dtype=float) + eps
    w = w / np.sum(w)
    return float(-np.sum(w * np.log(w)))


def run_e01():
    print("[E1] Running Experiment 1: Weight Characterization and Diagnostics...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load dataset (Training partition strictly used for reference weights)
    full_df, train_df, val_df, test_df = load_dataset()
    X_train_raw = train_df[TOP_14_FEATURES].to_numpy()

    # Normalization fitted strictly on training data
    bounds = fit_normalization(X_train_raw, TOP_14_FEATURES)
    X_train_norm = apply_normalization(X_train_raw, bounds, TOP_14_FEATURES)

    # Reference window of default size n = 600
    rng = np.random.default_rng(CONFIG["seeds"]["master_seed"])
    idx_win = rng.choice(len(X_train_norm), size=min(600, len(X_train_norm)), replace=False)
    X_ref_win = X_train_norm[idx_win]

    schemes = ["entropy", "critic", "equal"]

    # --- Compute Weights on Full Training Set and Default Window (n=600) ---
    weights_full = {}
    weights_win = {}
    weights_raw = {}

    for s in schemes:
        weighter = get_weighter(s)
        weights_full[s] = weighter.fit(X_train_norm)
        weights_win[s] = weighter.fit(X_ref_win)
        weights_raw[s] = weighter.fit_raw(X_ref_win)

    # Table of weights
    weight_records = []
    for j, feat in enumerate(TOP_14_FEATURES):
        rec = {
            "index": j + 1,
            "attribute": feat,
            "direction": FEATURE_DIRECTIONS[feat],
            "unit": FEATURE_UNITS[feat],
            "entropy_weight_full": weights_full["entropy"][j],
            "critic_weight_full": weights_full["critic"][j],
            "equal_weight_full": weights_full["equal"][j],
            "entropy_weight_win600": weights_win["entropy"][j],
            "critic_weight_win600": weights_win["critic"][j],
            "equal_weight_win600": weights_win["equal"][j],
            "entropy_raw_win600": weights_raw["entropy"][j],
            "critic_raw_win600": weights_raw["critic"][j],
            "equal_raw_win600": weights_raw["equal"][j],
        }
        weight_records.append(rec)
    df_weights = pd.DataFrame(weight_records)

    # Rank per scheme (1 = highest weight)
    for s in schemes:
        df_weights[f"{s}_rank_win600"] = df_weights[f"{s}_weight_win600"].rank(ascending=False, method="min").astype(int)

    df_weights.to_csv(os.path.join(out_dir, "e01_weights.csv"), index=False)
    print(f"  Saved e01_weights.csv ({len(df_weights)} attributes)")

    # --- Diagnostics per Scheme (on default window n=600) ---
    diag_records = []
    for s in schemes:
        w = weights_win[s]
        n_eff = 1.0 / np.sum(w ** 2)
        gini = gini_coefficient(w)
        h_w = weight_entropy(w)
        switched_off = int(np.sum(w < 0.01))
        dominant = int(np.sum(w > 0.15))
        diag_records.append({
            "scheme": s,
            "min_weight": float(np.min(w)),
            "max_weight": float(np.max(w)),
            "weight_range": float(np.max(w) - np.min(w)),
            "effective_n_attributes": float(n_eff),
            "gini_coefficient": float(gini),
            "shannon_entropy_of_weights": float(h_w),
            "switched_off_count_lt_001": switched_off,
            "dominant_count_gt_015": dominant,
        })
    df_diag = pd.DataFrame(diag_records)
    df_diag.to_csv(os.path.join(out_dir, "e01_diagnostics.csv"), index=False)
    print("  Saved e01_diagnostics.csv")

    # --- Pairwise Distances and Similarities ---
    pairwise_records = []
    for i, s1 in enumerate(schemes):
        for j, s2 in enumerate(schemes):
            if i >= j:
                continue
            w1 = weights_win[s1]
            w2 = weights_win[s2]
            l1_dist = float(np.sum(np.abs(w1 - w2)))
            l2_dist = float(np.linalg.norm(w1 - w2))
            cos_sim = float(1.0 - cosine(w1, w2)) if np.linalg.norm(w1) > 0 and np.linalg.norm(w2) > 0 else 1.0
            jsd = float(jensenshannon(w1, w2))
            spearman_rho, _ = stats.spearmanr(w1, w2)
            kendall_tau, _ = stats.kendalltau(w1, w2)

            # Top-3 and Top-5 Overlap
            top3_1 = set(np.argsort(w1)[-3:])
            top3_2 = set(np.argsort(w2)[-3:])
            top5_1 = set(np.argsort(w1)[-5:])
            top5_2 = set(np.argsort(w2)[-5:])

            overlap_top3 = len(top3_1.intersection(top3_2)) / 3.0
            overlap_top5 = len(top5_1.intersection(top5_2)) / 5.0

            pairwise_records.append({
                "pair": f"{s1}_vs_{s2}",
                "scheme1": s1,
                "scheme2": s2,
                "L1_distance": l1_dist,
                "L2_distance": l2_dist,
                "cosine_similarity": cos_sim,
                "jensen_shannon_divergence": jsd,
                "spearman_rho": float(spearman_rho),
                "kendall_tau": float(kendall_tau),
                "top3_overlap_fraction": overlap_top3,
                "top5_overlap_fraction": overlap_top5,
            })
    df_pairwise = pd.DataFrame(pairwise_records)
    df_pairwise.to_csv(os.path.join(out_dir, "e01_pairwise_distances.csv"), index=False)
    print("  Saved e01_pairwise_distances.csv")

    # --- Correlation Structure (14x14) on Default Window ---
    df_ref = pd.DataFrame(X_ref_win, columns=TOP_14_FEATURES)
    pearson_corr = df_ref.corr(method="pearson")
    spearman_corr = df_ref.corr(method="spearman")

    pearson_corr.to_csv(os.path.join(out_dir, "e01_correlation_matrix_pearson.csv"))
    spearman_corr.to_csv(os.path.join(out_dir, "e01_correlation_matrix_spearman.csv"))

    # Mean absolute off-diagonal correlation
    corr_mat = pearson_corr.to_numpy()
    m = len(TOP_14_FEATURES)
    mask_offdiag = ~np.eye(m, dtype=bool)
    mean_abs_offdiag = float(np.mean(np.abs(corr_mat[mask_offdiag])))
    print(f"  Mean Absolute Off-Diagonal Pearson Correlation: {mean_abs_offdiag:.4f}")

    # --- Per-Attribute Dispersion Statistics ---
    disp_records = []
    for j, feat in enumerate(TOP_14_FEATURES):
        col = X_ref_win[:, j]
        std_val = float(np.std(col, ddof=1))
        mean_val = float(np.mean(col))
        cv_val = float(std_val / mean_val) if mean_val > 1e-6 else 0.0
        skew_val = float(stats.skew(col))
        boundary_frac = float(np.mean((col < 0.05) | (col > 0.95)))
        mean_offdiag_corr = float(np.mean(np.abs(corr_mat[j, mask_offdiag[j]])))

        disp_records.append({
            "attribute": feat,
            "mean": mean_val,
            "std": std_val,
            "coefficient_of_variation": cv_val,
            "skewness": skew_val,
            "boundary_fraction": boundary_frac,
            "mean_abs_correlation": mean_offdiag_corr,
            "entropy_weight": weights_win["entropy"][j],
            "critic_weight": weights_win["critic"][j],
            "equal_weight": weights_win["equal"][j],
        })
    df_disp = pd.DataFrame(disp_records)

    # Rank correlation between dispersion (std) and scheme weights
    rho_ent_disp, _ = stats.spearmanr(df_disp["std"], df_disp["entropy_weight"])
    rho_cri_disp, _ = stats.spearmanr(df_disp["std"], df_disp["critic_weight"])
    rho_cri_corr, _ = stats.spearmanr(df_disp["mean_abs_correlation"], df_disp["critic_weight"])

    df_disp["spearman_rho_std_vs_entropy"] = float(rho_ent_disp)
    df_disp["spearman_rho_std_vs_critic"] = float(rho_cri_disp)
    df_disp["spearman_rho_corr_vs_critic"] = float(rho_cri_corr)
    df_disp.to_csv(os.path.join(out_dir, "e01_dispersion.csv"), index=False)
    print(f"  Saved e01_dispersion.csv (Spearman rho std vs CRITIC: {rho_cri_disp:.4f})")
    print("  [E1] Completed successfully.\n")


if __name__ == "__main__":
    run_e01()

