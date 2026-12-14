"""
e07_adversarial_manipulation.py -- Experiment 7: Adversarial Reference-Window Poisoning.

Evaluates:
  - Reference window contamination fraction f in {0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30}.
  - Three informed attacker strategies:
      1. Variance Suppression: crafts constant values for top discriminative features to deflate dispersion.
      2. Correlation Injection: crafts correlated pairs to deflate CRITIC conflict term.
      3. Distribution Flattening: flattens feature distribution to maximize entropy and suppress weight.
  - One uninformed baseline: Random noise crafting.
  - Optional extension (explicitly labeled EXTENSION):
      Robust Trimmed Entropy, Robust MAD CRITIC, and Weight-Clipping Defense.
  - Metrics: L1 weight shift, rank displacement of top-3 features, weight of top supervised feature,
             F1, MCC, ROC-AUC, TPR@5% FPR, and attacker budget to degrade (f for 5% and 10% drop).

Outputs to results/raw/:
  - e07_adversarial_results.csv
  - e07_adversarial_budgets.csv
  - e07_defense_extensions.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    BiEdgeTrustEvaluator, compute_binary_metrics,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e07():
    print("[E7] Running Experiment 7: Adversarial Reference-Window Poisoning...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    _, train_df, _, test_df = load_dataset()
    X_tr_raw = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te_raw = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Subsample test set for faster sweep (10,000 flows)
    sub_te_idx = rng.choice(len(X_te_raw), size=min(10000, len(X_te_raw)), replace=False)
    X_te_sub = X_te_raw[sub_te_idx]
    y_te_sub = y_te[sub_te_idx]

    # Layer 1 LightGBM
    lgb_model = lgb.LGBMClassifier(
        n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1
    )
    lgb_model.fit(X_tr_raw, y_tr)
    q_test = lgb_model.predict_proba(X_te_sub)[:, 1]

    # Normalized data
    bounds = fit_normalization(X_tr_raw, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr_raw, bounds, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te_sub, bounds, TOP_14_FEATURES)

    # Baseline clean reference window n=600
    ref_idx = rng.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
    X_ref_clean = X_tr_norm[ref_idx].copy()
    n_ref = len(X_ref_clean)

    schemes = ["entropy", "critic", "equal"]
    clean_weights = {s: get_weighter(s).fit(X_ref_clean) for s in schemes}

    # Identify top discriminative feature (e.g. Rate = index 0)
    top_feature_idx = 0
    clean_top3 = {s: set(np.argsort(clean_weights[s])[-3:]) for s in schemes}

    fractions = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    strategies = ["Variance_Suppression", "Correlation_Injection", "Distribution_Flattening", "Uninformed_Random"]

    results_records = []

    for strat in strategies:
        print(f"  Evaluating Adversarial Strategy: {strat}...")
        for f in fractions:
            n_poison = int(round(f * n_ref))
            X_ref_poisoned = X_ref_clean.copy()

            if n_poison > 0:
                p_idx = rng.choice(n_ref, size=n_poison, replace=False)

                if strat == "Variance_Suppression":
                    # Force top discriminative attributes to near-constant mean value
                    mean_val = np.mean(X_ref_clean[:, top_feature_idx])
                    X_ref_poisoned[p_idx, top_feature_idx] = mean_val + rng.normal(0, 1e-4, size=n_poison)

                elif strat == "Correlation_Injection":
                    # Inject collinear relationship between top feature (idx 0) and other features
                    col_target = 1 # urg_count
                    X_ref_poisoned[p_idx, top_feature_idx] = X_ref_clean[p_idx, col_target] + rng.normal(0, 1e-4, size=n_poison)

                elif strat == "Distribution_Flattening":
                    # Spread attribute across uniform grid [0, 1] to maximize entropy
                    X_ref_poisoned[p_idx, top_feature_idx] = rng.uniform(0.0, 1.0, size=n_poison)

                elif strat == "Uninformed_Random":
                    # Random independent uniform noise
                    X_ref_poisoned[p_idx] = rng.uniform(0.0, 1.0, size=(n_poison, 14))

            # Evaluate each scheme
            for s in schemes:
                weighter = get_weighter(s)
                w_p = weighter.fit(X_ref_poisoned)

                # Metrics
                l1_shift = float(np.sum(np.abs(w_p - clean_weights[s])))
                top_feat_w = float(w_p[top_feature_idx])

                # Rank displacement of clean top 3
                curr_ranks = stats.rankdata(-w_p, method="min")
                clean_ranks = stats.rankdata(-clean_weights[s], method="min")
                rank_disp = float(np.mean([abs(curr_ranks[idx] - clean_ranks[idx]) for idx in clean_top3[s]]))

                evaluator = BiEdgeTrustEvaluator(weights=w_p)
                res = evaluator.evaluate_sequence(X_te_norm, q_test)
                met = compute_binary_metrics(y_te_sub, res["predicted_attack"], scores=1.0 - res["T_pred"])

                results_records.append({
                    "strategy": strat,
                    "attacker_fraction_f": f,
                    "scheme": s,
                    "weight_shift_l1": l1_shift,
                    "rank_displacement_top3": rank_disp,
                    "weight_top_feature": top_feat_w,
                    "f1": met["f1"],
                    "mcc": met["mcc"],
                    "roc_auc": met["roc_auc"],
                    "tpr_at_5pct_fpr": met["tpr_at_fpr_5pct"],
                    "accuracy": met["accuracy"],
                })

    df_adv = pd.DataFrame(results_records)
    df_adv.to_csv(os.path.join(out_dir, "e07_adversarial_results.csv"), index=False)
    print("  Saved e07_adversarial_results.csv")

    # =================================================================
    # Attacker Budget to Degrade Analysis
    # =================================================================
    budget_records = []
    for strat in strategies:
        for s in schemes:
            sub = df_adv[(df_adv["strategy"] == strat) & (df_adv["scheme"] == s)].sort_values("attacker_fraction_f")
            clean_f1 = sub[sub["attacker_fraction_f"] == 0.0]["f1"].values[0]

            # Find budget for 5% drop
            drop_5_budget = "Immune / Not Reached"
            drop_10_budget = "Immune / Not Reached"

            for _, row in sub.iterrows():
                rel_drop = (clean_f1 - row["f1"]) / clean_f1 if clean_f1 > 0 else 0.0
                if rel_drop >= 0.05 and drop_5_budget == "Immune / Not Reached":
                    drop_5_budget = f"{row['attacker_fraction_f']:.2f}"
                if rel_drop >= 0.10 and drop_10_budget == "Immune / Not Reached":
                    drop_10_budget = f"{row['attacker_fraction_f']:.2f}"

            budget_records.append({
                "strategy": strat,
                "scheme": s,
                "clean_f1": float(clean_f1),
                "budget_for_5pct_f1_drop": drop_5_budget,
                "budget_for_10pct_f1_drop": drop_10_budget,
            })
    df_budg = pd.DataFrame(budget_records)
    df_budg.to_csv(os.path.join(out_dir, "e07_adversarial_budgets.csv"), index=False)
    print("  Saved e07_adversarial_budgets.csv")

    # =================================================================
    # EXTENSION: Robust Defenses (Trimmed Entropy, MAD CRITIC, Weight Clipping)
    # Clearly labeled as EXTENSION
    # =================================================================
    print("  Evaluating EXTENSION: Robust Defenses against Poisoning...")
    defense_records = []

    def robust_trimmed_entropy(X, trim_frac=0.05):
        # Trims upper and lower 5% outliers per attribute before entropy calculation
        X_trimmed = np.zeros_like(X)
        for j in range(14):
            col = X[:, j]
            lo, hi = np.percentile(col, [trim_frac * 100, (1 - trim_frac) * 100])
            X_trimmed[:, j] = np.clip(col, lo, hi)
        return get_weighter("entropy").fit(X_trimmed)

    def robust_mad_critic(X):
        # Uses Median Absolute Deviation (MAD) instead of std, and Spearman instead of Pearson
        mad = stats.median_abs_deviation(X, axis=0)
        df_x = pd.DataFrame(X)
        R_spearman = df_x.corr(method="spearman").to_numpy()
        np.nan_to_num(R_spearman, copy=False, nan=0.0)
        conflict = np.sum(1.0 - R_spearman, axis=1)
        C = mad * conflict
        sum_C = np.sum(C)
        return (C / sum_C) if sum_C > 1e-12 else np.full(14, 1.0 / 14)

    def weight_clipping_defense(w, cap=0.15, floor=0.02):
        w_clipped = np.clip(w, floor, cap)
        return w_clipped / np.sum(w_clipped)

    for f in [0.0, 0.05, 0.10, 0.20, 0.30]:
        n_p = int(round(f * n_ref))
        X_c = X_ref_clean.copy()
        if n_p > 0:
            p_idx = rng.choice(n_ref, size=n_p, replace=False)
            X_c[p_idx, top_feature_idx] = np.mean(X_ref_clean[:, top_feature_idx]) # Variance suppression

        # Defenses
        w_defenses = {
            "Standard_Entropy": get_weighter("entropy").fit(X_c),
            "Trimmed_Entropy (EXTENSION)": robust_trimmed_entropy(X_c),
            "Standard_CRITIC": get_weighter("critic").fit(X_c),
            "MAD_CRITIC (EXTENSION)": robust_mad_critic(X_c),
            "Clipped_CRITIC (EXTENSION)": weight_clipping_defense(get_weighter("critic").fit(X_c)),
            "Equal_Weights (Baseline)": get_weighter("equal").fit(X_c),
        }

        for d_name, w_def in w_defenses.items():
            res = BiEdgeTrustEvaluator(weights=w_def).evaluate_sequence(X_te_norm, q_test)
            met = compute_binary_metrics(y_te_sub, res["predicted_attack"], scores=1.0 - res["T_pred"])
            defense_records.append({
                "label": "EXTENSION" if "EXTENSION" in d_name else "STANDARD",
                "variant": d_name,
                "attacker_fraction_f": f,
                "f1": met["f1"],
                "roc_auc": met["roc_auc"],
                "mcc": met["mcc"],
            })

    df_def = pd.DataFrame(defense_records)
    df_def.to_csv(os.path.join(out_dir, "e07_defense_extensions.csv"), index=False)
    print("  Saved e07_defense_extensions.csv")
    print("  [E7] Completed successfully.\n")


if __name__ == "__main__":
    run_e07()

