"""
e06_robustness.py -- Experiment 6: Robustness to Data Conditions and Stress Testing.

Sweeps across 8 stress dimensions:
  1. Gaussian measurement noise: sigma in {0.01, 0.02, 0.05, 0.10, 0.20}
  2. Missing completely at random (MCAR): missing_rate in {0.01, 0.05, 0.10, 0.20, 0.30}
  3. Outlier injection: outlier_rate in {0.005, 0.01, 0.02, 0.05}
  4. Class-prior shift: attack share in reference window in {0.01, 0.05, 0.10, 0.30, 0.50, 0.70}
  5. Reference-window contamination: contamination in {0.0, 0.10, 0.20, 0.30, 0.50}
  6. Cold start: reference window size in {50, 100, 200}
  7. Normalization sensitivity: min-max, robust (median/IQR), quantile transform, z-score + sigmoid
  8. Attribute ablation: all 14, random subsets of 7 & 10, leave-one-out (14 runs), top-1/top-3 removal

Outputs to results/raw/:
  - e06_robustness_sweeps.csv
  - e06_normalization_sensitivity.csv
  - e06_attribute_ablation.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import RobustScaler, QuantileTransformer, StandardScaler
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    BiEdgeTrustEvaluator, compute_binary_metrics,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e06():
    print("[E6] Running Experiment 6: Robustness to Data Conditions and Stress Testing...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    _, train_df, _, test_df = load_dataset()
    X_tr_raw = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te_raw = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Subsample test set for faster evaluation across dozens of stress sweeps (10,000 flows)
    sub_te_idx = rng.choice(len(X_te_raw), size=min(10000, len(X_te_raw)), replace=False)
    X_te_sub = X_te_raw[sub_te_idx]
    y_te_sub = y_te[sub_te_idx]

    # Fit LightGBM Layer 1
    lgb_model = lgb.LGBMClassifier(
        n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1
    )
    lgb_model.fit(X_tr_raw, y_tr)
    q_test = lgb_model.predict_proba(X_te_sub)[:, 1]

    # Baseline clean normalization and weights
    bounds_clean = fit_normalization(X_tr_raw, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr_raw, bounds_clean, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te_sub, bounds_clean, TOP_14_FEATURES)

    # Clean reference window n=600
    ref_idx = rng.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
    X_ref_clean = X_tr_norm[ref_idx].copy()

    schemes = ["entropy", "critic", "equal"]
    clean_weights = {s: get_weighter(s).fit(X_ref_clean) for s in schemes}

    robust_records = []

    # Helper evaluation function
    def eval_stress(X_ref_stressed, factor_name, level_val, X_test_eval=X_te_norm):
        for s in schemes:
            weighter = get_weighter(s)
            w_stressed = weighter.fit(X_ref_stressed)
            l1_shift = float(np.sum(np.abs(w_stressed - clean_weights[s])))

            evaluator = BiEdgeTrustEvaluator(weights=w_stressed)
            res = evaluator.evaluate_flows(X_test_eval, q_test)
            met = compute_binary_metrics(y_te_sub, res["predicted_attack"], scores=res["attack_scores"],
                                         protocol="Robustness_Sweep", scheme=s, enforce_sanity_gate=False)

            robust_records.append({
                "factor": factor_name,
                "stress_level": str(level_val),
                "scheme": s,
                "weight_shift_l1": l1_shift,
                "f1": met["f1"],
                "roc_auc": met["roc_auc"],
                "mcc": met["mcc"],
                "accuracy": met["accuracy"],
            })

    # 1. Gaussian Measurement Noise (sigma in {0.01, 0.02, 0.05, 0.10, 0.20})
    print("  Stress factor 1: Gaussian Measurement Noise...")
    for sig in [0.01, 0.02, 0.05, 0.10, 0.20]:
        noise = rng.normal(0, sig, size=X_ref_clean.shape)
        X_ref_noisy = np.clip(X_ref_clean + noise, 0.0, 1.0)
        eval_stress(X_ref_noisy, "Gaussian_Noise", sig)

    # 2. Missing Values MCAR (missing_rate in {0.01, 0.05, 0.10, 0.20, 0.30})
    print("  Stress factor 2: Missing Values (MCAR)...")
    for m_rate in [0.01, 0.05, 0.10, 0.20, 0.30]:
        mask_miss = rng.uniform(0, 1, size=X_ref_clean.shape) < m_rate
        X_ref_miss = X_ref_clean.copy()
        # Imputation rule: attribute median of available values
        for j in range(14):
            valid_vals = X_ref_clean[~mask_miss[:, j], j]
            med = np.median(valid_vals) if len(valid_vals) > 0 else 0.5
            X_ref_miss[mask_miss[:, j], j] = med
        eval_stress(X_ref_miss, "Missing_Values_MCAR", m_rate)

    # 3. Outlier Injection (outlier_rate in {0.005, 0.01, 0.02, 0.05})
    print("  Stress factor 3: Outlier Injection...")
    for o_rate in [0.005, 0.01, 0.02, 0.05]:
        X_ref_out = X_ref_clean.copy()
        n_out = int(round(o_rate * len(X_ref_out)))
        out_rows = rng.choice(len(X_ref_out), size=n_out, replace=False)
        X_ref_out[out_rows] = rng.uniform(0.9, 1.0, size=(n_out, 14)) # Extreme spikes
        eval_stress(X_ref_out, "Outlier_Injection", o_rate)

    # 4. Class-Prior Shift (attack share in reference window in {0.01, 0.05, 0.10, 0.30, 0.50, 0.70})
    print("  Stress factor 4: Class-Prior Shift...")
    benign_pool = X_tr_norm[y_tr == 0]
    attack_pool = X_tr_norm[y_tr == 1]
    n_ref = 600

    for a_share in [0.01, 0.05, 0.10, 0.30, 0.50, 0.70]:
        n_a = int(round(a_share * n_ref))
        n_b = n_ref - n_a
        idx_b = rng.choice(len(benign_pool), size=n_b, replace=(len(benign_pool) < n_b))
        idx_a = rng.choice(len(attack_pool), size=n_a, replace=False)
        X_ref_prior = np.vstack([benign_pool[idx_b], attack_pool[idx_a]])
        eval_stress(X_ref_prior, "Class_Prior_Shift", a_share)

    # 5. Reference-Window Contamination ({0.0, 0.10, 0.20, 0.30, 0.50})
    print("  Stress factor 5: Reference-Window Contamination...")
    # Reference window starts 100% benign, contaminated with attack rows
    idx_b_pure = rng.choice(len(benign_pool), size=n_ref, replace=True)
    X_ref_pure = benign_pool[idx_b_pure].copy()
    for contam in [0.0, 0.10, 0.20, 0.30, 0.50]:
        n_contam = int(round(contam * n_ref))
        X_ref_c = X_ref_pure.copy()
        if n_contam > 0:
            idx_a_c = rng.choice(len(attack_pool), size=n_contam, replace=False)
            X_ref_c[:n_contam] = attack_pool[idx_a_c]
        eval_stress(X_ref_c, "Contamination", contam)

    # 6. Cold Start (reference windows of 50, 100, 200 rows)
    print("  Stress factor 6: Cold Start...")
    for cs_n in [50, 100, 200]:
        idx_cs = rng.choice(len(X_tr_norm), size=cs_n, replace=False)
        eval_stress(X_tr_norm[idx_cs], "Cold_Start", cs_n)

    df_rob = pd.DataFrame(robust_records)
    df_rob.to_csv(os.path.join(out_dir, "e06_robustness_sweeps.csv"), index=False)
    print("  Saved e06_robustness_sweeps.csv")

    # =================================================================
    # Normalization Sensitivity Analysis
    # =================================================================
    print("  Evaluating Normalization Sensitivity (Min-Max, Robust, Quantile, Z-Score+Sigmoid)...")
    norm_records = []
    norm_methods = {
        "MinMax": lambda tr, te: (
            apply_normalization(tr, fit_normalization(tr)),
            apply_normalization(te, fit_normalization(tr))
        ),
        "Robust_Median_IQR": lambda tr, te: (
            np.clip(RobustScaler().fit(tr).transform(tr) / 4.0 + 0.5, 0.0, 1.0),
            np.clip(RobustScaler().fit(tr).transform(te) / 4.0 + 0.5, 0.0, 1.0)
        ),
        "Quantile_Transform": lambda tr, te: (
            QuantileTransformer(n_quantiles=100, random_state=master_seed).fit(tr).transform(tr),
            QuantileTransformer(n_quantiles=100, random_state=master_seed).fit(tr).transform(te)
        ),
        "ZScore_Sigmoid": lambda tr, te: (
            1.0 / (1.0 + np.exp(-StandardScaler().fit(tr).transform(tr))),
            1.0 / (1.0 + np.exp(-StandardScaler().fit(tr).transform(te)))
        )
    }

    for n_name, n_func in norm_methods.items():
        tr_norm_m, te_norm_m = n_func(X_tr_raw, X_te_sub)
        X_ref_m = tr_norm_m[ref_idx]
        for s in schemes:
            weighter = get_weighter(s)
            w_m = weighter.fit(X_ref_m)
            evaluator = BiEdgeTrustEvaluator(weights=w_m)
            res = evaluator.evaluate_flows(te_norm_m, q_test)
            met = compute_binary_metrics(y_te_sub, res["predicted_attack"], scores=res["attack_scores"],
                                         protocol="Norm_Sensitivity", scheme=s, enforce_sanity_gate=False)
            norm_records.append({
                "normalization_method": n_name,
                "scheme": s,
                "f1": met["f1"],
                "roc_auc": met["roc_auc"],
                "mcc": met["mcc"],
                "accuracy": met["accuracy"],
            })
    df_norm = pd.DataFrame(norm_records)
    df_norm.to_csv(os.path.join(out_dir, "e06_normalization_sensitivity.csv"), index=False)
    print("  Saved e06_normalization_sensitivity.csv")

    # =================================================================
    # Attribute Subset Sensitivity and Leave-One-Out Ablation
    # =================================================================
    print("  Evaluating Attribute Ablations and Leave-One-Out...")
    ablation_records = []

    # Leave-One-Attribute-Out (14 runs)
    for j_out, feat_out in enumerate(TOP_14_FEATURES):
        keep_idx = [i for i in range(14) if i != j_out]
        X_ref_loo = X_ref_clean[:, keep_idx]
        X_te_loo = X_te_norm[:, keep_idx]

        for s in schemes:
            weighter = get_weighter(s)
            w_loo = weighter.fit(X_ref_loo)
            evaluator = BiEdgeTrustEvaluator(weights=w_loo)
            res = evaluator.evaluate_flows(X_te_loo, q_test)
            met = compute_binary_metrics(y_te_sub, res["predicted_attack"], scores=res["attack_scores"],
                                         protocol="Leave_One_Out", scheme=s, enforce_sanity_gate=False)

            base_f1 = next(r["f1"] for r in robust_records if r["factor"] == "Contamination" and r["stress_level"] == "0.0" and r["scheme"] == s)
            f1_drop = base_f1 - met["f1"]

            ablation_records.append({
                "ablation_type": "Leave_One_Out",
                "removed_attribute": feat_out,
                "n_attributes": 13,
                "scheme": s,
                "f1": met["f1"],
                "f1_drop": f1_drop,
                "roc_auc": met["roc_auc"],
                "mcc": met["mcc"],
            })

    # Removal of Top-1 and Top-3 dominant attributes per scheme
    for s in schemes:
        base_f1_s = next(r["f1"] for r in robust_records if r["factor"] == "Contamination" and r["stress_level"] == "0.0" and r["scheme"] == s)
        w_orig = clean_weights[s]
        ranked_desc = np.argsort(w_orig)[::-1]

        # Remove Top-1
        top1_idx = ranked_desc[0]
        keep_top1 = [i for i in range(14) if i != top1_idx]
        w_sub1 = get_weighter(s).fit(X_ref_clean[:, keep_top1])
        res1 = BiEdgeTrustEvaluator(weights=w_sub1).evaluate_flows(X_te_norm[:, keep_top1], q_test)
        met1 = compute_binary_metrics(y_te_sub, res1["predicted_attack"], scores=res1["attack_scores"],
                                      protocol="Remove_Top1", scheme=s, enforce_sanity_gate=False)
        ablation_records.append({
            "ablation_type": "Remove_Top1_Dominant",
            "removed_attribute": TOP_14_FEATURES[top1_idx],
            "n_attributes": 13,
            "scheme": s,
            "f1": met1["f1"],
            "f1_drop": base_f1_s - met1["f1"],
            "roc_auc": met1["roc_auc"],
            "mcc": met1["mcc"],
        })

        # Remove Top-3
        top3_idx = ranked_desc[:3]
        keep_top3 = [i for i in range(14) if i not in top3_idx]
        w_sub3 = get_weighter(s).fit(X_ref_clean[:, keep_top3])
        res3 = BiEdgeTrustEvaluator(weights=w_sub3).evaluate_flows(X_te_norm[:, keep_top3], q_test)
        met3 = compute_binary_metrics(y_te_sub, res3["predicted_attack"], scores=res3["attack_scores"],
                                      protocol="Remove_Top3", scheme=s, enforce_sanity_gate=False)
        ablation_records.append({
            "ablation_type": "Remove_Top3_Dominant",
            "removed_attribute": f"{TOP_14_FEATURES[top3_idx[0]]}+{TOP_14_FEATURES[top3_idx[1]]}+{TOP_14_FEATURES[top3_idx[2]]}",
            "n_attributes": 11,
            "scheme": s,
            "f1": met3["f1"],
            "f1_drop": base_f1_s - met3["f1"],
            "roc_auc": met3["roc_auc"],
            "mcc": met3["mcc"],
        })

    df_abl = pd.DataFrame(ablation_records)
    df_abl.to_csv(os.path.join(out_dir, "e06_attribute_ablation.csv"), index=False)
    print("  Saved e06_attribute_ablation.csv")
    print("  [E6] Completed successfully.\n")


if __name__ == "__main__":
    run_e06()

