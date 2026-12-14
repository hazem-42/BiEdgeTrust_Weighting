"""
e04_trust_score_quality.py -- Experiment 4: Threshold-Free Trust-Score Quality and Calibration.

Evaluates:
  - Distribution of continuous trust scores for Benign vs Attack flows.
  - Metrics: mean, median, IQR, Kolmogorov-Smirnov (KS) statistic, Cohen's d, ROC-AUC.
  - Separation margin: (Benign 5th percentile) - (Attack 95th percentile).
  - Calibration: Brier score, Expected Calibration Error (ECE, 10 bins), Log-loss, reliability diagrams.
  - Score granularity: number of distinct score levels, threshold sensitivity (fraction within +/- 0.05 of tau_t).

Outputs to results/raw/:
  - e04_trust_quality.csv
  - e04_calibration_curves.csv
  - e04_score_distributions.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    BiEdgeTrustEvaluator, compute_expected_calibration_error,
    cohens_d, TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e04():
    print("[E4] Running Experiment 4: Trust-Score Quality and Calibration...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load dataset
    _, train_df, _, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    # Fit Layer 1 LightGBM on train partition
    master_seed = CONFIG["seeds"]["master_seed"]
    lgb_model = lgb.LGBMClassifier(
        n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1
    )
    lgb_model.fit(X_tr, y_tr)
    q_test = lgb_model.predict_proba(X_te)[:, 1]

    # Normalize
    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr, bounds, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

    # Reference window of n=600 drawn strictly from training partition
    rng = np.random.default_rng(master_seed)
    ref_idx = rng.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
    X_ref = X_tr_norm[ref_idx]

    schemes = ["entropy", "critic", "equal"]

    quality_records = []
    dist_records = []
    all_calib_curves = []

    for s in schemes:
        weighter = get_weighter(s)
        w = weighter.fit(X_ref)

        evaluator = BiEdgeTrustEvaluator(weights=w)
        res = evaluator.evaluate_flows(X_te_norm, q_test)

        trust_scores = res["T_t"] # continuous trust score in [0, 1] (high = benign, low = attack)
        tau_thresholds = res["tau_t"]
        attack_probs = res["attack_scores"] # attack probability (1 - T_t)

        benign_mask = (y_te == 0)
        attack_mask = (y_te == 1)

        t_benign = trust_scores[benign_mask]
        t_attack = trust_scores[attack_mask]

        # 1. Distribution statistics
        mean_benign = float(np.mean(t_benign))
        median_benign = float(np.median(t_benign))
        iqr_benign = float(stats.iqr(t_benign))
        p05_benign = float(np.percentile(t_benign, 5))

        mean_attack = float(np.mean(t_attack))
        median_attack = float(np.median(t_attack))
        iqr_attack = float(stats.iqr(t_attack))
        p95_attack = float(np.percentile(t_attack, 95))

        # Separation margin = benign 5th percentile - attack 95th percentile
        sep_margin = float(p05_benign - p95_attack)

        # Kolmogorov-Smirnov test
        ks_stat, ks_pval = stats.ks_2samp(t_benign, t_attack)

        # Cohen's d between benign and attack trust distributions
        d_val = cohens_d(t_benign, t_attack)

        # AUC on trust score (benign vs attack)
        auc_val = float(roc_auc_score(y_te, attack_probs))

        # 2. Calibration Metrics
        brier = float(brier_score_loss(y_te, attack_probs))
        lloss = float(log_loss(y_te, attack_probs))
        ece, df_rel = compute_expected_calibration_error(y_te, attack_probs, n_bins=10)
        df_rel["scheme"] = s
        all_calib_curves.append(df_rel)

        # 3. Score Granularity and Threshold Sensitivity
        # Granularity: number of distinct score levels (rounded to 4 decimal places)
        n_distinct = len(np.unique(np.round(trust_scores, 4)))

        # Threshold sensitivity: fraction of devices with trust within +/- 0.05 of tau_t
        near_threshold_frac = float(np.mean(np.abs(trust_scores - tau_thresholds) <= 0.05))

        quality_records.append({
            "scheme": s,
            "mean_trust_benign": mean_benign,
            "median_trust_benign": median_benign,
            "iqr_trust_benign": iqr_benign,
            "p05_trust_benign": p05_benign,
            "mean_trust_attack": mean_attack,
            "median_trust_attack": median_attack,
            "iqr_trust_attack": iqr_attack,
            "p95_trust_attack": p95_attack,
            "separation_margin": sep_margin,
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pval),
            "cohens_d": d_val,
            "roc_auc": auc_val,
            "brier_score": brier,
            "log_loss": lloss,
            "expected_calibration_error": ece,
            "distinct_score_levels": n_distinct,
            "threshold_sensitivity_frac_005": near_threshold_frac,
        })

        # Subsample for distribution plotting (5,000 benign, 5,000 attack)
        idx_b = rng.choice(len(t_benign), size=min(5000, len(t_benign)), replace=False)
        idx_a = rng.choice(len(t_attack), size=min(5000, len(t_attack)), replace=False)
        for val in t_benign[idx_b]:
            dist_records.append({"scheme": s, "class": "Benign", "trust_score": float(val)})
        for val in t_attack[idx_a]:
            dist_records.append({"scheme": s, "class": "Attack", "trust_score": float(val)})

    df_qual = pd.DataFrame(quality_records)
    df_qual.to_csv(os.path.join(out_dir, "e04_trust_quality.csv"), index=False)
    print("  Saved e04_trust_quality.csv")

    df_calib = pd.concat(all_calib_curves, ignore_index=True)
    df_calib.to_csv(os.path.join(out_dir, "e04_calibration_curves.csv"), index=False)
    print("  Saved e04_calibration_curves.csv")

    df_dist = pd.DataFrame(dist_records)
    df_dist.to_csv(os.path.join(out_dir, "e04_score_distributions.csv"), index=False)
    print("  Saved e04_score_distributions.csv")
    print("  [E4] Completed successfully.\n")


if __name__ == "__main__":
    run_e04()

