"""
e21_synthetic_k_channel.py -- Experiment 21: Synthetic k-Channel Stealth Attack Evaluation.

Tests the core candidate thesis: 'CRITIC catches stealth attacks that Equal Weights dilutes'
and tests the converse: 'Equal Weights catches attacks on channels that CRITIC or Entropy starve'.

Methodology:
  - Takes benign test flows.
  - Modifies exactly k attributes (k in {1, 2, 3, 5, 8, 14}) shifting them to the attack-class median.
  - Channel selection strategies:
    1. Highest-Weight Channels (favored by scheme)
    2. Lowest-Weight Channels (starved by scheme)
    3. Uniformly Random Channels
  - Reports detection rate at E12 validation threshold (decoupled) and Full Pipeline threshold.

Outputs to results/raw/:
  - e21_synthetic_k_channel_results.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, CONFIG, ROOT_DIR, sigmoid, BiEdgeTrustEvaluator
)
from weighters.weighters import get_weighter


def run_e21():
    print("[E21] Running Experiment 21: Synthetic k-Channel Stealth Attack Evaluation...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    R_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)
    R_val_norm = apply_normalization(val_df[TOP_14_FEATURES].to_numpy(), bounds, TOP_14_FEATURES)
    y_val = val_df["binary_label"].to_numpy()

    # Isolate benign test flows
    benign_mask = (y_te == 0)
    R_benign = R_te_norm[benign_mask].copy()
    n_benign = len(R_benign)

    # Compute attack median per attribute in normalized space
    attack_mask = (y_te == 1)
    R_attack_median = np.median(R_te_norm[attack_mask], axis=0)

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Train Layer 1
    lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_model.fit(X_tr, y_tr)
    q_benign = lgb_model.predict_proba(X_te[benign_mask])[:, 1]
    q_val = lgb_model.predict_proba(val_df[TOP_14_FEATURES].to_numpy())[:, 1]

    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

    schemes = ["equal", "entropy", "critic"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # Precalculate validation thresholds
    p_cfg = CONFIG["bi_edgetrust_params"]
    rho = float(p_cfg.get("rho", 0.3))
    alpha = float(p_cfg.get("alpha", 0.5))

    thrs_e12 = {}
    for s in schemes:
        w = weights[s]
        s_val = 1.0 - np.dot(R_val_norm, w)
        thrs_e12[s] = float(np.percentile(s_val[y_val == 0], 99.0)) # 1% FPR threshold

    k_values = [1, 2, 3, 5, 8, 14]
    strategies = ["highest_weight", "lowest_weight", "random"]

    records = []

    for k in k_values:
        for strat in strategies:
            for s in schemes:
                w = weights[s]

                # Select channels to manipulate
                ranked_channels = np.argsort(w) # ascending order: index 0 is lowest weight

                if strat == "highest_weight":
                    channels = ranked_channels[-k:]
                elif strat == "lowest_weight":
                    channels = ranked_channels[:k]
                elif strat == "random":
                    channels = rng.choice(14, size=k, replace=False)

                # Construct synthetic stealth attack flows
                R_stealth = R_benign.copy()
                for ch in channels:
                    R_stealth[:, ch] = R_attack_median[ch]

                # 1. Decoupled E12 Detection Rate
                s_stealth_e12 = 1.0 - np.dot(R_stealth, w)
                det_e12 = float(np.mean(s_stealth_e12 >= thrs_e12[s]))

                # 2. Full Pipeline Detection Rate (with Layer 1 on original flow)
                evaluator = BiEdgeTrustEvaluator(weights=w)
                res = evaluator.evaluate_flows(R_stealth, q_benign)
                det_pipe = float(np.mean(res["predicted_attack"]))

                records.append({
                    "k_channels": k,
                    "channel_strategy": strat,
                    "scheme": s,
                    "selected_channels": "+".join([TOP_14_FEATURES[ch] for ch in channels]),
                    "manipulated_weight_sum": float(np.sum(w[channels])),
                    "decoupled_e12_detection_rate": det_e12,
                    "pipeline_detection_rate": det_pipe,
                })

    df_k = pd.DataFrame(records)
    df_k.to_csv(os.path.join(out_dir, "e21_synthetic_k_channel_results.csv"), index=False)
    print("  Saved e21_synthetic_k_channel_results.csv")
    print("  [E21] Completed successfully.\n")


if __name__ == "__main__":
    run_e21()

