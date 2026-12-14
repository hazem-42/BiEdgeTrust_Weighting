"""
e08_generalization_drift.py -- Experiment 8: Generalization, Drift, and Recalibration.

Evaluates:
  1. Leave-One-Attack-Family-Out (LOAFO):
     Weights computed from reference window strictly excluding the held-out attack family;
     tested on the held-out family. Reports per-family recall and macro average.
  2. Temporal Split (60% Train/Ref, 40% Test):
     Evaluates temporal generalization and concept drift over continuous time order.
  3. Periodic Recalibration:
     Recomputes weights every R in {1, 5, 10, 50, 100} epochs; evaluates F1 vs weight volatility.
  4. Second IoT Dataset Check:
     Checks for offline availability of TON_IoT or Bot-IoT. If unavailable, records NOT RUN with reason.

Outputs to results/raw/:
  - e08_leave_family_out.csv
  - e08_temporal_split.csv
  - e08_recalibration_intervals.csv
  - e08_second_dataset_status.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    BiEdgeTrustEvaluator, compute_binary_metrics,
    TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter, get_streaming_weighter


def run_e08():
    print("[E8] Running Experiment 8: Generalization, Drift, and Recalibration...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, _, test_df = load_dataset()
    X_tr_raw = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    cat_tr = train_df["category"].to_numpy()

    X_te_raw = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()
    cat_te = test_df["category"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Subsample test set for faster processing (10,000 flows)
    sub_te_idx = rng.choice(len(X_te_raw), size=min(10000, len(X_te_raw)), replace=False)
    X_te_sub = X_te_raw[sub_te_idx]
    y_te_sub = y_te[sub_te_idx]
    cat_te_sub = cat_te[sub_te_idx]

    bounds = fit_normalization(X_tr_raw, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr_raw, bounds, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te_sub, bounds, TOP_14_FEATURES)

    # Layer 1 LightGBM
    lgb_model = lgb.LGBMClassifier(
        n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1
    )
    lgb_model.fit(X_tr_raw, y_tr)
    q_test = lgb_model.predict_proba(X_te_sub)[:, 1]

    schemes = ["entropy", "critic", "equal"]
    attack_families = ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web-based", "BruteForce"]

    # =================================================================
    # Part 1: Leave-One-Attack-Family-Out (LOAFO)
    # =================================================================
    print("  Evaluating Leave-One-Attack-Family-Out (LOAFO)...")
    loafo_records = []

    for held_out in attack_families:
        # Reference window excludes held_out attack family
        mask_allowed = (cat_tr != held_out)
        pool_allowed = X_tr_norm[mask_allowed]
        ref_idx = rng.choice(len(pool_allowed), size=min(600, len(pool_allowed)), replace=False)
        X_ref_held = pool_allowed[ref_idx]

        # Test strictly on the held_out attack family flows
        mask_test_held = (cat_te_sub == held_out)
        if np.sum(mask_test_held) == 0:
            # Fall back to full test set held out flows
            mask_test_full = (cat_te == held_out)
            X_eval_held = apply_normalization(X_te_raw[mask_test_full], bounds)
            y_eval_held = y_te[mask_test_full]
            q_eval_held = lgb_model.predict_proba(X_te_raw[mask_test_full])[:, 1]
        else:
            X_eval_held = X_te_norm[mask_test_held]
            y_eval_held = y_te_sub[mask_test_held]
            q_eval_held = q_test[mask_test_held]

        for s in schemes:
            weighter = get_weighter(s)
            w_held = weighter.fit(X_ref_held)
            evaluator = BiEdgeTrustEvaluator(weights=w_held)
            res = evaluator.evaluate_sequence(X_eval_held, q_eval_held)
            rec = float(recall_score(y_eval_held, res["predicted_attack"], zero_division=0))

            loafo_records.append({
                "held_out_family": held_out,
                "scheme": s,
                "test_flow_count": int(len(y_eval_held)),
                "family_recall": rec,
            })

    df_loafo = pd.DataFrame(loafo_records)
    df_loafo.to_csv(os.path.join(out_dir, "e08_leave_family_out.csv"), index=False)
    print("  Saved e08_leave_family_out.csv")

    # =================================================================
    # Part 2: Temporal Split (First 60% Train, Last 40% Test)
    # =================================================================
    print("  Evaluating Temporal Split (60% Train / 40% Test)...")
    n_total = len(full_df)
    n_split = int(round(0.60 * n_total))

    X_time_tr_raw = full_df[TOP_14_FEATURES].iloc[:n_split].to_numpy()
    y_time_tr = full_df["binary_label"].iloc[:n_split].to_numpy()
    X_time_te_raw = full_df[TOP_14_FEATURES].iloc[n_split:].to_numpy()
    y_time_te = full_df["binary_label"].iloc[n_split:].to_numpy()

    # Subsample temporal test for fast scoring (10,000 flows)
    sub_time_te_idx = rng.choice(len(X_time_te_raw), size=min(10000, len(X_time_te_raw)), replace=False)
    X_time_te_sub = X_time_te_raw[sub_time_te_idx]
    y_time_te_sub = y_time_te[sub_time_te_idx]

    # Fit on first 60%
    lgb_time = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_time.fit(X_time_tr_raw, y_time_tr)
    q_time_te = lgb_time.predict_proba(X_time_te_sub)[:, 1]

    bounds_time = fit_normalization(X_time_tr_raw, TOP_14_FEATURES)
    X_time_tr_norm = apply_normalization(X_time_tr_raw, bounds_time)
    X_time_te_norm = apply_normalization(X_time_te_sub, bounds_time)

    ref_time_idx = rng.choice(len(X_time_tr_norm), size=min(600, len(X_time_tr_norm)), replace=False)
    X_ref_time = X_time_tr_norm[ref_time_idx]

    temporal_records = []
    for s in schemes:
        weighter = get_weighter(s)
        w_time = weighter.fit(X_ref_time)
        evaluator = BiEdgeTrustEvaluator(weights=w_time)
        res = evaluator.evaluate_sequence(X_time_te_norm, q_time_te)
        met = compute_binary_metrics(y_time_te_sub, res["predicted_attack"], scores=1.0 - res["T_pred"])
        temporal_records.append({
            "split_type": "Temporal_60_40",
            "scheme": s,
            "f1": met["f1"],
            "roc_auc": met["roc_auc"],
            "mcc": met["mcc"],
            "accuracy": met["accuracy"],
            "precision": met["precision"],
            "recall": met["recall"],
        })
    df_temp = pd.DataFrame(temporal_records)
    df_temp.to_csv(os.path.join(out_dir, "e08_temporal_split.csv"), index=False)
    print("  Saved e08_temporal_split.csv")

    # =================================================================
    # Part 3: Periodic Recalibration Intervals (R in {1, 5, 10, 50, 100})
    # =================================================================
    print("  Evaluating Periodic Recalibration Intervals (R in {1, 5, 10, 50, 100})...")
    stream_seq_len = 1000
    win_size = 300
    X_seq = X_te_norm[:stream_seq_len]
    q_seq = q_test[:stream_seq_len]
    y_seq = y_te_sub[:stream_seq_len]

    recalib_records = []
    intervals = [1, 5, 10, 50, 100]

    for R in intervals:
        for s in schemes:
            sw = get_streaming_weighter(s, m=14, n=win_size)
            sw.initialize_from_batch(X_seq[:win_size])
            current_w = sw.get_weights()
            evaluator = BiEdgeTrustEvaluator(weights=current_w)

            total_recalibrations = 0
            weight_volatility = []
            states = []
            preds = []

            for step in range(win_size, stream_seq_len):
                x_curr = X_seq[step]
                sw.push(x_curr)

                # Recalibrate every R steps
                if (step - win_size) % R == 0:
                    total_recalibrations += 1
                    new_w = sw.get_weights()
                    shift = float(np.sum(np.abs(new_w - current_w)))
                    weight_volatility.append(shift)
                    current_w = new_w
                    evaluator.w = current_w

                out = evaluator.step(x_curr, float(q_seq[step]))
                states.append(out["state"])
                preds.append(out["predicted_attack"])

            met = compute_binary_metrics(y_seq[win_size:], np.array(preds))
            mean_vol = float(np.mean(weight_volatility)) if len(weight_volatility) > 0 else 0.0

            recalib_records.append({
                "interval_R": R,
                "scheme": s,
                "recalibrations_count": total_recalibrations,
                "mean_weight_volatility_per_recalibration": mean_vol,
                "f1": met["f1"],
                "accuracy": met["accuracy"],
                "mcc": met["mcc"],
            })

    df_recal = pd.DataFrame(recalib_records)
    df_recal.to_csv(os.path.join(out_dir, "e08_recalibration_intervals.csv"), index=False)
    print("  Saved e08_recalibration_intervals.csv")

    # =================================================================
    # Part 4: Second IoT Dataset Offline Check
    # =================================================================
    print("  Checking for second IoT dataset (TON_IoT or Bot-IoT)...")
    possible_paths = [
        "d:/PHD/Implementation/data/TON_IoT",
        "d:/PHD/Implementation/data/Bot_IoT",
        "d:/PHD/Implementation/TON_IoT",
        "d:/PHD/Implementation/Bot_IoT"
    ]
    found = any(os.path.exists(p) for p in possible_paths)
    status_msg = "FOUND" if found else "NOT RUN: second dataset unavailable"
    print(f"  Second Dataset Status: {status_msg}")

    df_second = pd.DataFrame([{
        "dataset_name": "TON_IoT / Bot-IoT",
        "status": status_msg,
        "reason": "Secondary dataset not present offline in workspace directory." if not found else "Available"
    }])
    df_second.to_csv(os.path.join(out_dir, "e08_second_dataset_status.csv"), index=False)
    print("  Saved e08_second_dataset_status.csv")
    print("  [E8] Completed successfully.\n")


if __name__ == "__main__":
    run_e08()

