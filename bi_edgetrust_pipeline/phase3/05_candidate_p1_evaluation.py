"""
phase3/05_candidate_p1_evaluation.py -- Prompt 3 Item 5: Evaluation of Candidate P1.

Model: Candidate P1 (600 trees, 31 leaves, class weight 20.0)
Regenerates:
  1. Confusion counts on test partition (TN, FP, FN, TP, Acc, F1, BalAcc)
  2. Table 3 feature gain row / distribution
  3. Per-family gate decomposition (q_t >= 0.90)
  4. Item-4 session ablation with Candidate P1 as Layer 1 classifier

Outputs written to outputs/phase3/adopted_P1/ without overwriting existing files.
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_auc_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from test_controller_equivalence import BiEdgeTrustUnified
import src.entropy_weights as EW

ADOPTED_P1_DIR = os.path.join(C.OUTPUT_DIR, "phase3", "adopted_P1")
os.makedirs(ADOPTED_P1_DIR, exist_ok=True)


def main():
    print("=" * 80)
    print("PROMPT 3 ITEM 5: Candidate P1 Evaluation (600 trees, 31 leaves, class weight 20)")
    print("=" * 80)

    # 1. Load candidate P1
    p1_path = os.path.join(C.OUTPUT_DIR, "phase2", "candidates", "candidate_P1.pkl")
    print(f"[Setup] Loading Candidate P1 from: {p1_path}")
    p1_model = joblib.load(p1_path)

    cache = joblib.load(C.CACHE_DATA_PATH)
    train_df = cache["train_df"]
    test_df = cache["test_df"]
    top_features = cache["top_features"]
    y_test = test_df["binary_label"].to_numpy()

    # 2. Confusion Counts on Holdout Test Partition
    print("\n--- Computing Confusion Counts & Classification Metrics ---")
    X_test_top = test_df[top_features]
    probs = p1_model.predict_proba(X_test_top)[:, 1]
    preds = (probs >= 0.5).astype(int)

    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    acc = float(accuracy_score(y_test, preds))
    bal_acc = float(balanced_accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_test, preds))
    auc = float(roc_auc_score(y_test, probs))

    confusion_results = {
        "candidate": "P1_Detection",
        "parameters": {
            "n_estimators": 600,
            "num_leaves": 31,
            "class_weight": 20.0,
        },
        "total_test_flows": len(test_df),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": round(acc, 6),
        "accuracy_pct": round(acc * 100.0, 4),
        "balanced_accuracy": round(bal_acc, 6),
        "balanced_accuracy_pct": round(bal_acc * 100.0, 4),
        "precision": round(prec, 6),
        "recall_attack": round(rec, 6),
        "specificity_benign": round(spec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": round(auc, 6),
    }

    out_conf_json = os.path.join(ADOPTED_P1_DIR, "confusion_counts.json")
    with open(out_conf_json, "w", encoding="utf-8") as f:
        json.dump(confusion_results, f, indent=2)

    pd.DataFrame([confusion_results]).to_csv(os.path.join(ADOPTED_P1_DIR, "confusion_counts.csv"), index=False)
    print(f"  TN: {tn:,} | FP: {fp:,} | FN: {fn:,} | TP: {tp:,}")
    print(f"  Accuracy: {acc*100:.2f}% | BalAcc: {bal_acc*100:.2f}% | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

    # 3. Table 3: Feature Weights / Gain Distribution for Candidate P1
    print("\n--- Extracting Feature Gains and Importances ---")
    gains = p1_model.booster_.feature_importance(importance_type="gain")
    splits = p1_model.booster_.feature_importance(importance_type="split")
    tot_gain = float(np.sum(gains)) if np.sum(gains) > 0 else 1.0

    feat_records = []
    for rank, feat in enumerate(top_features, 1):
        g = float(gains[rank - 1])
        s = int(splits[rank - 1])
        feat_records.append({
            "Rank": rank,
            "Feature": feat,
            "Gain": round(g, 2),
            "Gain_Pct": round(g / tot_gain * 100.0, 4),
            "Splits": s,
        })
    df_feat = pd.DataFrame(feat_records)
    out_feat_csv = os.path.join(ADOPTED_P1_DIR, "table_3_feature_weights_p1.csv")
    df_feat.to_csv(out_feat_csv, index=False)
    with open(os.path.join(ADOPTED_P1_DIR, "table_3_feature_weights_p1.json"), "w", encoding="utf-8") as f:
        json.dump(feat_records, f, indent=2)

    # 4. Per-Family Gate Decomposition (q_t >= 0.90)
    print("\n--- Computing Fast-Path Gate Decomposition (q_t >= 0.90) ---")
    test_df_copy = test_df.copy()
    test_df_copy["p1_prob"] = probs
    gate_thresh = 0.90

    gate_records = []
    tot_flows_sum = 0
    tot_gated_sum = 0

    for cat in sorted(test_df_copy["category"].unique()):
        cat_df = test_df_copy[test_df_copy["category"] == cat]
        total = len(cat_df)
        gated = int(np.sum(cat_df["p1_prob"] >= gate_thresh))
        passed = total - gated
        pct = round(gated / total * 100.0, 2) if total > 0 else 0.0

        role = "False Early Quarantine (FP at Gate)" if cat == "Benign" else "True Fast-Path Interceptions"
        gate_records.append({
            "Traffic_Class": cat,
            "Total_Flows": total,
            "Flows_Gated": gated,
            "Flows_Passed_to_Layer2": passed,
            "Gate_Activation_Pct": pct,
            "Architectural_Role": role,
        })
        tot_flows_sum += total
        tot_gated_sum += gated

    # Total row
    gate_records.append({
        "Traffic_Class": "Total Network Traffic",
        "Total_Flows": tot_flows_sum,
        "Flows_Gated": tot_gated_sum,
        "Flows_Passed_to_Layer2": tot_flows_sum - tot_gated_sum,
        "Gate_Activation_Pct": round(tot_gated_sum / tot_flows_sum * 100.0, 2),
        "Architectural_Role": "Global Fast-Path Bypass Ratio",
    })

    df_gate = pd.DataFrame(gate_records)
    out_gate_csv = os.path.join(ADOPTED_P1_DIR, "gate_decomposition_p1.csv")
    df_gate.to_csv(out_gate_csv, index=False)
    with open(os.path.join(ADOPTED_P1_DIR, "gate_decomposition_p1.json"), "w", encoding="utf-8") as f:
        json.dump(gate_records, f, indent=2)
    print(df_gate.to_string(index=False))

    # 5. Item-4 Session Ablation Rerun with Candidate P1
    print("\n--- Rerunning Calibrated Session Ablation with Candidate P1 ---")
    import importlib
    calib_mod = importlib.import_module("phase3.04_real_flow_calibration")
    build_calibrated_sessions = calib_mod.build_calibrated_sessions
    evaluate_variant = calib_mod.evaluate_variant

    # Orientation & bounds on benign training flows
    y_train = train_df["binary_label"].to_numpy()
    orient_learned = {}
    for feat in top_features:
        r_pb, _ = stats.pointbiserialr(y_train, train_df[feat].fillna(0.0).to_numpy())
        orient_learned[feat] = "cost" if r_pb > 0 else "benefit"

    benign_train = train_df[train_df["category"] == "Benign"].reset_index(drop=True)
    bounds_benign = {}
    for feat in top_features:
        col = benign_train[feat].fillna(0.0)
        bounds_benign[feat] = {"L": float(col.min()), "U": float(col.max())}

    # Training entropy weights
    m = len(top_features)
    r_train = pd.DataFrame(index=train_df.index)
    for feat in top_features:
        L = bounds_benign[feat]["L"]
        U = bounds_benign[feat]["U"]
        denom = (U - L) if (U - L) != 0 else 1.0
        x = train_df[feat].fillna(0.0)
        direction = orient_learned[feat]
        r_train[feat] = np.clip((x - L)/denom if direction == "benefit" else (U - x)/denom, 0.0, 1.0)

    weights_learned = EW.compute_entropy_weights(r_train).to_numpy()
    weights_uniform = np.full(m, 1.0 / m)

    mixed_sessions, benign_sessions = build_calibrated_sessions(test_df, n_sessions=20, session_len=90, seed=C.MASTER_SEED)

    variants = {
        "Full Bi-EdgeTrust (P1)": lambda: BiEdgeTrustUnified(weights_learned, holt=True, adaptive=True, delta=0.08, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "Uniform weights (P1)": lambda: BiEdgeTrustUnified(weights_uniform, holt=True, adaptive=True, delta=0.08, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "No Holt (P1)": lambda: BiEdgeTrustUnified(weights_learned, holt=False, adaptive=True, delta=0.08, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "Static 0.5 without hysteresis (P1)": lambda: BiEdgeTrustUnified(weights_learned, holt=False, adaptive=False, delta=0.0, confirm=1, rho=0.0, alpha=0.5, hard=0.90),
    }

    session_records = []
    for var_name, ctrl_fn in variants.items():
        res_mixed = evaluate_variant(ctrl_fn, mixed_sessions, p1_model, top_features, bounds_benign, orient_learned, weights_learned)
        res_benign = evaluate_variant(ctrl_fn, benign_sessions, p1_model, top_features, bounds_benign, orient_learned, weights_learned)

        session_records.append({
            "Variant": var_name,
            "Mixed_State_Accuracy_Pct": res_mixed["state_accuracy_pct"],
            "Mixed_Flaps_per_100": res_mixed["flaps_per_100"],
            "Mixed_Benign_Restricted_Pct": res_mixed["benign_restricted_pct"],
            "BenignOnly_State_Accuracy_Pct": res_benign["state_accuracy_pct"],
            "BenignOnly_Flaps_per_100": res_benign["flaps_per_100"],
            "BenignOnly_Restricted_Pct": res_benign["benign_restricted_pct"],
        })

    df_sess = pd.DataFrame(session_records)
    out_sess_csv = os.path.join(ADOPTED_P1_DIR, "session_ablation_p1.csv")
    df_sess.to_csv(out_sess_csv, index=False)
    with open(os.path.join(ADOPTED_P1_DIR, "session_ablation_p1.json"), "w", encoding="utf-8") as f:
        json.dump(session_records, f, indent=2)

    print("\n" + "=" * 80)
    print("SESSION ABLATION WITH CANDIDATE P1")
    print("=" * 80)
    print(df_sess.to_string(index=False))
    print(f"\nAll Candidate P1 outputs successfully written to: {ADOPTED_P1_DIR}")


if __name__ == "__main__":
    main()
