"""
06_leakage_audit.py -- Task C.1 Flow Leakage and Exact-Duplicate Audit.
Generates:
  outputs/phase2/leakage_audit.json
"""
import os
import sys
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE2_OUT = os.path.join(C.OUTPUT_DIR, "phase2")


def hash_dataframe_rows(df, feature_cols, label_col="label"):
    """Computes SHA-256 hash of each row over the 46 raw features plus label."""
    # Convert features to string representation and hash
    cols_to_hash = [c for c in feature_cols if c in df.columns] + [label_col]
    # Use tuples for fast hashing
    hashes = []
    # Process in chunks for speed
    chunk_size = 50000
    for start in range(0, len(df), chunk_size):
        sub = df.iloc[start:start+chunk_size][cols_to_hash]
        for row in sub.itertuples(index=False, name=None):
            # Deterministic representation
            row_str = "|".join(str(x) for x in row).encode("utf-8")
            hashes.append(hashlib.md5(row_str).digest())
    return set(hashes), hashes


def main():
    print("=" * 80)
    print("TASK C.1: Dataset Leakage & Exact-Duplicate Audit")
    print("=" * 80)

    cache = joblib.load(C.CACHE_DATA_PATH)
    train_df = cache["train_df"]
    test_df = cache["test_df"]
    top_features = cache["top_features"]

    # Raw 46 features
    raw_features = [c for c in C.RAW_FEATURES if c in train_df.columns]
    print(f"Hashing {len(train_df):,} training rows across {len(raw_features)} features + label...")
    train_hash_set, _ = hash_dataframe_rows(train_df, raw_features, C.LABEL_COL)
    print(f"Unique training row hashes: {len(train_hash_set):,} of {len(train_df):,} ({len(train_hash_set)/len(train_df)*100:.1f}%)")

    print(f"Checking {len(test_df):,} test rows against training set...")
    _, test_hashes = hash_dataframe_rows(test_df, raw_features, C.LABEL_COL)

    is_duplicate = np.array([h in train_hash_set for h in test_hashes], dtype=bool)
    total_test = len(test_df)
    n_dups = int(np.sum(is_duplicate))
    dup_pct = round(n_dups / total_test * 100.0, 2)
    print(f"Total test rows: {total_test:,}")
    print(f"Test rows with exact duplicate in training set: {n_dups:,} ({dup_pct}%)")

    # Per-category breakdown
    categories = test_df["category"].unique()
    cat_breakdown = {}
    for cat in sorted(categories):
        mask_cat = (test_df["category"] == cat).to_numpy()
        cat_total = int(np.sum(mask_cat))
        cat_dups = int(np.sum(is_duplicate & mask_cat))
        cat_dup_pct = round(cat_dups / cat_total * 100.0, 2) if cat_total > 0 else 0.0
        cat_breakdown[cat] = {
            "total_test_flows": cat_total,
            "duplicate_flows": cat_dups,
            "unique_flows": cat_total - cat_dups,
            "duplicate_pct": cat_dup_pct
        }
        print(f"  {cat:15s}: {cat_dups:,} / {cat_total:,} duplicates ({cat_dup_pct}%)")

    # Evaluate current model on Full Test vs. Deduplicated Test
    model = joblib.load(os.path.join(C.MODELS_DIR, "layer1_lgb.pkl"))
    y_test = test_df["binary_label"].to_numpy()
    X_test = test_df[top_features]

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    def calc_eval_metrics(y_true, y_pred, y_prob):
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = (int(x) for x in cm.ravel())
        return {
            "flow_count": int(len(y_true)),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
            "specificity": round(float(tn / (tn + fp)), 6) if (tn + fp) > 0 else 0.0,
            "f1_score": round(float(f1_score(y_true, y_pred)), 6),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        }

    metrics_full = calc_eval_metrics(y_test, preds, probs)

    # Deduplicated test subset (only flows NOT in training set)
    mask_unique = ~is_duplicate
    metrics_dedup = calc_eval_metrics(y_test[mask_unique], preds[mask_unique], probs[mask_unique])

    print("\n--- Model Performance: Full Test vs Deduplicated Test ---")
    print(f"Full Test        : Acc={metrics_full['accuracy']*100:.2f}%, BalAcc={metrics_full['balanced_accuracy']*100:.2f}%, F1={metrics_full['f1_score']:.4f}, AUC={metrics_full['roc_auc']:.4f} (N={metrics_full['flow_count']:,})")
    print(f"Deduplicated Test: Acc={metrics_dedup['accuracy']*100:.2f}%, BalAcc={metrics_dedup['balanced_accuracy']*100:.2f}%, F1={metrics_dedup['f1_score']:.4f}, AUC={metrics_dedup['roc_auc']:.4f} (N={metrics_dedup['flow_count']:,})")
    bal_acc_drop = round((metrics_full["balanced_accuracy"] - metrics_dedup["balanced_accuracy"]) * 100.0, 3)
    print(f"Balanced Accuracy drop on unseen deduplicated flows: {bal_acc_drop} percentage points")

    # Save duplicate mask array for candidates evaluation
    mask_path = os.path.join(PHASE2_OUT, "test_dedup_mask.npy")
    np.save(mask_path, mask_unique)

    audit_result = {
        "summary": {
            "total_test_flows": total_test,
            "exact_duplicate_flows": n_dups,
            "unique_test_flows": int(np.sum(mask_unique)),
            "exact_duplicate_pct": dup_pct,
            "unique_test_pct": round(100.0 - dup_pct, 2)
        },
        "per_category_breakdown": cat_breakdown,
        "current_model_full_test": metrics_full,
        "current_model_deduplicated_test": metrics_dedup,
        "generalization_delta": {
            "accuracy_delta": round(metrics_full["accuracy"] - metrics_dedup["accuracy"], 6),
            "balanced_accuracy_delta": round(metrics_full["balanced_accuracy"] - metrics_dedup["balanced_accuracy"], 6),
            "f1_delta": round(metrics_full["f1_score"] - metrics_dedup["f1_score"], 6),
            "roc_auc_delta": round(metrics_full["roc_auc"] - metrics_dedup["roc_auc"], 6),
        }
    }

    audit_path = os.path.join(PHASE2_OUT, "leakage_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_result, f, indent=2)
    print(f"\nSaved leakage audit report to: {audit_path}")


if __name__ == "__main__":
    main()
