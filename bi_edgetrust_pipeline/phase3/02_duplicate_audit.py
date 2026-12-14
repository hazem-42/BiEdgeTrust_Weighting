"""
phase3/02_duplicate_audit.py -- Prompt 3 Item 2: Full dataset duplicate audit and deduplicated test metrics.

Generates:
  outputs/phase3/duplicate_audit.json
  outputs/phase3/duplicate_audit.csv
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_auc_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE3_OUT = os.path.join(C.OUTPUT_DIR, "phase3")
os.makedirs(PHASE3_OUT, exist_ok=True)


def main():
    print("=" * 80)
    print("PROMPT 3 ITEM 2: Full Partition Duplicate Audit (560,241 train vs 186,747 test)")
    print("=" * 80)

    cache = joblib.load(C.CACHE_DATA_PATH)
    train_df = cache["train_df"]
    test_df = cache["test_df"]
    top_features = cache["top_features"]
    raw_features = [c for c in C.RAW_FEATURES if c in train_df.columns]

    print(f"[Audit] Training rows: {len(train_df):,} | Test rows: {len(test_df):,}")
    print(f"[Audit] Total raw features: {len(raw_features)} | Top features: {len(top_features)}")

    # 1. Audit A: 46 raw features + label
    print("\n--- Hashing 46 features + label ---")
    train_tuples_46_lab = list(zip(*[train_df[c] for c in raw_features + [C.LABEL_COL]]))
    train_set_46_lab = set(train_tuples_46_lab)
    test_tuples_46_lab = list(zip(*[test_df[c] for c in raw_features + [C.LABEL_COL]]))
    is_dup_46_lab = np.array([t in train_set_46_lab for t in test_tuples_46_lab], dtype=bool)
    n_dups_46_lab = int(np.sum(is_dup_46_lab))
    print(f"  Test rows with exact duplicate in training: {n_dups_46_lab:,} / {len(test_df):,} ({n_dups_46_lab/len(test_df)*100:.4f}%)")

    # 2. Audit B: 46 raw features only (unlabeled)
    print("\n--- Hashing 46 raw features only ---")
    train_tuples_46 = list(zip(*[train_df[c] for c in raw_features]))
    train_set_46 = set(train_tuples_46)
    test_tuples_46 = list(zip(*[test_df[c] for c in raw_features]))
    is_dup_46 = np.array([t in train_set_46 for t in test_tuples_46], dtype=bool)
    n_dups_46 = int(np.sum(is_dup_46))
    print(f"  Test rows with exact feature duplicate in training: {n_dups_46:,} / {len(test_df):,} ({n_dups_46/len(test_df)*100:.4f}%)")

    # 3. Audit C: 14 top features + label
    print("\n--- Hashing 14 top features + label ---")
    train_tuples_14_lab = list(zip(*[train_df[c] for c in top_features + [C.LABEL_COL]]))
    train_set_14_lab = set(train_tuples_14_lab)
    test_tuples_14_lab = list(zip(*[test_df[c] for c in top_features + [C.LABEL_COL]]))
    is_dup_14_lab = np.array([t in train_set_14_lab for t in test_tuples_14_lab], dtype=bool)
    n_dups_14_lab = int(np.sum(is_dup_14_lab))
    print(f"  Test rows with 14-feature duplicate in training: {n_dups_14_lab:,} / {len(test_df):,} ({n_dups_14_lab/len(test_df)*100:.4f}%)")

    # Load Layer 1 model to evaluate deduplicated metrics
    model_path = os.path.join(C.MODELS_DIR, "layer1_lgb.pkl")
    model = joblib.load(model_path)

    X_test_top = test_df[top_features]
    y_test = test_df["binary_label"].to_numpy()
    test_probs = model.predict_proba(X_test_top)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    def compute_metrics(y_true, y_pred, y_prob):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        return {
            "flow_count": len(y_true),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
            "recall_attack": round(float(recall_score(y_true, y_pred)), 6),
            "specificity_benign": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 6),
            "f1_score": round(float(f1_score(y_true, y_pred)), 6),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        }

    full_metrics = compute_metrics(y_test, test_preds, test_probs)

    # Deduplicated test subset (based on 46 features + label)
    if n_dups_46_lab > 0:
        mask_dedup = ~is_dup_46_lab
        dedup_metrics = compute_metrics(y_test[mask_dedup], test_preds[mask_dedup], test_probs[mask_dedup])
    else:
        dedup_metrics = dict(full_metrics)

    # Per-category duplicate counts
    cat_breakdown = {}
    for cat in test_df["category"].unique():
        cat_mask = (test_df["category"] == cat).to_numpy()
        cat_total = int(np.sum(cat_mask))
        cat_dups = int(np.sum(is_dup_46_lab[cat_mask]))
        cat_breakdown[cat] = {
            "total_flows": cat_total,
            "duplicate_flows": cat_dups,
            "duplicate_pct": round(cat_dups / cat_total * 100.0, 4) if cat_total > 0 else 0.0,
        }

    out_data = {
        "metadata": {
            "total_train_rows": len(train_df),
            "total_test_rows": len(test_df),
            "unique_train_hashes_46_lab": len(train_set_46_lab),
        },
        "exact_duplicates_audit": {
            "features_46_plus_label": {
                "duplicate_count": n_dups_46_lab,
                "duplicate_pct": round(n_dups_46_lab / len(test_df) * 100.0, 4),
            },
            "features_46_unlabeled": {
                "duplicate_count": n_dups_46,
                "duplicate_pct": round(n_dups_46 / len(test_df) * 100.0, 4),
            },
            "features_14_plus_label": {
                "duplicate_count": n_dups_14_lab,
                "duplicate_pct": round(n_dups_14_lab / len(test_df) * 100.0, 4),
            },
        },
        "category_breakdown_46_lab": cat_breakdown,
        "full_test_metrics": full_metrics,
        "deduplicated_test_metrics": dedup_metrics,
    }

    out_json = os.path.join(PHASE3_OUT, "duplicate_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    # Summary table CSV
    rows = [
        {"Subset": "Full Test Partition", **full_metrics},
        {"Subset": "Deduplicated Test Subset", **dedup_metrics},
    ]
    df_comp = pd.DataFrame(rows)
    out_csv = os.path.join(PHASE3_OUT, "duplicate_audit.csv")
    df_comp.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("DUPLICATE AUDIT METRICS COMPARISON")
    print("=" * 80)
    print(df_comp[["Subset", "flow_count", "balanced_accuracy", "accuracy", "f1_score", "roc_auc"]].to_string(index=False))
    print(f"\nSaved results to:\n  {out_json}\n  {out_csv}")


if __name__ == "__main__":
    main()
