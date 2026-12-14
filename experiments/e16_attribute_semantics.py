"""
e16_attribute_semantics.py -- Experiment 16: Attribute Semantics, Value Clustering, and Direction Diagnostics.

Evaluates:
  1. Duration value distribution and top-10 frequencies (TTL clustering check).
  2. Protocol Type unique values and frequency counts (categorical integer check).
  3. Direction validation: Univariate AUC, mean(benign) - mean(attack), declared vs implied direction.
  4. Variant evaluation:
     - Variant (a): Declared directions (default).
     - Variant (b): Data-driven directions (derived strictly from training fold sign).
     - Variant (c): Protocol Type removed (13 attributes).
     - Variant (d): Protocol Type one-hot encoded (block weights sum = 1).
     - Variant (e): Duration removed (13 attributes).
     Recomputes weights and decoupled E12 ROC-AUC for each variant across Entropy, CRITIC, Equal.

Outputs to results/raw/:
  - e16_duration_histogram.csv
  - e16_protocol_type_counts.csv
  - e16_direction_validation.csv
  - e16_variants_comparison.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, FEATURE_DIRECTIONS, ROOT_DIR
)
from weighters.weighters import get_weighter


def run_e16():
    print("[E16] Running Experiment 16: Attribute Semantics and Direction Diagnostics...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    y_tr = train_df["binary_label"].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    # 1. Duration Top 10 values and histogram
    dur_counts = train_df["Duration"].value_counts().head(20).reset_index()
    dur_counts.columns = ["duration_value", "frequency_count"]
    dur_counts["frequency_pct"] = (dur_counts["frequency_count"] / len(train_df)) * 100.0
    dur_counts.to_csv(os.path.join(out_dir, "e16_duration_histogram.csv"), index=False)
    print("  Saved e16_duration_histogram.csv")

    # 2. Protocol Type unique values and counts
    proto_counts = train_df["Protocol Type"].value_counts().reset_index()
    proto_counts.columns = ["protocol_code", "frequency_count"]
    proto_counts["frequency_pct"] = (proto_counts["frequency_count"] / len(train_df)) * 100.0
    proto_names = {6.0: "TCP (6)", 17.0: "UDP (17)", 1.0: "ICMP (1)", 47.0: "GRE (47)", 0.0: "HOPOPT (0)"}
    proto_counts["iana_protocol_name"] = proto_counts["protocol_code"].map(lambda x: proto_names.get(x, f"Protocol_{x}"))
    proto_counts.to_csv(os.path.join(out_dir, "e16_protocol_type_counts.csv"), index=False)
    print("  Saved e16_protocol_type_counts.csv")

    # 3. Direction Validation for all 14 attributes
    dir_rows = []
    b_mask = (y_tr == 0)
    a_mask = (y_tr == 1)

    data_driven_directions = {}
    for feat in TOP_14_FEATURES:
        col = train_df[feat].to_numpy()
        mean_b = float(np.mean(col[b_mask]))
        mean_a = float(np.mean(col[a_mask]))
        diff = mean_b - mean_a
        implied_dir = "benefit" if diff > 0 else "cost"
        data_driven_directions[feat] = implied_dir
        declared_dir = FEATURE_DIRECTIONS.get(feat, "cost")
        is_mismatch = (implied_dir != declared_dir)

        # Univariate AUC
        auc_raw = float(roc_auc_score(y_tr, col))

        dir_rows.append({
            "attribute": feat,
            "declared_direction": declared_dir,
            "implied_direction": implied_dir,
            "direction_mismatch": is_mismatch,
            "mean_benign": mean_b,
            "mean_attack": mean_a,
            "diff_benign_minus_attack": diff,
            "univariate_auc_raw": auc_raw,
        })

    df_dir = pd.DataFrame(dir_rows)
    df_dir.to_csv(os.path.join(out_dir, "e16_direction_validation.csv"), index=False)
    print("  Saved e16_direction_validation.csv")

    # 4. Variant Evaluations
    variants = [
        "Variant_A_Declared_Directions",
        "Variant_B_DataDriven_Directions",
        "Variant_C_Remove_Protocol_Type",
        "Variant_D_Protocol_Type_OneHot",
        "Variant_E_Remove_Duration",
    ]

    schemes = ["equal", "entropy", "critic"]
    variant_records = []

    # Clean bounds
    bounds_clean = fit_normalization(train_df[TOP_14_FEATURES].to_numpy(), TOP_14_FEATURES)

    for var in variants:
        if var == "Variant_A_Declared_Directions":
            feat_set = TOP_14_FEATURES
            dirs = FEATURE_DIRECTIONS
            X_tr_sub = train_df[feat_set].to_numpy()
            X_te_sub = test_df[feat_set].to_numpy()

            bnds = fit_normalization(X_tr_sub, feat_set)
            X_tr_n = apply_normalization(X_tr_sub, bnds, feat_set)
            X_te_n = apply_normalization(X_te_sub, bnds, feat_set)

        elif var == "Variant_B_DataDriven_Directions":
            feat_set = TOP_14_FEATURES
            X_tr_sub = train_df[feat_set].to_numpy()
            X_te_sub = test_df[feat_set].to_numpy()

            bnds = fit_normalization(X_tr_sub, feat_set)
            # Apply custom directions
            X_tr_n = np.zeros_like(X_tr_sub)
            X_te_n = np.zeros_like(X_te_sub)
            for j, f in enumerate(feat_set):
                L, U = bnds[f]
                denom = (U - L) if (U - L) > 1e-12 else 1.0
                d = data_driven_directions[f]
                if d == "benefit":
                    X_tr_n[:, j] = np.clip((X_tr_sub[:, j] - L) / denom, 0, 1)
                    X_te_n[:, j] = np.clip((X_te_sub[:, j] - L) / denom, 0, 1)
                else:
                    X_tr_n[:, j] = np.clip((U - X_tr_sub[:, j]) / denom, 0, 1)
                    X_te_n[:, j] = np.clip((U - X_te_sub[:, j]) / denom, 0, 1)

        elif var == "Variant_C_Remove_Protocol_Type":
            feat_set = [f for f in TOP_14_FEATURES if f != "Protocol Type"]
            X_tr_sub = train_df[feat_set].to_numpy()
            X_te_sub = test_df[feat_set].to_numpy()
            bnds = fit_normalization(X_tr_sub, feat_set)
            X_tr_n = apply_normalization(X_tr_sub, bnds, feat_set)
            X_te_n = apply_normalization(X_te_sub, bnds, feat_set)

        elif var == "Variant_D_Protocol_Type_OneHot":
            # Top 3 protocols: 6 (TCP), 17 (UDP), 1 (ICMP), and Other
            p_tr = train_df["Protocol Type"].to_numpy()
            p_te = test_df["Protocol Type"].to_numpy()
            is_tcp_tr = (p_tr == 6.0).astype(float)
            is_udp_tr = (p_tr == 17.0).astype(float)
            is_icmp_tr = (p_tr == 1.0).astype(float)
            is_tcp_te = (p_te == 6.0).astype(float)
            is_udp_te = (p_te == 17.0).astype(float)
            is_icmp_te = (p_te == 1.0).astype(float)

            other_feats = [f for f in TOP_14_FEATURES if f != "Protocol Type"]
            bnds = fit_normalization(train_df[other_feats].to_numpy(), other_feats)
            X_tr_other = apply_normalization(train_df[other_feats].to_numpy(), bnds, other_feats)
            X_te_other = apply_normalization(test_df[other_feats].to_numpy(), bnds, other_feats)

            X_tr_n = np.column_stack([X_tr_other, is_tcp_tr, is_udp_tr, is_icmp_tr])
            X_te_n = np.column_stack([X_te_other, is_tcp_te, is_udp_te, is_icmp_te])
            feat_set = other_feats + ["Proto_TCP", "Proto_UDP", "Proto_ICMP"]

        elif var == "Variant_E_Remove_Duration":
            feat_set = [f for f in TOP_14_FEATURES if f != "Duration"]
            X_tr_sub = train_df[feat_set].to_numpy()
            X_te_sub = test_df[feat_set].to_numpy()
            bnds = fit_normalization(X_tr_sub, feat_set)
            X_tr_n = apply_normalization(X_tr_sub, bnds, feat_set)
            X_te_n = apply_normalization(X_te_sub, bnds, feat_set)

        # Draw reference window n=600
        rng_v = np.random.default_rng(2026)
        r_idx = rng_v.choice(len(X_tr_n), size=600, replace=False)
        X_ref_v = X_tr_n[r_idx]

        for s in schemes:
            weighter = get_weighter(s)
            w = weighter.fit(X_ref_v)

            # Decoupled E12 attack score = 1 - w^T r
            scores_te = 1.0 - np.dot(X_te_n, w)
            auc_val = float(roc_auc_score(y_te, scores_te))
            min_w = float(np.min(w))
            max_w = float(np.max(w))

            variant_records.append({
                "variant": var,
                "scheme": s,
                "n_attributes": len(feat_set),
                "decoupled_e12_roc_auc": auc_val,
                "min_weight": min_w,
                "max_weight": max_w,
            })

    df_variants = pd.DataFrame(variant_records)
    df_variants.to_csv(os.path.join(out_dir, "e16_variants_comparison.csv"), index=False)
    print("  Saved e16_variants_comparison.csv")
    print("  [E16] Completed successfully.\n")


if __name__ == "__main__":
    run_e16()

