"""
phase3/03_entropy_weights.py -- Prompt 3 Item 3: Entropy weights from training partition with two orientations.

Computes:
1. All attributes treated as cost.
2. Orientation learned on training data (sign of point-biserial correlation with attack label).
3. Rank correlation between the two weight vectors.
4. Spearman correlation of each vector with LightGBM feature gain.

Generates:
  outputs/phase3/entropy_weights.json
  outputs/phase3/entropy_weights.csv
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
import src.data_pipeline as DP
import src.entropy_weights as EW

PHASE3_OUT = os.path.join(C.OUTPUT_DIR, "phase3")
os.makedirs(PHASE3_OUT, exist_ok=True)


def main():
    print("=" * 80)
    print("PROMPT 3 ITEM 3: Shannon Entropy Weights on Training Partition")
    print("=" * 80)

    # 1. Load training data
    cache = joblib.load(C.CACHE_DATA_PATH)
    train_df = cache["train_df"]
    top_features = cache["top_features"]
    y_train = train_df["binary_label"].to_numpy()

    # 2. Fit bounds on training partition
    bounds = DP.fit_normalization_bounds(train_df, top_features)

    # 3. Point-biserial correlation with attack label
    pb_correlations = {}
    orient_learned = {}
    for feat in top_features:
        x = train_df[feat].fillna(0.0).to_numpy()
        r_pb, p_val = stats.pointbiserialr(y_train, x)
        pb_correlations[feat] = {"r_pb": float(r_pb), "p_val": float(p_val)}
        orient_learned[feat] = "cost" if r_pb > 0 else "benefit"

    # Helper function for normalization
    def normalize_matrix(df, features, bounds_dict, orient_dict):
        out = pd.DataFrame(index=df.index)
        for feat in features:
            L = bounds_dict[feat]["L"]
            U = bounds_dict[feat]["U"]
            x = df[feat].fillna(0.0)
            direction = orient_dict.get(feat, "cost")
            denom = (U - L) if (U - L) != 0 else 1.0
            if direction == "benefit":
                r = (x - L) / denom
            else:
                r = (U - x) / denom
            out[feat] = r.clip(0.0, 1.0)
        return out

    # 4. Weight vector 1: All cost
    orient_all_cost = {f: "cost" for f in top_features}
    r_train_all_cost = normalize_matrix(train_df, top_features, bounds, orient_all_cost)
    w_all_cost = EW.compute_entropy_weights(r_train_all_cost)

    # 5. Weight vector 2: Learned orientation
    r_train_learned = normalize_matrix(train_df, top_features, bounds, orient_learned)
    w_learned = EW.compute_entropy_weights(r_train_learned)

    # 6. Load LightGBM gain from Layer 1 model
    model_path = os.path.join(C.MODELS_DIR, "layer1_lgb.pkl")
    lgb_model = joblib.load(model_path)
    gains = lgb_model.booster_.feature_importance(importance_type="gain")
    gain_series = pd.Series(gains, index=top_features)

    # 7. Correlations
    rank_corr_weights, p_rank_weights = stats.spearmanr(w_all_cost, w_learned)
    corr_cost_gain, p_cost_gain = stats.spearmanr(w_all_cost, gain_series)
    corr_learned_gain, p_learned_gain = stats.spearmanr(w_learned, gain_series)

    # Build detailed records
    records = []
    for rank, feat in enumerate(top_features, 1):
        records.append({
            "Rank": rank,
            "Feature": feat,
            "Point_Biserial_r": round(pb_correlations[feat]["r_pb"], 4),
            "Point_Biserial_p": f"{pb_correlations[feat]['p_val']:.2e}",
            "Learned_Orientation": orient_learned[feat],
            "Weight_All_Cost": round(float(w_all_cost[feat]), 6),
            "Weight_Learned_Orient": round(float(w_learned[feat]), 6),
            "LightGBM_Gain": round(float(gain_series[feat]), 2),
        })

    df_out = pd.DataFrame(records)
    out_csv = os.path.join(PHASE3_OUT, "entropy_weights.csv")
    df_out.to_csv(out_csv, index=False)

    summary = {
        "features_count": len(top_features),
        "point_biserial_correlations": pb_correlations,
        "learned_orientations": orient_learned,
        "weights_all_cost": {f: round(float(w_all_cost[f]), 6) for f in top_features},
        "weights_learned_orientation": {f: round(float(w_learned[f]), 6) for f in top_features},
        "lightgbm_gains": {f: round(float(gain_series[f]), 2) for f in top_features},
        "correlations": {
            "weights_rank_correlation": {
                "spearman_r": round(float(rank_corr_weights), 4),
                "p_value": float(p_rank_weights),
            },
            "all_cost_vs_lightgbm_gain": {
                "spearman_r": round(float(corr_cost_gain), 4),
                "p_value": float(p_cost_gain),
            },
            "learned_orient_vs_lightgbm_gain": {
                "spearman_r": round(float(corr_learned_gain), 4),
                "p_value": float(p_learned_gain),
            },
        },
    }

    out_json = os.path.join(PHASE3_OUT, "entropy_weights.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("ENTROPY WEIGHTS AND CORRELATIONS TABLE")
    print("=" * 80)
    print(df_out[["Feature", "Point_Biserial_r", "Learned_Orientation", "Weight_All_Cost", "Weight_Learned_Orient", "LightGBM_Gain"]].to_string(index=False))
    print(f"\nRank Correlation between w_all_cost and w_learned: r = {rank_corr_weights:.4f} (p = {p_rank_weights:.4e})")
    print(f"Spearman Correlation (w_all_cost vs LightGBM Gain):  r = {corr_cost_gain:.4f} (p = {p_cost_gain:.4e})")
    print(f"Spearman Correlation (w_learned vs LightGBM Gain):   r = {corr_learned_gain:.4f} (p = {p_learned_gain:.4e})")
    print(f"\nSaved outputs to:\n  {out_json}\n  {out_csv}")


if __name__ == "__main__":
    main()
