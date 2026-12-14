"""
phase3/04_real_flow_calibration.py -- Prompt 3 Item 4: Real-flow calibration and session ablation.

Uses:
- Orientation learned in item 3 (sign of point-biserial correlation with attack label)
- Min-max bounds computed on BENIGN training flows only
- 20 pseudo-sessions of 90 epochs (mixed attack/recovery)
- 20 pseudo-sessions of 90 epochs (benign only)
- Fresh controller per session
- 4 variants: Full Bi-EdgeTrust, Uniform weights, No Holt, Static 0.5 without hysteresis

Generates:
  outputs/phase3/session_ablation_calibrated.json
  outputs/phase3/session_ablation_calibrated.csv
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
from test_controller_equivalence import BiEdgeTrustUnified
import src.entropy_weights as EW

PHASE3_OUT = os.path.join(C.OUTPUT_DIR, "phase3")
os.makedirs(PHASE3_OUT, exist_ok=True)


def build_calibrated_sessions(test_df, n_sessions=20, session_len=90, seed=C.MASTER_SEED):
    """Builds 20 mixed attack sessions and 20 benign sessions from real test flows."""
    rng = np.random.default_rng(seed)

    cats = test_df["category"].unique()
    cat_dfs = {c: test_df[test_df["category"] == c].reset_index(drop=True) for c in cats}
    benign_df = cat_dfs["Benign"]

    # Subtle and overt attack pools
    subtle_cats = [c for c in ["Spoofing", "Recon", "Web-based", "BruteForce"] if c in cat_dfs]
    overt_cats = [c for c in ["DDoS", "DoS", "Mirai"] if c in cat_dfs]
    all_attack_df = pd.concat([cat_dfs[c] for c in (subtle_cats + overt_cats)], ignore_index=True)

    def draw_flows(df, n):
        idx = rng.integers(0, max(1, len(df) - n))
        return df.iloc[idx:idx + n].copy().reset_index(drop=True)

    # 1. Benign-only sessions (20 sessions of 90 epochs)
    benign_sessions = []
    for s_id in range(n_sessions):
        rows = draw_flows(benign_df, session_len)
        benign_sessions.append({
            "session_id": f"benign_{s_id}",
            "rows": rows,
            "onset": None,
            "offset": None,
            "is_benign_only": True,
        })

    # 2. Mixed attack sessions (20 sessions of 90 epochs)
    mixed_sessions = []
    for s_id in range(n_sessions):
        prefix_len = rng.integers(20, 31)   # 20 to 30 clean epochs
        attack_len = rng.integers(25, 36)   # 25 to 35 attack epochs
        suffix_len = session_len - prefix_len - attack_len  # clean recovery epochs

        b1 = draw_flows(benign_df, prefix_len)
        att = draw_flows(all_attack_df, attack_len)
        b2 = draw_flows(benign_df, suffix_len)
        rows = pd.concat([b1, att, b2], ignore_index=True)
        mixed_sessions.append({
            "session_id": f"mixed_{s_id}",
            "rows": rows,
            "onset": prefix_len,
            "offset": prefix_len + attack_len,
            "is_benign_only": False,
        })

    return mixed_sessions, benign_sessions


def evaluate_variant(controller_fn, sessions, lgb_model, top_features, bounds, orient_dict, weights):
    """Evaluates one variant over a set of sessions with a fresh controller per session."""
    total_epochs = 0
    correct_epochs = 0
    total_flaps = 0
    benign_epochs = 0
    benign_restricted_epochs = 0

    all_S_benign = []
    all_S_attack = []

    m = len(top_features)

    for sess in sessions:
        rows = sess["rows"]
        # Normalize features using benign bounds and learned orientation
        R_mat = np.zeros((len(rows), m), dtype=np.float64)
        for j, feat in enumerate(top_features):
            L = bounds[feat]["L"]
            U = bounds[feat]["U"]
            denom = (U - L) if (U - L) != 0 else 1.0
            x = rows[feat].fillna(0.0).to_numpy()
            direction = orient_dict.get(feat, "cost")
            if direction == "benefit":
                r = (x - L) / denom
            else:
                r = (U - x) / denom
            R_mat[:, j] = np.clip(r, 0.0, 1.0)

        # Layer 1 probabilities
        Q = lgb_model.predict_proba(rows[top_features])[:, 1]
        y_true = rows["binary_label"].to_numpy()

        # Compute behavioral evidence score S_t = w * r_t
        S_vec = R_mat @ weights
        for t in range(len(rows)):
            if y_true[t] == 0:
                all_S_benign.append(float(S_vec[t]))
            else:
                all_S_attack.append(float(S_vec[t]))

        # Fresh controller per session
        ctrl = controller_fn()
        states = []
        for t in range(len(rows)):
            s_t = ctrl.step(R_mat[t], Q[t])
            states.append(s_t)

        states = np.array(states)
        flaps = int(np.sum(np.abs(np.diff(states)) > 0))
        total_flaps += flaps
        total_epochs += len(rows)

        # Accuracy: Benign correct if state == 0 (TRUSTED); Attack correct if state in {1, 2}
        for t in range(len(rows)):
            is_att = (y_true[t] == 1)
            st = states[t]
            if is_att:
                if st > 0:
                    correct_epochs += 1
            else:
                benign_epochs += 1
                if st == 0:
                    correct_epochs += 1
                else:
                    benign_restricted_epochs += 1

    state_accuracy = round(correct_epochs / total_epochs * 100.0, 2)
    flaps_per_100 = round(total_flaps / total_epochs * 100.0, 4)
    benign_restricted_pct = round(benign_restricted_epochs / benign_epochs * 100.0, 2) if benign_epochs > 0 else 0.0

    return {
        "state_accuracy_pct": state_accuracy,
        "flaps_per_100": flaps_per_100,
        "benign_restricted_pct": benign_restricted_pct,
        "total_epochs": total_epochs,
        "total_flaps": total_flaps,
        "benign_epochs": benign_epochs,
        "benign_restricted_epochs": benign_restricted_epochs,
        "S_benign": all_S_benign,
        "S_attack": all_S_attack,
    }


def main():
    print("=" * 80)
    print("PROMPT 3 ITEM 4: Real-Flow Calibration and Session Ablation")
    print("=" * 80)

    # 1. Load data
    cache = joblib.load(C.CACHE_DATA_PATH)
    train_df = cache["train_df"]
    test_df = cache["test_df"]
    top_features = cache["top_features"]
    lgb_model = joblib.load(os.path.join(C.MODELS_DIR, "layer1_lgb.pkl"))

    # 2. Orientation learned from training partition (item 3)
    y_train = train_df["binary_label"].to_numpy()
    orient_learned = {}
    for feat in top_features:
        r_pb, _ = stats.pointbiserialr(y_train, train_df[feat].fillna(0.0).to_numpy())
        orient_learned[feat] = "cost" if r_pb > 0 else "benefit"

    # 3. Min-max bounds on BENIGN training flows only
    benign_train = train_df[train_df["category"] == "Benign"].reset_index(drop=True)
    bounds_benign = {}
    for feat in top_features:
        col = benign_train[feat].fillna(0.0)
        bounds_benign[feat] = {"L": float(col.min()), "U": float(col.max())}
    print(f"[Calibration] Computed bounds on {len(benign_train):,} benign training flows.")

    # 4. Compute entropy weights on training set with benign bounds and learned orientation
    m = len(top_features)
    r_train = pd.DataFrame(index=train_df.index)
    for feat in top_features:
        L = bounds_benign[feat]["L"]
        U = bounds_benign[feat]["U"]
        denom = (U - L) if (U - L) != 0 else 1.0
        x = train_df[feat].fillna(0.0)
        direction = orient_learned[feat]
        if direction == "benefit":
            r = (x - L) / denom
        else:
            r = (U - x) / denom
        r_train[feat] = r.clip(0.0, 1.0)

    weights_learned = EW.compute_entropy_weights(r_train).to_numpy()
    weights_uniform = np.full(m, 1.0 / m)

    # 5. Build sessions (20 mixed, 20 benign, 90 epochs each)
    mixed_sessions, benign_sessions = build_calibrated_sessions(test_df, n_sessions=20, session_len=90, seed=C.MASTER_SEED)
    print(f"[Sessions] Generated 20 mixed attack sessions (90 epochs) and 20 benign sessions (90 epochs).")

    # 6. Define the 4 variants
    variants = {
        "Full Bi-EdgeTrust": lambda: BiEdgeTrustUnified(weights_learned, holt=True, adaptive=True, delta=0.08, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "Uniform weights": lambda: BiEdgeTrustUnified(weights_uniform, holt=True, adaptive=True, delta=0.08, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "No Holt": lambda: BiEdgeTrustUnified(weights_learned, holt=False, adaptive=True, delta=0.08, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "Static 0.5 without hysteresis": lambda: BiEdgeTrustUnified(weights_learned, holt=False, adaptive=False, delta=0.0, confirm=1, rho=0.0, alpha=0.5, hard=0.90),
    }

    records = []
    s_dist_data = {}

    for var_name, ctrl_fn in variants.items():
        print(f"\n--- Evaluating variant: {var_name} ---")
        # Evaluate on mixed sessions
        res_mixed = evaluate_variant(ctrl_fn, mixed_sessions, lgb_model, top_features, bounds_benign, orient_learned, weights_learned)
        # Evaluate on benign-only sessions
        res_benign = evaluate_variant(ctrl_fn, benign_sessions, lgb_model, top_features, bounds_benign, orient_learned, weights_learned)

        records.append({
            "Variant": var_name,
            "Mixed_State_Accuracy_Pct": res_mixed["state_accuracy_pct"],
            "Mixed_Flaps_per_100": res_mixed["flaps_per_100"],
            "Mixed_Benign_Restricted_Pct": res_mixed["benign_restricted_pct"],
            "BenignOnly_State_Accuracy_Pct": res_benign["state_accuracy_pct"],
            "BenignOnly_Flaps_per_100": res_benign["flaps_per_100"],
            "BenignOnly_Restricted_Pct": res_benign["benign_restricted_pct"],
        })

        if "Full Bi-EdgeTrust" == var_name:
            s_dist_data["mixed"] = {
                "S_benign": res_mixed["S_benign"],
                "S_attack": res_mixed["S_attack"],
            }

    # Behavioral score S distribution summary
    def dist_summary(arr):
        if not arr:
            return {"mean": 0.0, "p5": 0.0, "p50": 0.0, "p95": 0.0}
        return {
            "mean": round(float(np.mean(arr)), 4),
            "p5": round(float(np.percentile(arr, 5)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
        }

    s_summary = {
        "benign_epochs": dist_summary(s_dist_data["mixed"]["S_benign"]),
        "attack_epochs": dist_summary(s_dist_data["mixed"]["S_attack"]),
    }

    df_out = pd.DataFrame(records)
    out_csv = os.path.join(PHASE3_OUT, "session_ablation_calibrated.csv")
    df_out.to_csv(out_csv, index=False)

    final_json = {
        "configuration": {
            "n_sessions_each": 20,
            "session_length": 90,
            "normalization_bounds": "Benign training flows only",
            "feature_orientation": "Learned via point-biserial correlation",
        },
        "behavioral_score_S_distribution": s_summary,
        "variant_results": records,
    }

    out_json = os.path.join(PHASE3_OUT, "session_ablation_calibrated.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2)

    print("\n" + "=" * 80)
    print("REAL-FLOW CALIBRATION ABLATION RESULTS")
    print("=" * 80)
    print(df_out.to_string(index=False))
    print("\n--- Distribution of Normalized Behavioral Score S ---")
    print(f"Benign Epochs: mean={s_summary['benign_epochs']['mean']}, p5={s_summary['benign_epochs']['p5']}, p50={s_summary['benign_epochs']['p50']}, p95={s_summary['benign_epochs']['p95']}")
    print(f"Attack Epochs: mean={s_summary['attack_epochs']['mean']}, p5={s_summary['attack_epochs']['p5']}, p50={s_summary['attack_epochs']['p50']}, p95={s_summary['attack_epochs']['p95']}")
    print(f"\nSaved outputs to:\n  {out_json}\n  {out_csv}")


if __name__ == "__main__":
    main()
