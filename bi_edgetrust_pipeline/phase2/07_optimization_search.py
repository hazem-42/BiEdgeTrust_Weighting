"""
07_optimization_search.py -- Task C.3 Systematic Layer 1 Pre-Registered Optimization Search.
Explores:
  K1: Tree budget (num_iteration sweep)
  K2: 80 seeded hyperparameter trials
  K3: Training data scaling
  K4: Feature budget (8, 10, 14, 20, 46 features)
  K5: Operating point & gate sensitivity
  K6: Compiled runtime status
Outputs:
  outputs/phase2/optimization_trials.csv
  outputs/phase2/candidates/ (saved models for P1, P2, P3)
"""
import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import balanced_accuracy_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE2_OUT = os.path.join(C.OUTPUT_DIR, "phase2")
CANDIDATES_DIR = os.path.join(PHASE2_OUT, "candidates")
os.makedirs(CANDIDATES_DIR, exist_ok=True)


def evaluate_val_metrics(model, X_val, y_val, num_iter=None, threshold=0.5):
    """Evaluates validation metrics without touching the test set."""
    if num_iter is not None:
        probs = model.predict_proba(X_val, num_iteration=num_iter)[:, 1]
    else:
        probs = model.predict_proba(X_val)[:, 1]

    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_val, preds)
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    bal_acc = float(balanced_accuracy_score(y_val, preds))
    acc = float(accuracy_score(y_val, preds))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    prec = float(precision_score(y_val, preds, zero_division=0))
    f1 = float(f1_score(y_val, preds))
    auc = float(roc_auc_score(y_val, probs))

    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "balanced_accuracy": round(bal_acc, 6),
        "accuracy": round(acc, 6),
        "specificity_benign_recall": round(spec, 6),
        "attack_recall": round(rec, 6),
        "precision": round(prec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": round(auc, 6),
    }


def main():
    print("=" * 80)
    print("TASK C.3: Pre-Registered Layer 1 Optimization Search (Validation Set Only)")
    print("=" * 80)

    cache = joblib.load(C.CACHE_DATA_PATH)
    train_df = cache["train_df"]
    val_df = cache["val_df"]
    top_features = cache["top_features"]

    X_train_top = train_df[top_features]
    y_train = train_df["binary_label"]
    X_val_top = val_df[top_features]
    y_val = val_df["binary_label"]

    current_model = joblib.load(os.path.join(C.MODELS_DIR, "layer1_lgb.pkl"))
    current_val_metrics = evaluate_val_metrics(current_model, X_val_top, y_val)
    print(f"Current Model Baseline: Val BalAcc={current_val_metrics['balanced_accuracy']*100:.3f}%, Val Acc={current_val_metrics['accuracy']*100:.3f}%")

    all_trials = []

    # ------------------------------------------------------------------
    # Baseline Entry
    # ------------------------------------------------------------------
    row_base = {
        "trial_id": "current_model",
        "category": "Baseline",
        "n_trees": current_model.n_estimators,
        "num_leaves": current_model.get_params().get("num_leaves", 31),
        "max_depth": current_model.get_params().get("max_depth", 8),
        "learning_rate": current_model.get_params().get("learning_rate", 0.05),
        "complexity_trees_x_leaves": current_model.n_estimators * current_model.get_params().get("num_leaves", 31),
        "n_features": len(top_features),
        "threshold": 0.5,
        "benign_weight": 1.0,
        **current_val_metrics
    }
    all_trials.append(row_base)

    # ------------------------------------------------------------------
    # K1: Tree Budget on Current Model
    # ------------------------------------------------------------------
    print("\n--- Running K1: Tree Budget Sweep on Current Model ---")
    tree_budgets = [25, 50, 75, 100, 150, 200, 300]
    for nb in tree_budgets:
        m_eval = evaluate_val_metrics(current_model, X_val_top, y_val, num_iter=nb)
        row = {
            "trial_id": f"K1_trees_{nb}",
            "category": "K1_Tree_Budget",
            "n_trees": nb,
            "num_leaves": 31,
            "max_depth": 8,
            "learning_rate": 0.05,
            "complexity_trees_x_leaves": nb * 31,
            "n_features": len(top_features),
            "threshold": 0.5,
            "benign_weight": 1.0,
            **m_eval
        }
        all_trials.append(row)
        print(f"  Trees={nb:3d}: Val BalAcc={m_eval['balanced_accuracy']*100:.3f}%, Specificity={m_eval['specificity_benign_recall']*100:.2f}%, Recall={m_eval['attack_recall']*100:.2f}%")

    # ------------------------------------------------------------------
    # K4: Feature Budget (8, 10, 14, 20, 46 features)
    # ------------------------------------------------------------------
    print("\n--- Running K4: Feature Budget Exploration ---")
    # Feature rank list
    import src.data_pipeline as DP
    all_raw = [c for c in C.RAW_FEATURES if c in train_df.columns]
    feature_sets = {
        8: top_features[:8],
        10: top_features[:10],
        14: top_features[:14],
        20: all_raw[:20] if len(all_raw) >= 20 else top_features,
        46: all_raw
    }

    for n_f, f_list in feature_sets.items():
        if n_f == 14:
            continue
        print(f"  Training LightGBM on top {n_f} features...")
        m_k4 = lgb.LGBMClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.05,
            random_state=C.RANDOM_SEED, verbosity=-1, n_jobs=-1
        )
        m_k4.fit(
            train_df[f_list], y_train,
            eval_set=[(val_df[f_list], y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
        )
        m_eval = evaluate_val_metrics(m_k4, val_df[f_list], y_val)
        row = {
            "trial_id": f"K4_features_{n_f}",
            "category": "K4_Feature_Budget",
            "n_trees": m_k4.best_iteration_ if hasattr(m_k4, "best_iteration_") else 300,
            "num_leaves": 31,
            "max_depth": 8,
            "learning_rate": 0.05,
            "complexity_trees_x_leaves": (m_k4.best_iteration_ if hasattr(m_k4, "best_iteration_") else 300) * 31,
            "n_features": n_f,
            "threshold": 0.5,
            "benign_weight": 1.0,
            **m_eval
        }
        all_trials.append(row)
        print(f"  Features={n_f:2d}: Val BalAcc={m_eval['balanced_accuracy']*100:.3f}%, Acc={m_eval['accuracy']*100:.3f}%")

    # ------------------------------------------------------------------
    # K2: 80 Random Hyperparameter Trials
    # ------------------------------------------------------------------
    print("\n--- Running K2: 80 Seeded Hyperparameter Trials ---")
    rng = np.random.default_rng(C.RANDOM_SEED)

    num_leaves_choices = [7, 15, 31, 63, 127]
    max_depth_choices = [4, 6, 8, 10, -1]
    min_child_samples_choices = [10, 20, 50, 100]
    max_bin_choices = [63, 127, 255]
    benign_weights_choices = [1.0, 2.0, 5.0, 10.0, 20.0]

    k2_models = {}

    for t_idx in range(1, 81):
        nl = int(rng.choice(num_leaves_choices))
        md = int(rng.choice(max_depth_choices))
        lr = float(np.exp(rng.uniform(np.log(0.02), np.log(0.20))))
        mcs = int(rng.choice(min_child_samples_choices))
        subs = float(rng.uniform(0.60, 1.00))
        cols = float(rng.uniform(0.60, 1.00))
        reg_l = float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0))))
        mbin = int(rng.choice(max_bin_choices))
        bw = float(rng.choice(benign_weights_choices))

        cw = {0: bw, 1: 1.0} if bw > 1.0 else None

        t_start = time.perf_counter()
        mod_trial = lgb.LGBMClassifier(
            n_estimators=600,
            num_leaves=nl,
            max_depth=md,
            learning_rate=lr,
            min_child_samples=mcs,
            subsample=subs,
            subsample_freq=1 if subs < 1.0 else 0,
            colsample_bytree=cols,
            reg_lambda=reg_l,
            max_bin=mbin,
            class_weight=cw,
            random_state=C.RANDOM_SEED + t_idx,
            verbosity=-1,
            n_jobs=-1
        )
        mod_trial.fit(
            X_train_top, y_train,
            eval_set=[(X_val_top, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
        )
        t_fit = time.perf_counter() - t_start

        best_iter = mod_trial.best_iteration_ if hasattr(mod_trial, "best_iteration_") and mod_trial.best_iteration_ else mod_trial.n_estimators
        m_eval = evaluate_val_metrics(mod_trial, X_val_top, y_val)
        complexity = best_iter * nl

        trial_id = f"K2_trial_{t_idx:02d}"
        row = {
            "trial_id": trial_id,
            "category": "K2_Hyperparameter_Search",
            "n_trees": best_iter,
            "num_leaves": nl,
            "max_depth": md,
            "learning_rate": round(lr, 4),
            "complexity_trees_x_leaves": complexity,
            "min_child_samples": mcs,
            "subsample": round(subs, 3),
            "colsample_bytree": round(cols, 3),
            "reg_lambda": round(reg_l, 4),
            "max_bin": mbin,
            "n_features": 14,
            "threshold": 0.5,
            "benign_weight": bw,
            "fit_time_s": round(t_fit, 2),
            **m_eval
        }
        all_trials.append(row)
        k2_models[trial_id] = mod_trial

        if t_idx % 10 == 0 or t_idx == 80:
            print(f"  Trial {t_idx:2d}/80: BalAcc={m_eval['balanced_accuracy']*100:.3f}%, Spec={m_eval['specificity_benign_recall']*100:.2f}%, Trees={best_iter:3d}, Leaves={nl:3d}, BW={bw:.1f}")

    # ------------------------------------------------------------------
    # K5: Operating Point Threshold Optimization
    # ------------------------------------------------------------------
    print("\n--- Running K5: Operating Point Threshold Optimization ---")
    val_probs = current_model.predict_proba(X_val_top)[:, 1]
    y_val_np = y_val.to_numpy()

    thresh_candidates = np.linspace(0.10, 0.90, 81)
    best_thresh = 0.50
    best_thresh_bal_acc = 0.0

    for th in thresh_candidates:
        p_bin = (val_probs >= th).astype(int)
        rec = float(recall_score(y_val_np, p_bin, zero_division=0))
        if rec >= 0.9950:  # Constraint: attack recall >= 99.5%
            bacc = float(balanced_accuracy_score(y_val_np, p_bin))
            if bacc > best_thresh_bal_acc:
                best_thresh_bal_acc = bacc
                best_thresh = th

    print(f"  Best Operating Point: threshold={best_thresh:.3f} (Val BalAcc={best_thresh_bal_acc*100:.3f}%)")

    # Evaluate best threshold on baseline model
    m_eval_th = evaluate_val_metrics(current_model, X_val_top, y_val, threshold=best_thresh)
    row_th = {
        "trial_id": f"K5_opt_thresh_{best_thresh:.3f}",
        "category": "K5_Operating_Point",
        "n_trees": current_model.n_estimators,
        "num_leaves": 31,
        "max_depth": 8,
        "learning_rate": 0.05,
        "complexity_trees_x_leaves": current_model.n_estimators * 31,
        "n_features": 14,
        "threshold": round(best_thresh, 3),
        "benign_weight": 1.0,
        **m_eval_th
    }
    all_trials.append(row_th)

    # Hard-block sensitivity {0.85, 0.90, 0.95}
    gate_sensitivity = {}
    for hb in [0.85, 0.90, 0.95]:
        gated_att = int(np.sum((val_probs >= hb) & (y_val_np == 1)))
        gated_all = int(np.sum(val_probs >= hb))
        tot_att = int(np.sum(y_val_np == 1))
        gate_sensitivity[str(hb)] = {
            "attack_flows_gated": gated_att,
            "attack_flows_total": tot_att,
            "attack_gate_pct": round(gated_att / tot_att * 100.0, 2),
            "attack_flows_passed_to_l2": tot_att - gated_att,
            "all_flows_gated": gated_all
        }
        print(f"  Gate Threshold={hb:.2f}: Attack Gated={gated_att:,}/{tot_att:,} ({gated_att/tot_att*100.0:.2f}%), Passed to L2={tot_att-gated_att:,}")

    # Save all trials to CSV
    df_trials = pd.DataFrame(all_trials)
    trials_csv = os.path.join(PHASE2_OUT, "optimization_trials.csv")
    df_trials.to_csv(trials_csv, index=False)
    print(f"\nSaved all {len(df_trials)} optimization trials to: {trials_csv}")

    # ------------------------------------------------------------------
    # Selection Rule (P1, P2, P3) on Validation Set
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("APPLYING PRE-REGISTERED SELECTION RULE (Section 4.4)")
    print("=" * 80)

    # Standard error of validation balanced accuracy
    # SE = sqrt(bal_acc * (1 - bal_acc) / N_val)
    n_val = len(y_val)
    base_bacc = current_val_metrics["balanced_accuracy"]
    se_val = np.sqrt(base_bacc * (1.0 - base_bacc) / n_val)
    print(f"Validation sample size N={n_val:,}, Standard Error SE = {se_val:.5f} ({se_val*100:.3f} points)")

    # Exclude baseline from candidates
    candidates_pool = df_trials[df_trials["category"] == "K2_Hyperparameter_Search"].copy()

    # 1. P1 Detection: Highest validation balanced accuracy
    candidates_sorted = candidates_pool.sort_values(by="balanced_accuracy", ascending=False)
    top_cand = candidates_sorted.iloc[0]
    p1_trial_id = top_cand["trial_id"]
    p1_bacc = top_cand["balanced_accuracy"]
    print(f"\nCandidate P1 (Detection): {p1_trial_id} | Val BalAcc = {p1_bacc*100:.3f}% (Trees={top_cand['n_trees']}, Leaves={top_cand['num_leaves']}, BW={top_cand['benign_weight']})")

    # Tolerance band: within 1 SE of P1
    cand_within_1se = candidates_pool[candidates_pool["balanced_accuracy"] >= (p1_bacc - se_val)].copy()
    print(f"Candidates within 1 SE of P1 (>= {(p1_bacc - se_val)*100:.3f}%): {len(cand_within_1se)} models")

    # 2. P2 Edge: Smallest model (trees * leaves) within 1 SE of P1
    p2_cand = cand_within_1se.sort_values(by="complexity_trees_x_leaves", ascending=True).iloc[0]
    p2_trial_id = p2_cand["trial_id"]
    print(f"Candidate P2 (Edge)     : {p2_trial_id} | Complexity = {p2_cand['complexity_trees_x_leaves']} (Trees={p2_cand['n_trees']}, Leaves={p2_cand['num_leaves']}) | Val BalAcc = {p2_cand['balanced_accuracy']*100:.3f}%")

    # 3. P3 Latency: Lowest latency / complexity within 1 SE of P1 (fewest trees)
    p3_cand = cand_within_1se.sort_values(by=["n_trees", "complexity_trees_x_leaves"], ascending=True).iloc[0]
    p3_trial_id = p3_cand["trial_id"]
    print(f"Candidate P3 (Latency)  : {p3_trial_id} | Trees = {p3_cand['n_trees']} (Complexity={p3_cand['complexity_trees_x_leaves']}) | Val BalAcc = {p3_cand['balanced_accuracy']*100:.3f}%")

    # Save candidate models to disk
    joblib.dump(current_model, os.path.join(CANDIDATES_DIR, "current_model.pkl"))
    joblib.dump(k2_models[p1_trial_id], os.path.join(CANDIDATES_DIR, "candidate_P1.pkl"))
    joblib.dump(k2_models[p2_trial_id], os.path.join(CANDIDATES_DIR, "candidate_P2.pkl"))
    joblib.dump(k2_models[p3_trial_id], os.path.join(CANDIDATES_DIR, "candidate_P3.pkl"))

    selection_metadata = {
        "validation_sample_size": n_val,
        "standard_error_val": round(float(se_val), 6),
        "P1_detection": {
            "trial_id": p1_trial_id,
            "val_balanced_accuracy": p1_bacc,
            "params": top_cand.to_dict()
        },
        "P2_edge": {
            "trial_id": p2_trial_id,
            "complexity_trees_x_leaves": int(p2_cand["complexity_trees_x_leaves"]),
            "val_balanced_accuracy": float(p2_cand["balanced_accuracy"]),
            "params": p2_cand.to_dict()
        },
        "P3_latency": {
            "trial_id": p3_trial_id,
            "trees": int(p3_cand["n_trees"]),
            "val_balanced_accuracy": float(p3_cand["balanced_accuracy"]),
            "params": p3_cand.to_dict()
        },
        "gate_sensitivity": gate_sensitivity
    }

    with open(os.path.join(PHASE2_OUT, "selection_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(selection_metadata, f, indent=2)
    print("Saved selection metadata and candidate models successfully.")


if __name__ == "__main__":
    main()
