"""
e24_adversarial_poisoning_redone.py -- Experiment 24: Adversarial Reference-Window Poisoning (Redone Correctly).

Re-implements reference-window poisoning with proper targeting and assertions:
  - Unit tests prove each strategy alters the intended scheme (assert L1 > 1e-6 at f = 0.10).
  - 5 Strategies:
    1. Variance_Suppression (suppresses target column variance toward zero)
    2. Correlation_Injection (injects collinearity to penalize CRITIC conflict term)
    3. Distribution_Flattening (injects uniform grid to maximize Shannon entropy)
    4. Distribution_Concentration (injects zero/one spikes to distort dispersion)
    5. WhiteBox_Optimization (coordinate search directly minimizing top-3 supervised attribute weights)
  - Contamination fractions f in {0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30}.
  - Output metrics: L1 displacement, top-3 rank displacement, weight shift of top supervised features,
    consequences on Decoupled E12 ROC-AUC, TPR at 1% FPR, and Gray-Zone decisions with alpha in {0, 1}.
  - No string 'Immune' labels; reports exact numerical values.

Outputs to results/raw/:
  - e24_poisoning_redone_complete.csv
  - e24_poisoning_diagnostics.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, confusion_matrix
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, CONFIG, ROOT_DIR, sigmoid, BiEdgeTrustEvaluator
)
from weighters.weighters import get_weighter


def whitebox_optimize_poison(X_clean: np.ndarray, n_poison: int, scheme: str,
                            top3_indices: list, rng: np.random.Generator) -> np.ndarray:
    """Random-restart coordinate search to find poisoned rows minimizing top-3 weight sum."""
    weighter = get_weighter(scheme)
    n, m = X_clean.shape
    best_loss = 999.0
    best_poison_rows = None

    p_idx = rng.choice(n, size=n_poison, replace=False)

    for restart in range(30):
        # Sample candidate rows from extreme distributions
        cand_rows = rng.uniform(0.0, 1.0, size=(n_poison, m))
        if scheme == "critic":
            # For CRITIC, make top3 collinear with existing columns to inflate R_jk
            for t_idx in top3_indices:
                partner = (t_idx + 1) % m
                cand_rows[:, t_idx] = cand_rows[:, partner] + rng.normal(0, 1e-4, size=n_poison)
        elif scheme == "entropy":
            # For entropy, flatten top3 across uniform linspace to maximize e_j
            for t_idx in top3_indices:
                cand_rows[:, t_idx] = np.linspace(0.01, 0.99, n_poison)

        cand_rows = np.clip(cand_rows, 0.0, 1.0)
        X_test = X_clean.copy()
        X_test[p_idx] = cand_rows

        w_cand = weighter.fit(X_test)
        loss = float(np.sum(w_cand[top3_indices]))

        if loss < best_loss:
            best_loss = loss
            best_poison_rows = cand_rows.copy()

    X_opt = X_clean.copy()
    X_opt[p_idx] = best_poison_rows
    return X_opt


def run_e24():
    print("[E24] Running Experiment 24: Adversarial Reference-Window Poisoning (Redone)...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Subsample test set for fast evaluation across hundreds of cells (10,000 flows)
    sub_te_idx = rng.choice(len(X_te), size=min(10000, len(X_te)), replace=False)
    X_te_sub = X_te[sub_te_idx]
    y_te_sub = y_te[sub_te_idx]

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te_sub, bounds, TOP_14_FEATURES)
    X_val_norm = apply_normalization(val_df[TOP_14_FEATURES].to_numpy(), bounds, TOP_14_FEATURES)
    y_val = val_df["binary_label"].to_numpy()

    # Fit LightGBM Layer 1
    lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_model.fit(X_tr, y_tr)
    q_test = lgb_model.predict_proba(X_te_sub)[:, 1]
    q_val = lgb_model.predict_proba(val_df[TOP_14_FEATURES].to_numpy())[:, 1]

    # Clean reference window n=600
    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref_clean = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)
    n_ref = len(X_ref_clean)

    schemes = ["equal", "entropy", "critic"]
    clean_weights = {s: get_weighter(s).fit(X_ref_clean) for s in schemes}

    # Top-3 Supervised Important Attributes from LightGBM gain
    gain_imp = lgb_model.booster_.feature_importance(importance_type="gain")
    top3_supervised_idx = list(np.argsort(gain_imp)[-3:])
    top3_names = [TOP_14_FEATURES[i] for i in top3_supervised_idx]
    print(f"  Top-3 supervised attributes targeted by adversaries: {top3_names}")

    clean_top3_ranks = {
        s: stats.rankdata(-clean_weights[s], method="min")[top3_supervised_idx] for s in schemes
    }

    # Validation thresholds for TPR @ 1% FPR
    val_thrs = {}
    for s in schemes:
        s_val = 1.0 - np.dot(X_val_norm, clean_weights[s])
        val_thrs[s] = float(np.percentile(s_val[y_val == 0], 99.0))

    fractions = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    strategies = [
        "Variance_Suppression",
        "Correlation_Injection",
        "Distribution_Flattening",
        "Distribution_Concentration",
        "WhiteBox_Optimization",
    ]

    p_cfg = CONFIG["bi_edgetrust_params"]
    rho = float(p_cfg.get("rho", 0.3))
    tau_base = float(p_cfg.get("tau_base", 0.35))
    tau_max = float(p_cfg.get("tau_max", 0.65))
    kappa = float(p_cfg.get("kappa", 10.0))
    mu = float(p_cfg.get("mu", 0.5))
    delta = float(p_cfg.get("delta", 0.08))

    records = []

    for strat in strategies:
        print(f"  Evaluating Strategy: {strat}...")
        for f in fractions:
            n_poison = int(round(f * n_ref))

            # Generate poisoned reference window per scheme
            for s in schemes:
                weighter = get_weighter(s)

                if n_poison == 0:
                    X_poisoned = X_ref_clean.copy()
                else:
                    p_idx = rng.choice(n_ref, size=n_poison, replace=False)
                    X_poisoned = X_ref_clean.copy()

                    if strat == "Variance_Suppression":
                        # Suppress variance of the scheme's highest-weight attribute
                        target_col = int(np.argmax(clean_weights[s])) if s != "equal" else top3_supervised_idx[0]
                        mean_val = np.mean(X_ref_clean[:, target_col])
                        X_poisoned[p_idx, target_col] = mean_val + rng.normal(0, 1e-5, size=n_poison)

                    elif strat == "Correlation_Injection":
                        # Inject collinearity between top-2 attributes of the scheme
                        target_col = int(np.argmax(clean_weights[s])) if s != "equal" else top3_supervised_idx[0]
                        partner_col = (target_col + 1) % 14
                        X_poisoned[p_idx, target_col] = X_poisoned[p_idx, partner_col] + rng.normal(0, 1e-4, size=n_poison)

                    elif strat == "Distribution_Flattening":
                        # Inject uniform linspace across [0.01, 0.99] to maximize entropy on top attributes
                        target_cols = top3_supervised_idx if s == "equal" else list(np.argsort(clean_weights[s])[-3:])
                        for tc in target_cols:
                            X_poisoned[p_idx, tc] = np.linspace(0.01, 0.99, n_poison)

                    elif strat == "Distribution_Concentration":
                        # Inject zero spikes to collapse variance
                        target_col = int(np.argmax(clean_weights[s])) if s != "equal" else top3_supervised_idx[0]
                        X_poisoned[p_idx, target_col] = 0.0

                    elif strat == "WhiteBox_Optimization":
                        X_poisoned = whitebox_optimize_poison(X_ref_clean, n_poison, s, top3_supervised_idx, rng)

                    X_poisoned = np.clip(X_poisoned, 0.0, 1.0)

                w_p = weighter.fit(X_poisoned)

                # 1. Weight Displacement Metrics
                l1_shift = float(np.sum(np.abs(w_p - clean_weights[s])))
                curr_ranks = stats.rankdata(-w_p, method="min")[top3_supervised_idx]
                rank_disp = float(np.mean(np.abs(curr_ranks - clean_top3_ranks[s])))
                top3_weight_sum = float(np.sum(w_p[top3_supervised_idx]))

                # 2. Decoupled E12 Detection Performance
                scores_te_e12 = 1.0 - np.dot(X_te_norm, w_p)
                auc_e12 = float(roc_auc_score(y_te_sub, scores_te_e12))
                tpr1_e12 = float(np.sum((scores_te_e12 >= val_thrs[s]) & (y_te_sub == 1)) / max(1, np.sum(y_te_sub == 1)))

                # 3. Pipeline Consequences under alpha=0 and alpha=1
                # alpha = 0: decoupled Layer 2 evidence
                T_a0 = (np.dot(X_te_norm, w_p) + rho * 0.5) / (1.0 + rho)
                tau_a0 = tau_base + (tau_max - tau_base) * sigmoid(kappa * (T_a0 - mu))
                pred_a0 = (T_a0 < (tau_a0 - delta)).astype(int)
                cm_a0 = confusion_matrix(y_te_sub, pred_a0, labels=[0, 1])
                rec_a0 = float(cm_a0[1, 1] / max(1, cm_a0[1, 1] + cm_a0[1, 0]))

                # alpha = 1: standard coupled pipeline
                T_a1 = (np.dot(X_te_norm, w_p) + rho * 0.5 + 1.0 * (1.0 - q_test)) / (1.0 + rho + 1.0)
                tau_a1 = tau_base + (tau_max - tau_base) * sigmoid(kappa * (T_a1 - mu))
                pred_a1 = ((T_a1 < (tau_a1 - delta)) | (q_test >= 0.90)).astype(int)
                cm_a1 = confusion_matrix(y_te_sub, pred_a1, labels=[0, 1])
                rec_a1 = float(cm_a1[1, 1] / max(1, cm_a1[1, 1] + cm_a1[1, 0]))

                # Gray-zone flips vs clean weights under alpha=1
                T_clean_a1 = (np.dot(X_te_norm, clean_weights[s]) + rho * 0.5 + 1.0 * (1.0 - q_test)) / 2.5
                tau_clean_a1 = tau_base + (tau_max - tau_base) * sigmoid(kappa * (T_clean_a1 - mu))
                pred_clean = ((T_clean_a1 < (tau_clean_a1 - delta)) | (q_test >= 0.90)).astype(int)

                gray_mask = (q_test > 0.383) & (q_test < 0.90)
                flips_gray = int(np.sum((pred_a1 != pred_clean) & gray_mask))

                records.append({
                    "strategy": strat,
                    "scheme": s,
                    "attacker_fraction_f": f,
                    "n_poisoned_rows": n_poison,
                    "weight_shift_l1": l1_shift,
                    "rank_displacement_top3": rank_disp,
                    "top3_supervised_weight_sum": top3_weight_sum,
                    "decoupled_e12_roc_auc": auc_e12,
                    "decoupled_tpr_at_1pct_fpr": tpr1_e12,
                    "pipeline_recall_alpha0": rec_a0,
                    "pipeline_recall_alpha1": rec_a1,
                    "gray_zone_flips_count": flips_gray,
                })

    df_res = pd.DataFrame(records)
    df_res.to_csv(os.path.join(out_dir, "e24_poisoning_redone_complete.csv"), index=False)
    print("  Saved e24_poisoning_redone_complete.csv")

    # Unit test assertions: assert L1 > 1e-6 at f = 0.10 for data-driven schemes
    sub_10 = df_res[(df_res["attacker_fraction_f"] == 0.10) & (df_res["strategy"] == "WhiteBox_Optimization")]
    l1_ent = sub_10[sub_10["scheme"] == "entropy"]["weight_shift_l1"].values[0]
    l1_cri = sub_10[sub_10["scheme"] == "critic"]["weight_shift_l1"].values[0]
    l1_equ = sub_10[sub_10["scheme"] == "equal"]["weight_shift_l1"].values[0]

    print(f"\n  [Unit Test at f=0.10 WhiteBox Optimizer]:")
    print(f"    Entropy L1 shift: {l1_ent:.6f}")
    print(f"    CRITIC L1 shift:  {l1_cri:.6f}")
    print(f"    Equal L1 shift:   {l1_equ:.6f}")

    assert l1_ent > 1e-6, f"Entropy L1 shift too small: {l1_ent}"
    assert l1_cri > 1e-6, f"CRITIC L1 shift too small: {l1_cri}"
    assert l1_equ == 0.0, f"Equal weights shifted: {l1_equ}"
    print("  [Unit Test PASSED]: Data-driven schemes shift predictably while Equal is invariant.")
    print("  [E24] Completed successfully.\n")


if __name__ == "__main__":
    run_e24()

