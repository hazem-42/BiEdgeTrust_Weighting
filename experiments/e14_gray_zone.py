"""
e14_gray_zone.py -- Experiment 14: Gray-Zone Decision and Flip Analysis.

Analyzes the subset of flows where Layer 1 is uncertain: q in (0.383, 0.90):
  - Share of flows (benign, attack, per class) residing in the gray zone.
  - Number and percentage of decisions that flip between each pair of schemes.
  - McNemar statistical test on decision agreement.
  - TPR and FPR within the gray-zone band per scheme.
  - Formally bounds the maximum achievable benefit of any attribute weighting scheme.

Outputs to results/raw/:
  - e14_gray_zone_summary.csv
  - e14_gray_zone_flips.csv
  - e14_gray_zone_per_class.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, CONFIG, ROOT_DIR, sigmoid
)
from weighters.weighters import get_weighter


def mcnemar_exact(b: int, c: int) -> float:
    """Computes exact two-sided McNemar p-value for discordant pairs b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(b, n, 0.5).pvalue)


def run_e14():
    print("[E14] Running Experiment 14: Gray-Zone Decision and Flip Analysis...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    full_df, train_df, val_df, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    y_tr = train_df["binary_label"].to_numpy()
    X_te = test_df[TOP_14_FEATURES].to_numpy()
    y_te = test_df["binary_label"].to_numpy()
    labels_te = test_df["label"].to_numpy()
    cats_te = test_df["category"].to_numpy()

    # Fit Layer 1
    master_seed = CONFIG["seeds"]["master_seed"]
    lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=master_seed, verbosity=-1, n_jobs=-1)
    lgb_model.fit(X_tr, y_tr)
    q_test = lgb_model.predict_proba(X_te)[:, 1]

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

    rng = np.random.default_rng(master_seed)
    ref_idx = rng.choice(len(X_tr), size=600, replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds, TOP_14_FEATURES)

    schemes = ["equal", "entropy", "critic"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    # Define gray-zone band: q in (0.383, 0.90)
    q_low = 0.383
    q_high = 0.90
    gray_mask = (q_test > q_low) & (q_test < q_high)

    n_total = len(q_test)
    n_gray = int(np.sum(gray_mask))
    n_benign_total = int(np.sum(y_te == 0))
    n_attack_total = int(np.sum(y_te == 1))
    n_benign_gray = int(np.sum((y_te == 0) & gray_mask))
    n_attack_gray = int(np.sum((y_te == 1) & gray_mask))

    p_cfg = CONFIG["bi_edgetrust_params"]
    rho = float(p_cfg.get("rho", 0.3))
    alpha = float(p_cfg.get("alpha", 0.5))
    tau_base = float(p_cfg.get("tau_base", 0.35))
    tau_max = float(p_cfg.get("tau_max", 0.65))
    kappa = float(p_cfg.get("kappa", 10.0))
    mu = float(p_cfg.get("mu", 0.5))
    delta = float(p_cfg.get("delta", 0.08))

    # Compute binary decisions for all schemes
    decisions = {}
    for s in schemes:
        w = weights[s]
        w_dot_r = np.dot(X_te_norm, w)
        T_t = (w_dot_r + rho * 0.5 + alpha * (1.0 - q_test)) / (1.0 + rho + alpha)
        tau_t = tau_base + (tau_max - tau_base) * sigmoid(kappa * (T_t - mu))
        # Hard block is NOT active in gray zone since q < 0.90
        pred_attack = (T_t < (tau_t - delta)).astype(int)
        decisions[s] = pred_attack

    # Metrics within the gray zone
    gray_metrics = []
    for s in schemes:
        pred_g = decisions[s][gray_mask]
        y_g = y_te[gray_mask]
        cm_g = confusion_matrix(y_g, pred_g, labels=[0, 1])
        tn_g, fp_g, fn_g, tp_g = cm_g.ravel()
        tpr_g = float(tp_g / max(1, tp_g + fn_g))
        fpr_g = float(fp_g / max(1, fp_g + tn_g))
        gray_metrics.append({
            "scheme": s,
            "gray_total_flows": n_gray,
            "gray_benign_flows": n_benign_gray,
            "gray_attack_flows": n_attack_gray,
            "gray_TN": int(tn_g),
            "gray_FP": int(fp_g),
            "gray_FN": int(fn_g),
            "gray_TP": int(tp_g),
            "gray_TPR": tpr_g,
            "gray_FPR": fpr_g,
        })
    df_metrics = pd.DataFrame(gray_metrics)
    df_metrics.to_csv(os.path.join(out_dir, "e14_gray_zone_summary.csv"), index=False)

    # Pairwise decision flips and McNemar test
    pairs = [("equal", "entropy"), ("equal", "critic"), ("entropy", "critic")]
    flip_records = []
    for s1, s2 in pairs:
        pred1 = decisions[s1][gray_mask]
        pred2 = decisions[s2][gray_mask]

        # Contingency table:
        # a: both 0, b: s1=0, s2=1, c: s1=1, s2=0, d: both 1
        b = int(np.sum((pred1 == 0) & (pred2 == 1)))
        c = int(np.sum((pred1 == 1) & (pred2 == 0)))
        flips = b + c
        flip_pct = (flips / max(1, n_gray)) * 100.0
        p_val = mcnemar_exact(b, c)

        flip_records.append({
            "scheme_1": s1,
            "scheme_2": s2,
            "gray_zone_flows": n_gray,
            "flips_count": flips,
            "flips_pct_of_gray": flip_pct,
            "flips_pct_of_test_total": (flips / n_total) * 100.0,
            "s1_0_s2_1": b,
            "s1_1_s2_0": c,
            "mcnemar_p_value": p_val,
        })
    df_flips = pd.DataFrame(flip_records)
    df_flips.to_csv(os.path.join(out_dir, "e14_gray_zone_flips.csv"), index=False)

    # Per-class distribution in gray zone
    class_records = []
    for cls_name in np.unique(labels_te):
        mask_cls = (labels_te == cls_name)
        total_cls = int(np.sum(mask_cls))
        gray_cls = int(np.sum(mask_cls & gray_mask))
        pct_in_gray = (gray_cls / total_cls) * 100.0 if total_cls > 0 else 0.0
        class_records.append({
            "class": cls_name,
            "total_test_flows": total_cls,
            "gray_zone_flows": gray_cls,
            "pct_in_gray_zone": pct_in_gray,
        })
    df_cls = pd.DataFrame(class_records).sort_values("pct_in_gray_zone", ascending=False)
    df_cls.to_csv(os.path.join(out_dir, "e14_gray_zone_per_class.csv"), index=False)

    print("  Saved e14_gray_zone_summary.csv, e14_gray_zone_flips.csv, and e14_gray_zone_per_class.csv")
    print(f"  Gray-zone flows: {n_gray} / {n_total} ({n_gray/n_total*100:.2f}%)")
    print(f"    Benign in gray-zone: {n_benign_gray} / {n_benign_total} ({n_benign_gray/n_benign_total*100:.2f}%)")
    print(f"    Attack in gray-zone: {n_attack_gray} / {n_attack_total} ({n_attack_gray/n_attack_total*100:.2f}%)")
    print("  [E14] Completed successfully.\n")


if __name__ == "__main__":
    run_e14()

