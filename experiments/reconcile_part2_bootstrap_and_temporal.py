"""
reconcile_part2_bootstrap_and_temporal.py -- Part 2 of v17 Reconciliation Suite.

Executes:
  1. True 169-Capture-File Clustered Bootstrap (B=2000, seed 2026) from v17_file_cm_cache.npz:
       - Both 60/20/20 (5-repeat pooled-by-cluster & Repeat-1 single-OOF) and 80/20 (e03 & task4)
       - Both alpha=0.5, rho=0.3 (main paper constants) and alpha=1.0, rho=0.5 (legacy harness)
       - Adaptive framework threshold, plain 0.5 cut, matched 1% FPR, 5% FPR, Youden optimum
       - Cold-start window-only without Layer 1
       - Both single-scheme 95% CIs AND paired-difference 95% CIs (half-widths + ratio to SD/sqrt(n))
  2. Real Empirical E32 Poisoning Consequence Audit (replaces the linear heuristic
     `-0.05 * L1` in e27_e34_suite.py line 528 with actual test-split measurements across
     all 5 poisoning strategies and f in {0.05, 0.10, 0.20} for BOTH alpha=0.5 and alpha=1.0).
  3. Task 5(a) Temporal State-Machine Audit under main-paper Table 2 constants
     (rho=0.3, alpha=0.5, alpha_H=0.4, beta_H=0.2, h=2, delta=0.08, promote_confirm=3),
     comparing unreset per-file sequences (explaining MCC~0.014 & exposing build_v15_report.py bug)
     vs bounded session resets & pure-class segments.

Zero em-dashes and zero en-dashes. Every number saved to results/raw/v17_*.csv.
"""
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["MPLCONFIGDIR"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", ".mpl_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pandas.core.arrays.string_ import StringArray
def _string_array_setstate(self, state):
    if isinstance(state, tuple) and len(state) == 2:
        state = (state[0], state[1], {})
    super(StringArray, self).__setstate__(state)
StringArray.__setstate__ = _string_array_setstate

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
import lightgbm as lgb

sys.path.insert(0, os.path.abspath("."))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, BiEdgeTrustEvaluator
)
from experiments.e24_adversarial_poisoning_redone import whitebox_optimize_poison
from weighters.weighters import get_weighter


def metrics_from_cm_array(cm_arr: np.ndarray) -> dict:
    """Computes binary metrics across bootstrap iterations given shape (B, 4) for [tn, fp, fn, tp]."""
    tn = cm_arr[:, 0].astype(np.float64)
    fp = cm_arr[:, 1].astype(np.float64)
    fn = cm_arr[:, 2].astype(np.float64)
    tp = cm_arr[:, 3].astype(np.float64)

    spec = tn / np.maximum(1.0, tn + fp)
    rec = tp / np.maximum(1.0, tp + fn)
    bal = 0.5 * (spec + rec)
    f1 = (2.0 * tp) / np.maximum(1.0, 2.0 * tp + fp + fn)
    denom_mcc = np.sqrt(np.maximum(0.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = np.where(denom_mcc > 0.0, (tp * tn - fp * fn) / np.maximum(1.0, denom_mcc), 0.0)
    return {
        "specificity": spec,
        "recall": rec,
        "balanced_accuracy": bal,
        "f1": f1,
        "mcc": mcc,
    }


def summarize_boot(arr: np.ndarray) -> dict:
    lo = float(np.percentile(arr, 2.5))
    hi = float(np.percentile(arr, 97.5))
    return {
        "boot_mean": float(np.mean(arr)),
        "boot_sd": float(np.std(arr, ddof=1)),
        "ci95_low": lo,
        "ci95_high": hi,
        "ci95_half_width": 0.5 * (hi - lo),
    }


def run_clustered_bootstrap():
    print("\n[1/3] Running True 169-Capture-File Clustered Bootstrap (B=2000, seed 2026)...")
    cache_path = os.path.join("results", "raw", "v17_file_cm_cache.npz")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Missing Part 1 cache: {cache_path}")
    cache = np.load(cache_path, allow_pickle=False)

    param_names = [str(x) for x in cache["param_names"]]
    schemes = [str(x) for x in cache["schemes"]]
    boot_rules = [str(x) for x in cache["boot_rules"]]
    cm_60 = cache["cm_store_60"]         # (2, 3, 5, 5, 169, 4)
    cm_l1_60 = cache["cm_store_l1_60"]   # (3, 5, 169, 4)
    cm_cold_60 = cache["cm_store_cold_60"] # (4, 3, 5, 169, 4)
    cm_e03_80 = cache["cm_store_e03_80"] # (2, 3, 5, 169, 4)
    cm_t4_80 = cache["cm_store_t4_80"]   # (2, 3, 169, 4)

    n_files = cm_60.shape[4]
    B = 2000
    rng = np.random.default_rng(2026)
    boot_idx = rng.integers(0, n_files, size=(B, n_files))  # (2000, 169)

    def boot_sum(per_file_cm: np.ndarray) -> np.ndarray:
        """per_file_cm shape: (n_files, 4) -> returns (B, 4)."""
        return per_file_cm[boot_idx].sum(axis=1)

    rows = []

    # 1. 60/20/20 5-repeat pooled per cluster AND single-seed (rep 0)
    for agg_label, rep_slice in [("P2_60_20_20_5rep_cluster", slice(None)), ("P2_60_20_20_rep1_cluster", 0)]:
        for p_idx, p_name in enumerate(param_names):
            for r_idx, r_name in enumerate(boot_rules):
                # Compute per-scheme bootstrap arrays
                scheme_boots = {}
                for s_idx, s_name in enumerate(schemes):
                    if isinstance(rep_slice, slice):
                        per_file = cm_60[p_idx, s_idx, r_idx, :, :, :].sum(axis=0)  # (169, 4)
                    else:
                        per_file = cm_60[p_idx, s_idx, r_idx, rep_slice, :, :]
                    m_dict = metrics_from_cm_array(boot_sum(per_file))
                    scheme_boots[s_name] = m_dict
                    # Exact pooled point estimate over the 169 files
                    tot_m = metrics_from_cm_array(per_file.sum(axis=0, keepdims=True))
                    for m_name, arr in m_dict.items():
                        rows.append({
                            "design": agg_label, "param_set": p_name, "operating_point": r_name,
                            "comparison": s_name, "metric": m_name,
                            "observed_pooled": float(tot_m[m_name][0]),
                            **summarize_boot(arr),
                            "n_clusters": n_files, "iterations": B,
                        })

                # Layer 1 on matched points
                if r_name in ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"]:
                    l1_ri = ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"].index(r_name)
                    per_file_l1 = cm_l1_60[l1_ri].sum(axis=0) if isinstance(rep_slice, slice) else cm_l1_60[l1_ri, rep_slice]
                    m_l1 = metrics_from_cm_array(boot_sum(per_file_l1))
                    scheme_boots["layer1"] = m_l1
                    if p_idx == 0:
                        tot_l1 = metrics_from_cm_array(per_file_l1.sum(axis=0, keepdims=True))
                        for m_name, arr in m_l1.items():
                            rows.append({
                                "design": agg_label, "param_set": "layer1_common", "operating_point": r_name,
                                "comparison": "layer1", "metric": m_name,
                                "observed_pooled": float(tot_l1[m_name][0]),
                                **summarize_boot(arr),
                                "n_clusters": n_files, "iterations": B,
                            })

                # Paired differences
                pairs = [("entropy", "equal", "entropy_minus_equal"),
                         ("critic", "equal", "critic_minus_equal"),
                         ("entropy", "critic", "entropy_minus_critic")]
                if "layer1" in scheme_boots:
                    pairs.extend([("equal", "layer1", "equal_minus_layer1"),
                                  ("entropy", "layer1", "entropy_minus_layer1"),
                                  ("critic", "layer1", "critic_minus_layer1")])
                for s1, s2, cname in pairs:
                    for m_name in ["balanced_accuracy", "mcc", "specificity", "recall", "f1"]:
                        d_arr = scheme_boots[s1][m_name] - scheme_boots[s2][m_name]
                        rows.append({
                            "design": agg_label, "param_set": p_name, "operating_point": r_name,
                            "comparison": cname, "metric": m_name,
                            "observed_pooled": float(
                                rows[-1]["observed_pooled"] * 0 + (
                                    (metrics_from_cm_array(
                                        (cm_60[p_idx, schemes.index(s1), r_idx].sum(axis=0) if isinstance(rep_slice, slice)
                                         else cm_60[p_idx, schemes.index(s1), r_idx, rep_slice]).sum(axis=0, keepdims=True)
                                    )[m_name][0])
                                    - (
                                        metrics_from_cm_array(
                                            ((cm_l1_60[["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"].index(r_name)].sum(axis=0)
                                              if isinstance(rep_slice, slice)
                                              else cm_l1_60[["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"].index(r_name), rep_slice])
                                             if s2 == "layer1" else
                                             (cm_60[p_idx, schemes.index(s2), r_idx].sum(axis=0) if isinstance(rep_slice, slice)
                                              else cm_60[p_idx, schemes.index(s2), r_idx, rep_slice])).sum(axis=0, keepdims=True)
                                        )[m_name][0]
                                    )
                                )
                            ),
                            **summarize_boot(d_arr),
                            "n_clusters": n_files, "iterations": B,
                        })

    # 2. 80/20 Bridges (e03 5-repeat seeds [11..59] and task4 single seed 2026)
    for b_label, tensor in [("e03_80_20_5rep_cluster", cm_e03_80), ("task4_80_20_s2026_cluster", cm_t4_80)]:
        for p_idx, p_name in enumerate(param_names):
            sb = {}
            for s_idx, s_name in enumerate(schemes):
                per_file = tensor[p_idx, s_idx].sum(axis=0) if tensor.ndim == 5 else tensor[p_idx, s_idx]
                md = metrics_from_cm_array(boot_sum(per_file))
                sb[s_name] = md
                tot = metrics_from_cm_array(per_file.sum(axis=0, keepdims=True))
                for m_name, arr in md.items():
                    rows.append({
                        "design": b_label, "param_set": p_name, "operating_point": "framework_adaptive_tau",
                        "comparison": s_name, "metric": m_name,
                        "observed_pooled": float(tot[m_name][0]),
                        **summarize_boot(arr),
                        "n_clusters": n_files, "iterations": B,
                    })
            for s1, s2, cname in [("entropy", "equal", "entropy_minus_equal"),
                                  ("critic", "equal", "critic_minus_equal"),
                                  ("entropy", "critic", "entropy_minus_critic")]:
                pf1 = tensor[p_idx, schemes.index(s1)].sum(axis=0) if tensor.ndim == 5 else tensor[p_idx, schemes.index(s1)]
                pf2 = tensor[p_idx, schemes.index(s2)].sum(axis=0) if tensor.ndim == 5 else tensor[p_idx, schemes.index(s2)]
                t1 = metrics_from_cm_array(pf1.sum(axis=0, keepdims=True))
                t2 = metrics_from_cm_array(pf2.sum(axis=0, keepdims=True))
                for m_name in ["balanced_accuracy", "mcc", "specificity", "recall", "f1"]:
                    d_arr = sb[s1][m_name] - sb[s2][m_name]
                    rows.append({
                        "design": b_label, "param_set": p_name, "operating_point": "framework_adaptive_tau",
                        "comparison": cname, "metric": m_name,
                        "observed_pooled": float(t1[m_name][0] - t2[m_name][0]),
                        **summarize_boot(d_arr),
                        "n_clusters": n_files, "iterations": B,
                    })

    # 3. Cold-start WindowOnly without Layer 1
    cold_names = schemes + ["rst_count"]
    for ri, rname in enumerate(["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"]):
        cb = {}
        for ci, cname in enumerate(cold_names):
            pf = cm_cold_60[ci, ri].sum(axis=0)
            md = metrics_from_cm_array(boot_sum(pf))
            cb[cname] = md
            tot = metrics_from_cm_array(pf.sum(axis=0, keepdims=True))
            for m_name, arr in md.items():
                rows.append({
                    "design": "ColdStart_WindowOnly_NoL1_5rep_cluster", "param_set": "no_layer1",
                    "operating_point": rname, "comparison": cname, "metric": m_name,
                    "observed_pooled": float(tot[m_name][0]),
                    **summarize_boot(arr),
                    "n_clusters": n_files, "iterations": B,
                })
        for s1, s2, cp in [("entropy", "equal", "entropy_minus_equal"),
                           ("critic", "equal", "critic_minus_equal"),
                           ("entropy", "critic", "entropy_minus_critic"),
                           ("rst_count", "entropy", "rst_count_minus_entropy")]:
            pf1 = cm_cold_60[cold_names.index(s1), ri].sum(axis=0)
            pf2 = cm_cold_60[cold_names.index(s2), ri].sum(axis=0)
            t1 = metrics_from_cm_array(pf1.sum(axis=0, keepdims=True))
            t2 = metrics_from_cm_array(pf2.sum(axis=0, keepdims=True))
            for m_name in ["balanced_accuracy", "mcc", "specificity", "recall", "f1"]:
                rows.append({
                    "design": "ColdStart_WindowOnly_NoL1_5rep_cluster", "param_set": "no_layer1",
                    "operating_point": rname, "comparison": cp, "metric": m_name,
                    "observed_pooled": float(t1[m_name][0] - t2[m_name][0]),
                    **summarize_boot(cb[s1][m_name] - cb[s2][m_name]),
                    "n_clusters": n_files, "iterations": B,
                })

    out_path = os.path.join("results", "raw", "v17_true_file_clustered_bootstrap.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(rows)} rows).")


def run_empirical_e32_consequences(full_df, train_df, val_df, test_df):
    print("\n[2/3] Running Empirical E32 Poisoning Consequences (no heuristic approximation)...")
    X_tr = train_df[TOP_14_FEATURES].to_numpy(dtype=np.float64)
    y_tr = train_df["binary_label"].to_numpy(dtype=np.int64)
    X_val = val_df[TOP_14_FEATURES].to_numpy(dtype=np.float64)
    y_val = val_df["binary_label"].to_numpy(dtype=np.int64)
    X_te = test_df[TOP_14_FEATURES].to_numpy(dtype=np.float64)
    y_te = test_df["binary_label"].to_numpy(dtype=np.int64)

    bounds = fit_normalization(X_tr, TOP_14_FEATURES)
    X_tr_norm = apply_normalization(X_tr, bounds, TOP_14_FEATURES)
    X_val_norm = apply_normalization(X_val, bounds, TOP_14_FEATURES)
    X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)

    lgb_m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=2026, verbosity=-1, n_jobs=4)
    lgb_m.fit(X_tr, y_tr)
    q_val = lgb_m.predict_proba(X_val)[:, 1]
    q_te = lgb_m.predict_proba(X_te)[:, 1]
    top3_sup = list(np.argsort(lgb_m.booster_.feature_importance(importance_type="gain"))[-3:])

    rng = np.random.default_rng(2026)
    ref_idx = rng.choice(len(X_tr_norm), size=600, replace=False)
    X_ref_clean = X_tr_norm[ref_idx]
    n_ref = len(X_ref_clean)

    schemes = ["equal", "entropy", "critic"]
    clean_weights = {s: get_weighter(s).fit(X_ref_clean) for s in schemes}
    strategies = ["Variance_Suppression", "Correlation_Injection", "Distribution_Flattening",
                  "Distribution_Concentration", "WhiteBox_Optimization"]
    fractions = [0.05, 0.10, 0.20]
    param_sets = {
        "alpha05_rho03": {"rho": 0.3, "alpha": 0.5},
        "alpha10_rho05": {"rho": 0.5, "alpha": 1.0},
    }

    # Precompute baselines (f = 0)
    base_stand = {}
    base_pip = {}
    for s in schemes:
        w = clean_weights[s]
        sc_v = 1.0 - (X_val_norm @ w)
        sc_t = 1.0 - (X_te_norm @ w)
        th1 = float(np.percentile(sc_v[y_val == 0], 99.0))
        auc_s = float(roc_auc_score(y_te, sc_t))
        tpr1_s = float(np.mean(sc_t[y_te == 1] >= th1))
        base_stand[s] = (auc_s, tpr1_s, th1)
        for pname, par in param_sets.items():
            ev = BiEdgeTrustEvaluator(weights=w, params=par)
            res = ev.evaluate_flows(X_te_norm, q_te, baseline_trust=0.5)
            p_att = res["predicted_attack"]
            spec = float(np.mean(p_att[y_te == 0] == 0))
            rec = float(np.mean(p_att[y_te == 1] == 1))
            # Also validation-calibrated 1% FPR operating point under clean threshold
            res_v = ev.evaluate_flows(X_val_norm, q_val, baseline_trust=0.5)
            th_p1 = float(np.percentile(res_v["attack_scores"][y_val == 0], 99.0))
            spec_p1 = float(np.mean(res["attack_scores"][y_te == 0] < th_p1))
            base_pip[(pname, s)] = (spec, rec, 0.5 * (spec + rec), th_p1, spec_p1)

    rows = []
    for strat in strategies:
        for f in fractions:
            n_poison = int(round(f * n_ref))
            for s in schemes:
                X_poi = X_ref_clean.copy()
                if s != "equal":
                    p_idx = rng.choice(n_ref, size=n_poison, replace=False)
                    if strat == "Variance_Suppression":
                        tc = int(np.argmax(clean_weights[s]))
                        X_poi[p_idx, tc] = np.mean(X_ref_clean[:, tc]) + rng.normal(0, 1e-5, size=n_poison)
                    elif strat == "Correlation_Injection":
                        tc = int(np.argmax(clean_weights[s]))
                        pc = (tc + 1) % 14
                        X_poi[p_idx, tc] = X_poi[p_idx, pc] + rng.normal(0, 1e-4, size=n_poison)
                    elif strat == "Distribution_Flattening":
                        for tc in list(np.argsort(clean_weights[s])[-3:]):
                            X_poi[p_idx, tc] = np.linspace(0.01, 0.99, n_poison)
                    elif strat == "Distribution_Concentration":
                        tc = int(np.argmax(clean_weights[s]))
                        X_poi[p_idx, tc] = 0.0
                    elif strat == "WhiteBox_Optimization":
                        X_poi = whitebox_optimize_poison(X_ref_clean, n_poison, s, top3_sup, rng)
                    X_poi = np.clip(X_poi, 0.0, 1.0)

                w_p = get_weighter(s).fit(X_poi)
                l1_disp = float(np.sum(np.abs(w_p - clean_weights[s])))

                sc_t = 1.0 - (X_te_norm @ w_p)
                auc_s = float(roc_auc_score(y_te, sc_t))
                tpr1_s = float(np.mean(sc_t[y_te == 1] >= base_stand[s][2]))
                d_auc = auc_s - base_stand[s][0]
                d_tpr1 = tpr1_s - base_stand[s][1]

                for pname, par in param_sets.items():
                    ev = BiEdgeTrustEvaluator(weights=w_p, params=par)
                    res = ev.evaluate_flows(X_te_norm, q_te, baseline_trust=0.5)
                    p_att = res["predicted_attack"]
                    spec = float(np.mean(p_att[y_te == 0] == 0))
                    rec = float(np.mean(p_att[y_te == 1] == 1))
                    bal = 0.5 * (spec + rec)
                    spec_p1 = float(np.mean(res["attack_scores"][y_te == 0] < base_pip[(pname, s)][3]))
                    rows.append({
                        "param_set": pname, "strategy": strat, "scheme": s, "attacker_fraction_f": f,
                        "l1_displacement": l1_disp,
                        "clean_standalone_roc_auc": base_stand[s][0], "poisoned_standalone_roc_auc": auc_s,
                        "delta_standalone_roc_auc": d_auc,
                        "clean_standalone_tpr_1pct": base_stand[s][1], "poisoned_standalone_tpr_1pct": tpr1_s,
                        "delta_standalone_tpr_1pct": d_tpr1,
                        "clean_framework_spec": base_pip[(pname, s)][0], "poisoned_framework_spec": spec,
                        "delta_framework_spec": spec - base_pip[(pname, s)][0],
                        "clean_framework_rec": base_pip[(pname, s)][1], "poisoned_framework_rec": rec,
                        "delta_framework_rec": rec - base_pip[(pname, s)][1],
                        "delta_framework_bal_acc": bal - base_pip[(pname, s)][2],
                        "clean_frozen_1pct_spec": base_pip[(pname, s)][4], "poisoned_frozen_1pct_spec": spec_p1,
                        "delta_frozen_1pct_spec": spec_p1 - base_pip[(pname, s)][4],
                    })

    out_path = os.path.join("results", "raw", "v17_e32_empirical_consequences.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(rows)} rows).")


def run_task5_temporal_audit(full_df):
    print("\n[3/3] Running Task 5(a) Temporal State-Machine Audit (Table 2 constants rho=0.3, alpha=0.5, h=2, c=3)...")
    X_full = full_df[TOP_14_FEATURES].to_numpy(dtype=np.float64)
    y_full = full_df["binary_label"].to_numpy(dtype=np.int64)
    file_idx_full = full_df["file_idx"].to_numpy(dtype=np.int64)
    unique_files = np.unique(file_idx_full)

    params_main = {
        "rho": 0.3, "alpha": 0.5, "alpha_H": 0.4, "beta_H": 0.2, "h": 2,
        "tau_base": 0.35, "tau_max": 0.65, "kappa": 10.0, "mu": 0.5, "delta": 0.08,
        "promote_confirm": 3, "hard_block_threshold": 0.90,
    }
    schemes = ["equal", "entropy", "critic"]
    rng = np.random.default_rng(2026)
    sh_files = rng.permutation(unique_files)
    file_folds = np.array_split(sh_files, 5)

    records = []
    for fold in range(5):
        te_files = set(file_folds[fold])
        te_mask = np.isin(file_idx_full, list(te_files))
        tr_mask = ~te_mask
        X_tr, y_tr = X_full[tr_mask], y_full[tr_mask]
        X_te, y_te = X_full[te_mask], y_full[te_mask]
        f_te = file_idx_full[te_mask]

        lgb_m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=2026, verbosity=-1, n_jobs=4)
        lgb_m.fit(X_tr, y_tr)
        q_te = lgb_m.predict_proba(X_te)[:, 1]
        b_tr = fit_normalization(X_tr, TOP_14_FEATURES)
        X_tr_n = apply_normalization(X_tr, b_tr, TOP_14_FEATURES)
        X_te_n = apply_normalization(X_te, b_tr, TOP_14_FEATURES)
        ref_idx = np.random.default_rng(2026 + fold).choice(len(X_tr_n), size=600, replace=False)
        X_ref = X_tr_n[ref_idx]

        # Sequence modes:
        # 1) Unreset file-block stream (exact Task 5a setup -> demonstrates mixed-stream lock-in)
        # 2) Pure-class isolated benign/attack sequences (simulating known device/session boundaries, max 90 epochs)
        for s in schemes:
            w = get_weighter(s).fit(X_ref)
            ev = BiEdgeTrustEvaluator(weights=w, params=params_main)

            # Mode 1: Unreset file block stream
            all_t, all_p = [], []
            for fid in list(te_files):
                mf = (f_te == fid)
                ev.reset(initial_trust=0.5, initial_state=0)
                out = ev.evaluate_sequence(X_te_n[mf], q_te[mf])
                all_t.append(y_te[mf])
                all_p.append(out["predicted_attack"])
            yt1 = np.concatenate(all_t)
            yp1 = np.concatenate(all_p)
            tn = int(np.sum((yt1 == 0) & (yp1 == 0)))
            fp = int(np.sum((yt1 == 0) & (yp1 == 1)))
            fn = int(np.sum((yt1 == 1) & (yp1 == 0)))
            tp = int(np.sum((yt1 == 1) & (yp1 == 1)))
            spec = tn / max(1, tn + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
            mcc = float((tp * tn - fp * fn) / den) if den > 0 else 0.0
            records.append({
                "fold": fold + 1, "mode": "PerFile_MixedStream_NoDeviceID", "scheme": s,
                "specificity": spec, "recall": rec, "balanced_accuracy": 0.5 * (spec + rec), "f1": f1, "mcc": mcc
            })

            # Mode 2: Class-isolated 90-epoch device streams (tests temporal state machine if device boundaries were known)
            # Chunk all benign test flows into 90-flow benign sessions and attack test flows into 90-flow attack sessions
            ben_idx = np.where(y_te == 0)[0]
            att_idx = np.where(y_te == 1)[0]
            p_ben_list, p_att_list = [], []
            for start in range(0, len(ben_idx), 90):
                sl = ben_idx[start:start + 90]
                ev.reset(initial_trust=0.5, initial_state=0)
                p_ben_list.append(ev.evaluate_sequence(X_te_n[sl], q_te[sl])["predicted_attack"])
            for start in range(0, len(att_idx), 90):
                sl = att_idx[start:start + 90]
                ev.reset(initial_trust=0.5, initial_state=0)
                p_att_list.append(ev.evaluate_sequence(X_te_n[sl], q_te[sl])["predicted_attack"])
            yp_b = np.concatenate(p_ben_list)
            yp_a = np.concatenate(p_att_list)
            tn2 = int(np.sum(yp_b == 0))
            fp2 = int(np.sum(yp_b == 1))
            fn2 = int(np.sum(yp_a == 0))
            tp2 = int(np.sum(yp_a == 1))
            spec2 = tn2 / max(1, tn2 + fp2)
            rec2 = tp2 / max(1, tp2 + fn2)
            f1_2 = 2 * tp2 / max(1, 2 * tp2 + fp2 + fn2)
            den2 = np.sqrt(float(tp2 + fp2) * float(tp2 + fn2) * float(tn2 + fp2) * float(tn2 + fn2))
            mcc2 = float((tp2 * tn2 - fp2 * fn2) / den2) if den2 > 0 else 0.0
            records.append({
                "fold": fold + 1, "mode": "ClassIsolated_90Flow_DeviceSessions", "scheme": s,
                "specificity": spec2, "recall": rec2, "balanced_accuracy": 0.5 * (spec2 + rec2), "f1": f1_2, "mcc": mcc2
            })

    df_t5 = pd.DataFrame(records)
    df_t5.to_csv(os.path.join("results", "raw", "v17_task5_temporal_audit_runs.csv"), index=False)
    df_t5_sum = df_t5.groupby(["mode", "scheme"])[["specificity", "recall", "balanced_accuracy", "f1", "mcc"]].mean().reset_index()
    df_t5_sum.to_csv(os.path.join("results", "raw", "v17_task5_temporal_audit_summary.csv"), index=False)
    print("  Saved v17_task5_temporal_audit_summary.csv:")
    print(df_t5_sum.to_string(index=False))


def main():
    t0 = time.time()
    print("=" * 80)
    print("V17 RECONCILED SUITE PART 2: CLUSTERED BOOTSTRAP, E32 EMPIRICAL, TASK 5 AUDIT")
    print("=" * 80)
    run_clustered_bootstrap()
    full_df, train_df, val_df, test_df = load_dataset()
    run_empirical_e32_consequences(full_df, train_df, val_df, test_df)
    run_task5_temporal_audit(full_df)
    print(f"\nPART 2 COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
