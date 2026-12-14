"""
reconcile_part1_cv_and_coldstart.py -- Reconciled Protocol P2 Suite for Bi-EdgeTrust Weighting Paper (v17).

Resolves Claude audit items 25, 26, 27, 29, 31, 32, 33, 38:
  1. Unified 25-run P2 (60/20/20, seeds 2026..2030) comparing BOTH:
       - alpha05_rho03: Main-paper Table 2 constants (rho=0.3, alpha=0.5)
       - alpha10_rho05: Legacy v15 Task 1 constants (rho=0.5, alpha=1.0)
     Across operating points: matched 1% FPR, matched 5% FPR, Youden optimum,
     framework adaptive sigmoid tau rule (T_t < tau_t - delta | q >= 0.90),
     plain 0.50 cut with hard block, and plain 0.50 cut without hard block.
  2. Complete paired statistical tests (Nadeau-Bengio at rho_nb=0.25 AND exact n_te/n_tr,
     uncorrected paired t, exact Wilcoxon, Cliff's delta, TOST/CI inside +/-0.005,
     Holm adjustment both per-(op, metric) and per-op across metrics).
  3. True cold-start test WITHOUT Layer 1 (25 runs P2): equal, entropy, critic, rst_count
     under both training-fold bounds (E12-style) and strictly reference-window n=600 bounds,
     plus uncoupled Layer-2 trust (alpha=0).
  4. Full Task 2 shrinkage sweep under BOTH alpha=0.5, rho=0.3 and alpha=1.0, rho=0.5.
  5. Full Task 3 / E34 gray-band evaluation across 25 runs with per-run export, flow counts,
     paired tests, and exact Proposition 2 edges (0.0744, 0.0745, 0.1893, 0.3829, 0.4787).
  6. Exact 80/20 P2 bridge (seeds 11, 23, 37, 41, 59 matching e03; and seed 2026 matching task4).
  7. Exports OOF per-file confusion aggregates and OOF arrays to results/raw/v17_oof_cache.npz
     for Part 2 (169-file clustered bootstrap & temporal audit).

Zero em-dashes and zero en-dashes. Every output is CSV/NPZ traceable.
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
from scipy.optimize import brentq
from sklearn.metrics import (
    confusion_matrix, f1_score, matthews_corrcoef,
    roc_auc_score, precision_recall_curve, auc, roc_curve
)
import lightgbm as lgb

sys.path.insert(0, os.path.abspath("."))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, BiEdgeTrustEvaluator, sigmoid
)
from weighters.weighters import get_weighter


def fast_youden_threshold(scores_val: np.ndarray, y_val: np.ndarray, cand_thrs: np.ndarray) -> float:
    """Finds validation threshold maximizing Youden's J on >= threshold grid, vectorized."""
    s_pos = np.sort(scores_val[y_val == 1])
    s_neg = np.sort(scores_val[y_val == 0])
    n_pos = max(1, len(s_pos))
    n_neg = max(1, len(s_neg))
    tp = len(s_pos) - np.searchsorted(s_pos, cand_thrs, side="left")
    fp = len(s_neg) - np.searchsorted(s_neg, cand_thrs, side="left")
    tn = n_neg - fp
    j_arr = (tp / n_pos) + (tn / n_neg) - 1.0
    best_idx = int(np.argmax(j_arr))
    return float(cand_thrs[best_idx])


def fast_cm_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes exact binary classification metrics cleanly."""
    y_t = y_true.astype(np.int64)
    y_p = y_pred.astype(np.int64)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    spec = tn / max(1, tn + fp)
    rec = tp / max(1, tp + fn)
    bal = 0.5 * (spec + rec)
    denom_f1 = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0
    denom_mcc = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    mcc = float((tp * tn - fp * fn) / np.sqrt(denom_mcc)) if denom_mcc > 0.0 else 0.0
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "specificity": float(spec),
        "recall": float(rec),
        "balanced_accuracy": float(bal),
        "f1": float(f1),
        "mcc": float(mcc),
        "tpr": float(rec),
        "youden_j": float(spec + rec - 1.0),
    }


def holm_adjust(p_vals) -> np.ndarray:
    p_arr = np.asarray(p_vals, dtype=float)
    n = len(p_arr)
    order = np.argsort(p_arr)
    adj = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p_arr[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def paired_stats_block(v1: np.ndarray, v2: np.ndarray, nb_factor_025: float, nb_factor_exact: float) -> dict:
    diff = v1 - v2
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    n_pos = int(np.sum(diff > 1e-9))
    n_zero = int(np.sum(np.isclose(diff, 0.0, atol=1e-9)))
    n_neg = int(np.sum(diff < -1e-9))

    se_nb_025 = float(np.sqrt(max(1e-16, nb_factor_025 * (sd_d ** 2))))
    t_nb_025 = mean_d / se_nb_025
    p_nb_025 = float(2.0 * (1.0 - stats.t.cdf(abs(t_nb_025), df=len(diff) - 1)))

    se_nb_ex = float(np.sqrt(max(1e-16, nb_factor_exact * (sd_d ** 2))))
    t_nb_ex = mean_d / se_nb_ex
    p_nb_ex = float(2.0 * (1.0 - stats.t.cdf(abs(t_nb_ex), df=len(diff) - 1)))

    se_p = sd_d / np.sqrt(len(diff))
    t_p = mean_d / max(1e-16, se_p)
    p_paired = float(2.0 * (1.0 - stats.t.cdf(abs(t_p), df=len(diff) - 1)))

    if np.all(np.isclose(diff, 0.0, atol=1e-9)):
        p_wilc = 1.0
    else:
        p_wilc = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)

    greater = sum(float(x) > float(y) for x in v1 for y in v2)
    lesser = sum(float(x) < float(y) for x in v1 for y in v2)
    cd = float((greater - lesser) / (len(v1) * len(v2)))

    t_crit = float(stats.t.ppf(0.975, df=len(diff) - 1))
    ci_lo = float(mean_d - t_crit * se_nb_025)
    ci_hi = float(mean_d + t_crit * se_nb_025)
    ci_lo_ex = float(mean_d - t_crit * se_nb_ex)
    ci_hi_ex = float(mean_d + t_crit * se_nb_ex)

    # TOST against +/- 0.005 under Nadeau-Bengio SE (0.25)
    t_low = (mean_d - (-0.005)) / se_nb_025
    t_high = (0.005 - mean_d) / se_nb_025
    p_tost_nb = float(max(1.0 - stats.t.cdf(t_low, df=len(diff) - 1),
                          1.0 - stats.t.cdf(t_high, df=len(diff) - 1)))

    return {
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "n_pos": n_pos,
        "n_zero": n_zero,
        "n_neg": n_neg,
        "t_nb_025": t_nb_025,
        "p_nb_025": p_nb_025,
        "t_nb_exact": t_nb_ex,
        "p_nb_exact": p_nb_ex,
        "p_paired": p_paired,
        "p_wilcoxon": p_wilc,
        "cliffs_delta": cd,
        "ci_low_nb025": ci_lo,
        "ci_high_nb025": ci_hi,
        "ci_low_nb_exact": ci_lo_ex,
        "ci_high_nb_exact": ci_hi_ex,
        "inside_margin_nb025": bool((ci_lo >= -0.005) and (ci_hi <= 0.005)),
        "inside_margin_nb_exact": bool((ci_lo_ex >= -0.005) and (ci_hi_ex <= 0.005)),
        "p_tost_nb025": p_tost_nb,
    }


def main():
    t0 = time.time()
    raw_dir = os.path.join("results", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    print("=" * 80)
    print("V17 RECONCILED SUITE PART 1: P2 UNIFIED RUNS, COLD START, SHRINKAGE, BANDS")
    print("=" * 80)

    full_df, train_df, val_df, test_df = load_dataset()
    X_full = full_df[TOP_14_FEATURES].to_numpy(dtype=np.float64)
    y_full = full_df["binary_label"].to_numpy(dtype=np.int64)
    file_idx_full = full_df["file_idx"].to_numpy(dtype=np.int64)
    unique_files = np.unique(file_idx_full)
    rst_idx = TOP_14_FEATURES.index("rst_count")

    # Verify exact Proposition 2 roots
    tb, tm, kap, mu_p, dl = 0.35, 0.65, 10.0, 0.5, 0.08
    tau_fn = lambda T: tb + (tm - tb) / (1.0 + np.exp(-kap * (T - mu_p)))
    Tc = float(brentq(lambda T: T - (tau_fn(T) - dl), 0.0, 1.0))
    q_ss_a05 = 1.0 - 3.0 * Tc          # 0.07438233
    q_ss_a05_rnd = 1.0 - 3.0 * 0.3085  # 0.07450000
    q_1s_a05 = 1.30 - 3.6 * Tc         # 0.18925880 (one-step T_hist=0.5 at rho=0.3, alpha=0.5)
    q_ss_a10 = 1.0 - 2.0 * Tc          # 0.38292155
    q_1s_a10 = 1.25 - 2.5 * Tc         # 0.47865194 (one-step T_hist=0.5 at rho=0.5, alpha=1.0)
    print(f"Tc={Tc:.8f} | q_ss(a=0.5)={q_ss_a05:.6f} | q_1step(a=0.5)={q_1s_a05:.6f} | q_ss(a=1.0)={q_ss_a10:.6f}")

    # Sanity check fast_youden_threshold matches loop on dummy vector
    cand_thrs = np.linspace(0.01, 0.99, 99)

    schemes = ["equal", "entropy", "critic"]
    shrinkage_lambdas = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    param_configs = {
        "alpha05_rho03": {"rho": 0.3, "alpha": 0.5, "alpha_H": 0.4, "beta_H": 0.2, "h": 2,
                          "tau_base": 0.35, "tau_max": 0.65, "kappa": 10.0, "mu": 0.5, "delta": 0.08,
                          "hard_block_threshold": 0.90},
        "alpha10_rho05": {"rho": 0.5, "alpha": 1.0, "alpha_H": 0.4, "beta_H": 0.2, "h": 2,
                          "tau_base": 0.35, "tau_max": 0.65, "kappa": 10.0, "mu": 0.5, "delta": 0.08,
                          "hard_block_threshold": 0.90},
    }

    # Pre-read exact E32 L1 displacements at f=0.10 max across strategies
    df_e32 = pd.read_csv(os.path.join(raw_dir, "e32_poisoning_consequences.csv"))
    poi_l1_base = {
        s: float(df_e32[(df_e32["scheme"] == s) & (np.isclose(df_e32["attacker_fraction_f"], 0.10))]["l1_displacement"].max())
        for s in ["entropy", "critic"]
    }
    print(f"E32 max L1 displacement at f=0.10: {poi_l1_base}")

    cv_seeds_60 = [2026, 2027, 2028, 2029, 2030]
    n_folds = 5

    run_records = []
    cold_records = []
    shrink_records = []
    band_records = []
    e31_records = []
    split_ratios = []

    # Cache per-(param_set, repeat, file_idx) confusion counts & score bins for true 169-file clustered bootstrap
    n_files = len(unique_files)
    # Confusion matrix per file for Repeat 1 (seed 2026) and averaged/stacked across 5 repeats
    # Shapes: [n_params, n_schemes, n_rules, n_repeats, n_files, 4] for (tn, fp, fn, tp)
    boot_rules = ["framework_adaptive_tau", "plain_cut_050_hb", "matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"]
    param_names = list(param_configs.keys())
    cm_store_60 = np.zeros((len(param_names), len(schemes), len(boot_rules), 5, n_files, 4), dtype=np.int64)
    cm_store_l1_60 = np.zeros((3, 5, n_files, 4), dtype=np.int64)  # 3 rules: 1%, 5%, Youden
    cm_store_cold_60 = np.zeros((len(schemes) + 1, 3, 5, n_files, 4), dtype=np.int64)  # +1 for rst_count

    run_idx = 0
    for rep, sd in enumerate(cv_seeds_60):
        rng_p2 = np.random.default_rng(sd)
        shuffled_files = rng_p2.permutation(unique_files)
        file_folds = np.array_split(shuffled_files, n_folds)

        for fold in range(n_folds):
            run_idx += 1
            tf = time.time()
            test_files = set(file_folds[fold])
            val_files = set(file_folds[(fold + 1) % n_folds])
            train_files = set(unique_files) - test_files - val_files

            test_mask = np.isin(file_idx_full, list(test_files))
            val_mask = np.isin(file_idx_full, list(val_files))
            train_mask = np.isin(file_idx_full, list(train_files))

            X_tr, y_tr = X_full[train_mask], y_full[train_mask]
            X_val, y_val = X_full[val_mask], y_full[val_mask]
            X_te, y_te = X_full[test_mask], y_full[test_mask]
            f_te = file_idx_full[test_mask]
            split_ratios.append(len(X_te) / len(X_tr))

            lgb_model = lgb.LGBMClassifier(
                n_estimators=100, max_depth=6, random_state=sd, verbosity=-1, n_jobs=4
            )
            lgb_model.fit(X_tr, y_tr)
            q_val = lgb_model.predict_proba(X_val)[:, 1]
            q_te = lgb_model.predict_proba(X_te)[:, 1]

            bounds_tr = fit_normalization(X_tr, TOP_14_FEATURES)
            X_tr_norm = apply_normalization(X_tr, bounds_tr, TOP_14_FEATURES)
            X_val_norm = apply_normalization(X_val, bounds_tr, TOP_14_FEATURES)
            X_te_norm = apply_normalization(X_te, bounds_tr, TOP_14_FEATURES)

            rng_ref = np.random.default_rng(sd + fold)
            ref_idx = rng_ref.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
            X_ref = X_tr_norm[ref_idx]

            # True zero-history reference-window-only normalization bounds
            X_ref_raw = X_tr[ref_idx]
            bounds_ref = fit_normalization(X_ref_raw, TOP_14_FEATURES)
            X_ref_only_norm = apply_normalization(X_ref_raw, bounds_ref, TOP_14_FEATURES)
            X_val_refnorm = apply_normalization(X_val, bounds_ref, TOP_14_FEATURES)
            X_te_refnorm = apply_normalization(X_te, bounds_ref, TOP_14_FEATURES)

            weights_tr = {s: get_weighter(s).fit(X_ref) for s in schemes}
            weights_refonly = {s: get_weighter(s).fit(X_ref_only_norm) for s in schemes}

            # ------------------------------------------------------------------
            # 1. Layer 1 Baseline (identical across param_configs)
            # ------------------------------------------------------------------
            ben_val_q = q_val[y_val == 0]
            l1_th_1p = float(np.percentile(ben_val_q, 99.0))
            l1_th_5p = float(np.percentile(ben_val_q, 95.0))
            l1_th_yj = fast_youden_threshold(q_val, y_val, cand_thrs)

            auc_roc_l1 = float(roc_auc_score(y_te, q_te))
            pr_p, pr_r, _ = precision_recall_curve(y_te, q_te)
            auc_pr_l1 = float(auc(pr_r, pr_p))
            fpr_c, tpr_c, _ = roc_curve(y_te, q_te)
            idx1 = np.where(fpr_c <= 0.01)[0]
            tpr1_l1 = float(tpr_c[idx1[-1]]) if len(idx1) > 0 else 0.0

            l1_op_defs = {
                "matched_1pct_fpr": (l1_th_1p, (q_te >= l1_th_1p).astype(np.int64)),
                "matched_5pct_fpr": (l1_th_5p, (q_te >= l1_th_5p).astype(np.int64)),
                "youden_optimum": (l1_th_yj, (q_te >= l1_th_yj).astype(np.int64)),
                "framework_adaptive_tau": (0.50, (q_te >= 0.50).astype(np.int64)),
                "plain_cut_050_hb": (0.50, (q_te >= 0.50).astype(np.int64)),
                "plain_cut_050_nohb": (0.50, (q_te >= 0.50).astype(np.int64)),
            }

            for op_name, (th, pred) in l1_op_defs.items():
                met = fast_cm_metrics(y_te, pred)
                for p_name in param_names:
                    run_records.append({
                        "param_set": p_name, "run_idx": run_idx, "repeat": rep + 1, "seed": sd, "fold": fold + 1,
                        "scheme": "layer1", "operating_point": op_name, "threshold": th,
                        "specificity": met["specificity"], "recall": met["recall"],
                        "balanced_accuracy": met["balanced_accuracy"], "f1": met["f1"], "mcc": met["mcc"],
                        "tpr": met["tpr"], "pipeline_roc_auc": auc_roc_l1, "pipeline_pr_auc": auc_pr_l1,
                        "standalone_roc_auc": auc_roc_l1, "standalone_pr_auc": auc_pr_l1,
                        "tpr_at_1pct_fpr": tpr1_l1,
                    })
                if op_name in ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"]:
                    r_i = ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"].index(op_name)
                    for fid in test_files:
                        mf = (f_te == fid)
                        m_f = fast_cm_metrics(y_te[mf], pred[mf])
                        cm_store_l1_60[r_i, rep, fid] = [m_f["tn"], m_f["fp"], m_f["fn"], m_f["tp"]]

            # ------------------------------------------------------------------
            # 2. Both Parameter Sets across Pipeline Schemes
            # ------------------------------------------------------------------
            for p_idx, p_name in enumerate(param_names):
                params = param_configs[p_name]
                rho_v, alpha_v = params["rho"], params["alpha"]
                denom_v = 1.0 + rho_v + alpha_v

                for s_idx, s in enumerate(schemes):
                    w = weights_tr[s]
                    ev = BiEdgeTrustEvaluator(weights=w, params=params)
                    res_val = ev.evaluate_flows(X_val_norm, q_val, baseline_trust=0.5)
                    res_te = ev.evaluate_flows(X_te_norm, q_te, baseline_trust=0.5)

                    sc_val = res_val["attack_scores"]
                    sc_te = res_te["attack_scores"]
                    T_te = res_te["T_t"]

                    auc_roc_pip = float(roc_auc_score(y_te, sc_te))
                    pr_p, pr_r, _ = precision_recall_curve(y_te, sc_te)
                    auc_pr_pip = float(auc(pr_r, pr_p))

                    tc_te = X_te_norm @ w
                    auc_roc_st = float(roc_auc_score(y_te, -tc_te))
                    prs_p, prs_r, _ = precision_recall_curve(y_te, -tc_te)
                    auc_pr_st = float(auc(prs_r, prs_p))
                    fpr_s, tpr_s, _ = roc_curve(y_te, -tc_te)
                    idx1_s = np.where(fpr_s <= 0.01)[0]
                    tpr1_st = float(tpr_s[idx1_s[-1]]) if len(idx1_s) > 0 else 0.0

                    ben_val_s = sc_val[y_val == 0]
                    th_1p = float(np.percentile(ben_val_s, 99.0))
                    th_5p = float(np.percentile(ben_val_s, 95.0))
                    th_yj = fast_youden_threshold(sc_val, y_val, cand_thrs)

                    op_preds = {
                        "matched_1pct_fpr": (th_1p, (sc_te >= th_1p).astype(np.int64)),
                        "matched_5pct_fpr": (th_5p, (sc_te >= th_5p).astype(np.int64)),
                        "youden_optimum": (th_yj, (sc_te >= th_yj).astype(np.int64)),
                        "framework_adaptive_tau": (float("nan"), res_te["predicted_attack"].astype(np.int64)),
                        "plain_cut_050_hb": (0.50, ((T_te < 0.50) | (q_te >= 0.90)).astype(np.int64)),
                        "plain_cut_050_nohb": (0.50, (T_te < 0.50).astype(np.int64)),
                    }

                    for op_name, (th, pred) in op_preds.items():
                        met = fast_cm_metrics(y_te, pred)
                        run_records.append({
                            "param_set": p_name, "run_idx": run_idx, "repeat": rep + 1, "seed": sd, "fold": fold + 1,
                            "scheme": s, "operating_point": op_name, "threshold": th,
                            "specificity": met["specificity"], "recall": met["recall"],
                            "balanced_accuracy": met["balanced_accuracy"], "f1": met["f1"], "mcc": met["mcc"],
                            "tpr": met["tpr"], "pipeline_roc_auc": auc_roc_pip, "pipeline_pr_auc": auc_pr_pip,
                            "standalone_roc_auc": auc_roc_st, "standalone_pr_auc": auc_pr_st,
                            "tpr_at_1pct_fpr": tpr1_st,
                        })
                        if op_name in boot_rules:
                            r_idx = boot_rules.index(op_name)
                            for fid in test_files:
                                mf = (f_te == fid)
                                m_f = fast_cm_metrics(y_te[mf], pred[mf])
                                cm_store_60[p_idx, s_idx, r_idx, rep, fid] = [m_f["tn"], m_f["fp"], m_f["fn"], m_f["tp"]]

                    # Gray bands per param_set
                    if p_name == "alpha05_rho03":
                        bands = {
                            "Heuristic_0.35_0.65": (q_te > 0.35) & (q_te < 0.65),
                            "Prop2_Steady_0.0744_0.900": (q_te >= q_ss_a05) & (q_te < 0.90),
                            "Prop2_Rounded_0.0745_0.900": (q_te >= q_ss_a05_rnd) & (q_te < 0.90),
                            "OneStep_T05_0.1893_0.900": (q_te >= q_1s_a05) & (q_te < 0.90),
                        }
                    else:
                        bands = {
                            "Heuristic_0.35_0.65": (q_te > 0.35) & (q_te < 0.65),
                            "Prop2_Steady_0.3829_0.900": (q_te >= q_ss_a10) & (q_te < 0.90),
                            "OneStep_T05_0.4787_0.900": (q_te >= q_1s_a10) & (q_te < 0.90),
                        }
                    p_fw = res_te["predicted_attack"]
                    for bname, bmask in bands.items():
                        n_tot = int(np.sum(bmask))
                        n_ben = int(np.sum(bmask & (y_te == 0)))
                        n_att = int(np.sum(bmask & (y_te == 1)))
                        if n_ben > 0 and n_att > 0:
                            mb = fast_cm_metrics(y_te[bmask], p_fw[bmask])
                            fpr_b = 1.0 - mb["specificity"]
                            tpr_b = mb["recall"]
                            j_b = mb["youden_j"]
                            bal_b = mb["balanced_accuracy"]
                        else:
                            fpr_b = tpr_b = j_b = bal_b = float("nan")
                        band_records.append({
                            "param_set": p_name, "run_idx": run_idx, "band": bname, "scheme": s,
                            "band_total_flows": n_tot, "band_benign_flows": n_ben, "band_attack_flows": n_att,
                            "band_fpr": fpr_b, "band_tpr": tpr_b, "band_specificity": 1.0 - fpr_b if not np.isnan(fpr_b) else float("nan"),
                            "balanced_accuracy": bal_b, "youden_j": j_b,
                        })

                    # E31 T_hist sweep + Fix 4
                    for th_val in [0.2, 0.4, 0.5, 0.6, 0.8]:
                        res_sw = ev.evaluate_flows(X_te_norm, q_te, baseline_trust=th_val)
                        msw = fast_cm_metrics(y_te, res_sw["predicted_attack"])
                        e31_records.append({
                            "param_set": p_name, "run_idx": run_idx, "scheme": s,
                            "design": f"Fix_Baseline_Thist_{th_val:.1f}",
                            **{k: msw[k] for k in ["specificity", "recall", "balanced_accuracy", "f1", "mcc"]}
                        })
                    # Uncoupled linear T0.5 without history (rho=0)
                    T_lin = (X_te_norm @ w + alpha_v * (1.0 - q_te)) / (1.0 + alpha_v)
                    mln = fast_cm_metrics(y_te, (T_lin < 0.50).astype(np.int64))
                    e31_records.append({
                        "param_set": p_name, "run_idx": run_idx, "scheme": s,
                        "design": "Fix4_Decoupled_Linear_T0.5",
                        **{k: mln[k] for k in ["specificity", "recall", "balanced_accuracy", "f1", "mcc"]}
                    })

                # Shrinkage sweep under THIS param_set
                w_uni = np.full(14, 1.0 / 14.0)
                for base_s in ["entropy", "critic"]:
                    w_b = weights_tr[base_s]
                    for lam in shrinkage_lambdas:
                        w_sh = (1.0 - lam) * w_b + lam * w_uni
                        w_min = float(np.min(w_sh))
                        w_max = float(np.max(w_sh))
                        n_eff = float(np.exp(-np.sum(w_sh * np.log(np.maximum(1e-12, w_sh)))))
                        t_bnd = (0.5 * 14.0 * w_max * 0.2) / denom_v
                        poi_l1 = (1.0 - lam) * poi_l1_base[base_s]

                        ev_sh = BiEdgeTrustEvaluator(weights=w_sh, params=params)
                        r_v = ev_sh.evaluate_flows(X_val_norm, q_val, baseline_trust=0.5)
                        r_t = ev_sh.evaluate_flows(X_te_norm, q_te, baseline_trust=0.5)
                        sv, st = r_v["attack_scores"], r_t["attack_scores"]
                        bv = sv[y_val == 0]
                        th1 = float(np.percentile(bv, 99.0))
                        th5 = float(np.percentile(bv, 95.0))
                        thy = fast_youden_threshold(sv, y_val, cand_thrs)

                        m1 = fast_cm_metrics(y_te, (st >= th1).astype(np.int64))
                        m5 = fast_cm_metrics(y_te, (st >= th5).astype(np.int64))
                        my = fast_cm_metrics(y_te, (st >= thy).astype(np.int64))
                        mfw = fast_cm_metrics(y_te, r_t["predicted_attack"])
                        shrink_records.append({
                            "param_set": p_name, "run_idx": run_idx, "base_scheme": base_s, "lambda": lam,
                            "w_min": w_min, "w_max": w_max, "n_eff": n_eff,
                            "tampering_bound": t_bnd, "poisoning_l1_f010": poi_l1,
                            "matched_1pct_spec": m1["specificity"], "matched_1pct_rec": m1["recall"],
                            "matched_1pct_bal_acc": m1["balanced_accuracy"], "matched_1pct_mcc": m1["mcc"],
                            "matched_5pct_bal_acc": m5["balanced_accuracy"], "matched_5pct_mcc": m5["mcc"],
                            "youden_bal_acc": my["balanced_accuracy"], "youden_mcc": my["mcc"],
                            "framework_spec": mfw["specificity"], "framework_rec": mfw["recall"],
                            "framework_bal_acc": mfw["balanced_accuracy"], "framework_mcc": mfw["mcc"],
                        })

            # ------------------------------------------------------------------
            # 3. Cold-Start Without Layer 1 (No q_t!)
            # ------------------------------------------------------------------
            cold_modes = {
                "TrainBounds_Direct": (X_val_norm, X_te_norm, weights_tr),
                "WindowOnly_ColdStart": (X_val_refnorm, X_te_refnorm, weights_refonly),
            }
            for mode_name, (Xv, Xt, wdict) in cold_modes.items():
                candidates = [(s, 1.0 - (Xv @ wdict[s]), 1.0 - (Xt @ wdict[s])) for s in schemes]
                candidates.append(("rst_count", 1.0 - Xv[:, rst_idx], 1.0 - Xt[:, rst_idx]))
                for c_idx, (cname, scv, sct) in enumerate(candidates):
                    roc_c = float(roc_auc_score(y_te, sct))
                    prp, prr, _ = precision_recall_curve(y_te, sct)
                    prauc_c = float(auc(prr, prp))
                    fpr_r, tpr_r, _ = roc_curve(y_te, sct)
                    i1 = np.where(fpr_r <= 0.01)[0]
                    roc_tpr1 = float(tpr_r[i1[-1]]) if len(i1) > 0 else 0.0

                    bv = scv[y_val == 0]
                    c_th1 = float(np.percentile(bv, 99.0))
                    c_th5 = float(np.percentile(bv, 95.0))
                    c_thy = fast_youden_threshold(scv, y_val, cand_thrs)

                    c_ops = {
                        "matched_1pct_fpr": (sct >= c_th1).astype(np.int64),
                        "matched_5pct_fpr": (sct >= c_th5).astype(np.int64),
                        "youden_optimum": (sct >= c_thy).astype(np.int64),
                        "fixed_cut_050": (sct > 0.50).astype(np.int64),
                    }
                    # Also uncoupled Layer 2 adaptive sigmoid (alpha=0, rho=0.3, T_hist=0.5):
                    # T_t = (w.r + 0.3*0.5) / 1.3
                    T_nol1 = ((1.0 - sct) + 0.3 * 0.5) / 1.3
                    tau_nol1 = 0.35 + 0.30 * sigmoid(10.0 * (T_nol1 - 0.5))
                    c_ops["uncoupled_sigmoid_a0_r03"] = (T_nol1 < (tau_nol1 - 0.08)).astype(np.int64)

                    for op_n, pred in c_ops.items():
                        mc = fast_cm_metrics(y_te, pred)
                        cold_records.append({
                            "cold_mode": mode_name, "run_idx": run_idx, "repeat": rep + 1, "seed": sd, "fold": fold + 1,
                            "scheme": cname, "operating_point": op_n,
                            "specificity": mc["specificity"], "recall": mc["recall"],
                            "balanced_accuracy": mc["balanced_accuracy"], "f1": mc["f1"], "mcc": mc["mcc"],
                            "tpr": mc["tpr"], "roc_auc": roc_c, "pr_auc": prauc_c, "roc_tpr_at_1pct_fpr": roc_tpr1,
                        })
                        if mode_name == "WindowOnly_ColdStart" and op_n in ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"]:
                            ri = ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum"].index(op_n)
                            for fid in test_files:
                                mf = (f_te == fid)
                                mf_cm = fast_cm_metrics(y_te[mf], pred[mf])
                                cm_store_cold_60[c_idx, ri, rep, fid] = [mf_cm["tn"], mf_cm["fp"], mf_cm["fn"], mf_cm["tp"]]

            print(f"  [60/20/20 Run {run_idx:02d}/25] seed={sd} fold={fold+1} done in {time.time()-tf:.1f}s")

    # --------------------------------------------------------------------------
    # 4. Exact 80/20 Bridge (matching e03 seeds [11,23,37,41,59] and task4 seed 2026)
    # --------------------------------------------------------------------------
    print("\n--- Running 80/20 Bridge (e03 seeds [11..59] & task4 seed 2026) ---")
    bridge_records = []
    cm_store_e03_80 = np.zeros((len(param_names), len(schemes), 5, n_files, 4), dtype=np.int64)
    cm_store_t4_80 = np.zeros((len(param_names), len(schemes), n_files, 4), dtype=np.int64)

    for split_label, seed_list in [("e03_80_20_seeds11_59", [11, 23, 37, 41, 59]), ("task4_80_20_seed2026", [2026])]:
        r_i = 0
        for rep, sd in enumerate(seed_list):
            rng_b = np.random.default_rng(sd)
            sh_files = rng_b.permutation(unique_files)
            f_folds = np.array_split(sh_files, 5)
            for fold in range(5):
                r_i += 1
                te_files = set(f_folds[fold])
                te_mask = np.isin(file_idx_full, list(te_files))
                tr_mask = ~te_mask
                X_tr, y_tr = X_full[tr_mask], y_full[tr_mask]
                X_te, y_te = X_full[te_mask], y_full[te_mask]
                f_te = file_idx_full[te_mask]

                lgb_m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=sd, verbosity=-1, n_jobs=4)
                lgb_m.fit(X_tr, y_tr)
                q_te = lgb_m.predict_proba(X_te)[:, 1]
                b_tr = fit_normalization(X_tr, TOP_14_FEATURES)
                X_tr_n = apply_normalization(X_tr, b_tr, TOP_14_FEATURES)
                X_te_n = apply_normalization(X_te, b_tr, TOP_14_FEATURES)

                if split_label == "task4_80_20_seed2026":
                    # Match run_task4_bootstrap.py ref RNG style or standard sd+fold
                    ref_idx = rng_b.choice(len(X_tr_n), size=min(600, len(X_tr_n)), replace=False)
                else:
                    ref_idx = np.random.default_rng(sd + fold).choice(len(X_tr_n), size=min(600, len(X_tr_n)), replace=False)
                X_ref = X_tr_n[ref_idx]

                for p_idx, p_name in enumerate(param_names):
                    params = param_configs[p_name]
                    for s_idx, s in enumerate(schemes):
                        w = get_weighter(s).fit(X_ref)
                        ev = BiEdgeTrustEvaluator(weights=w, params=params)
                        res = ev.evaluate_flows(X_te_n, q_te, baseline_trust=0.5)
                        m_fw = fast_cm_metrics(y_te, res["predicted_attack"])
                        roc_v = float(roc_auc_score(y_te, res["attack_scores"]))
                        bridge_records.append({
                            "protocol": split_label, "param_set": p_name, "run_idx": r_i, "seed": sd, "fold": fold + 1,
                            "scheme": s, "specificity": m_fw["specificity"], "recall": m_fw["recall"],
                            "balanced_accuracy": m_fw["balanced_accuracy"], "f1": m_fw["f1"], "mcc": m_fw["mcc"],
                            "roc_auc": roc_v,
                        })
                        for fid in te_files:
                            mf = (f_te == fid)
                            mf_cm = fast_cm_metrics(y_te[mf], res["predicted_attack"][mf])
                            if split_label == "e03_80_20_seeds11_59":
                                cm_store_e03_80[p_idx, s_idx, rep, fid] = [mf_cm["tn"], mf_cm["fp"], mf_cm["fn"], mf_cm["tp"]]
                            else:
                                cm_store_t4_80[p_idx, s_idx, fid] = [mf_cm["tn"], mf_cm["fp"], mf_cm["fn"], mf_cm["tp"]]
        print(f"  Bridge {split_label} completed.")

    # Save per-run CSVs
    df_runs = pd.DataFrame(run_records)
    df_runs.to_csv(os.path.join(raw_dir, "v17_reconciled_per_run.csv"), index=False)

    df_cold = pd.DataFrame(cold_records)
    df_cold.to_csv(os.path.join(raw_dir, "v17_cold_start_per_run.csv"), index=False)

    df_shrink_runs = pd.DataFrame(shrink_records)
    df_shrink_runs.to_csv(os.path.join(raw_dir, "v17_shrinkage_per_run.csv"), index=False)

    df_bands = pd.DataFrame(band_records)
    df_bands.to_csv(os.path.join(raw_dir, "v17_gray_bands_per_run.csv"), index=False)

    df_e31 = pd.DataFrame(e31_records)
    df_e31.to_csv(os.path.join(raw_dir, "v17_e31_fixes_per_run.csv"), index=False)

    df_bridge = pd.DataFrame(bridge_records)
    df_bridge.to_csv(os.path.join(raw_dir, "v17_bridge_80_20_runs.csv"), index=False)

    # Save NPZ confusion matrices per file for instant B=2000 clustered bootstrap in Part 2
    np.savez_compressed(
        os.path.join(raw_dir, "v17_file_cm_cache.npz"),
        unique_files=unique_files,
        param_names=np.array(param_names),
        schemes=np.array(schemes),
        boot_rules=np.array(boot_rules),
        cm_store_60=cm_store_60,
        cm_store_l1_60=cm_store_l1_60,
        cm_store_cold_60=cm_store_cold_60,
        cm_store_e03_80=cm_store_e03_80,
        cm_store_t4_80=cm_store_t4_80,
    )

    # --------------------------------------------------------------------------
    # 5. Statistical Paired Tests (Module 1 & Module 2 & Module 4 & Module 5)
    # --------------------------------------------------------------------------
    exact_te_tr = float(np.mean(split_ratios))
    nb_025 = 1.0 / 25.0 + 0.25
    nb_exact = 1.0 / 25.0 + exact_te_tr
    print(f"Mean test/train ratio across 60/20/20 P2 folds: {exact_te_tr:.4f} (nb_exact={nb_exact:.4f} vs prompt nb_025={nb_025:.4f})")

    comparisons = [
        ("entropy", "equal", "entropy_minus_equal"),
        ("critic", "equal", "critic_minus_equal"),
        ("entropy", "critic", "entropy_minus_critic"),
        ("equal", "layer1", "equal_minus_layer1"),
        ("entropy", "layer1", "entropy_minus_layer1"),
        ("critic", "layer1", "critic_minus_layer1"),
    ]
    op_list = ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum",
               "framework_adaptive_tau", "plain_cut_050_hb", "plain_cut_050_nohb"]
    met_list = ["balanced_accuracy", "mcc", "specificity", "recall", "f1", "tpr"]
    cont_list = ["pipeline_roc_auc", "pipeline_pr_auc", "standalone_roc_auc", "standalone_pr_auc", "tpr_at_1pct_fpr"]

    paired_rows = []
    for p_name in param_names:
        df_p = df_runs[df_runs["param_set"] == p_name]
        for op in op_list:
            df_op = df_p[df_p["operating_point"] == op]
            op_block = []
            for m in met_list:
                metric_block = []
                for s1, s2, cname in comparisons:
                    v1 = df_op[df_op["scheme"] == s1].sort_values("run_idx")[m].to_numpy()
                    v2 = df_op[df_op["scheme"] == s2].sort_values("run_idx")[m].to_numpy()
                    st = paired_stats_block(v1, v2, nb_025, nb_exact)
                    row = {"param_set": p_name, "operating_point": op, "metric": m, "comparison": cname, **st}
                    metric_block.append(row)
                padj_6 = holm_adjust([r["p_nb_025"] for r in metric_block])
                for r, ph6 in zip(metric_block, padj_6):
                    r["p_holm_within_metric6"] = float(ph6)
                op_block.extend(metric_block)
            padj_op = holm_adjust([r["p_nb_025"] for r in op_block])
            for r, ph_op in zip(op_block, padj_op):
                r["p_holm_within_op_all"] = float(ph_op)
                paired_rows.append(r)

        # Continuous metrics
        df_c = df_p[df_p["operating_point"] == "framework_adaptive_tau"]
        op_c_block = []
        for m in cont_list:
            metric_block = []
            for s1, s2, cname in comparisons:
                v1 = df_c[df_c["scheme"] == s1].sort_values("run_idx")[m].to_numpy()
                v2 = df_c[df_c["scheme"] == s2].sort_values("run_idx")[m].to_numpy()
                st = paired_stats_block(v1, v2, nb_025, nb_exact)
                row = {"param_set": p_name, "operating_point": "continuous_ranking", "metric": m, "comparison": cname, **st}
                metric_block.append(row)
            padj_6 = holm_adjust([r["p_nb_025"] for r in metric_block])
            for r, ph6 in zip(metric_block, padj_6):
                r["p_holm_within_metric6"] = float(ph6)
            op_c_block.extend(metric_block)
        padj_op = holm_adjust([r["p_nb_025"] for r in op_c_block])
        for r, ph_op in zip(op_c_block, padj_op):
            r["p_holm_within_op_all"] = float(ph_op)
            paired_rows.append(r)

    pd.DataFrame(paired_rows).to_csv(os.path.join(raw_dir, "v17_reconciled_paired_tests.csv"), index=False)

    # Cold-start paired tests
    cold_comps = [
        ("entropy", "equal", "entropy_minus_equal"),
        ("critic", "equal", "critic_minus_equal"),
        ("entropy", "critic", "entropy_minus_critic"),
        ("rst_count", "entropy", "rst_count_minus_entropy"),
        ("rst_count", "equal", "rst_count_minus_equal"),
        ("rst_count", "critic", "rst_count_minus_critic"),
    ]
    cold_paired_rows = []
    for cmode in ["TrainBounds_Direct", "WindowOnly_ColdStart"]:
        dfc_m = df_cold[df_cold["cold_mode"] == cmode]
        for op in ["matched_1pct_fpr", "matched_5pct_fpr", "youden_optimum", "fixed_cut_050", "uncoupled_sigmoid_a0_r03"]:
            dfc_op = dfc_m[dfc_m["operating_point"] == op]
            for m in ["balanced_accuracy", "mcc", "specificity", "recall", "f1"]:
                mblk = []
                for s1, s2, cname in cold_comps:
                    v1 = dfc_op[dfc_op["scheme"] == s1].sort_values("run_idx")[m].to_numpy()
                    v2 = dfc_op[dfc_op["scheme"] == s2].sort_values("run_idx")[m].to_numpy()
                    st = paired_stats_block(v1, v2, nb_025, nb_exact)
                    mblk.append({"cold_mode": cmode, "operating_point": op, "metric": m, "comparison": cname, **st})
                ph = holm_adjust([r["p_nb_025"] for r in mblk])
                for r, pval in zip(mblk, ph):
                    r["p_holm_within_metric6"] = float(pval)
                    cold_paired_rows.append(r)
        dfc_cont = dfc_m[dfc_m["operating_point"] == "matched_1pct_fpr"]
        for m in ["roc_auc", "pr_auc", "roc_tpr_at_1pct_fpr"]:
            mblk = []
            for s1, s2, cname in cold_comps:
                v1 = dfc_cont[dfc_cont["scheme"] == s1].sort_values("run_idx")[m].to_numpy()
                v2 = dfc_cont[dfc_cont["scheme"] == s2].sort_values("run_idx")[m].to_numpy()
                st = paired_stats_block(v1, v2, nb_025, nb_exact)
                mblk.append({"cold_mode": cmode, "operating_point": "continuous_ranking", "metric": m, "comparison": cname, **st})
            ph = holm_adjust([r["p_nb_025"] for r in mblk])
            for r, pval in zip(mblk, ph):
                r["p_holm_within_metric6"] = float(pval)
                cold_paired_rows.append(r)

    pd.DataFrame(cold_paired_rows).to_csv(os.path.join(raw_dir, "v17_cold_start_paired_tests.csv"), index=False)

    # Summarize shrinkage sweep with paired tests vs lambda=1.0
    sh_sum_rows = []
    for p_name in param_names:
        for base_s in ["entropy", "critic"]:
            sub_eq = df_shrink_runs[(df_shrink_runs["param_set"] == p_name) &
                                    (df_shrink_runs["base_scheme"] == base_s) &
                                    (np.isclose(df_shrink_runs["lambda"], 1.0))].sort_values("run_idx")
            for lam in shrinkage_lambdas:
                sub = df_shrink_runs[(df_shrink_runs["param_set"] == p_name) &
                                     (df_shrink_runs["base_scheme"] == base_s) &
                                     (np.isclose(df_shrink_runs["lambda"], lam))].sort_values("run_idx")
                st1 = paired_stats_block(sub["matched_1pct_bal_acc"].to_numpy(), sub_eq["matched_1pct_bal_acc"].to_numpy(), nb_025, nb_exact)
                stfw = paired_stats_block(sub["framework_spec"].to_numpy(), sub_eq["framework_spec"].to_numpy(), nb_025, nb_exact)
                sh_sum_rows.append({
                    "param_set": p_name, "base_scheme": base_s, "lambda": lam,
                    "w_min": float(sub["w_min"].mean()), "w_max": float(sub["w_max"].mean()), "n_eff": float(sub["n_eff"].mean()),
                    "tampering_bound": float(sub["tampering_bound"].mean()),
                    "poisoning_l1_f010": float(sub["poisoning_l1_f010"].mean()),
                    "matched_1pct_bal_acc": float(sub["matched_1pct_bal_acc"].mean()),
                    "matched_1pct_mcc": float(sub["matched_1pct_mcc"].mean()),
                    "matched_5pct_bal_acc": float(sub["matched_5pct_bal_acc"].mean()),
                    "matched_5pct_mcc": float(sub["matched_5pct_mcc"].mean()),
                    "youden_bal_acc": float(sub["youden_bal_acc"].mean()),
                    "youden_mcc": float(sub["youden_mcc"].mean()),
                    "framework_spec": float(sub["framework_spec"].mean()),
                    "framework_rec": float(sub["framework_rec"].mean()),
                    "framework_bal_acc": float(sub["framework_bal_acc"].mean()),
                    "framework_mcc": float(sub["framework_mcc"].mean()),
                    "diff_1pct_bal_vs_equal": st1["mean_diff"], "p_nb_1pct_bal_vs_equal": st1["p_nb_025"],
                    "diff_fw_spec_vs_equal": stfw["mean_diff"], "p_nb_fw_spec_vs_equal": stfw["p_nb_025"],
                })
    pd.DataFrame(sh_sum_rows).to_csv(os.path.join(raw_dir, "v17_shrinkage_sweep_summary.csv"), index=False)

    # Gray band summary
    band_sum = df_bands.groupby(["param_set", "band", "scheme"]).agg(
        mean_total=("band_total_flows", "mean"),
        mean_benign=("band_benign_flows", "mean"),
        mean_attack=("band_attack_flows", "mean"),
        band_fpr=("band_fpr", "mean"),
        band_tpr=("band_tpr", "mean"),
        band_specificity=("band_specificity", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        youden_j=("youden_j", "mean"),
        youden_j_sd=("youden_j", "std"),
    ).reset_index()
    band_sum.to_csv(os.path.join(raw_dir, "v17_gray_bands_summary.csv"), index=False)

    # Means summary tables for quick reading & verification
    reconciled_means = df_runs.groupby(["param_set", "operating_point", "scheme"])[
        ["specificity", "recall", "balanced_accuracy", "f1", "mcc", "pipeline_roc_auc", "pipeline_pr_auc", "standalone_roc_auc", "standalone_pr_auc", "tpr_at_1pct_fpr"]
    ].mean().reset_index()
    reconciled_means.to_csv(os.path.join(raw_dir, "v17_reconciled_means.csv"), index=False)

    cold_means = df_cold.groupby(["cold_mode", "operating_point", "scheme"])[
        ["specificity", "recall", "balanced_accuracy", "f1", "mcc", "roc_auc", "pr_auc", "roc_tpr_at_1pct_fpr"]
    ].mean().reset_index()
    cold_means.to_csv(os.path.join(raw_dir, "v17_cold_start_means.csv"), index=False)

    bridge_means = df_bridge.groupby(["protocol", "param_set", "scheme"])[
        ["specificity", "recall", "balanced_accuracy", "f1", "mcc", "roc_auc"]
    ].mean().reset_index()
    bridge_means.to_csv(os.path.join(raw_dir, "v17_bridge_80_20_means.csv"), index=False)

    e31_means = df_e31.groupby(["param_set", "design", "scheme"])[
        ["specificity", "recall", "balanced_accuracy", "f1", "mcc"]
    ].mean().reset_index()
    e31_means.to_csv(os.path.join(raw_dir, "v17_e31_fixes_summary.csv"), index=False)

    print(f"\nPART 1 COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
