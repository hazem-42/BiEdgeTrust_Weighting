"""
08_selection_and_decision.py -- Task C.4 Single Test Evaluation & Pre-Registered Adoption Decision.
Generates:
  outputs/phase2/optimization_test_eval.json
  outputs/phase2/decision_table.md
"""
import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, precision_recall_curve, auc, confusion_matrix
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE2_OUT = os.path.join(C.OUTPUT_DIR, "phase2")
CANDIDATES_DIR = os.path.join(PHASE2_OUT, "candidates")


def compute_comprehensive_metrics(y_true, probs, threshold=0.5, cats=None):
    """Computes all required Section 4.2 metrics."""
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    acc = float(accuracy_score(y_true, preds))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec_benign = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    att_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    att_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1_att = float(f1_score(y_true, preds))
    f1_macro = float(f1_score(y_true, preds, average="macro"))
    roc_auc = float(roc_auc_score(y_true, probs))

    # PR-AUC with benign as positive class (label 0)
    # y_true==0 is 1, y_true==1 is 0; benign prob is 1.0 - probs
    p_prec, p_rec, _ = precision_recall_curve((y_true == 0).astype(int), 1.0 - probs)
    pr_auc_benign = float(auc(p_rec, p_prec))

    # Hard-block share (q >= 0.90)
    gated_count = int(np.sum(probs >= 0.90))
    gated_share_pct = round(gated_count / len(y_true) * 100.0, 2)

    # Per-family recall
    per_family = {}
    if cats is not None:
        for c in sorted(np.unique(cats)):
            mask_c = (cats == c)
            c_tot = int(np.sum(mask_c))
            if c == "Benign":
                c_correct = int(np.sum((preds == 0) & mask_c))
            else:
                c_correct = int(np.sum((preds == 1) & mask_c))
            rec_c = round(c_correct / c_tot * 100.0, 2) if c_tot > 0 else 0.0
            per_family[c] = {"total": c_tot, "correct": c_correct, "recall_pct": rec_c}

    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "benign_recall_specificity": round(spec, 6),
        "benign_precision": round(prec_benign, 6),
        "attack_recall": round(att_rec, 6),
        "attack_precision": round(att_prec, 6),
        "f1_attack": round(f1_att, 6),
        "macro_f1": round(f1_macro, 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc_benign": round(pr_auc_benign, 6),
        "hard_block_count": gated_count,
        "hard_block_share_pct": gated_share_pct,
        "per_family_recall": per_family,
        "correct_mask": (preds == y_true)
    }


def compute_bootstrap_cis(y_true, probs, n_boot=2000, seed=C.MASTER_SEED):
    """Computes 95% bootstrap confidence intervals for bal_acc, spec, att_rec."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds = (probs >= 0.5).astype(int)

    bal_accs = np.zeros(n_boot)
    specs = np.zeros(n_boot)
    att_recs = np.zeros(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b, yp_b = y_true[idx], preds[idx]

        cm = confusion_matrix(yt_b, yp_b, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        re = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        bal_accs[b] = 0.5 * (sp + re)
        specs[b] = sp
        att_recs[b] = re

    def ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)]

    return {
        "balanced_accuracy_95ci": ci(bal_accs),
        "benign_recall_95ci": ci(specs),
        "attack_recall_95ci": ci(att_recs)
    }


def compute_paired_bootstrap_diff(y_true, probs_base, probs_cand, n_boot=2000, seed=C.MASTER_SEED):
    """Computes paired bootstrap difference in balanced accuracy (Candidate - Baseline)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds_base = (probs_base >= 0.5).astype(int)
    preds_cand = (probs_cand >= 0.5).astype(int)

    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = y_true[idx]
        p_base_b = preds_base[idx]
        p_cand_b = preds_cand[idx]

        bacc_base = balanced_accuracy_score(yt_b, p_base_b)
        bacc_cand = balanced_accuracy_score(yt_b, p_cand_b)
        diffs[b] = bacc_cand - bacc_base

    ci_diff = [round(float(np.percentile(diffs, 2.5)), 6), round(float(np.percentile(diffs, 97.5)), 6)]
    mean_diff = round(float(np.mean(diffs)), 6)
    excludes_zero = bool(ci_diff[0] > 0.0 or ci_diff[1] < 0.0)
    return {
        "mean_diff": mean_diff,
        "ci_95": ci_diff,
        "excludes_zero": excludes_zero
    }


def compute_mcnemar_exact(correct_base, correct_cand):
    """Computes exact McNemar test using binomial test on discordant pairs."""
    # n01: base wrong (0), cand right (1)
    # n10: base right (1), cand wrong (0)
    n01 = int(np.sum((~correct_base) & correct_cand))
    n10 = int(np.sum(correct_base & (~correct_cand)))
    total_discordant = n01 + n10

    if total_discordant == 0:
        p_val = 1.0
    else:
        # Exact two-sided binomial test
        res = stats.binomtest(n01, total_discordant, 0.5, alternative="two-sided")
        p_val = float(res.pvalue)

    return {
        "n01_base_wrong_cand_right": n01,
        "n10_base_right_cand_wrong": n10,
        "total_discordant": total_discordant,
        "p_value_exact": p_val
    }


def main():
    print("=" * 80)
    print("TASK C.4: Single Test Evaluation & Pre-Registered Adoption Decision")
    print("=" * 80)

    cache = joblib.load(C.CACHE_DATA_PATH)
    test_df = cache["test_df"]
    top_features = cache["top_features"]
    y_test = test_df["binary_label"].to_numpy()
    X_test = test_df[top_features]
    cats_test = test_df["category"].to_numpy()

    # Load candidate models
    current_model = joblib.load(os.path.join(CANDIDATES_DIR, "current_model.pkl"))
    p1_model = joblib.load(os.path.join(CANDIDATES_DIR, "candidate_P1.pkl"))
    p2_model = joblib.load(os.path.join(CANDIDATES_DIR, "candidate_P2.pkl"))
    p3_model = joblib.load(os.path.join(CANDIDATES_DIR, "candidate_P3.pkl"))

    # Load deduplication mask
    mask_dedup = np.load(os.path.join(PHASE2_OUT, "test_dedup_mask.npy"))

    models_dict = {
        "Current_Model": current_model,
        "P1_Detection": p1_model,
        "P2_Edge": p2_model,
        "P3_Latency": p3_model,
    }

    results = {}
    print("\n--- Evaluating Models on Test Set (Touched Once) ---")

    # Time p99 single-flow latency and artifact size for each candidate
    X_sample = X_test.iloc[:1000].to_numpy()
    benchmarks = {}

    for name, mod in models_dict.items():
        # Save temporary model to check artifact size
        tmp_path = os.path.join(CANDIDATES_DIR, f"{name}_tmp.joblib")
        joblib.dump(mod, tmp_path)
        art_size_bytes = os.path.getsize(tmp_path)
        art_size_mb = round(art_size_bytes / (1024 * 1024), 3)

        # Single-flow latency (p99)
        times_ns = np.zeros(1000)
        for i in range(1000):
            t0 = time.perf_counter_ns()
            _ = mod.predict_proba(X_sample[i:i+1])[0, 1]
            t1 = time.perf_counter_ns()
            times_ns[i] = t1 - t0
        times_ms = times_ns / 1_000_000.0
        p99_lat = round(float(np.percentile(times_ms, 99)), 4)
        med_lat = round(float(np.median(times_ms)), 4)

        # Predict full test set
        t_start = time.perf_counter()
        probs = mod.predict_proba(X_test)[:, 1]
        t_full = time.perf_counter() - t_start

        # Full test metrics
        m_full = compute_comprehensive_metrics(y_test, probs, threshold=0.5, cats=cats_test)
        # Deduplicated test metrics
        m_dedup = compute_comprehensive_metrics(y_test[mask_dedup], probs[mask_dedup], threshold=0.5)

        # 95% bootstrap CIs
        boot_cis = compute_bootstrap_cis(y_test, probs, n_boot=2000)

        n_trees = mod.best_iteration_ if hasattr(mod, "best_iteration_") and mod.best_iteration_ else mod.n_estimators
        num_leaves = mod.get_params().get("num_leaves", 31)

        benchmarks[name] = {
            "artifact_size_bytes": art_size_bytes,
            "artifact_size_mb": art_size_mb,
            "latency_median_ms": med_lat,
            "latency_p99_ms": p99_lat,
            "n_trees": n_trees,
            "num_leaves": num_leaves,
            "complexity": n_trees * num_leaves
        }

        results[name] = {
            "benchmark": benchmarks[name],
            "full_test_metrics": m_full,
            "deduplicated_test_metrics": m_dedup,
            "bootstrap_95ci": boot_cis,
            "probs": probs
        }
        print(f"  {name:15s}: BalAcc={m_full['balanced_accuracy']*100:.3f}% (95% CI: [{boot_cis['balanced_accuracy_95ci'][0]*100:.3f}%, {boot_cis['balanced_accuracy_95ci'][1]*100:.3f}%]), Acc={m_full['accuracy']*100:.3f}%, Size={art_size_mb} MB, p99={p99_lat} ms")

    # ------------------------------------------------------------------
    # Paired Statistical Tests against Current Model
    # ------------------------------------------------------------------
    print("\n--- Paired Statistical Tests against Current Model ---")
    base_probs = results["Current_Model"]["probs"]
    base_correct = results["Current_Model"]["full_test_metrics"]["correct_mask"]
    base_size = benchmarks["Current_Model"]["artifact_size_bytes"]
    base_p99 = benchmarks["Current_Model"]["latency_p99_ms"]

    candidates = ["P1_Detection", "P2_Edge", "P3_Latency"]
    mcnemar_results = {}
    bootstrap_diffs = {}

    for cand in candidates:
        cand_probs = results[cand]["probs"]
        cand_correct = results[cand]["full_test_metrics"]["correct_mask"]

        mcn = compute_mcnemar_exact(base_correct, cand_correct)
        mcnemar_results[cand] = mcn

        b_diff = compute_paired_bootstrap_diff(y_test, base_probs, cand_probs, n_boot=2000)
        bootstrap_diffs[cand] = b_diff

    # Holm-Bonferroni correction over the 3 candidates
    p_raw = [mcnemar_results[c]["p_value_exact"] for c in candidates]
    sorted_indices = np.argsort(p_raw)
    holm_p = np.zeros(3)
    for rank, idx in enumerate(sorted_indices):
        m = 3 - rank
        holm_p[idx] = min(1.0, p_raw[idx] * m)

    for rank, idx in enumerate(sorted_indices):
        cand = candidates[idx]
        mcnemar_results[cand]["holm_adjusted_p_value"] = float(holm_p[idx])
        print(f"  {cand:15s}: McNemar raw p={p_raw[idx]:.4e}, Holm p={holm_p[idx]:.4e} | BalAcc Diff={bootstrap_diffs[cand]['mean_diff']*100:+.3f}% (95% CI: [{bootstrap_diffs[cand]['ci_95'][0]*100:+.3f}%, {bootstrap_diffs[cand]['ci_95'][1]*100:+.3f}%])")

    # ------------------------------------------------------------------
    # Adoption Criteria Evaluation (Section 4.4, item 3)
    # (i) Test BalAcc improves with Holm p < 0.01 and 95% CI excludes zero
    # (ii) Model artifact size and p99 latency are no more than 10% above current model
    # (iii) Deduplicated-test metrics are within 0.1 point of full-test metrics
    # ------------------------------------------------------------------
    print("\n--- Evaluating Pre-Registered Adoption Criteria ---")
    adoption_eval = {}
    any_adopted = False
    adopted_candidate = None

    for cand in candidates:
        diff_mean = bootstrap_diffs[cand]["mean_diff"]
        diff_ci = bootstrap_diffs[cand]["ci_95"]
        holm_p_val = mcnemar_results[cand]["holm_adjusted_p_value"]

        # Condition (i)
        cond_i = bool(diff_mean > 0 and holm_p_val < 0.01 and diff_ci[0] > 0.0)

        # Condition (ii)
        cand_size = benchmarks[cand]["artifact_size_bytes"]
        cand_p99 = benchmarks[cand]["latency_p99_ms"]
        size_pct = ((cand_size - base_size) / base_size) * 100.0
        lat_pct = ((cand_p99 - base_p99) / base_p99) * 100.0
        cond_ii = bool(size_pct <= 10.0 and lat_pct <= 10.0)

        # Condition (iii)
        full_bacc = results[cand]["full_test_metrics"]["balanced_accuracy"]
        dedup_bacc = results[cand]["deduplicated_test_metrics"]["balanced_accuracy"]
        dedup_diff_pts = abs(full_bacc - dedup_bacc) * 100.0
        cond_iii = bool(dedup_diff_pts <= 0.10)

        passed_all = bool(cond_i and cond_ii and cond_iii)
        if passed_all and not any_adopted:
            any_adopted = True
            adopted_candidate = cand

        adoption_eval[cand] = {
            "condition_i_significance": {
                "passed": cond_i,
                "bal_acc_improvement": round(diff_mean * 100.0, 3),
                "ci_95": [round(diff_ci[0] * 100.0, 3), round(diff_ci[1] * 100.0, 3)],
                "holm_p_value": holm_p_val,
                "rule": "improve with Holm p < 0.01 and 95% CI excluding zero"
            },
            "condition_ii_budget": {
                "passed": cond_ii,
                "size_change_pct": round(size_pct, 2),
                "latency_change_pct": round(lat_pct, 2),
                "rule": "artifact size and p99 latency <= +10% above current model"
            },
            "condition_iii_generalization": {
                "passed": cond_iii,
                "dedup_gap_pts": round(dedup_diff_pts, 3),
                "rule": "deduplicated-test metrics within 0.1 point of full-test metrics"
            },
            "adoption_verdict": "ADOPT" if passed_all else "REJECT"
        }
        print(f"  {cand:15s}: Cond (i)={cond_i} | Cond (ii)={cond_ii} (Size: {size_pct:+.1f}%, Lat: {lat_pct:+.1f}%) | Cond (iii)={cond_iii} (Gap: {dedup_diff_pts:.3f} pts) => Verdict: {adoption_eval[cand]['adoption_verdict']}")

    print(f"\nOverall Adoption Outcome: {'ADOPT CANDIDATE: ' + adopted_candidate if any_adopted else 'NO SIGNIFICANT GAIN (Current Layer 1 Stays)'}")

    # Remove non-serializable elements before JSON dump
    for m in results:
        del results[m]["probs"]
        del results[m]["full_test_metrics"]["correct_mask"]
        del results[m]["deduplicated_test_metrics"]["correct_mask"]

    final_payload = {
        "adoption_outcome": "ADOPT" if any_adopted else "NO_SIGNIFICANT_GAIN",
        "adopted_candidate": adopted_candidate,
        "models_evaluation": results,
        "statistical_tests": {
            "mcnemar": mcnemar_results,
            "paired_bootstrap": bootstrap_diffs
        },
        "adoption_criteria_eval": adoption_eval
    }

    json_path = os.path.join(PHASE2_OUT, "optimization_test_eval.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    print(f"Saved evaluation payload to: {json_path}")

    # ------------------------------------------------------------------
    # Decision Table Markdown
    # ------------------------------------------------------------------
    table_lines = [
        "# Table Decision: Pre-Registered Layer 1 Optimization Evaluation",
        "",
        "This table records the evaluation of the current Layer 1 baseline and candidates P1, P2, and P3 on the test set.",
        "",
        "| Candidate Profile | Model Architecture | Test Balanced Accuracy (95% CI) | Test Accuracy | Benign Recall (Spec) | Attack Recall | Artifact Size | p99 Latency | McNemar Holm p | Paired Diff 95% CI | Cond (i) | Cond (ii) | Cond (iii) | Adoption Verdict |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for name in ["Current_Model", "P1_Detection", "P2_Edge", "P3_Latency"]:
        b = benchmarks[name]
        m = results[name]["full_test_metrics"]
        ci = results[name]["bootstrap_95ci"]["balanced_accuracy_95ci"]
        arch = f"{b['n_trees']} trees, {b['num_leaves']} leaves"

        if name == "Current_Model":
            p_str = "Baseline (N/A)"
            diff_str = "Baseline (N/A)"
            c1, c2, c3 = "PASS (Base)", "PASS (Base)", "PASS (Base)"
            verdict = "CURRENT BASELINE"
        else:
            p_val = mcnemar_results[name]["holm_adjusted_p_value"]
            p_str = f"{p_val:.2e}" if p_val < 0.01 else f"{p_val:.4f}"
            diff_ci = bootstrap_diffs[name]["ci_95"]
            diff_str = f"[{diff_ci[0]*100:+.2f}%, {diff_ci[1]*100:+.2f}%]"
            ev = adoption_eval[name]
            c1 = "PASS" if ev["condition_i_significance"]["passed"] else "FAIL"
            c2 = "PASS" if ev["condition_ii_budget"]["passed"] else "FAIL"
            c3 = "PASS" if ev["condition_iii_generalization"]["passed"] else "FAIL"
            verdict = ev["adoption_verdict"]

        row = (
            f"| {name.replace('_', ' ')} | {arch} | "
            f"{m['balanced_accuracy']*100:.2f}% [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%] | "
            f"{m['accuracy']*100:.2f}% | {m['benign_recall_specificity']*100:.2f}% | {m['attack_recall']*100:.2f}% | "
            f"{b['artifact_size_mb']} MB | {b['latency_p99_ms']:.4f} ms | "
            f"{p_str} | {diff_str} | {c1} | {c2} | {c3} | **{verdict}** |"
        )
        table_lines.append(row)

    table_lines.append("")
    table_lines.append(f"**Final Adoption Status**: {'Candidate ' + adopted_candidate + ' meets all pre-registered criteria.' if any_adopted else 'No candidate satisfies all pre-registered criteria simultaneously. As specified in Section 4.4, the current Layer 1 is retained and the report records: **No significant gain**.'}")
    table_lines.append("")

    table_md_path = os.path.join(PHASE2_OUT, "decision_table.md")
    with open(table_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(table_lines))
    print(f"Saved decision table to: {table_md_path}")


if __name__ == "__main__":
    main()
