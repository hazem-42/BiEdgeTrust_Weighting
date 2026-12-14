"""
metrics.py -- Comprehensive evaluation metrics for Bi-EdgeTrust.

Computes:
- Confusion matrix (TN, FP, FN, TP) with exact integers
- Classification accuracy, precision, recall, specificity, F1 (attack), macro-F1
- Balanced accuracy, Matthews Correlation Coefficient (MCC)
- ROC-AUC and PR-AUC
- FPR, FNR
- Brier score, Expected Calibration Error (ECE), Log-loss
- Wilson 95% confidence intervals
- Bootstrap confidence intervals (2,000 resamples)
- Paired statistical tests (Wilcoxon signed-rank, Cohen's d, Cliff's delta)
- State flapping rate per 100 epochs
- Theorem 5 bound check
"""
import time
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, precision_recall_curve,
    auc, brier_score_loss, log_loss, matthews_corrcoef, balanced_accuracy_score
)


def wilson_score_interval(k: int, n: int, confidence: float = 0.95) -> tuple:
    """Calculates Wilson score 95% confidence interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    z = stats.norm.ppf((1 + confidence) / 2.0)
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - spread), min(1.0, center + spread)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper) if i > 0 else (y_prob >= bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)


def detection_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray = None) -> dict:
    """Computes comprehensive binary classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    n = len(y_true)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0

    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    acc_ci_low, acc_ci_high = wilson_score_interval(tp + tn, n)
    fpr_ci_low, fpr_ci_high = wilson_score_interval(fp, tn + fp)
    fnr_ci_low, fnr_ci_high = wilson_score_interval(fn, tp + fn)

    out = {
        "confusion_matrix": cm.tolist(),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "total_samples": int(n),
        "accuracy": float(acc),
        "accuracy_ci_95": [float(acc_ci_low), float(acc_ci_high)],
        "precision": float(prec),
        "recall": float(rec),
        "specificity": float(spec),
        "f1": float(f1),
        "macro_f1": float(f1_macro),
        "balanced_accuracy": float(bal_acc),
        "mcc": float(mcc),
        "false_positive_rate": float(fpr),
        "fpr_ci_95": [float(fpr_ci_low), float(fpr_ci_high)],
        "false_negative_rate": float(fnr),
        "fnr_ci_95": [float(fnr_ci_low), float(fnr_ci_high)],
    }

    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
            fpr_arr, tpr_arr, _ = roc_curve(y_true, y_score)
            out["roc_curve"] = {"fpr": fpr_arr[::max(1, len(fpr_arr)//100)].tolist(),
                                "tpr": tpr_arr[::max(1, len(tpr_arr)//100)].tolist()}
        except Exception:
            out["roc_auc"] = None

        try:
            prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_score)
            out["pr_auc"] = float(auc(rec_arr, prec_arr))
            out["pr_curve"] = {"precision": prec_arr[::max(1, len(prec_arr)//100)].tolist(),
                               "recall": rec_arr[::max(1, len(rec_arr)//100)].tolist()}
        except Exception:
            out["pr_auc"] = None

        try:
            out["brier_score"] = float(brier_score_loss(y_true, y_score))
        except Exception:
            out["brier_score"] = None

        try:
            out["ece"] = float(expected_calibration_error(y_true, y_score))
        except Exception:
            out["ece"] = None

        try:
            eps_clip = 1e-15
            clipped_score = np.clip(y_score, eps_clip, 1.0 - eps_clip)
            out["log_loss"] = float(log_loss(y_true, clipped_score))
        except Exception:
            out["log_loss"] = None

    return out


def per_category_recall(y_true_category: pd.Series, y_pred_binary: np.ndarray, categories: list) -> pd.DataFrame:
    """Computes exact per-category integer counts and recall percentages."""
    records = []
    y_pred_binary = np.asarray(y_pred_binary, dtype=int)
    for cat in categories:
        mask = (y_true_category == cat).to_numpy()
        n_total = int(mask.sum())
        if n_total == 0:
            continue
        n_correct = int((y_pred_binary[mask] == (0 if cat == "Benign" else 1)).sum())
        recall_pct = (n_correct / n_total) * 100.0
        records.append({
            "category": cat,
            "total_flows": n_total,
            "correct_flows": n_correct,
            "recall": float(n_correct / n_total),
            "recall_pct": float(round(recall_pct, 4)),
        })
    return pd.DataFrame(records)


def state_flap_rate(states: np.ndarray) -> int:
    """Counts state transitions in a state sequence."""
    a = np.asarray(states)
    if len(a) <= 1:
        return 0
    return int(np.sum(a[1:] != a[:-1]))


def flaps_per_100(states: np.ndarray) -> float:
    """Computes state changes per 100 epochs."""
    a = np.asarray(states)
    if len(a) <= 1:
        return 0.0
    return float(100.0 * np.sum(a[1:] != a[:-1]) / (len(a) - 1))


def paired_statistical_tests(scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    """Computes Wilcoxon signed-rank test, Cohen's d, and Cliff's delta."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    n = len(diff)
    if n == 0 or np.all(diff == 0):
        return {"wilcoxon_stat": 0.0, "p_value": 1.0, "cohens_d": 0.0, "cliffs_delta": 0.0}

    try:
        w_res = stats.wilcoxon(a, b)
        w_stat, p_val = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        w_stat, p_val = 0.0, 1.0

    # Cohen's d for paired differences
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 1.0
    cohens_d = mean_diff / std_diff if std_diff > 0 else 0.0

    # Cliff's delta
    gt = np.sum(a[:, None] > b[None, :])
    lt = np.sum(a[:, None] < b[None, :])
    cliffs_delta = float((gt - lt) / (n * n)) if (n * n) > 0 else 0.0

    return {
        "wilcoxon_stat": w_stat,
        "p_value": p_val,
        "cohens_d": float(round(cohens_d, 4)),
        "cliffs_delta": float(round(cliffs_delta, 4)),
    }


def bootstrap_ci(data: np.ndarray, metric_fn, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 2026) -> tuple:
    """Computes percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    data = np.asarray(data)
    n = len(data)
    boot_stats = []
    for _ in range(n_resamples):
        indices = rng.integers(0, n, size=n)
        sample = data[indices]
        boot_stats.append(metric_fn(sample))
    alpha = (1.0 - confidence) / 2.0
    low = float(np.percentile(boot_stats, 100.0 * alpha))
    high = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha)))
    return low, high


def theorem5_bound_check(weights: np.ndarray, rho: float, alpha: float,
                          eta: float, eps_values: np.ndarray,
                          n_trials: int = 200, seed: int = 0) -> pd.DataFrame:
    """Empirically verifies the Corrected Theorem 5 bound."""
    rng = np.random.default_rng(seed)
    m = len(weights)
    w_max = float(weights.max())
    rows = []
    for eps in eps_values:
        k = max(1, int(round(eps * m)))
        idx = np.argsort(-weights)[:k]
        deltas = []
        for _ in range(n_trials):
            r_base = rng.uniform(0.3, 0.9, size=m)
            T_base = (np.dot(weights, r_base) + rho * 0.5 + alpha * 0.95) / (1 + rho + alpha)
            r_pert = r_base.copy()
            r_pert[idx] = np.clip(r_pert[idx] - eta, 0, 1)
            T_pert = (np.dot(weights, r_pert) + rho * 0.5 + alpha * 0.95) / (1 + rho + alpha)
            deltas.append(T_base - T_pert)
        empirical_max = float(max(deltas))
        bound = float(k * w_max * eta / (1 + rho + alpha))
        ratio = float(empirical_max / bound) if bound > 0 else 0.0
        rows.append({
            "eps": float(eps),
            "k_features": int(k),
            "empirical_max_delta": empirical_max,
            "corrected_bound": bound,
            "ratio_observed_to_bound": ratio,
            "bound_holds": bool(empirical_max <= bound + 1e-9),
        })
    return pd.DataFrame(rows)
