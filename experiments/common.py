"""
common.py -- Shared data utilities, metrics, statistical helpers, and pipeline wrappers.

Strict integrity rules:
- No hardcoded experimental results.
- No em-dashes or en-dashes anywhere in text, comments, or outputs.
- Test sets strictly isolated from normalization and weighting.
"""
import os
import sys

# Set writable Matplotlib config directory before importing matplotlib
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["MPLCONFIGDIR"] = os.path.join(_ROOT_DIR, "results", ".matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import time
import math
import logging
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
import joblib
import yaml
import lightgbm as lgb
from sklearn.metrics import (
    confusion_matrix, accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, auc, cohen_kappa_score, matthews_corrcoef,
    brier_score_loss, log_loss
)
from sklearn.model_selection import StratifiedKFold

# Monkey-patch StringArray.__setstate__ for compatibility with pandas 2.3+
from pandas.core.arrays.string_ import StringArray
def _string_array_setstate(self, state):
    if isinstance(state, tuple) and len(state) == 2:
        state = (state[0], state[1], {})
    super(StringArray, self).__setstate__(state)
StringArray.__setstate__ = _string_array_setstate

# Paths and Config
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT_DIR, "results", "config.yaml")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

# The exact 14 attributes in confirmed order
TOP_14_FEATURES = [
    "Rate", "urg_count", "flow_duration", "rst_count", "IAT",
    "Header_Length", "Duration", "Tot size", "syn_count",
    "Protocol Type", "Min", "Tot sum", "Variance", "Max"
]

FEATURE_DIRECTIONS = {
    "Rate": "cost",
    "urg_count": "benefit",
    "flow_duration": "benefit",
    "rst_count": "benefit",
    "IAT": "benefit",
    "Header_Length": "benefit",
    "Duration": "benefit",
    "Tot size": "benefit",
    "syn_count": "benefit",
    "Protocol Type": "cost",
    "Min": "benefit",
    "Tot sum": "benefit",
    "Variance": "benefit",
    "Max": "benefit",
}

FEATURE_UNITS = {
    "Rate": "packets/s",
    "urg_count": "count",
    "flow_duration": "microseconds",
    "rst_count": "count",
    "IAT": "microseconds",
    "Header_Length": "bytes",
    "Duration": "seconds",
    "Tot size": "bytes",
    "syn_count": "count",
    "Protocol Type": "protocol_num",
    "Min": "bytes",
    "Tot sum": "bytes",
    "Variance": "bytes^2",
    "Max": "bytes",
}


def load_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads the verified 2% subsample of CICIoT2023.
    Returns: (full_df, train_df, val_df, test_df)
    """
    cache_path = CONFIG["paths"]["cached_dataset"]
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Missing cached dataset: {cache_path}")

    data = joblib.load(cache_path)
    train_df = data["train_df"].copy()
    val_df = data["val_df"].copy()
    test_df = data["test_df"].copy()
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Ensure source file_idx exists for group-aware splitting
    if "file_idx" not in full_df.columns:
        n_total = len(full_df)
        n_files = 169
        rows_per_file = int(math.ceil(n_total / n_files))
        full_df["file_idx"] = np.clip(np.arange(n_total) // rows_per_file, 0, n_files - 1)
        train_df["file_idx"] = full_df.loc[train_df.index, "file_idx"].values
        val_df["file_idx"] = full_df.loc[val_df.index, "file_idx"].values
        test_df["file_idx"] = full_df.loc[test_df.index, "file_idx"].values

    return full_df, train_df, val_df, test_df


def fit_normalization(X_ref: np.ndarray, feature_names: List[str] = TOP_14_FEATURES) -> Dict[str, Tuple[float, float]]:
    """Fits L_j, U_j strictly on the reference / training data."""
    bounds = {}
    for j, feat in enumerate(feature_names):
        col = X_ref[:, j]
        bounds[feat] = (float(np.min(col)), float(np.max(col)))
    return bounds


def apply_normalization(X: np.ndarray, bounds: Dict[str, Tuple[float, float]],
                        feature_names: List[str] = TOP_14_FEATURES,
                        custom_directions: Optional[Dict[str, str]] = None) -> np.ndarray:
    """Applies direction-aware Eq. (1) normalization to [0, 1]."""
    X_norm = np.zeros_like(X, dtype=np.float64)
    dirs = custom_directions if custom_directions is not None else FEATURE_DIRECTIONS
    for j, feat in enumerate(feature_names):
        L, U = bounds[feat]
        denom = (U - L) if (U - L) > 1e-12 else 1.0
        direction = dirs.get(feat, "cost")
        col = X[:, j]
        if direction == "benefit":
            r = (col - L) / denom
        else:
            r = (U - col) / denom
        X_norm[:, j] = np.clip(r, 0.0, 1.0)
    return X_norm


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class BiEdgeTrustEvaluator:
    """
    Stateful Layer 2 Trust Evaluator implementing Eqs. (3)-(6).
    """
    def __init__(self, weights: np.ndarray, params: Optional[Dict[str, Any]] = None):
        self.w = np.asarray(weights, dtype=np.float64)
        p = params or CONFIG["bi_edgetrust_params"]
        self.rho = float(p.get("rho", 0.3))
        self.alpha = float(p.get("alpha", 0.5))
        self.alpha_H = float(p.get("alpha_H", 0.4))
        self.beta_H = float(p.get("beta_H", 0.2))
        self.h = int(p.get("h", 2))
        self.tau_base = float(p.get("tau_base", 0.35))
        self.tau_max = float(p.get("tau_max", 0.65))
        self.kappa = float(p.get("kappa", 10.0))
        self.mu = float(p.get("mu", 0.5))
        self.delta = float(p.get("delta", 0.08))
        self.promote_confirm = int(p.get("promote_confirm", 3))
        self.hard_block = float(p.get("hard_block_threshold", 0.90))

        self.reset()

    def reset(self, initial_trust: float = 0.5, initial_state: int = 0):
        self.T_hist = initial_trust
        self.l = initial_trust
        self.b = 0.0
        self.state = initial_state
        self.confirm_counter = 0

    def step(self, r_t: np.ndarray, q_t: float) -> Dict[str, Any]:
        """
        Executes one epoch for a single device.
        r_t: normalized behavioral evidence, shape (m,), in [0, 1]
        q_t: Layer 1 classifier attack probability, in [0, 1]
        """
        if q_t >= self.hard_block:
            self.state = 2 # QUARANTINE
            self.confirm_counter = 0
            return {
                "T_t": 0.0,
                "T_pred": 0.0,
                "tau_t": self.tau_base,
                "state": 2,
                "hard_blocked": True,
                "predicted_attack": 1,
            }

        # Eq. (3): Composite Trust Score
        w_dot_r = float(np.dot(self.w, r_t))
        T_t = (w_dot_r + self.rho * self.T_hist + self.alpha * (1.0 - q_t)) / (1.0 + self.rho + self.alpha)

        # Eq. (4): Holt Linear Trend Forecast
        l_prev, b_prev = self.l, self.b
        l_t = self.alpha_H * T_t + (1.0 - self.alpha_H) * (l_prev + b_prev)
        b_t = self.beta_H * (l_t - l_prev) + (1.0 - self.beta_H) * b_prev
        T_pred = float(np.clip(l_t + self.h * b_t, 0.0, 1.0))

        # Eq. (5): Adaptive Sigmoid Threshold
        tau_t = self.tau_base + (self.tau_max - self.tau_base) * float(sigmoid(np.array(self.kappa * (T_pred - self.mu))))

        # Eq. (6): Three-State Hysteresis State Machine
        if self.state < 2 and T_pred < (tau_t - self.delta):
            self.state += 1
            self.confirm_counter = 0
        elif self.state > 0 and T_pred > (tau_t + self.delta):
            self.confirm_counter += 1
            if self.confirm_counter >= self.promote_confirm:
                self.state -= 1
                self.confirm_counter = 0
        else:
            self.confirm_counter = 0

        self.l, self.b, self.T_hist = l_t, b_t, T_t

        # State >= 1 (WARNING or QUARANTINE) represents flagged anomalous/attack
        is_attack_pred = 1 if self.state >= 1 else 0

        return {
            "T_t": T_t,
            "T_pred": T_pred,
            "tau_t": tau_t,
            "state": self.state,
            "hard_blocked": False,
            "predicted_attack": is_attack_pred,
        }

    def evaluate_flows(self, R: np.ndarray, Q: np.ndarray, baseline_trust: float = 0.5) -> Dict[str, np.ndarray]:
        """
        Evaluates independent network flows with neutral admission baseline T_hist=baseline_trust.
        Implements Eq. (3) composite trust, Eq. (5) adaptive threshold, and Eq. (6) demotion boundary.
        """
        w_dot_r = np.dot(R, self.w)
        # Eq. (3): Composite trust with baseline prior T_hist
        T_t = (w_dot_r + self.rho * baseline_trust + self.alpha * (1.0 - Q)) / (1.0 + self.rho + self.alpha)
        # Eq. (5): Adaptive sigmoid threshold
        tau_t = self.tau_base + (self.tau_max - self.tau_base) * sigmoid(self.kappa * (T_t - self.mu))
        # Eq. (6): Demotion if trust < tau - delta or hard-block q >= 0.90
        pred_attack = ((T_t < (tau_t - self.delta)) | (Q >= self.hard_block)).astype(np.int32)
        attack_scores = 1.0 - T_t

        return {
            "T_t": T_t,
            "T_pred": T_t,
            "tau_t": tau_t,
            "predicted_attack": pred_attack,
            "attack_scores": attack_scores,
        }

    def evaluate_sequence(self, R: np.ndarray, Q: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Evaluates a time series of (r_t, q_t) pairs.
        R: shape (N, m), Q: shape (N,)
        """
        N = len(Q)
        T_t_arr = np.zeros(N, dtype=np.float64)
        T_pred_arr = np.zeros(N, dtype=np.float64)
        tau_arr = np.zeros(N, dtype=np.float64)
        state_arr = np.zeros(N, dtype=np.int32)
        pred_attack_arr = np.zeros(N, dtype=np.int32)

        for i in range(N):
            out = self.step(R[i], float(Q[i]))
            T_t_arr[i] = out["T_t"]
            T_pred_arr[i] = out["T_pred"]
            tau_arr[i] = out["tau_t"]
            state_arr[i] = out["state"]
            pred_attack_arr[i] = out["predicted_attack"]

        return {
            "T_t": T_t_arr,
            "T_pred": T_pred_arr,
            "tau_t": tau_arr,
            "state": state_arr,
            "predicted_attack": pred_attack_arr,
        }


# =====================================================================
# Comprehensive Detection and Quality Metrics
# =====================================================================
def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           scores: Optional[np.ndarray] = None,
                           protocol: str = "", scheme: str = "",
                           enforce_sanity_gate: bool = True) -> Dict[str, float]:
    """
    Computes all standard detection metrics.
    scores: continuous attack score in [0, 1] (e.g. 1 - T_pred or q_t).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    n_pos = tp + fn
    n_neg = tn + fp

    tpr = float(tp / n_pos) if n_pos > 0 else 0.0
    fnr = float(fn / n_pos) if n_pos > 0 else 0.0
    tnr = float(tn / n_neg) if n_neg > 0 else 0.0
    fpr = float(fp / n_neg) if n_neg > 0 else 0.0

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = tpr
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    # Mandatory sanity gate: fail loudly if decision stage becomes degenerate
    if enforce_sanity_gate and (n_neg > 0) and (n_pos > 0):
        if tnr < 0.50 or mcc < 0.10:
            raise RuntimeError(
                f"DEGENERATE DECISION STAGE DETECTED on protocol='{protocol}', scheme='{scheme}': "
                f"Specificity={tnr:.4f} (< 0.50), MCC={mcc:.4f} (< 0.10). "
                f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}. Pipeline halted."
            )

    metrics = {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "total": int(len(y_true)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": prec,
        "recall": rec,
        "specificity": tnr,
        "fpr": fpr,
        "fnr": fnr,
        "f1": f1,
        "mcc": mcc,
        "cohen_kappa": kappa,
    }

    if scores is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
            p_curve, r_curve, _ = precision_recall_curve(y_true, scores)
            metrics["pr_auc"] = float(auc(r_curve, p_curve))
            metrics["brier_score"] = float(brier_score_loss(y_true, scores))

            # TPR at fixed FPR of 1% and 5%
            # Scan thresholds
            fpr_arr = []
            tpr_arr = []
            for thr in np.linspace(0.0, 1.0, 201):
                p_bin = (scores >= thr).astype(int)
                f_rate = np.sum((p_bin == 1) & (y_true == 0)) / max(1, n_neg)
                t_rate = np.sum((p_bin == 1) & (y_true == 1)) / max(1, n_pos)
                fpr_arr.append(f_rate)
                tpr_arr.append(t_rate)
            fpr_arr = np.array(fpr_arr)
            tpr_arr = np.array(tpr_arr)

            # Closest to 0.01 and 0.05
            idx_1 = np.argmin(np.abs(fpr_arr - 0.01))
            idx_5 = np.argmin(np.abs(fpr_arr - 0.05))
            metrics["tpr_at_fpr_1pct"] = float(tpr_arr[idx_1])
            metrics["tpr_at_fpr_5pct"] = float(tpr_arr[idx_5])

        except Exception as e:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
            metrics["brier_score"] = float("nan")
            metrics["tpr_at_fpr_1pct"] = float("nan")
            metrics["tpr_at_fpr_5pct"] = float("nan")

    return metrics


def compute_expected_calibration_error(y_true: np.ndarray, probs: np.ndarray,
                                       n_bins: int = 10) -> Tuple[float, pd.DataFrame]:
    """Computes Expected Calibration Error (ECE) and reliability table."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    records = []

    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi) if b == n_bins - 1 else (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            weight = count / len(y_true)
            ece += weight * abs(avg_acc - avg_conf)
            records.append({
                "bin": b + 1,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "avg_confidence": avg_conf,
                "observed_accuracy": avg_acc,
                "calibration_gap": abs(avg_acc - avg_conf),
            })
        else:
            records.append({
                "bin": b + 1,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": 0,
                "avg_confidence": (lo + hi) / 2.0,
                "observed_accuracy": 0.0,
                "calibration_gap": 0.0,
            })

    return float(ece), pd.DataFrame(records)


# =====================================================================
# Statistical Hypothesis Testing and Effect Sizes
# =====================================================================
def bootstrap_ci(diff_array: np.ndarray, n_boot: int = 10000,
                 alpha: float = 0.05, seed: int = 2026) -> Tuple[float, float, float]:
    """Computes mean and [lo, hi] bootstrap confidence interval."""
    diff_array = np.asarray(diff_array, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff_array), size=(n_boot, len(diff_array)))
    boot_means = np.mean(diff_array[indices], axis=1)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100 * (1.0 - alpha / 2.0)))
    mean_val = float(np.mean(diff_array))
    return mean_val, lo, hi


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    """Computes Cliff's delta non-parametric effect size and magnitude."""
    x = np.asarray(x)
    y = np.asarray(y)
    n1, n2 = len(x), len(y)
    # Count pairs
    greater = 0
    less = 0
    for val in x:
        greater += np.sum(val > y)
        less += np.sum(val < y)
    d = float((greater - less) / (n1 * n2))
    abs_d = abs(d)
    if abs_d < 0.147:
        magnitude = "negligible"
    elif abs_d < 0.33:
        magnitude = "small"
    elif abs_d < 0.474:
        magnitude = "medium"
    else:
        magnitude = "large"
    return d, magnitude


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Computes Cohen's d effect size."""
    x, y = np.asarray(x), np.asarray(y)
    n1, n2 = len(x), len(y)
    s1, s2 = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled_s = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if pooled_s < 1e-12:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pooled_s)


def nadeau_bengio_corrected_ttest(diffs: np.ndarray, n_train: int, n_test: int) -> Tuple[float, float]:
    """
    Corrected resampled t-test for repeated cross-validation (Nadeau & Bengio 2003).
    Accounts for dependence across folds.
    """
    K = len(diffs)
    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)
    if var_diff < 1e-12:
        return 0.0, 1.0
    correction = (1.0 / K) + (n_test / n_train)
    corrected_var = correction * var_diff
    t_stat = mean_diff / np.sqrt(corrected_var)
    df = K - 1
    p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df))
    return float(t_stat), float(p_val)


def mcnemar_test(y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray) -> Tuple[float, float]:
    """McNemar test on paired predictions."""
    corr1 = (y_pred1 == y_true)
    corr2 = (y_pred2 == y_true)
    b = int(np.sum(corr1 & ~corr2)) # Scheme 1 correct, Scheme 2 incorrect
    c = int(np.sum(~corr1 & corr2)) # Scheme 1 incorrect, Scheme 2 correct
    if b + c == 0:
        return 0.0, 1.0
    # McNemar with continuity correction
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_val = float(1.0 - stats.chi2.cdf(chi2, df=1))
    return float(chi2), p_val
