"""
scenarios.py -- Stateful comparators (S0 to S7), ablations, and real-data session families (A, B, C).

Stateful Comparators:
  S0: Stateless LightGBM verdict per epoch (no temporal memory)
  S1: Eq. (3) score + static 0.5 threshold (no forecast, no hysteresis)
  S2: LightGBM probability smoothed by EMA + static threshold + hysteresis + 3-epoch confirmation
  S3: Eq. (3) score + Holt forecast + static threshold + hysteresis (no sigmoid)
  S4: Eq. (3) score + adaptive sigmoid threshold + hysteresis (no Holt)
  S5: Full Bi-EdgeTrust (Eqs. 3-6)
  S6: ART-style fusion rule (threshold on credibility and asset criticality)
  S7: ART mechanism proxy (fast-drop / slow-rise + tolerance margin)

Session Families (built from real held-out CICIoT2023 flows):
  Family A: Benign-dominated (>= 90% benign epochs with injected attack segments)
  Family B: Attack-onset (benign prefix then persistent attack, measuring isolation delay)
  Family C: On-off alternating attack/benign epochs (half-periods 1, 2, 3, 4, 6, 8)
"""
import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from trust_engine import BiEdgeTrustEngine, sigmoid
from art_proxy import ARTProxy
import metrics as M


# ----------------------------------------------------------------------
# Stateful Comparators Implementations
# ----------------------------------------------------------------------
class S0_Stateless:
    """S0: Stateless LightGBM (memoryless). Verdict based purely on current q_t >= 0.5."""
    def __init__(self, thr=0.5):
        self.thr = thr
        self.s = 0
    def step(self, r_t, q_t):
        self.s = 2 if q_t >= 0.90 else (1 if q_t >= self.thr else 0)
        return self.s


class S1_StaticTrust:
    """S1: Eq. (3) score, static 0.5 threshold, no forecast, no hysteresis."""
    def __init__(self, weights, rho=0.3, alpha=0.5, thr=0.5):
        self.w = weights
        self.rho = rho
        self.alpha = alpha
        self.thr = thr
        self.Th = 0.5
        self.s = 0
    def step(self, r_t, q_t):
        if q_t >= 0.90:
            self.s = 2
            return self.s
        w_r = float(np.dot(self.w, r_t)) if np.ndim(r_t) > 0 else float(r_t)
        T = (w_r + self.rho * self.Th + self.alpha * (1 - q_t)) / (1 + self.rho + self.alpha)
        self.Th = T
        self.s = 2 if T < 0.35 else (1 if T < self.thr else 0)
        return self.s


class S2_EMAHysteresis:
    """
    S2: Simple EMA smoothing on LightGBM score (1 - q_t) with static 0.5 threshold,
    hysteresis delta=0.08, and 3-epoch promotion confirmation rule.
    Direct competitor to test what Holt + sigmoid threshold add over simple smoothed hysteresis.
    """
    def __init__(self, gamma=0.3, thr=0.5, delta=0.08, confirm=3):
        self.gamma = gamma
        self.thr = thr
        self.delta = delta
        self.confirm = confirm
        self.ema = 0.5
        self.s = 0
        self.c = 0
    def step(self, r_t, q_t):
        if q_t >= 0.90:
            self.s = 2
            self.c = 0
            return self.s
        score = 1.0 - q_t
        self.ema = self.gamma * score + (1.0 - self.gamma) * self.ema
        if self.s < 2 and self.ema < (self.thr - self.delta):
            self.s += 1
            self.c = 0
        elif self.s > 0 and self.ema > (self.thr + self.delta):
            self.c += 1
            if self.c >= self.confirm:
                self.s -= 1
                self.c = 0
        else:
            self.c = 0
        return self.s


class S3_HoltStaticHysteresis:
    """S3: Eq. (3) + Holt forecast + static 0.5 threshold + hysteresis delta=0.08 (no sigmoid)."""
    def __init__(self, weights, params=C.PARAMS):
        self.engine = BiEdgeTrustEngine(weights, params)
        self.engine.p = C.BiEdgeTrustParams(**{**params.__dict__})
    def step(self, r_t, q_t):
        p = self.engine.p
        if q_t >= p.hard_block_threshold:
            self.engine.s = 2
            self.engine.c = 0
            return 2
        w_r = float(np.dot(self.engine.w, r_t)) if np.ndim(r_t) > 0 else float(r_t)
        T_t = (w_r + p.rho * self.engine.T_hist + p.alpha * (1 - q_t)) / (1 + p.rho + p.alpha)
        l_prev, b_prev = self.engine.l, self.engine.b
        l_t = p.alpha_H * T_t + (1 - p.alpha_H) * (l_prev + b_prev)
        b_t = p.beta_H * (l_t - l_prev) + (1 - p.beta_H) * b_prev
        T_pred = float(np.clip(l_t + p.h * b_t, 0.0, 1.0))
        tau_t = 0.50  # Static threshold
        if self.engine.s < 2 and T_pred < (tau_t - p.delta):
            self.engine.s += 1
            self.engine.c = 0
        elif self.engine.s > 0 and T_pred > (tau_t + p.delta):
            self.engine.c += 1
            if self.engine.c >= p.promote_confirm:
                self.engine.s -= 1
                self.engine.c = 0
        else:
            self.engine.c = 0
        self.engine.l, self.engine.b, self.engine.T_hist = l_t, b_t, T_t
        return self.engine.s


class S4_SigmoidNoHolt:
    """S4: Eq. (3) + adaptive sigmoid threshold + hysteresis delta=0.08 (no Holt forecast)."""
    def __init__(self, weights, params=C.PARAMS):
        self.engine = BiEdgeTrustEngine(weights, params)
        self.engine.p = C.BiEdgeTrustParams(**{**params.__dict__})
    def step(self, r_t, q_t):
        p = self.engine.p
        if q_t >= p.hard_block_threshold:
            self.engine.s = 2
            self.engine.c = 0
            return 2
        w_r = float(np.dot(self.engine.w, r_t)) if np.ndim(r_t) > 0 else float(r_t)
        T_t = (w_r + p.rho * self.engine.T_hist + p.alpha * (1 - q_t)) / (1 + p.rho + p.alpha)
        # Directly use T_t in sigmoid threshold (no Holt forecast)
        tau_t = p.tau_base + (p.tau_max - p.tau_base) * sigmoid(p.kappa * (T_t - p.mu))
        if self.engine.s < 2 and T_t < (tau_t - p.delta):
            self.engine.s += 1
            self.engine.c = 0
        elif self.engine.s > 0 and T_t > (tau_t + p.delta):
            self.engine.c += 1
            if self.engine.c >= p.promote_confirm:
                self.engine.s -= 1
                self.engine.c = 0
        else:
            self.engine.c = 0
        self.engine.T_hist = T_t
        return self.engine.s


class S5_FullBiEdgeTrust:
    """S5: Full proposed Bi-EdgeTrust pipeline (Eqs. 3-6)."""
    def __init__(self, weights, params=C.PARAMS):
        self.engine = BiEdgeTrustEngine(weights, params)
    def step(self, r_t, q_t):
        out = self.engine.step(r_t, q_t)
        return out["state"]


class S6_ARTStyleRule:
    """S6: ART-style fusion rule (thresholding on credibility and asset criticality)."""
    def __init__(self, asset=0.85, trig=0.15, thr=0.50):
        self.asset = asset
        self.trig = trig
        self.thr = thr
        self.last_r = 0.5
        self.wb = 0.5
        self.wa = 0.5
        self.s = 0
        self.updates = 0
    def step(self, r_t, q_t):
        R = 1.0 - q_t  # Credibility: high = benign
        diff = abs(R - self.last_r)
        if diff > self.trig:
            self.updates += 1
            self.last_r = R
            if R < 0.40:
                self.wb, self.wa = 0.70, 0.30
            else:
                self.wb, self.wa = 0.50, 0.50
        T = self.wb * R + self.wa * self.asset
        self.s = 0 if T >= self.thr else 2
        return self.s


class S7_ARTMechanismProxy:
    """S7: Tuned ART Mechanism Proxy based on Wang et al. (2026)."""
    def __init__(self, m=14, V=0.5, tol=0.06, fast=0.9, slow=0.12, iso=0.30, weights=None):
        self.proxy = ARTProxy(m=m, delta_tol=tol, gamma_base=0.12, fast_drop_gain=fast,
                              slow_rise_gain=slow, weights=weights)
        self.dev = self.proxy.new_device(V_s=V)
        self.V = V
        self.ref_window = []
    def step(self, r_t, q_t):
        self.ref_window.append(r_t)
        deviation = float(q_t)  # threat deviation
        T_t, iso = self.proxy.step(self.dev, r_t, deviation, self.V, self.ref_window)
        return 2 if iso else (1 if T_t < 0.50 else 0)


# ----------------------------------------------------------------------
# Session Families Construction from Real Held-Out Flows
# ----------------------------------------------------------------------
def build_session_families(test_df: pd.DataFrame, feature_cols: list,
                           bounds: dict, n_sessions: int = 200,
                           seed: int = C.MASTER_SEED) -> Dict[str, list]:
    """
    Constructs real-flow session families:
      Family A: Benign-dominated (>= 90% benign epochs with injected attack bursts)
      Family B: Attack-onset (20 benign epochs followed by sustained attack)
      Family C: On-off alternating attacks with half-periods 1, 2, 3, 4, 6, 8
    """
    from data_pipeline import apply_normalization
    rng = np.random.default_rng(seed)

    # Separate benign and attack flows
    benign_df = test_df[test_df["binary_label"] == 0].reset_index(drop=True)
    attack_df = test_df[test_df["binary_label"] == 1].reset_index(drop=True)

    families = {"A": [], "B": [], "C": []}

    # Family A: Benign-dominated (length = 100 epochs, burst of 5-15 attack epochs)
    for s_idx in range(n_sessions):
        sess_len = 100
        burst_len = rng.integers(5, 16)
        burst_start = rng.integers(20, sess_len - burst_len - 10)

        # Draw benign and attack flow blocks
        b_idx = rng.integers(0, len(benign_df) - sess_len)
        a_idx = rng.integers(0, len(attack_df) - burst_len)

        b_rows = benign_df.iloc[b_idx:b_idx + sess_len].copy().reset_index(drop=True)
        a_rows = attack_df.iloc[a_idx:a_idx + burst_len].copy().reset_index(drop=True)

        rows = b_rows.copy()
        rows.iloc[burst_start:burst_start + burst_len] = a_rows.values
        rows["binary_label"] = b_rows["binary_label"].values
        rows.loc[burst_start:burst_start + burst_len - 1, "binary_label"] = 1

        families["A"].append({
            "session_id": f"A_{s_idx}",
            "rows": rows,
            "attack_onset": burst_start,
            "attack_end": burst_start + burst_len,
        })

    # Family B: Attack-onset (length = 80 epochs: 20 benign prefix, 60 sustained attack)
    for s_idx in range(n_sessions):
        prefix_len = 20
        attack_len = 60
        b_idx = rng.integers(0, len(benign_df) - prefix_len)
        a_idx = rng.integers(0, len(attack_df) - attack_len)

        b_rows = benign_df.iloc[b_idx:b_idx + prefix_len].copy()
        a_rows = attack_df.iloc[a_idx:a_idx + attack_len].copy()

        rows = pd.concat([b_rows, a_rows], ignore_index=True)
        families["B"].append({
            "session_id": f"B_{s_idx}",
            "rows": rows,
            "attack_onset": prefix_len,
            "attack_end": len(rows),
        })

    # Family C: On-off alternating epochs (half-periods 1, 2, 3, 4, 6, 8; length = 120 epochs)
    for s_idx in range(n_sessions):
        k = rng.choice([1, 2, 3, 4, 6, 8])
        sess_len = 120
        rows_list = []
        labels_list = []
        for ep in range(sess_len):
            is_attack = bool((ep // k) % 2 == 1 and ep >= 10)
            if is_attack:
                a_sample = attack_df.iloc[[rng.integers(0, len(attack_df))]]
                rows_list.append(a_sample)
                labels_list.append(1)
            else:
                b_sample = benign_df.iloc[[rng.integers(0, len(benign_df))]]
                rows_list.append(b_sample)
                labels_list.append(0)

        rows = pd.concat(rows_list, ignore_index=True)
        rows["binary_label"] = labels_list
        families["C"].append({
            "session_id": f"C_{s_idx}",
            "rows": rows,
            "half_period": k,
        })

    return families


def evaluate_comparators_on_sessions(sessions: list, lgb_model, feature_cols: list,
                                     weights: np.ndarray, bounds: dict) -> Dict[str, dict]:
    """Evaluates S0 to S7 on a list of sessions."""
    from data_pipeline import apply_normalization
    m = len(weights)

    comparator_names = ["S0_Stateless", "S1_StaticTrust", "S2_EMAHysteresis",
                        "S3_HoltStatic", "S4_SigmoidNoHolt", "S5_BiEdgeTrust",
                        "S6_ARTStyleRule", "S7_ARTProxy"]

    comp_results = {name: {"accuracy": [], "flaps": [], "delay": [], "collateral": [], "miss": []}
                    for name in comparator_names}

    for sess in sessions:
        rows = sess["rows"]
        y_true = rows["binary_label"].to_numpy()
        r_df = apply_normalization(rows, feature_cols, bounds)
        R = r_df[feature_cols].to_numpy()
        Q = lgb_model.predict_proba(rows[feature_cols])[:, 1]
        n_epochs = len(y_true)

        # Initialize engines
        engines = {
            "S0_Stateless": S0_Stateless(),
            "S1_StaticTrust": S1_StaticTrust(weights),
            "S2_EMAHysteresis": S2_EMAHysteresis(),
            "S3_HoltStatic": S3_HoltStaticHysteresis(weights),
            "S4_SigmoidNoHolt": S4_SigmoidNoHolt(weights),
            "S5_BiEdgeTrust": S5_FullBiEdgeTrust(weights),
            "S6_ARTStyleRule": S6_ARTStyleRule(),
            "S7_ARTProxy": S7_ARTMechanismProxy(m=m, weights=weights),
        }

        # Step through epochs
        for name, eng in engines.items():
            states = []
            for t in range(n_epochs):
                s = eng.step(R[t], Q[t])
                states.append(s)
            states = np.array(states)

            # Accuracy (state >= 1 treated as attack detection)
            preds = (states >= 1).astype(int)
            acc = float(np.mean(preds == y_true))
            flaps = float(M.flaps_per_100(states))

            # Collateral on benign epochs (benign epochs restricted)
            benign_mask = (y_true == 0)
            collateral = float(np.mean(preds[benign_mask])) if benign_mask.sum() > 0 else 0.0

            # Miss on attack epochs (attack epochs left permit)
            attack_mask = (y_true == 1)
            miss = float(np.mean(preds[attack_mask] == 0)) if attack_mask.sum() > 0 else 0.0

            # Delay to isolation (if attack_onset specified in session)
            delay = 0.0
            if "attack_onset" in sess:
                onset = sess["attack_onset"]
                first_iso = next((i - onset for i in range(onset, n_epochs) if states[i] >= 1), n_epochs - onset)
                delay = float(first_iso)

            comp_results[name]["accuracy"].append(acc)
            comp_results[name]["flaps"].append(flaps)
            comp_results[name]["delay"].append(delay)
            comp_results[name]["collateral"].append(collateral)
            comp_results[name]["miss"].append(miss)

    # Summarize mean and SD
    summary = {}
    for name in comparator_names:
        summary[name] = {
            "accuracy_mean": float(np.mean(comp_results[name]["accuracy"])),
            "accuracy_sd": float(np.std(comp_results[name]["accuracy"])),
            "flaps_mean": float(np.mean(comp_results[name]["flaps"])),
            "flaps_sd": float(np.std(comp_results[name]["flaps"])),
            "delay_median": float(np.median(comp_results[name]["delay"])),
            "delay_iqr": float(np.percentile(comp_results[name]["delay"], 75) - np.percentile(comp_results[name]["delay"], 25)),
            "collateral_mean": float(np.mean(comp_results[name]["collateral"])),
            "miss_mean": float(np.mean(comp_results[name]["miss"])),
            "raw_scores": comp_results[name],
        }
    return summary


def run_full_ablation(sessions: list, lgb_model, feature_cols: list,
                      weights: np.ndarray, bounds: dict) -> List[dict]:
    """Runs full component ablation on session data."""
    from data_pipeline import apply_normalization
    m = len(weights)
    equal_w = np.full(m, 1.0 / m)

    ablation_cfgs = {
        "Full Bi-EdgeTrust (S5)": dict(weights=weights, delta=0.08, holt=True, adaptive=True, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "Uniform weights (no entropy)": dict(weights=equal_w, delta=0.08, holt=True, adaptive=True, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "No Holt forecasting": dict(weights=weights, delta=0.08, holt=False, adaptive=True, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "Static threshold (no sigmoid)": dict(weights=weights, delta=0.08, holt=True, adaptive=False, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "No hysteresis (delta = 0)": dict(weights=weights, delta=0.0, holt=True, adaptive=True, confirm=3, rho=0.3, alpha=0.5, hard=0.90),
        "No promotion confirm (c = 1)": dict(weights=weights, delta=0.08, holt=True, adaptive=True, confirm=1, rho=0.3, alpha=0.5, hard=0.90),
        "No history (rho = 0)": dict(weights=weights, delta=0.08, holt=True, adaptive=True, confirm=3, rho=0.0, alpha=0.5, hard=0.90),
        "No classifier (alpha = 0)": dict(weights=weights, delta=0.08, holt=True, adaptive=True, confirm=3, rho=0.3, alpha=0.0, hard=0.90),
        "Hard block disabled (q_t < 1.0)": dict(weights=weights, delta=0.08, holt=True, adaptive=True, confirm=3, rho=0.3, alpha=0.5, hard=1.01),
    }

    out_records = []
    for cfg_name, cfg in ablation_cfgs.items():
        accs, flaps_list, delays, collaterals, misses = [], [], [], [], []
        p = C.BiEdgeTrustParams(
            rho=cfg["rho"], alpha=cfg["alpha"], delta=cfg["delta"],
            promote_confirm=cfg["confirm"], hard_block_threshold=cfg["hard"]
        )

        for sess in sessions:
            rows = sess["rows"]
            y_true = rows["binary_label"].to_numpy()
            r_df = apply_normalization(rows, feature_cols, bounds)
            R = r_df[feature_cols].to_numpy()
            Q = lgb_model.predict_proba(rows[feature_cols])[:, 1]
            n_epochs = len(y_true)

            eng = BiEdgeTrustEngine(cfg["weights"], p)
            states = []
            for t in range(n_epochs):
                r_t, q_t = R[t], Q[t]
                if q_t >= p.hard_block_threshold:
                    eng.s = 2
                    eng.c = 0
                else:
                    w_r = float(np.dot(cfg["weights"], r_t)) if np.ndim(r_t) > 0 else float(r_t)
                    T_t = (w_r + p.rho * eng.T_hist + p.alpha * (1 - q_t)) / (1 + p.rho + p.alpha)
                    if cfg["holt"]:
                        l_prev, b_prev = eng.l, eng.b
                        l_t = p.alpha_H * T_t + (1 - p.alpha_H) * (l_prev + b_prev)
                        b_t = p.beta_H * (l_t - l_prev) + (1 - p.beta_H) * b_prev
                        T_pred = float(np.clip(l_t + p.h * b_t, 0.0, 1.0))
                        eng.l, eng.b = l_t, b_t
                    else:
                        T_pred = T_t

                    tau_t = p.tau_base + (p.tau_max - p.tau_base) * sigmoid(p.kappa * (T_pred - p.mu)) if cfg["adaptive"] else 0.50

                    if eng.s < 2 and T_pred < (tau_t - p.delta):
                        eng.s += 1
                        eng.c = 0
                    elif eng.s > 0 and T_pred > (tau_t + p.delta):
                        eng.c += 1
                        if eng.c >= p.promote_confirm:
                            eng.s -= 1
                            eng.c = 0
                    else:
                        eng.c = 0
                    eng.T_hist = T_t
                states.append(eng.s)

            states = np.array(states)
            preds = (states >= 1).astype(int)
            accs.append(float(np.mean(preds == y_true)))
            flaps_list.append(float(M.flaps_per_100(states)))

            b_mask = (y_true == 0)
            collaterals.append(float(np.mean(preds[b_mask])) if b_mask.sum() > 0 else 0.0)
            a_mask = (y_true == 1)
            misses.append(float(np.mean(preds[a_mask] == 0)) if a_mask.sum() > 0 else 0.0)

            if "attack_onset" in sess:
                onset = sess["attack_onset"]
                first_iso = next((i - onset for i in range(onset, n_epochs) if states[i] >= 1), n_epochs - onset)
                delays.append(float(first_iso))
            else:
                delays.append(0.0)

        out_records.append({
            "configuration": cfg_name,
            "state_accuracy": float(np.mean(accs)),
            "state_accuracy_sd": float(np.std(accs)),
            "flaps_per_100": float(np.mean(flaps_list)),
            "flaps_per_100_sd": float(np.std(flaps_list)),
            "detection_delay_median": float(np.median(delays)),
            "collateral_restricted_pct": float(np.mean(collaterals) * 100.0),
            "attack_permit_miss_pct": float(np.mean(misses) * 100.0),
        })

    return out_records
