"""
trust_engine.py -- Bi-EdgeTrust Layer 1 (LightGBM) wrapper and Layer 2 trust engine.

Layer 2 implements Eqs. (3)-(6):
  Eq. (3): Bounded composite score T_t
  Eq. (4): Holt linear trend forecast T_pred
  Eq. (5): Adaptive sigmoid threshold tau_t
  Eq. (6): Three-state hysteresis (TRUSTED, WARNING, QUARANTINE) with single delta=0.08
           and 3-epoch promotion-confirmation rule (c >= 3).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train_layer1(X_train: pd.DataFrame, y_train: pd.Series,
                  X_val: pd.DataFrame, y_val: pd.Series,
                  seed: int = C.RANDOM_SEED) -> lgb.LGBMClassifier:
    """Trains the operational Layer 1 LightGBM model on the 14 selected features."""
    model = lgb.LGBMClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        random_state=seed, verbosity=-1, n_jobs=-1
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    return model


class BiEdgeTrustEngine:
    """
    Bi-EdgeTrust Layer 2 engine. One instance per monitored device.
    Call .step(r_t, q_t) once per epoch.
    r_t: length-m array of normalized behavioral evidence in [0, 1].
    q_t: LightGBM attack probability in [0, 1].
    """

    def __init__(self, weights: np.ndarray, params: C.BiEdgeTrustParams = C.PARAMS):
        self.w = np.asarray(weights, dtype=float)
        self.p = params
        self.T_hist = 0.5
        self.l = 0.5
        self.b = 0.0
        self.s = 0          # 0=TRUSTED, 1=WARNING, 2=QUARANTINE
        self.c = 0          # promotion-confirmation counter

    @classmethod
    def new_first_join(cls, weights, params=C.PARAMS):
        return cls(weights, params)

    @classmethod
    def new_post_block(cls, weights, params=C.PARAMS):
        eng = cls(weights, params)
        eng.T_hist, eng.l, eng.s = 0.2, 0.2, 1
        return eng

    def step(self, r_t: np.ndarray, q_t: float):
        p = self.p
        if q_t >= p.hard_block_threshold:
            self.s = 2
            self.c = 0
            return dict(T_t=None, T_pred=None, tau_t=None, state=self.s, hard_blocked=True)

        # Eq. (3): Bounded composite score
        w_dot_r = float(np.dot(self.w, r_t)) if np.ndim(r_t) > 0 else float(self.w[0] * r_t if len(self.w) == 1 else r_t)
        T_t = (w_dot_r + p.rho * self.T_hist + p.alpha * (1 - q_t)) / (1 + p.rho + p.alpha)

        # Eq. (4): Holt linear forecast
        l_prev, b_prev = self.l, self.b
        l_t = p.alpha_H * T_t + (1 - p.alpha_H) * (l_prev + b_prev)
        b_t = p.beta_H * (l_t - l_prev) + (1 - p.beta_H) * b_prev
        T_pred = float(np.clip(l_t + p.h * b_t, 0.0, 1.0))

        # Eq. (5): Adaptive sigmoid threshold
        tau_t = p.tau_base + (p.tau_max - p.tau_base) * sigmoid(p.kappa * (T_pred - p.mu))

        # Eq. (6): Three-state hysteresis with 3-epoch confirmation
        if self.s < 2 and T_pred < (tau_t - p.delta):
            self.s += 1
            self.c = 0
        elif self.s > 0 and T_pred > (tau_t + p.delta):
            self.c += 1
            if self.c >= p.promote_confirm:
                self.s -= 1
                self.c = 0
        else:
            self.c = 0

        self.l, self.b, self.T_hist = l_t, b_t, T_t
        return dict(T_t=T_t, T_pred=T_pred, tau_t=tau_t, state=self.s, hard_blocked=False)


# Deprecated alias for backward compatibility
# EdgeTrustEngine = BiEdgeTrustEngine
EdgeTrustEngine = BiEdgeTrustEngine

STATE_NAMES = {0: "TRUSTED", 1: "WARNING", 2: "QUARANTINE"}


def abac_decision(state: int) -> str:
    if state == 0:
        return "PERMIT"
    if state == 1:
        return "RESTRICT (read-only)"
    return "DENY"


def run_stream(engine: BiEdgeTrustEngine, R: np.ndarray, Q: np.ndarray) -> pd.DataFrame:
    """Runs a sequence of (r_t, q_t) pairs through one device engine."""
    records = []
    for t in range(len(Q)):
        out = engine.step(R[t], Q[t])
        records.append({
            "epoch": t,
            "T_t": out["T_t"],
            "T_pred": out["T_pred"],
            "tau_t": out["tau_t"],
            "state": out["state"],
            "state_name": STATE_NAMES[out["state"]],
            "hard_blocked": out["hard_blocked"],
            "decision": "DENY" if out["hard_blocked"] else abac_decision(out["state"]),
        })
    return pd.DataFrame(records)
