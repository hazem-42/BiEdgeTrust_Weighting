"""
test_controller_equivalence.py -- Step 0 Controller Correctness Verification.

Verifies that the unified controller with switches exactly matches
BiEdgeTrustEngine across at least 240,000 random steps with zero mismatches,
confirming that all three states (0, 1, 2) occur.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config as C
from trust_engine import BiEdgeTrustEngine, sigmoid


class BiEdgeTrustUnified:
    """Unified controller with individual component switches for ablation study."""
    def __init__(self, weights, holt=True, adaptive=True, delta=0.08, confirm=3,
                 rho=0.3, alpha=0.5, alpha_H=0.4, beta_H=0.2, h=2,
                 tau_base=0.35, tau_max=0.65, kappa=10.0, mu=0.5, hard=0.90):
        self.w = np.asarray(weights, dtype=float)
        self.holt = holt
        self.adaptive = adaptive
        self.delta = delta
        self.confirm = confirm
        self.rho = rho
        self.alpha = alpha
        self.alpha_H = alpha_H
        self.beta_H = beta_H
        self.h = h
        self.tau_base = tau_base
        self.tau_max = tau_max
        self.kappa = kappa
        self.mu = mu
        self.hard = hard

        # State variables
        self.T_hist = 0.50
        self.l = 0.50
        self.b = 0.00
        self.s = 0
        self.c = 0

    def step(self, r_t, q_t):
        if q_t >= self.hard:
            self.s = 2
            self.c = 0
            return self.s

        w_r = float(np.dot(self.w, r_t)) if np.ndim(r_t) > 0 else float(r_t)
        denom = 1.0 + self.rho + self.alpha
        T_t = (w_r + self.rho * self.T_hist + self.alpha * (1.0 - q_t)) / denom

        if self.holt:
            l_prev, b_prev = self.l, self.b
            l_t = self.alpha_H * T_t + (1.0 - self.alpha_H) * (l_prev + b_prev)
            b_t = self.beta_H * (l_t - l_prev) + (1.0 - self.beta_H) * b_prev
            T_pred = float(np.clip(l_t + self.h * b_t, 0.0, 1.0))
            self.l, self.b = l_t, b_t
        else:
            T_pred = float(np.clip(T_t, 0.0, 1.0))

        if self.adaptive:
            tau_t = self.tau_base + (self.tau_max - self.tau_base) * sigmoid(self.kappa * (T_pred - self.mu))
        else:
            tau_t = 0.50

        # State update
        if self.s < 2 and T_pred < (tau_t - self.delta):
            self.s += 1
            self.c = 0
        elif self.s > 0 and T_pred > (tau_t + self.delta):
            self.c += 1
            if self.c >= self.confirm:
                self.s -= 1
                self.c = 0
        else:
            self.c = 0

        self.T_hist = T_t
        return self.s


def run_equivalence_test(n_steps=250000, seed=C.MASTER_SEED):
    print("=" * 80)
    print(f"Testing Controller Equivalence Across {n_steps:,} Steps...")
    print("=" * 80)

    rng = np.random.default_rng(seed)
    m = 14
    w = rng.dirichlet(np.ones(m))

    eng = BiEdgeTrustEngine(w, C.PARAMS)
    ctrl = BiEdgeTrustUnified(w, holt=True, adaptive=True, delta=0.08, confirm=3,
                              rho=0.3, alpha=0.5, hard=0.90)

    states_eng = np.zeros(n_steps, dtype=int)
    states_ctrl = np.zeros(n_steps, dtype=int)

    mismatches = 0
    for t in range(n_steps):
        # Generate varied inputs: drifting evidence, spikes, normal, hard-block
        phase = t % 1000
        if phase < 700:
            r = np.clip(rng.normal(0.65, 0.15, m), 0, 1)
            q = float(np.clip(rng.beta(1, 5), 0, 0.89))
        elif phase < 900:
            r = np.clip(rng.normal(0.35, 0.15, m), 0, 1)
            q = float(np.clip(rng.beta(4, 2), 0, 0.89))
        else:
            r = np.clip(rng.normal(0.20, 0.10, m), 0, 1)
            q = float(rng.uniform(0.90, 1.0))  # Hard block

        out_eng = eng.step(r, q)
        s_ctrl = ctrl.step(r, q)

        states_eng[t] = out_eng["state"]
        states_ctrl[t] = s_ctrl

        if out_eng["state"] != s_ctrl:
            mismatches += 1

    print(f"Total Steps Tested: {n_steps:,}")
    print(f"Mismatches: {mismatches}")
    print(f"Eng States Distribution: 0={np.sum(states_eng==0):,}, 1={np.sum(states_eng==1):,}, 2={np.sum(states_eng==2):,}")
    print(f"Ctrl States Distribution: 0={np.sum(states_ctrl==0):,}, 1={np.sum(states_ctrl==1):,}, 2={np.sum(states_ctrl==2):,}")

    has_all_states = (len(np.unique(states_eng)) == 3 and len(np.unique(states_ctrl)) == 3)
    passed = (mismatches == 0 and has_all_states)

    if passed:
        print("\n[STEP 0 PASS] Unified controller exactly matches BiEdgeTrustEngine with zero mismatches.")
    else:
        print("\n[STEP 0 FAIL] Equivalence test failed.")
        sys.exit(1)


if __name__ == "__main__":
    run_equivalence_test()
