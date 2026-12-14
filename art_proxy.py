"""
EdgeTrust vs ART (Wang, Gu & Ye 2026, Sensors 26(12):3808) — mechanism-level
comparative simulation.

IMPORTANT SCOPE NOTE (read before citing any number from this script):
This is a *synthetic, same-protocol, mechanism-level* comparison, not a
reproduction of either paper's own hardware/dataset results.
  - EdgeTrust's own reported numbers (98.5% accuracy, 45 ms on Raspberry Pi
    4B / CICIoT2023) come from the manuscript itself and are NOT
    regenerated here.
  - ART's own reported number (76.4% reduction in accumulated weighting
    cost vs Standard EWM) comes from Wang, Gu & Ye (2026) and is NOT
    regenerated here either; ART's full trust-update equations were not
    all recoverable from the openly available abstract/sections, so the
    ART side below is a faithful *proxy* built from the mechanisms the
    paper documents (dual-plane evidence, Fuzzy Triggered-EWM, Fast-Drop
    Slow-Rise update with a tolerance margin, asset-value-modulated
    recovery) — not a literal re-implementation of its exact formulas.
Both models are driven by IDENTICAL synthetic traffic/attack traces so
that any difference in outcome reflects the *control logic*, not a
dataset or hardware artifact.
"""
import numpy as np

rng_global = np.random.default_rng(20260908)

# ----------------------------------------------------------------------
# EdgeTrust (Eqs. 1-6, corrected)
# ----------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

class BiEdgeTrust:
    """Implements Eqs. (3)-(6) with single hysteresis delta=0.08 and 3-epoch promotion confirmation."""
    def __init__(self, m=14, rho=0.3, alpha=0.5, alpha_H=0.4, beta_H=0.2, h=2,
                 tau_base=0.35, tau_max=0.65, kappa=10.0, mu=0.5, delta=0.08,
                 promote_confirm=3, weights=None):
        self.m = m
        self.rho, self.alpha = rho, alpha
        self.alpha_H, self.beta_H, self.h = alpha_H, beta_H, h
        self.tau_base, self.tau_max, self.kappa, self.mu = tau_base, tau_max, kappa, mu
        self.delta = delta
        self.promote_confirm = promote_confirm
        self.w = weights if weights is not None else np.ones(m) / m

    def new_device(self, kind="FIRST_JOIN"):
        if kind == "POST_BLOCK":
            return dict(T_hist=0.2, l=0.2, b=0.0, s=1, c=0)
        return dict(T_hist=0.5, l=0.5, b=0.0, s=0, c=0)

    def step(self, dev, r_t, q_t):
        """One epoch. r_t: length-m normalized behavioral vector in [0,1].
        q_t: LightGBM-style attack score in [0,1]. Returns (T_t, T_pred, tau_t, s_t)."""
        if q_t >= 0.90:
            dev["s"] = 2
            dev["c"] = 0
            return None, None, None, dev["s"]

        # Eq. 3
        T_t = (np.dot(self.w, r_t) + self.rho * dev["T_hist"] + self.alpha * (1 - q_t)) \
              / (1 + self.rho + self.alpha)

        # Eq. 4 (Holt)
        l_prev, b_prev = dev["l"], dev["b"]
        l_t = self.alpha_H * T_t + (1 - self.alpha_H) * (l_prev + b_prev)
        b_t = self.beta_H * (l_t - l_prev) + (1 - self.beta_H) * b_prev
        T_pred = np.clip(l_t + self.h * b_t, 0, 1)

        # Eq. 5
        tau_t = self.tau_base + (self.tau_max - self.tau_base) * sigmoid(self.kappa * (T_pred - self.mu))

        # Eq. 6, extended with promotion-confirmation counter
        s = dev["s"]
        if s < 2 and T_pred < (tau_t - self.delta):
            dev["s"] = s + 1
            dev["c"] = 0
        elif s > 0 and T_pred > (tau_t + self.delta):
            dev["c"] += 1
            if dev["c"] >= self.promote_confirm:
                dev["s"] = s - 1
                dev["c"] = 0
        else:
            dev["c"] = 0

        dev["l"], dev["b"], dev["T_hist"] = l_t, b_t, T_t
        return T_t, T_pred, tau_t, dev["s"]


# Backward compatibility alias
EdgeTrust = BiEdgeTrust


def entropy_weights(reference_matrix):
    """Eqs. (1)-(2): Shannon entropy weights over a reference (n x m) matrix
    of already-normalized r_ij in [0,1]."""
    n, m = reference_matrix.shape
    w = np.zeros(m)
    for j in range(m):
        col = reference_matrix[:, j]
        s = col.sum()
        p = np.full(n, 1.0 / n) if s == 0 else col / s
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log(p), 0.0)
        e_j = -1.0 / np.log(n) * terms.sum()
        w[j] = 1 - e_j
    total = w.sum()
    return np.full(m, 1.0 / m) if total == 0 else w / total


# ----------------------------------------------------------------------
# ART — mechanism-level proxy (see module docstring for scope caveat)
# ----------------------------------------------------------------------
class ARTProxy:
    """
    Proxy reconstruction of the mechanisms Wang, Gu & Ye (2026) document:
      - dual-plane: behavioral credibility (horizontal) x asset value V_s (vertical)
      - Fuzzy Triggered-EWM: weights refreshed only when evidence fluctuation
        exceeds an asset-aware trigger Gamma(V_s); otherwise cached
      - Fast-Drop Slow-Rise update with tolerance margin Delta_tol
      - severity factor kappa_sev drives the drop; V_s modulates recovery speed
    This is NOT ART's literal equation set (not fully public) — see caveat.
    """
    def __init__(self, m=14, delta_tol=0.06, theta0=0.5, gamma_base=0.12,
                 fast_drop_gain=0.9, slow_rise_gain=0.12, weights=None):
        self.m = m
        self.delta_tol = delta_tol
        self.theta0 = theta0
        self.gamma_base = gamma_base
        self.fast_drop_gain = fast_drop_gain
        self.slow_rise_gain = slow_rise_gain
        self.w_cached = weights if weights is not None else np.ones(m) / m
        self.refresh_count = 0
        self.total_epochs = 0

    def new_device(self, V_s=0.3, kind="FIRST_JOIN"):
        T0 = 0.2 if kind == "POST_BLOCK" else 0.5
        return dict(T=T0, ref=None, isolated=(kind == "POST_BLOCK"))

    def maybe_refresh_weights(self, ref_window, V_s):
        """Trigger-based weight refresh: recompute only if evidence fluctuation
        exceeds an asset-aware threshold (higher-asset nodes are watched more
        closely -> lower trigger)."""
        self.total_epochs += 1
        if ref_window is None or len(ref_window) < 8:
            return self.w_cached
        fluct = np.std(ref_window[-8:], axis=0).mean()
        gamma = self.gamma_base * (1 - 0.5 * V_s)  # tighter trigger for critical assets
        if fluct > gamma:
            self.w_cached = entropy_weights(np.array(ref_window[-32:]))
            self.refresh_count += 1
        return self.w_cached

    def step(self, dev, r_t, deviation, V_s, ref_window):
        """
        r_t: behavioral evidence vector (not used for weight refresh trigger
             decision directly here beyond ref_window bookkeeping).
        deviation: scalar in [0,1], how far current evidence departs from the
             node's expected/reference profile (plays the role of ART's
             payload-consistency / H1-H3 residual).
        V_s: asset criticality in [0,1].
        """
        w = self.maybe_refresh_weights(ref_window, V_s)
        evidence_score = float(np.dot(w, r_t))

        if deviation > self.delta_tol:
            # Fast-Drop: proportional to severity and asset criticality
            severity = min(1.0, (deviation - self.delta_tol) / (1 - self.delta_tol))
            drop = self.fast_drop_gain * severity * (0.6 + 0.4 * V_s)
            dev["T"] = max(0.0, dev["T"] - drop)
        else:
            # Slow-Rise recovery, throttled harder for high-asset nodes
            rise = self.slow_rise_gain * self.theta0 / (1 + V_s)
            # blend toward current evidence score, but bounded by slow-rise gain
            target = 0.5 * dev["T"] + 0.5 * evidence_score
            dev["T"] = dev["T"] + np.clip(target - dev["T"], -1, rise)
            dev["T"] = float(np.clip(dev["T"], 0, 1))

        dev["isolated"] = dev["T"] < 0.30
        return dev["T"], dev["isolated"]
