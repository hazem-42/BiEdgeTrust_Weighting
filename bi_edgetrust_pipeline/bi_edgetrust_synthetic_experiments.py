"""
bi_edgetrust_synthetic_experiments.py
Controller-level (synthetic) experiments for Bi-EdgeTrust, reference implementation.

Everything here probes Layer 2 (Eqs. 3-6) with controlled traces. It does NOT use the
CICIoT2023 data and must be labeled "synthetic" in every table and figure.
Run:  python bi_edgetrust_synthetic_experiments.py --out outputs/synthetic --runs 300
Outputs: results_synthetic.json and PNG figures (300 DPI).
Input semantics (used consistently by every controller):
  r in [0,1]  behavioral evidence, HIGH = benign
  q in [0,1]  Layer 1 attack probability, HIGH = attack
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sig = lambda z: 1 / (1 + np.exp(-z))

class BiEdgeTrust:
    """Eqs. (3)-(6) with one hysteresis half-width delta and 3-epoch promotion confirmation.
    State: 0 TRUSTED, 1 WARNING, 2 QUARANTINE. r is the weighted behavioral term (scalar)."""
    def __init__(self, T0=0.5, l0=0.5, state=0, delta=0.08, rho=0.3, alpha=0.5, aH=0.4, bH=0.2, h=2,
                 tb=0.35, tm=0.65, kappa=10.0, mu=0.5, confirm=3, hard=0.90, holt=True, adaptive=True):
        self.__dict__.update(dict(rho=rho, alpha=alpha, aH=aH, bH=bH, h=h, tb=tb, tm=tm, kappa=kappa, mu=mu,
                                  d=delta, confirm=confirm, hard=hard, holt=holt, adaptive=adaptive))
        self.Th, self.l, self.b, self.s, self.c = T0, l0, 0.0, state, 0
    def step(self, r, q):
        if q >= self.hard:
            self.s, self.c = 2, 0; return 2
        T = (r + self.rho * self.Th + self.alpha * (1 - q)) / (1 + self.rho + self.alpha)
        lp, bp = self.l, self.b
        l = self.aH * T + (1 - self.aH) * (lp + bp); b = self.bH * (l - lp) + (1 - self.bH) * bp
        Tp = float(np.clip(l + self.h * b, 0, 1)) if self.holt else float(np.clip(T, 0, 1))
        tau = self.tb + (self.tm - self.tb) * sig(self.kappa * (Tp - self.mu)) if self.adaptive else 0.5
        if self.s < 2 and Tp < tau - self.d: self.s += 1; self.c = 0
        elif self.s > 0 and Tp > tau + self.d:
            self.c += 1
            if self.c >= self.confirm: self.s -= 1; self.c = 0
        else: self.c = 0
        self.l, self.b, self.Th = l, b, T
        return self.s

class StaticTrust:
    """Same score, no forecast, no hysteresis, static threshold (ablation control)."""
    def __init__(s, thr=0.5): s.Th, s.thr = 0.5, thr
    def step(s, r, q):
        if q >= 0.90: return 2
        T = (r + 0.3 * s.Th + 0.5 * (1 - q)) / 1.8; s.Th = T
        return 1 if T < s.thr else 0

class ARTStyleRule:
    """ART-style fusion rule exactly as in the earlier Antigravity script (constants are ASSUMPTIONS).
    R = credibility (HIGH = benign). With these constants it reduces to a cutoff on q = 1 - R:
    flag if q > 0.85 (weights 0.5/0.5) or q > 0.65 (weights 0.7/0.3)."""
    def __init__(s, asset=0.85, trig=0.15, thr=0.50): s.a, s.trig, s.thr, s.last, s.wb, s.wa, s.upd = asset, trig, thr, 0.5, 0.5, 0.5, 0
    def step(s, R):
        if abs(R - s.last) > s.trig:
            s.upd += 1; s.last = R; s.wb, s.wa = (0.7, 0.3) if R < 0.40 else (0.5, 0.5)
        return 0 if s.wb * R + s.wa * s.a >= s.thr else 1

class ARTMechanismProxy:
    """Proxy of the mechanisms documented by Wang, Gu, Ye (Sensors 26(12):3808, 2026):
    fast-drop / slow-rise trust update with a tolerance margin and asset-modulated recovery.
    Not the authors' equations. All gains are tunable; sweep them (see prompt)."""
    def __init__(s, V=0.5, tol=0.06, fast=0.9, slow=0.12, iso=0.30, theta0=0.5):
        s.V, s.tol, s.fast, s.slow, s.iso, s.th0, s.T = V, tol, fast, slow, iso, theta0, 0.5
    def step(s, evidence_score, deviation):
        if deviation > s.tol:
            sev = min(1.0, (deviation - s.tol) / (1 - s.tol)); s.T = max(0.0, s.T - s.fast * sev * (0.6 + 0.4 * s.V))
        else:
            rise = s.slow * s.th0 / (1 + s.V); target = 0.5 * s.T + 0.5 * evidence_score
            s.T = float(np.clip(s.T + np.clip(target - s.T, -1, rise), 0, 1))
        return 1 if s.T < s.iso else 0

def flaps_per_100(states):
    a = np.asarray(states); return 100.0 * np.sum(a[1:] != a[:-1]) / (len(a) - 1)

def delta_sweep(N):
    deltas = [0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]; out = {"deltas": deltas, "flaps": [], "flaps_sd": [], "iso": [], "iso_sd": []}
    for d in deltas:
        fl, iso = [], []
        for sd in range(N):
            rg = np.random.default_rng(1000 + sd); n = 100; t = np.arange(n)
            r = np.clip(0.30 + 0.10 * np.sin(2 * np.pi * t / 8) + rg.normal(0, 0.03, n), 0, 1)
            e = BiEdgeTrust(delta=d); fl.append(flaps_per_100([e.step(r[i], 0.10) for i in range(n)]))
            e = BiEdgeTrust(delta=d); first = None
            for i in range(80):
                if i < 20: rr, qq = np.clip(rg.normal(0.85, 0.04), 0, 1), np.clip(rg.normal(0.06, 0.03), 0, 1)
                else: rr, qq = np.clip(rg.normal(0.35, 0.05), 0, 1), np.clip(rg.normal(0.60, 0.05), 0, 0.89)
                if e.step(rr, qq) == 2 and i >= 20 and first is None: first = i - 19
            iso.append(first if first else 60)
        out["flaps"].append(float(np.mean(fl))); out["flaps_sd"].append(float(np.std(fl)))
        out["iso"].append(float(np.mean(iso))); out["iso_sd"].append(float(np.std(iso)))
    return out

def evasion(N):
    qs = [0.50, 0.60, 0.70, 0.80, 0.85, 0.89]; res = {}
    for rv in (0.15, 0.35, 0.55):
        row = []
        for qh in qs:
            warn, quar = [], []
            for sd in range(N):
                rg = np.random.default_rng(5000 + sd); e = BiEdgeTrust(); w = qd = None
                for i in range(80):
                    if i < 20: rr, qq = np.clip(rg.normal(0.85, 0.04), 0, 1), np.clip(rg.normal(0.06, 0.03), 0, 1)
                    else: rr, qq = np.clip(rg.normal(rv, 0.05), 0, 1), min(0.895, np.clip(rg.normal(qh, 0.01), 0, 1))
                    s = e.step(rr, qq)
                    if i >= 20 and s >= 1 and w is None: w = i - 19
                    if i >= 20 and s == 2 and qd is None: qd = i - 19
                warn.append(w or 60); quar.append(qd or 60)
            row.append({"q": qh, "epochs_to_warning": float(np.mean(warn)), "epochs_to_quarantine": float(np.mean(quar)), "never_isolated_share": float(np.mean(np.array(quar) == 60))})
        res[str(rv)] = row
    return res

def onoff(N):
    Ks = [1, 2, 3, 4, 6, 8]; res = {"half_periods": Ks, "bi": [], "static": [], "bi_collateral": [], "static_collateral": []}
    for k in Ks:
        a1, a2, c1, c2 = [], [], [], []
        for sd in range(N):
            rg = np.random.default_rng(7000 + sd); e = BiEdgeTrust(); s = StaticTrust(); R1 = R2 = A = C1 = C2 = B = 0
            for i in range(120):
                bad = (i // k) % 2 == 1 and i >= 10
                if bad: rr, qq = np.clip(rg.normal(0.25, 0.05), 0, 1), np.clip(rg.normal(0.70, 0.05), 0, 0.89)
                else: rr, qq = np.clip(rg.normal(0.85, 0.04), 0, 1), np.clip(rg.normal(0.06, 0.03), 0, 1)
                o, p = e.step(rr, qq), s.step(rr, qq)
                if bad: A += 1; R1 += o >= 1; R2 += p >= 1
                else: B += 1; C1 += o >= 1; C2 += p >= 1
            a1.append(R1 / A); a2.append(R2 / A); c1.append(C1 / B); c2.append(C2 / B)
        res["bi"].append(float(np.mean(a1))); res["static"].append(float(np.mean(a2)))
        res["bi_collateral"].append(float(np.mean(c1))); res["static_collateral"].append(float(np.mean(c2)))
    return res

def noise_sensitivity(N, offset=0.03, n=1000):
    sig_list = [0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]; out = {"sigma": sig_list, "bi": [], "static": [], "art_rule": [], "bi_sd": [], "static_sd": [], "art_rule_sd": []}
    for sg in sig_list:
        a, b, c = [], [], []
        for sd in range(N):
            rg = np.random.default_rng(31000 + sd)
            r = np.clip(0.50 + offset + rg.normal(0, sg, n), 0, 1); q = np.clip(0.50 - offset + rg.normal(0, sg, n), 0, 0.89)
            e = BiEdgeTrust(); a.append(flaps_per_100([e.step(r[i], q[i]) for i in range(n)]))
            s = StaticTrust(); b.append(flaps_per_100([s.step(r[i], q[i]) for i in range(n)]))
            Rb = np.clip(0.35 + offset + rg.normal(0, sg, n), 0, 1); ar = ARTStyleRule(); c.append(flaps_per_100([ar.step(x) for x in Rb]))
        for k, v in (("bi", a), ("static", b), ("art_rule", c)): out[k].append(float(np.mean(v))); out[k + "_sd"].append(float(np.std(v)))
    return out

def rejoin():
    e = BiEdgeTrust(T0=0.2, l0=0.2, state=1); path = [e.step(0.85, 0.05) for _ in range(10)]
    return {"states_first_10_epochs": path, "epochs_to_trusted": next((i + 1 for i, s in enumerate(path) if s == 0), None)}

def figures(R, out):
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    d = R["delta"]; fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
    ax[0].errorbar(d["deltas"], d["flaps"], yerr=d["flaps_sd"], marker="o", capsize=2, color="#1f5fbf"); ax[0].axvline(0.08, ls="--", color="#d98000")
    ax[0].set_xlabel("hysteresis half-width δ"); ax[0].set_ylabel("state changes per 100 epochs"); ax[0].set_title("(a) borderline device", fontsize=8)
    ax[1].errorbar(d["deltas"], d["iso"], yerr=d["iso_sd"], marker="s", capsize=2, color="#c0392b"); ax[1].axvline(0.08, ls="--", color="#d98000")
    ax[1].set_xlabel("hysteresis half-width δ"); ax[1].set_ylabel("epochs to QUARANTINE"); ax[1].set_title("(b) isolation delay", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_delta_sweep.png")); plt.close(fig)
    nz = R["noise"]; fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for k, lab, col in (("art_rule", "ART-style rule, static 0.50", "#d98000"), ("static", "same score, static 0.50", "#c0392b"), ("bi", "Bi-EdgeTrust, δ = 0.08", "#7030A0")):
        ax.errorbar(nz["sigma"], nz[k], yerr=nz[k + "_sd"], marker="o", capsize=2, color=col, label=lab)
    ax.set_xlabel("telemetry noise σ"); ax.set_ylabel("state changes per 100 epochs"); ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_noise_sensitivity.png")); plt.close(fig)
    ev = R["evasion"]; oo = R["onoff"]; fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for rv, col in zip(ev, ("#1f5fbf", "#2e8b57", "#c0392b")):
        ax[0].plot([x["q"] for x in ev[rv]], [100 * (1 - x["never_isolated_share"]) for x in ev[rv]], marker="o", color=col, label=f"behavior score {rv}")
    ax[0].set_xlabel("classifier score held below the gate"); ax[0].set_ylabel("runs isolated within 60 epochs (%)"); ax[0].legend(frameon=False, fontsize=6.3)
    x = np.arange(len(oo["half_periods"])); w = 0.38
    ax[1].bar(x - w / 2, [100 * v for v in oo["bi"]], w, color="#1f5fbf", label="Bi-EdgeTrust"); ax[1].bar(x + w / 2, [100 * v for v in oo["static"]], w, color="#c0392b", label="static 0.5")
    ax[1].set_xticks(x); ax[1].set_xticklabels([str(2 * k) for k in oo["half_periods"]]); ax[1].set_xlabel("on-off period (epochs)"); ax[1].set_ylabel("attack epochs restricted (%)"); ax[1].legend(frameon=False, fontsize=6.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_evasion_onoff.png")); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs/synthetic"); ap.add_argument("--runs", type=int, default=300); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {"runs": a.runs, "label": "SYNTHETIC controller-level experiments (not CICIoT2023 data)",
         "delta": delta_sweep(a.runs), "evasion": evasion(a.runs), "onoff": onoff(a.runs),
         "noise": noise_sensitivity(min(a.runs, 100)), "rejoin": rejoin()}
    json.dump(R, open(os.path.join(a.out, "results_synthetic.json"), "w"), indent=2); figures(R, a.out)
    print("done", a.out)
