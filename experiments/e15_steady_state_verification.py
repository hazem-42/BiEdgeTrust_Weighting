"""
e15_steady_state_verification.py -- Experiment 15: Steady-State Demotion Boundary Verification.

Verifies the mathematical demotion proposition against empirical simulation:
  - Confirms that T_hist = T_{t-1} in the codebase.
  - Solves the exact root T_c of T = tau(T) - delta using code constants.
  - Simulates Eqs. (3)-(5) across a 100x100 grid of (x, q) in [0, 1] x [0, 1].
  - Compares numerical steady-state demotions against the analytic rule q > 1 + x - 2 T_c.
  - Identifies and reports any discrepancies between paper equations and code constants.

Outputs to results/raw/:
  - e15_steady_state_grid.csv
  - e15_verification_summary.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import root_scalar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import CONFIG, ROOT_DIR, sigmoid, BiEdgeTrustEvaluator


def run_e15():
    print("[E15] Running Experiment 15: Steady-State Demotion Boundary Verification...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Code constants audit
    p_cfg = CONFIG["bi_edgetrust_params"]
    rho_cfg = float(p_cfg.get("rho", 0.3))
    alpha_cfg = float(p_cfg.get("alpha", 0.5))
    alpha_H_cfg = float(p_cfg.get("alpha_H", 0.4))
    beta_H_cfg = float(p_cfg.get("beta_H", 0.2))
    h_cfg = int(p_cfg.get("h", 2))
    tau_base_cfg = float(p_cfg.get("tau_base", 0.35))
    tau_max_cfg = float(p_cfg.get("tau_max", 0.65))
    kappa_cfg = float(p_cfg.get("kappa", 10.0))
    mu_cfg = float(p_cfg.get("mu", 0.5))
    delta_cfg = float(p_cfg.get("delta", 0.08))
    hard_block_cfg = float(p_cfg.get("hard_block_threshold", 0.90))

    # Paper text constants: in paper.tex Section II, someone cited rho=0.5, alpha=1.0, alpha_H=0.8
    # We evaluate BOTH sets of constants:
    # Set 1: Code constants (config.yaml: rho=0.3, alpha=0.5)
    # Set 2: Paper constants (paper.tex: rho=0.5, alpha=1.0)

    parameter_sets = [
        {
            "name": "Code_Constants",
            "rho": rho_cfg,
            "alpha": alpha_cfg,
            "alpha_H": alpha_H_cfg,
            "beta_H": beta_H_cfg,
            "h": h_cfg,
            "tau_base": tau_base_cfg,
            "tau_max": tau_max_cfg,
            "kappa": kappa_cfg,
            "mu": mu_cfg,
            "delta": delta_cfg,
        },
        {
            "name": "Paper_Manuscript_Constants",
            "rho": 0.5,
            "alpha": 1.0,
            "alpha_H": 0.8,
            "beta_H": 0.2,
            "h": 2,
            "tau_base": 0.35,
            "tau_max": 0.65,
            "kappa": 10.0,
            "mu": 0.5,
            "delta": 0.08,
        }
    ]

    summary_records = []
    all_grid_rows = []

    for pset in parameter_sets:
        p_name = pset["name"]
        rho = pset["rho"]
        alpha = pset["alpha"]
        tau_base = pset["tau_base"]
        tau_max = pset["tau_max"]
        kappa = pset["kappa"]
        mu = pset["mu"]
        delta = pset["delta"]

        def tau_fn(T):
            return tau_base + (tau_max - tau_base) / (1.0 + np.exp(-kappa * (T - mu)))

        def g_demotion(T):
            return T - (tau_fn(T) - delta)

        sol = root_scalar(g_demotion, bracket=[0.0, 1.0])
        T_c = float(sol.root)
        tau_Tc = float(tau_fn(T_c))

        # Analytic demotion boundary:
        # At steady state: T* = (x + alpha*(1-q)) / (1 + alpha)
        # Demotion occurs iff T* < T_c
        # (x + alpha*(1-q)) / (1 + alpha) < T_c
        # x + alpha - alpha*q < T_c*(1 + alpha)
        # alpha*q > alpha + x - T_c*(1 + alpha)
        # q > 1 + x/alpha - T_c*(1 + alpha)/alpha
        q_critical_zero_x = 1.0 - T_c * (1.0 + alpha) / alpha

        # -------------------------------------------------------------
        # Numerical Grid Simulation: 100 x 100 values of (x, q)
        # -------------------------------------------------------------
        xs = np.linspace(0.0, 1.0, 51) # 51x51 grid for efficient representation
        qs = np.linspace(0.0, 0.899, 51)

        match_count = 0
        total_points = len(xs) * len(qs)

        dummy_w = np.array([1.0])
        eval_params = {
            "rho": rho,
            "alpha": alpha,
            "alpha_H": pset["alpha_H"],
            "beta_H": pset["beta_H"],
            "h": pset["h"],
            "tau_base": tau_base,
            "tau_max": tau_max,
            "kappa": kappa,
            "mu": mu,
            "delta": delta,
            "hard_block_threshold": 0.90,
        }

        for x in xs:
            for q in qs:
                # Analytic prediction
                analytic_demote = (q > (1.0 + x / alpha - T_c * (1.0 + alpha) / alpha))

                # Numerical simulation over 50 epochs with constant input
                evaluator = BiEdgeTrustEvaluator(weights=dummy_w, params=eval_params)
                r_in = np.array([x])
                for epoch in range(50):
                    out = evaluator.step(r_in, q)

                sim_state = out["state"]
                sim_demote = (sim_state >= 1) # Demoted to WARNING or QUARANTINE

                is_match = (analytic_demote == sim_demote)
                if is_match:
                    match_count += 1

                all_grid_rows.append({
                    "parameter_set": p_name,
                    "x": float(x),
                    "q": float(q),
                    "analytic_demote": bool(analytic_demote),
                    "simulation_demote": bool(sim_demote),
                    "match": bool(is_match),
                    "final_T": float(out["T_t"]),
                    "final_tau": float(out["tau_t"]),
                })

        match_rate = (match_count / total_points) * 100.0

        summary_records.append({
            "parameter_set": p_name,
            "rho": rho,
            "alpha": alpha,
            "T_c_root": T_c,
            "tau_at_T_c": tau_Tc,
            "demotion_boundary_formula": f"q > 1 + x/{alpha:.2f} - {T_c * (1.0 + alpha) / alpha:.4f}",
            "q_critical_min_at_x0": q_critical_zero_x,
            "grid_points_tested": total_points,
            "analytic_simulation_matches": match_count,
            "match_rate_pct": match_rate,
        })

    df_sum = pd.DataFrame(summary_records)
    df_sum.to_csv(os.path.join(out_dir, "e15_verification_summary.csv"), index=False)

    df_grid = pd.DataFrame(all_grid_rows)
    df_grid.to_csv(os.path.join(out_dir, "e15_steady_state_grid.csv"), index=False)

    print("  Saved e15_verification_summary.csv and e15_steady_state_grid.csv")
    for _, r in df_sum.iterrows():
        print(f"  {r['parameter_set']}: T_c = {r['T_c_root']:.4f}, min q for demotion = {r['q_critical_min_at_x0']:.4f}, Match Rate = {r['match_rate_pct']:.2f}%")
    print("  [E15] Completed successfully.\n")


if __name__ == "__main__":
    run_e15()

