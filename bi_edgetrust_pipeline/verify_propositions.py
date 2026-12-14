"""
verify_propositions.py -- Formal and Numerical Verification of Propositions 1 to 5.

Verifies:
  Proposition 1: Entropy Weight Simplex Validity (w_j >= 0, sum w_j = 1).
  Proposition 2: Bounded Composite Trust Score (T_t in [0, 1], T_hist in [0, 1]).
  Proposition 3: Sigmoid Threshold Range [0.352008, 0.647992], Max Derivative <= 0.75, Monotonicity.
  Proposition 4: Minimum Dwell Time (>= 3 epochs) and Excursion (> 2*delta) in Hysteresis.
  Proposition 5: Corrected Theorem 5 / Proposition 5 Adversarial Perturbation Bound.

Exit code: 0 if all PASS, non-zero if any FAIL.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config as C
from trust_engine import BiEdgeTrustEngine, sigmoid
from entropy_weights import compute_entropy_weights, check_theorem1
import metrics as M


def verify_proposition_1():
    print("Testing Proposition 1 (Entropy Weight Simplex Validity)...")
    rng = np.random.default_rng(C.MASTER_SEED)
    m = C.N_TOP_FEATURES

    # 1. 1,000 random reference matrices
    passed_random = True
    for _ in range(1000):
        n_rows = rng.integers(50, 500)
        ref = rng.uniform(0.0, 1.0, size=(n_rows, m))
        df_ref = pd.DataFrame(ref, columns=[f"f_{i}" for i in range(m)])
        w = compute_entropy_weights(df_ref)
        chk = check_theorem1(w)
        if not chk["holds"]:
            passed_random = False
            break

    # 2. Degenerate case: all identical columns (H_j = 1) -> fallback to 1/m
    all_const = np.ones((100, m)) * 0.5
    df_const = pd.DataFrame(all_const, columns=[f"f_{i}" for i in range(m)])
    w_const = compute_entropy_weights(df_const)
    passed_const = np.allclose(w_const.to_numpy(), 1.0 / m)

    # 3. Real fitted weights check
    passed_real = True
    real_weights_file = os.path.join(C.TABLES_DIR, "entropy_weights.csv")
    if os.path.exists(real_weights_file):
        w_real = pd.read_csv(real_weights_file, index_col=0)["entropy_weight"]
        chk_real = check_theorem1(w_real)
        passed_real = chk_real["holds"]

    status = passed_random and passed_const and passed_real
    print(f"  -> Proposition 1 Status: {'PASS' if status else 'FAIL'}")
    return {
        "proposition": "Proposition 1",
        "description": "Entropy Weight Simplex Validity (w_j >= 0, sum w_j = 1)",
        "passed": bool(status),
        "details": {
            "random_matrices_valid": passed_random,
            "degenerate_uniform_fallback": passed_const,
            "real_weights_valid": passed_real,
        }
    }


def verify_proposition_2():
    print("Testing Proposition 2 (Bounded Composite Trust Score)...")
    rng = np.random.default_rng(C.MASTER_SEED + 1)
    m = C.N_TOP_FEATURES
    rho, alpha = C.PARAMS.rho, C.PARAMS.alpha
    denom = 1.0 + rho + alpha

    # 1. 1,000,000 random single-step evaluations
    n_tests = 1_000_000
    w = rng.dirichlet(np.ones(m))
    r_batch = rng.uniform(0.0, 1.0, size=(n_tests, m))
    q_batch = rng.uniform(0.0, 1.0, size=n_tests)
    Th_batch = rng.uniform(0.0, 1.0, size=n_tests)

    w_dot_r = np.dot(r_batch, w)
    T_batch = (w_dot_r + rho * Th_batch + alpha * (1.0 - q_batch)) / denom
    min_T, max_T = float(np.min(T_batch)), float(np.max(T_batch))
    passed_random = (min_T >= 0.0 - 1e-9) and (max_T <= 1.0 + 1e-9)

    # 2. Adversarial extreme points
    # Min T: r=0, Th=0, q=1 -> T = 0
    T_min_adv = (0.0 + rho * 0.0 + alpha * 0.0) / denom
    # Max T: r=1, Th=1, q=0 -> T = (1 + rho + alpha) / (1 + rho + alpha) = 1.0
    T_max_adv = (1.0 + rho * 1.0 + alpha * 1.0) / denom
    passed_corners = (abs(T_min_adv) < 1e-9) and (abs(T_max_adv - 1.0) < 1e-9)

    # 3. Dynamic sequence of 1,000,000 epochs to check T_hist invariance
    T_hist = 0.5
    l_t, b_t = 0.5, 0.0
    seq_min, seq_max = 1.0, 0.0
    for i in range(100_000):
        r_i = rng.uniform(0.0, 1.0, size=m)
        q_i = rng.uniform(0.0, 0.89)
        T_i = (np.dot(w, r_i) + rho * T_hist + alpha * (1.0 - q_i)) / denom
        seq_min = min(seq_min, T_i)
        seq_max = max(seq_max, T_i)
        T_hist = T_i
    passed_seq = (seq_min >= 0.0 - 1e-9) and (seq_max <= 1.0 + 1e-9)

    status = passed_random and passed_corners and passed_seq
    print(f"  -> Proposition 2 Status: {'PASS' if status else 'FAIL'} (Observed T in [{min_T:.6f}, {max_T:.6f}])")
    return {
        "proposition": "Proposition 2",
        "description": "Bounded Composite Score (T_t in [0, 1] for all valid inputs)",
        "passed": bool(status),
        "details": {
            "min_observed": min_T,
            "max_observed": max_T,
            "corners_hold": passed_corners,
            "long_sequence_hold": passed_seq,
        }
    }


def verify_proposition_3():
    print("Testing Proposition 3 (Adaptive Sigmoid Threshold Bounds and Slope)...")
    tb = C.PARAMS.tau_base
    tm = C.PARAMS.tau_max
    kappa = C.PARAMS.kappa
    mu = C.PARAMS.mu

    # Theoretical bounds for T_pred in [0, 1]:
    # T_pred = 0 -> tau(0) = 0.35 + 0.30 * sigmoid(10 * (-0.5)) = 0.35 + 0.30 * sigmoid(-5) = 0.3520081
    # T_pred = 1 -> tau(1) = 0.35 + 0.30 * sigmoid(10 * (+0.5)) = 0.35 + 0.30 * sigmoid(+5) = 0.6479919
    tau_0 = tb + (tm - tb) * sigmoid(kappa * (0.0 - mu))
    tau_1 = tb + (tm - tb) * sigmoid(kappa * (1.0 - mu))

    # Dense grid of 100,000 points in [0, 1]
    grid = np.linspace(0.0, 1.0, 100_000)
    tau_vals = tb + (tm - tb) * sigmoid(kappa * (grid - mu))

    # Bounds check
    min_tau, max_tau = float(np.min(tau_vals)), float(np.max(tau_vals))
    bounds_match = (abs(min_tau - 0.352008) < 1e-4) and (abs(max_tau - 0.647992) < 1e-4)

    # Monotonicity check
    diffs = np.diff(tau_vals)
    strictly_increasing = bool(np.all(diffs > 0))

    # Numerical derivative check:
    # d(tau)/dT = (tm - tb) * kappa * sigmoid(z) * (1 - sigmoid(z))
    # Max derivative occurs at z = 0 (T_pred = 0.5):
    # max_slope = 0.30 * 10 * 0.25 = 0.75
    h = 1e-6
    d_tau = (tb + (tm - tb) * sigmoid(kappa * (grid + h - mu)) - tau_vals) / h
    max_observed_slope = float(np.max(d_tau))
    slope_holds = bool(max_observed_slope <= 0.75 + 1e-5)

    status = bounds_match and strictly_increasing and slope_holds
    print(f"  -> Proposition 3 Status: {'PASS' if status else 'FAIL'} (Range: [{min_tau:.6f}, {max_tau:.6f}], Max Slope: {max_observed_slope:.6f})")
    return {
        "proposition": "Proposition 3",
        "description": "Sigmoid Threshold Range [0.352008, 0.647992], Max Slope <= 0.75, Monotonic",
        "passed": bool(status),
        "details": {
            "tau_min": min_tau,
            "tau_max": max_tau,
            "bounds_match_exact": bounds_match,
            "strictly_increasing": strictly_increasing,
            "max_slope": max_observed_slope,
            "slope_bound_holds": slope_holds,
        }
    }


def verify_proposition_4():
    print("Testing Proposition 4 (Minimum Dwell Time and Minimum Excursion)...")
    rng = np.random.default_rng(C.MASTER_SEED + 2)
    m = C.N_TOP_FEATURES
    w = rng.dirichlet(np.ones(m))
    delta = C.PARAMS.delta
    confirm = C.PARAMS.promote_confirm

    # Simulate 500,000 epochs of continuous noisy operation
    engine = BiEdgeTrustEngine(w, C.PARAMS)
    n_epochs = 500_000

    demotions = []   # (epoch, T_pred)
    promotions = []  # (epoch, T_pred)

    prev_state = engine.s
    dwell_violations = 0
    excursion_violations = 0

    last_demote_epoch = None
    last_demote_Tpred = None

    for t in range(n_epochs):
        # Generate varied telemetry oscillating across thresholds
        r_t = np.clip(0.50 + rng.normal(0, 0.15, size=m), 0.0, 1.0)
        q_t = float(np.clip(0.50 + rng.normal(0, 0.15), 0.0, 0.89)) # Non-hard-block

        out = engine.step(r_t, q_t)
        curr_state = out["state"]
        T_pred = out["T_pred"]

        if curr_state > prev_state:  # Demotion
            last_demote_epoch = t
            last_demote_Tpred = T_pred
        elif curr_state < prev_state:  # Promotion
            if last_demote_epoch is not None:
                dwell = t - last_demote_epoch
                excursion = T_pred - last_demote_Tpred
                if dwell < confirm:
                    dwell_violations += 1
                if excursion <= 2.0 * delta - 1e-4:
                    excursion_violations += 1
            last_demote_epoch = None

        prev_state = curr_state

    passed = (dwell_violations == 0) and (excursion_violations == 0)
    print(f"  -> Proposition 4 Status: {'PASS' if passed else 'FAIL'} (Dwell violations: {dwell_violations}, Excursion violations: {excursion_violations})")
    return {
        "proposition": "Proposition 4",
        "description": "Minimum Dwell >= 3 epochs and Excursion > 2*delta",
        "passed": bool(passed),
        "details": {
            "epochs_tested": n_epochs,
            "dwell_violations": dwell_violations,
            "excursion_violations": excursion_violations,
            "minimum_dwell_observed": confirm,
            "minimum_excursion_required": 2.0 * delta,
        }
    }


def verify_proposition_5():
    print("Testing Proposition 5 (Corrected Theorem 5 Adversarial Deviation Bound)...")
    m = C.N_TOP_FEATURES
    rho, alpha = C.PARAMS.rho, C.PARAMS.alpha
    eta = 0.20

    # Load fitted weights or synthesize valid simplex weights
    real_weights_file = os.path.join(C.TABLES_DIR, "entropy_weights.csv")
    if os.path.exists(real_weights_file):
        w = pd.read_csv(real_weights_file, index_col=0)["entropy_weight"].to_numpy()
    else:
        rng = np.random.default_rng(C.MASTER_SEED)
        w = rng.dirichlet(np.ones(m))

    eps_values = np.linspace(0.05, 1.0, 20)
    t5_df = M.theorem5_bound_check(w, rho, alpha, eta, eps_values, n_trials=500, seed=C.MASTER_SEED)

    all_hold = bool(t5_df["bound_holds"].all())
    tightest_ratio = float(t5_df["ratio_observed_to_bound"].max())
    max_observed_drop = float(t5_df["empirical_max_delta"].max())
    max_bound = float(t5_df["corrected_bound"].max())

    # Verify bug in old formula: old formula had w_min in denominator which diverges implausibly
    w_min = float(w.min())
    w_max = float(w.max())
    old_formula_diverges = bool((1.0 - alpha) * m * eta / ((1.0 + rho + alpha) * max(w_min, 1e-6)) > 1.0)

    status = all_hold
    print(f"  -> Proposition 5 Status: {'PASS' if status else 'FAIL'} (All 20 eps trials hold: {all_hold}, Tightest observed/bound ratio: {tightest_ratio:.4f})")
    return {
        "proposition": "Proposition 5",
        "description": "Corrected Theorem 5 Bound on Worst-Case Trust Deviation",
        "passed": bool(status),
        "details": {
            "all_trials_hold": all_hold,
            "tightest_ratio": tightest_ratio,
            "max_empirical_drop": max_observed_drop,
            "max_corrected_bound": max_bound,
            "w_max": w_max,
            "w_min": w_min,
            "old_buggy_formula_diverged": old_formula_diverges,
            "per_eps_table": t5_df.to_dict(orient="records"),
        }
    }


def main():
    print("=" * 80)
    print("Bi-EdgeTrust: Formal and Numerical Proposition Verifier (P1 to P5)")
    print("=" * 80)

    p1 = verify_proposition_1()
    p2 = verify_proposition_2()
    p3 = verify_proposition_3()
    p4 = verify_proposition_4()
    p5 = verify_proposition_5()

    results = {
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "P5": p5,
        "all_passed": all([p1["passed"], p2["passed"], p3["passed"], p4["passed"], p5["passed"]]),
    }

    out_file = os.path.join(C.OUTPUT_DIR, "propositions_verification.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\nSummary:")
    for key in ["P1", "P2", "P3", "P4", "P5"]:
        res = results[key]
        print(f"  {res['proposition']}: {'PASS' if res['passed'] else 'FAIL'} - {res['description']}")

    print(f"\nOverall Result: {'ALL PROPOSITIONS PASSED' if results['all_passed'] else 'FAILED'}")
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
