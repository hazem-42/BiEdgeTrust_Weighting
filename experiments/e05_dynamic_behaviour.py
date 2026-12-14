"""
e05_dynamic_behaviour.py -- Experiment 5: Dynamic Behaviour in the Hysteresis State Machine.

Simulates stateful multi-device scenarios:
  1. Sudden Volumetric Flood Attack (rapid onset)
  2. Slow-Ramp Attack (stealth gradual escalation)
  3. On-Off Attack (intermittent alternating bursts)
  4. Whitewashing Attack (identity reset / churn)
  5. False-Data Injection (FDI, attribute manipulation)
  6. Selective Packet Dropping (degraded QoS / packet loss)
  7. Mixed Benign-Heavy Traffic (95% benign baseline)

Evaluated on N=100 and N=1,000 devices per scenario across Entropy, CRITIC, Equal weights.
Tracks:
  - Detection delay (epochs from attack onset to first QUARANTINE)
  - Time to restore (epochs from attack end to promotion)
  - False Quarantine Rate (FQR) on benign devices (%)
  - Flapping rate (state transitions per 100 epochs)
  - WARNING state dwell time (epochs)
  - Admission decisions: First Join, Rejoin Normal, Rejoin After Block

Outputs to results/raw/:
  - e05_dynamic_scenarios.csv
  - e05_device_timelines.csv
  - e05_admission_decisions.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    BiEdgeTrustEvaluator, TOP_14_FEATURES, CONFIG, ROOT_DIR
)
from weighters.weighters import get_weighter


def simulate_device_stream(evaluator: BiEdgeTrustEvaluator,
                           R_stream: np.ndarray, Q_stream: np.ndarray,
                           attack_start: int, attack_end: int) -> dict:
    """Simulates a single device timeline and measures latency, recovery, flaps."""
    evaluator.reset()
    T = len(Q_stream)
    states = []
    T_preds = []
    taus = []

    detection_epoch = None
    restoration_epoch = None

    for t in range(T):
        out = evaluator.step(R_stream[t], float(Q_stream[t]))
        st = out["state"]
        states.append(st)
        T_preds.append(out["T_pred"])
        taus.append(out["tau_t"])

        # Detection delay
        if t >= attack_start and t < attack_end:
            if st == 2 and detection_epoch is None:
                detection_epoch = t

        # Restoration time
        if t >= attack_end:
            if st < 2 and restoration_epoch is None:
                restoration_epoch = t

    states = np.array(states)
    T_preds = np.array(T_preds)
    taus = np.array(taus)

    # Metrics
    det_delay = (detection_epoch - attack_start) if detection_epoch is not None else (attack_end - attack_start)
    rec_time = (restoration_epoch - attack_end) if restoration_epoch is not None else (T - attack_end)

    # Flaps (state transitions)
    flaps = int(np.sum(states[1:] != states[:-1]))
    flaps_per_100 = (flaps / T) * 100.0 if T > 0 else 0.0

    # Warning dwell time
    warn_dwell = int(np.sum(states == 1))

    # False Quarantine Rate (before attack onset)
    benign_epochs = attack_start
    false_quar = int(np.sum(states[:benign_epochs] == 2)) if benign_epochs > 0 else 0
    fqr = (false_quar / benign_epochs) * 100.0 if benign_epochs > 0 else 0.0

    return {
        "detection_delay": det_delay,
        "restoration_time": rec_time,
        "flaps_total": flaps,
        "flaps_per_100": flaps_per_100,
        "warn_dwell": warn_dwell,
        "fqr": fqr,
        "states": states,
        "T_preds": T_preds,
        "taus": taus,
    }


def run_e05():
    print("[E5] Running Experiment 5: Dynamic Behaviour in Hysteresis State Machine...")
    out_dir = os.path.join(ROOT_DIR, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)

    # Load dataset to extract benign and attack archetypes
    _, train_df, _, test_df = load_dataset()
    X_tr = train_df[TOP_14_FEATURES].to_numpy()
    bounds = fit_normalization(X_tr, TOP_14_FEATURES)

    # Real normalized flows
    R_benign = apply_normalization(test_df[test_df["binary_label"] == 0][TOP_14_FEATURES].to_numpy(), bounds)
    R_attack = apply_normalization(test_df[test_df["binary_label"] == 1][TOP_14_FEATURES].to_numpy(), bounds)

    master_seed = CONFIG["seeds"]["master_seed"]
    rng = np.random.default_rng(master_seed)

    # Reference window of size 600
    ref_idx = rng.choice(len(X_tr), size=min(600, len(X_tr)), replace=False)
    X_ref = apply_normalization(X_tr[ref_idx], bounds)

    schemes = ["entropy", "critic", "equal"]
    weights = {s: get_weighter(s).fit(X_ref) for s in schemes}

    scenarios = [
        "Sudden_Flood", "Slow_Ramp", "On_Off", "Whitewashing",
        "False_Data_Injection", "Packet_Dropping", "Mixed_Benign_Heavy"
    ]
    populations = [100, 1000]

    scenario_records = []
    timeline_records = []
    admission_records = []

    T_epochs = 120
    t_start, t_end = 30, 80

    for N_devices in populations:
        print(f"  Simulating device population N = {N_devices}...")
        for scen in scenarios:
            for s in schemes:
                evaluator = BiEdgeTrustEvaluator(weights=weights[s])

                delays = []
                recoveries = []
                flaps_list = []
                fqrs = []
                dwells = []

                example_timeline = None

                for dev in range(N_devices):
                    # Build device session based on scenario
                    idx_b = rng.integers(0, len(R_benign), size=T_epochs)
                    idx_a = rng.integers(0, len(R_attack), size=T_epochs)

                    R_dev = R_benign[idx_b].copy()
                    Q_dev = rng.uniform(0.01, 0.08, size=T_epochs) # Low benign attack prob

                    if scen == "Sudden_Flood":
                        R_dev[t_start:t_end] = R_attack[idx_a[t_start:t_end]]
                        Q_dev[t_start:t_end] = rng.uniform(0.85, 0.98, size=(t_end - t_start))

                    elif scen == "Slow_Ramp":
                        ramp = np.linspace(0.0, 1.0, t_end - t_start)
                        for step_i, epoch_t in enumerate(range(t_start, t_end)):
                            w_blend = ramp[step_i]
                            R_dev[epoch_t] = (1 - w_blend) * R_benign[idx_b[epoch_t]] + w_blend * R_attack[idx_a[epoch_t]]
                            Q_dev[epoch_t] = 0.05 + 0.85 * w_blend

                    elif scen == "On_Off":
                        # Alternates every 5 epochs between attack and benign
                        for epoch_t in range(t_start, t_end):
                            if ((epoch_t - t_start) // 5) % 2 == 1:
                                R_dev[epoch_t] = R_attack[idx_a[epoch_t]]
                                Q_dev[epoch_t] = rng.uniform(0.80, 0.95)

                    elif scen == "Whitewashing":
                        # Attacker acts maliciously, gets quarantined, drops out and rejoins at t=60
                        R_dev[t_start:60] = R_attack[idx_a[t_start:60]]
                        Q_dev[t_start:60] = rng.uniform(0.85, 0.95)
                        # Rejoin at 60 with reset state
                        R_dev[60:t_end] = R_attack[idx_a[60:t_end]]
                        Q_dev[60:t_end] = rng.uniform(0.85, 0.95)

                    elif scen == "False_Data_Injection":
                        # Manipulates packet size attributes to mask attack
                        R_dev[t_start:t_end] = R_attack[idx_a[t_start:t_end]]
                        # Artificially inject high benign values for payload features
                        R_dev[t_start:t_end, 7] = 0.95 # Tot size
                        R_dev[t_start:t_end, 11] = 0.95 # Tot sum
                        Q_dev[t_start:t_end] = rng.uniform(0.70, 0.88)

                    elif scen == "Packet_Dropping":
                        # Degrades packet rate and syn count
                        R_dev[t_start:t_end] = R_benign[idx_b[t_start:t_end]]
                        R_dev[t_start:t_end, 0] = 0.01 # Rate dropped
                        R_dev[t_start:t_end, 8] = 0.0 # syn_count dropped
                        Q_dev[t_start:t_end] = rng.uniform(0.40, 0.70)

                    elif scen == "Mixed_Benign_Heavy":
                        # 95% benign with short random 2-epoch bursts
                        burst_epochs = rng.choice(np.arange(t_start, t_end), size=4, replace=False)
                        for b_e in burst_epochs:
                            R_dev[b_e:b_e+2] = R_attack[idx_a[b_e:b_e+2]]
                            Q_dev[b_e:b_e+2] = rng.uniform(0.80, 0.95)

                    sim = simulate_device_stream(evaluator, R_dev, Q_dev, t_start, t_end)
                    delays.append(sim["detection_delay"])
                    recoveries.append(sim["restoration_time"])
                    flaps_list.append(sim["flaps_per_100"])
                    fqrs.append(sim["fqr"])
                    dwells.append(sim["warn_dwell"])

                    if dev == 0 and N_devices == 100:
                        example_timeline = sim

                # Record aggregate scenario performance
                scenario_records.append({
                    "n_devices": N_devices,
                    "scenario": scen,
                    "scheme": s,
                    "mean_detection_delay_epochs": float(np.mean(delays)),
                    "std_detection_delay": float(np.std(delays)),
                    "mean_restoration_time_epochs": float(np.mean(recoveries)),
                    "std_restoration_time": float(np.std(recoveries)),
                    "mean_flaps_per_100": float(np.mean(flaps_list)),
                    "mean_false_quarantine_rate_pct": float(np.mean(fqrs)),
                    "mean_warn_dwell_epochs": float(np.mean(dwells)),
                })

                # Save example timeline for figure F16
                if example_timeline is not None:
                    for ep in range(T_epochs):
                        timeline_records.append({
                            "scenario": scen,
                            "scheme": s,
                            "epoch": ep,
                            "state": int(example_timeline["states"][ep]),
                            "trust_pred": float(example_timeline["T_preds"][ep]),
                            "threshold_tau": float(example_timeline["taus"][ep]),
                        })

    df_scen = pd.DataFrame(scenario_records)
    df_scen.to_csv(os.path.join(out_dir, "e05_dynamic_scenarios.csv"), index=False)
    print("  Saved e05_dynamic_scenarios.csv")

    df_time = pd.DataFrame(timeline_records)
    df_time.to_csv(os.path.join(out_dir, "e05_device_timelines.csv"), index=False)
    print("  Saved e05_device_timelines.csv")

    # --- Admission Decisions Simulation ---
    print("  Evaluating Admission Decisions (First Join, Rejoin Normal, Rejoin Post-Block)...")
    for s in schemes:
        weighter = get_weighter(s)
        w = weights[s]

        # Case 1: First Join of Benign Device
        ev_first = BiEdgeTrustEvaluator(weights=w)
        ev_first.reset(initial_trust=0.5, initial_state=0)
        dec_first = []
        for i in range(10):
            out = ev_first.step(R_benign[i], 0.03)
            dec_first.append(out["state"])
        admitted_first = bool(dec_first[0] == 0)

        # Case 2: Rejoin after Normal Disconnection
        ev_norm = BiEdgeTrustEvaluator(weights=w)
        ev_norm.reset(initial_trust=0.7, initial_state=0)
        dec_norm = []
        for i in range(10):
            out = ev_norm.step(R_benign[i], 0.03)
            dec_norm.append(out["state"])
        admitted_norm = bool(dec_norm[0] == 0)

        # Case 3: Rejoin after Quarantine / Block (Probationary)
        ev_block = BiEdgeTrustEvaluator(weights=w)
        ev_block.reset(initial_trust=0.2, initial_state=1) # Starts in WARNING with low trust
        dec_block = []
        for i in range(10):
            out = ev_block.step(R_benign[i], 0.03)
            dec_block.append(out["state"])
        # Should stay in WARNING for at least 3 epochs before promotion to TRUSTED
        epochs_to_promote = next((idx for idx, st in enumerate(dec_block) if st == 0), 10)

        admission_records.append({
            "scheme": s,
            "first_join_instant_admission": admitted_first,
            "rejoin_normal_instant_admission": admitted_norm,
            "rejoin_post_block_initial_state": "WARNING",
            "epochs_to_confirm_promotion": epochs_to_promote,
            "probation_respected": bool(epochs_to_promote >= 3),
        })

    df_adm = pd.DataFrame(admission_records)
    df_adm.to_csv(os.path.join(out_dir, "e05_admission_decisions.csv"), index=False)
    print("  Saved e05_admission_decisions.csv")
    print("  [E5] Completed successfully.\n")


if __name__ == "__main__":
    run_e05()

