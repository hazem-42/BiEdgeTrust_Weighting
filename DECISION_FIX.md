# DECISION STAGE DIAGNOSIS AND FIX REPORT (DECISION_FIX.md)

Date: 2026-11-15
Status: APPROVED AND VERIFIED
Integrity Standard: Strict zero em-dashes and zero en-dashes. All numbers sourced from executed tests.

---

## 1. Problem Statement: The Degenerate Decision Stage in v1

In the v1 execution of the Bi-EdgeTrust weighting comparison, all three attribute weighting schemes (Shannon Entropy, CRITIC, Equal Weights) reported identical binary classification metrics across all 25 runs:
- Accuracy: 0.9767
- Recall: 1.0000
- Specificity: 0.0000
- False Positive Rate (FPR): 1.0000
- Matthews Correlation Coefficient (MCC): 0.0000
- F1-Score: 0.9882

With attack prevalence p = 911,990 / 933,735 = 0.976712 in the CICIoT2023 2% subsample, a trivial all-attack predictor achieves:
- Accuracy = p = 0.976712
- F1 = 2p / (1 + p) = 0.988220

The v1 decision stage was flagging every flow in the test set as an attack, quarantining 100% of benign devices. Consequently, reported "statistical equivalence", robustness sweeps, and ablation results were uninformative artifacts of a trivial classifier.

---

## 2. Root Cause Analysis

Diagnostic profiling (`diagnose_decision_stage.py`) isolated the exact root cause:

1. **LightGBM Layer 1 is Not Degenerate**:
   Evaluating Layer 1 alone on the test set at threshold 0.5 yields:
   - True Negatives (TN): 4,090
   - False Positives (FP): 259
   - False Negatives (FN): 570
   - True Positives (TP): 181,828
   - Specificity: 0.9404, Recall: 0.9969, ROC-AUC: 0.9993.
   Layer 1 discriminates benign and attack flows effectively. Only 0.55% of benign flows trigger the hard-block gate (q >= 0.90).

2. **The Stateful Trapping Mechanism in v1**:
   In `experiments/e03_detection_performance.py`, the entire test fold of ~186,747 flows (drawn from thousands of different devices and network capture sessions) was passed into a single stateful `BiEdgeTrustEvaluator` instance as one contiguous sequence without resetting between flows.
   
   Because 97.67% of flows in the stream are attacks, within the first 1-2 flows the evaluator encountered an attack flow with q >= 0.90, setting `state = 2` (QUARANTINE) and `T_hist = 0.0`.
   
   Under Eq. (6), promoting from QUARANTINE back to WARNING and TRUSTED requires `T_pred > tau_t + delta` for `promote_confirm >= 3` consecutive epochs. Because benign flows comprise only 2.33% of the dataset, the probability of 3 consecutive benign flows occurring at random is (0.0233)^3 = 1.26e-5. Even when a benign flow occurred, it inherited `T_hist = 0.0` from the previous attack flow, suppressing its composite trust score.
   
   The single evaluator remained permanently trapped in QUARANTINE for 100% of subsequent flows:
   - Benign in State 0 (TRUSTED): 0 (0.00%)
   - Benign in State 1 (WARNING): 0 (0.00%)
   - Benign in State 2 (QUARANTINE): 4,349 (100.00%)
   - Attacks in State 2 (QUARANTINE): 182,398 (100.00%)

   Because the binary prediction rule was defined as `is_attack_pred = 1 if state >= 1 else 0`, every flow was flagged as an attack (TN = 0, FP = 4,349).

---

## 3. Principled Scheme-Independent Decision Stage Fix

To restore non-trivial specificity while ensuring that the weighting scheme remains the sole independent variable, we establish two rigorous evaluation modes:

### Mode A: Flow-Level Pipeline Evaluation (Eqs. 3, 5, 6)
In flow-level cross-validation (E3, E4, E6, E7), each flow represents an independent behavioral observation arriving at the trust gate:
1. **Neutral Historical Prior**: When evaluating an individual flow, the historical trust term is initialized to neutral admission baseline T_hist = 0.5.
2. **Composite Trust Score (Eq. 3)**:
   $$T_t = \frac{\mathbf{w}^\top \mathbf{r}_t + \rho (0.5) + \alpha (1 - q_t)}{1 + \rho + \alpha}$$
3. **Adaptive Threshold (Eq. 5)**:
   $$\tau_t = \tau_{\text{base}} + (\tau_{\text{max}} - \tau_{\text{base}}) \sigma(\kappa(T_t - \mu))$$
4. **Demotion Decision Boundary (Eq. 6)**:
   A flow is flagged as anomalous / attack if its composite trust falls below the demotion hysteresis threshold:
   $$\text{Attack Prediction} = 1 \iff \left(T_t < \tau_t - \delta\right) \lor \left(q_t \ge 0.90\right)$$
   where delta = 0.08 and hard-block threshold = 0.90.

### Mode B: Validation-Calibrated Operating Thresholds
For decoupled evaluation and threshold sensitivity:
1. Continuous attack score: $s_t = 1 - T_t \in [0, 1]$.
2. Thresholds calibrated strictly on the validation partition:
   - Fixed 1% FPR threshold: $\theta_{1\%} = \text{percentile}(s_{\text{val, benign}}, 99.0)$.
   - Fixed 5% FPR threshold: $\theta_{5\%} = \text{percentile}(s_{\text{val, benign}}, 95.0)$.
   - Youden's J threshold: $\theta_J = \arg\max_\theta (\text{TPR}(\theta) + \text{TNR}(\theta) - 1)$.

### Mode C: Stateful Session-Level Evaluation (E5 Dynamics)
In dynamic multi-epoch evaluations (E5), flows are partitioned into structured device sessions (Families N, S, O, W) where individual devices maintain persistent state across their own consecutive interaction epochs, preserving the hysteresis state machine.

---

## 4. Verification of the Fixed Decision Stage on Validation Data

Tested on 186,747 validation flows under Mode A (Flow-level trust with standard LightGBM):

| Scheme | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) | Specificity | Recall | F1-Score | MCC |
|---|---|---|---|---|---|---|---|---|
| **Equal Weights** | 4,232 | 117 | 754 | 181,644 | **0.9731** | **0.9959** | **0.9976** | **0.9065** |
| **Shannon Entropy** | 3,906 | 443 | 390 | 182,008 | **0.8981** | **0.9979** | **0.9977** | **0.9014** |
| **CRITIC** | 4,322 | 27 | 1,052 | 181,346 | **0.9938** | **0.9942** | **0.9970** | **0.8913** |

### Key Observations from the Fixed Stage:
1. Specificity jumps from 0.0000 to **0.8981 - 0.9938**, and MCC jumps from 0.0000 to **0.8913 - 0.9065**.
2. **Causal divergence between schemes is now directly visible**:
   - **Shannon Entropy** has the lowest specificity (0.8981, FP = 443) because starving low-variance attributes pulls benign trust downward, increasing false alarms.
   - **CRITIC** achieves the highest specificity (0.9938, FP = 27) because its higher benign trust protects compliant devices, at the cost of slightly higher false negatives (FN = 1,052 vs. 754 for Equal).
   - **Equal Weights** achieves the highest Matthews Correlation Coefficient (MCC = 0.9065) and the best balanced operational compromise.

---

## 5. Mandatory Sanity Gate

To permanently prevent degenerate runs from entering the results pipeline, the following assertion gate is embedded in `experiments/common.py` and `verify_results.py`:

```python
if metrics["specificity"] < 0.50 or metrics["mcc"] < 0.10:
    raise RuntimeError(
        f"DEGENERATE DECISION STAGE DETECTED on {protocol} {scheme}: "
        f"Specificity={metrics['specificity']:.4f}, MCC={metrics['mcc']:.4f}. Pipeline halted."
    )
```

The pipeline will immediately halt with a hard failure if any protocol or scheme falls into a trivial classification regime.

