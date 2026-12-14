# PREREGISTERED HYPOTHESES V2: Bi-EdgeTrust Weighting Scheme Comparison (Round 2)

Preregistration Timestamp: 2026-11-15T02:00:00
Status: LOCKED (Preregistered before any experimental executions in Round 2)
Note: In compliance with project integrity rules, no em-dashes or en-dashes are used in this document.

---

## Purpose and Scope

This document preregisters hypotheses H10 through H13 for the Phase 2 diagnostic and decoupled evaluation of attribute weighting inside Bi-EdgeTrust. Original hypotheses H1 through H9 remain verbatim in PREREGISTERED_HYPOTHESES.md and will be evaluated against their original text.

---

## Formal New Hypotheses (H10 to H13)

### Hypothesis H10: Coupling-Dependent Equivalence vs Divergence
- Formulation: With the fixed decision stage, scheme differences in decision metrics (F1, MCC, Balanced Accuracy) are inside the pre-registered equivalence margin (+/- 0.005) when alpha = 1.0 (strong Layer 1 coupling) and exceed the equivalence margin for alpha = 0.0 (decoupled Layer 2 evidence alone), with direction unspecified.
- Confirmation Metric: Paired differences in F1 and MCC between each pair of schemes at alpha = 1.0 and alpha = 0.0 across 25 repeated runs under Protocol P2.
- Statistical Test: 95% bootstrap CI of delta_metric at alpha = 1.0 falls strictly within [-0.005, +0.005]; at alpha = 0.0, the 95% bootstrap CI falls outside [-0.005, +0.005].
- Refutation Condition: Differences exceed the margin at alpha = 1.0, or remain within the margin at alpha = 0.0.

### Hypothesis H11: Worst-Channel Minimax Sensitivity Hierarchy
- Formulation: The minimum attribute weight min_j w_j satisfies the strict hierarchy: min_j w_entropy < min_j w_critic < min_j w_equal (where w_equal = 1/m = 0.0714), and detection of single-channel attacks on the lowest-weight channels is worst for Shannon entropy.
- Confirmation Metric: Analytic and measured min_j w_j per scheme, and empirical detection rate (TPR at validation threshold) under single-channel perturbation (E19 / E21) restricted to each scheme's lowest-weight channel.
- Statistical Test: Measured min_j w_entropy < min_j w_critic < 1/m, and detection TPR on the lowest-weight channel is significantly lower for entropy than for equal weights (p < 0.05).
- Refutation Condition: Any violation of the weight minimum ordering, or entropy detection rate on its minimum channel matching or exceeding equal weights.

### Hypothesis H12: Shrinkage Pareto Efficiency
- Formulation: Linear shrinkage of data-driven weights toward uniform weighting (w_lambda = (1 - lambda) w_data + lambda / m) with lambda >= 0.5 retains at least 95 percent of the best decoupled (E12) ROC-AUC among data-driven variants while raising the minimum attribute weight min_j w_j above 0.035 (50% of the uniform minimax bound).
- Confirmation Metric: Decoupled E12 ROC-AUC and min_j w_j as a function of shrinkage parameter lambda in {0.0, 0.25, 0.5, 0.75, 1.0}.
- Statistical Test: At lambda = 0.5, AUC(w_lambda) >= 0.95 * max(AUC(w_entropy), AUC(w_critic)) and min_j w_lambda >= 0.035.
- Refutation Condition: AUC drops by more than 5% relative to the unconstrained data-driven scheme, or min_j w_j < 0.035 at lambda = 0.5.

### Hypothesis H13: Vulnerability Under Informed White-Box Reference-Window Poisoning
- Formulation: Under targeted white-box reference-window poisoning designed to minimize the weights of top supervised-important attributes, the decoupled (E12) ROC-AUC of CRITIC and Shannon entropy degrades by more than the equivalence margin (+/- 0.005) at attacker contamination fraction f <= 0.20, whereas Equal weights exhibits zero change in weights and zero degradation in E12 ROC-AUC.
- Confirmation Metric: L1 weight displacement and drop in decoupled ROC-AUC as a function of contamination fraction f in {0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30}.
- Statistical Test: For Equal weights, delta_AUC = 0.0000 across all f; for CRITIC and Entropy, AUC(f=0.20) - AUC(f=0.0) < -0.005 with p < 0.01.
- Refutation Condition: Equal weights degrades, or data-driven schemes suffer less than 0.005 AUC loss at f = 0.20.

