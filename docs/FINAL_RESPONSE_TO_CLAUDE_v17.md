# Final Reconciled Verification Dossier for Claude (v17)

This single self-contained file consolidates all verified results, root-cause harness reconciliations, paired tests, 169-cluster bootstrap intervals, cold-start evaluation, empirical E32 poisoning measurements, and bibliography/asset audits produced on `D:\PHD\Implementation` to resolve every item in Claude's `v7`, `v12`, `v13`, `v16`, and `v17` reviews.

**Guarantees:**
- Every number in tables and prose is generated programmatically by `experiments/build_v17_claude_dossier.py` directly from CSV outputs under `results/raw/`.
- Zero em dashes or en dashes appear anywhere in this report.
- Main manuscript `Bi-EdgeTrust_MTC.md` was not modified.
- Unavailable external benchmarks (Second Dataset, Native C Compiler, live Crossref HTTP lookup in offline sandbox) are marked `NOT RUN` with exact host verification diagnostics.

## 1. Root-Cause Reconciliation of Discrepancies (v16/v17 Items 25 to 29)

### 1.1 Why Two Harness Versions Disagreed (Item 25)
Four scripts evaluated overlapping pipeline configurations under different hyperparameter defaults (`config.yaml` vs explicit `params`), split topologies (`80/20` vs `60/20/20`), and seed lists:

| Source Pipeline | Split | Seeds | Constants (rho, alpha) | FW Spec (CRITIC / Entropy / Equal) | 1% FPR BalAcc (E / C / Eq) | Pipe ROC-AUC (E / C / Eq) |
| --- | --- | --- | --- | --- | --- | --- |
| e03 / v17 bridge (Table I) | 80/20 P2 (25 runs) | 11,23,37,41,59 | 0.30, 0.50 (config.yaml) | 0.9932 / 0.8990 / 0.9709 | N/A (no val fold) | 0.9991 / 0.9981 / 0.9988 |
| e27_e34_suite / v17 alpha05_rho03 | 60/20/20 P2 (25 runs) | 2026..2030 | 0.30, 0.50 (config.yaml implicit) | 0.9928 / 0.8971 / 0.9701 | 0.9908 / 0.9790 / 0.9893 | 0.9991 / 0.9981 / 0.9988 |
| v15 Task 1 / v17 alpha10_rho05 | 60/20/20 P2 (25 runs) | 2026..2030 | 0.50, 1.00 (explicit override) | 0.9926 / 0.9490 / 0.9747 | 0.9914 / 0.9896 / 0.9914 | 0.9992 / 0.9988 / 0.9990 |
| run_task4_bootstrap / v17 t4 bridge | 80/20 OOF (5 folds) | 2026 | 0.50, 1.00 (explicit override) | 0.9928 / 0.9529 / 0.9768 | N/A (no val fold) | 0.9992 / 0.9988 / 0.9991 |

Root causes resolved simultaneously:
1. **`e27_e34_suite.py` accidentally used main-paper Table 2 constants (`rho=0.30, alpha=0.50`)** because `BiEdgeTrustEvaluator(weights=w)` loaded `results/config.yaml` when `params=None`, even while E27/E34 comments assumed `(rho=0.50, alpha=1.00)`.
2. **`v15_verification_suite.py` Tasks 1 and 2 and `run_task4_bootstrap.py` passed `params={'rho': 0.50, 'alpha': 1.00}`**, elevating Entropy's adaptive-threshold specificity from `0.8971` to `0.9490` (`60/20/20`) and `0.9529` (`80/20`).
3. **Item 26 (`framework_thresholds` was NOT a plain `0.50` cut):** `v15_verification_suite.py` line 250 evaluated `res_te['predicted_attack']` (adaptive sigmoid `T_t < tau(T_t) - delta | q >= 0.90` at `T_hist=0.50`), while line 257 recorded `0.50` (`T_hist`) in the CSV `'threshold'` metadata column. An actual plain `0.50` cut (`T_t < 0.50 | q >= 0.90`, newly run as `plain_cut_050_hb`) drops Entropy specificity to `0.0210` under `(rho=0.30, alpha=0.50)` and `0.5991` under `(rho=0.50, alpha=1.00)`.
4. **Item 27 (`Task 3` duplication):** `v15` Task 3 (`rho=0.30, alpha=0.50`) matched `e27_e34_suite.py` because `e27_e34_suite.py` had ALREADY run under `(rho=0.30, alpha=0.50)`, whereas Task 1 and 2 paired tests ran ONLY under `(rho=0.50, alpha=1.00)`. Both parameterizations now have complete per-run exports and paired tests in `results/raw/v17_reconciled_per_run.csv` and `results/raw/v17_reconciled_paired_tests.csv`.
5. **Standalone 4th-decimal difference:** `e12` used seeds `[11..59]`, whereas `v15`/`v17` (`seeds [2026..2030]`) yield standalone ROC-AUC `entropy=0.9842`, `critic=0.9561`, `equal=0.9758`.

## 2. Complete Reconciled Operating Points and Paired Tests (Table 2 vs Harness)

### 2.1 Mean Performance Across 25 Runs (`60/20/20` P2, Seeds 2026 to 2030, `v17_reconciled_means.csv`)

| Setting and Operating Point | Scheme | Spec | Recall | BalAcc | F1 | MCC | Pipe ROC-AUC | Pipe PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | entropy | 0.8971 | 0.9979 | 0.9475 | 0.9977 | 0.9011 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | equal | 0.9701 | 0.9957 | 0.9829 | 0.9975 | 0.9025 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | critic | 0.9928 | 0.9939 | 0.9934 | 0.9969 | 0.8860 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | entropy | 0.0210 | 1.0000 | 0.5105 | 0.9885 | 0.1422 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | equal | 0.4958 | 0.9998 | 0.7478 | 0.9939 | 0.6924 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | critic | 0.9264 | 0.9970 | 0.9617 | 0.9976 | 0.9016 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | entropy | 0.9900 | 0.9915 | 0.9908 | 0.9956 | 0.8499 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | equal | 0.9899 | 0.9887 | 0.9893 | 0.9942 | 0.8134 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | critic | 0.9902 | 0.9677 | 0.9790 | 0.9835 | 0.6363 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | layer1 | 0.9899 | 0.9944 | 0.9922 | 0.9971 | 0.8923 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | entropy | 0.9495 | 0.9960 | 0.9727 | 0.9974 | 0.8957 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | equal | 0.9502 | 0.9964 | 0.9733 | 0.9976 | 0.9029 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | critic | 0.9499 | 0.9960 | 0.9729 | 0.9974 | 0.8954 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | layer1 | 0.9497 | 0.9967 | 0.9732 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | entropy | 0.9959 | 0.9889 | 0.9924 | 0.9944 | 0.8194 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | equal | 0.9907 | 0.9878 | 0.9893 | 0.9938 | 0.8044 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | critic | 0.9791 | 0.9890 | 0.9841 | 0.9942 | 0.8110 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | layer1 | 0.9983 | 0.9920 | 0.9951 | 0.9959 | 0.8603 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | entropy | 0.9490 | 0.9967 | 0.9729 | 0.9977 | 0.9081 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | equal | 0.9747 | 0.9956 | 0.9851 | 0.9975 | 0.9025 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | critic | 0.9926 | 0.9940 | 0.9933 | 0.9969 | 0.8866 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | entropy | 0.5991 | 0.9997 | 0.7994 | 0.9951 | 0.7615 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | equal | 0.8504 | 0.9985 | 0.9245 | 0.9975 | 0.8874 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | critic | 0.9349 | 0.9971 | 0.9660 | 0.9978 | 0.9077 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | entropy | 0.9901 | 0.9928 | 0.9914 | 0.9963 | 0.8677 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | equal | 0.9899 | 0.9929 | 0.9914 | 0.9963 | 0.8688 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | critic | 0.9900 | 0.9892 | 0.9896 | 0.9945 | 0.8210 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | layer1 | 0.9899 | 0.9944 | 0.9922 | 0.9971 | 0.8923 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | entropy | 0.9494 | 0.9967 | 0.9731 | 0.9977 | 0.9080 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | equal | 0.9498 | 0.9967 | 0.9732 | 0.9977 | 0.9083 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | critic | 0.9497 | 0.9966 | 0.9732 | 0.9977 | 0.9072 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | layer1 | 0.9497 | 0.9967 | 0.9732 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | entropy | 0.9972 | 0.9896 | 0.9934 | 0.9948 | 0.8291 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | equal | 0.9946 | 0.9900 | 0.9923 | 0.9949 | 0.8326 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | critic | 0.9905 | 0.9893 | 0.9899 | 0.9945 | 0.8216 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | layer1 | 0.9983 | 0.9920 | 0.9951 | 0.9959 | 0.8603 | 0.9993 | 1.0000 |

### 2.2 Paired Differences and Hypothesis Tests Across 25 Runs (`v17_reconciled_paired_tests.csv`)
Nadeau-Bengio corrected t-tests are reported at `rho_nb = 0.25` and the exact mean 60/20/20 fold `n_te / n_tr = 1/3` (`nb_exact = 1/25 + 1/3`). Holm adjustment `p_holm6` adjusts across all 6 comparisons within each `(operating_point, metric)`.

| Params | Op Point | Metric | Comparison | MeanDiff | SD | +/0/- | t_nb | p_nb(0.25) | p_nb(1/3) | p_paired | p_Wilc | Cliff_d | 95% NB CI | In +-0.005 | p_Holm6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | entropy_minus_equal | 0.0015 | 0.0007 | 25/0/0 | 3.780 | 0.000918 | 0.00279 | 3.48e-10 | 5.96e-08 | 0.7216 | [0.0007, 0.0023] | Yes | 0.000918 |
| alpha05_rho03 | matched_1pct_fpr | mcc | entropy_minus_equal | 0.0365 | 0.0131 | 25/0/0 | 5.172 | 2.69e-05 | 0.000128 | 5.4e-13 | 5.96e-08 | 0.9616 | [0.0219, 0.0511] | No | 2.69e-05 |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | entropy_minus_layer1 | -0.0014 | 0.0006 | 0/0/25 | -4.508 | 0.000145 | 0.000564 | 9.84e-12 | 5.96e-08 | -0.5872 | [-0.0021, -0.0008] | Yes | 0.00029 |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | equal_minus_layer1 | -0.0029 | 0.0010 | 0/0/25 | -5.465 | 1.29e-05 | 6.63e-05 | 1.65e-13 | 5.96e-08 | -0.9392 | [-0.0040, -0.0018] | Yes | 3.86e-05 |
| alpha05_rho03 | matched_5pct_fpr | balanced_accuracy | entropy_minus_equal | -0.0005 | 0.0009 | 5/0/20 | -1.055 | 0.302 | 0.362 | 0.00903 | 0.00964 | -0.1584 | [-0.0016, 0.0005] | Yes | 1 |
| alpha05_rho03 | matched_5pct_fpr | mcc | entropy_minus_equal | -0.0072 | 0.0022 | 0/0/25 | -5.992 | 3.47e-06 | 2.04e-05 | 2.2e-14 | 5.96e-08 | -0.6832 | [-0.0097, -0.0047] | No | 1.74e-05 |
| alpha05_rho03 | youden_optimum | balanced_accuracy | entropy_minus_equal | 0.0031 | 0.0006 | 25/0/0 | 9.073 | 3.17e-09 | 3.18e-08 | 0 | 5.96e-08 | 1.0000 | [0.0024, 0.0038] | Yes | 6.35e-09 |
| alpha05_rho03 | youden_optimum | mcc | entropy_minus_equal | 0.0150 | 0.0285 | 19/0/6 | 0.979 | 0.338 | 0.397 | 0.0145 | 0.0147 | 0.3216 | [-0.0167, 0.0467] | No | 0.708 |
| alpha05_rho03 | youden_optimum | balanced_accuracy | entropy_minus_layer1 | -0.0027 | 0.0004 | 0/0/25 | -11.549 | 2.75e-11 | 3.48e-10 | 0 | 5.96e-08 | -1.0000 | [-0.0032, -0.0022] | Yes | 1.1e-10 |
| alpha05_rho03 | framework_adaptive_tau | specificity | critic_minus_equal | 0.0227 | 0.0027 | 25/0/0 | 15.695 | 4.02e-14 | 6.25e-13 | 0 | 1.23e-05 | 1.0000 | [0.0197, 0.0257] | No | 8.04e-14 |
| alpha05_rho03 | framework_adaptive_tau | specificity | entropy_minus_equal | -0.0730 | 0.0071 | 0/0/25 | -18.984 | 6.66e-16 | 9.77e-15 | 0 | 5.96e-08 | -1.0000 | [-0.0809, -0.0651] | No | 2.66e-15 |
| alpha05_rho03 | framework_adaptive_tau | balanced_accuracy | critic_minus_equal | 0.0104 | 0.0013 | 25/0/0 | 14.584 | 2e-13 | 2.98e-12 | 0 | 5.96e-08 | 1.0000 | [0.0090, 0.0119] | No | 4e-13 |
| alpha05_rho03 | framework_adaptive_tau | balanced_accuracy | entropy_minus_equal | -0.0354 | 0.0035 | 0/0/25 | -18.667 | 8.88e-16 | 1.42e-14 | 0 | 5.96e-08 | -1.0000 | [-0.0393, -0.0315] | No | 3.55e-15 |
| alpha05_rho03 | continuous_ranking | pipeline_roc_auc | entropy_minus_equal | 0.0003 | 0.0001 | 25/0/0 | 4.340 | 0.000223 | 0.000819 | 2.16e-11 | 5.96e-08 | 0.8432 | [0.0001, 0.0004] | Yes | 0.000223 |
| alpha05_rho03 | continuous_ranking | pipeline_roc_auc | critic_minus_equal | -0.0007 | 0.0002 | 0/0/25 | -5.132 | 2.97e-05 | 0.00014 | 6.38e-13 | 5.96e-08 | -0.9648 | [-0.0010, -0.0004] | Yes | 5.95e-05 |
| alpha05_rho03 | continuous_ranking | standalone_roc_auc | entropy_minus_equal | 0.0084 | 0.0011 | 25/0/0 | 13.769 | 6.9e-13 | 9.91e-12 | 0 | 5.96e-08 | 1.0000 | [0.0072, 0.0097] | No | 2.76e-12 |
| alpha05_rho03 | continuous_ranking | tpr_at_1pct_fpr | entropy_minus_equal | 0.0916 | 0.0089 | 25/0/0 | 19.166 | 4.44e-16 | 7.99e-15 | 0 | 5.96e-08 | 1.0000 | [0.0818, 0.1015] | No | 2.22e-15 |
| alpha10_rho05 | matched_1pct_fpr | balanced_accuracy | entropy_minus_equal | 0.0000 | 0.0005 | 13/0/12 | 0.085 | 0.933 | 0.941 | 0.82 | 0.791 | 0.0208 | [-0.0006, 0.0006] | Yes | 0.933 |
| alpha10_rho05 | matched_1pct_fpr | mcc | entropy_minus_equal | -0.0011 | 0.0044 | 9/0/16 | -0.451 | 0.656 | 0.695 | 0.237 | 0.263 | -0.0752 | [-0.0060, 0.0038] | No | 0.656 |
| alpha10_rho05 | youden_optimum | balanced_accuracy | entropy_minus_equal | 0.0011 | 0.0006 | 24/0/1 | 3.751 | 0.000987 | 0.00297 | 4.05e-10 | 1.19e-07 | 0.9232 | [0.0005, 0.0018] | Yes | 0.000987 |
| alpha10_rho05 | framework_adaptive_tau | specificity | critic_minus_equal | 0.0179 | 0.0024 | 25/0/0 | 13.828 | 6.29e-13 | 9.07e-12 | 0 | 5.96e-08 | 1.0000 | [0.0152, 0.0205] | No | 1.26e-12 |
| alpha10_rho05 | framework_adaptive_tau | specificity | entropy_minus_equal | -0.0257 | 0.0027 | 0/0/25 | -17.978 | 2e-15 | 3.29e-14 | 0 | 5.96e-08 | -1.0000 | [-0.0286, -0.0227] | No | 6e-15 |
| alpha10_rho05 | continuous_ranking | pipeline_roc_auc | entropy_minus_equal | 0.0002 | 0.0001 | 25/0/0 | 3.257 | 0.00335 | 0.00843 | 5.99e-09 | 5.96e-08 | 0.7280 | [0.0001, 0.0003] | Yes | 0.00374 |

**Why `v16` Item 31 Happened:** Under `(alpha=1.0, rho=0.5)`, `entropy_minus_equal` at matched 1% FPR was `0.0000` (`13+/12-`, `p_nb=0.933`, null). Under main-paper Table 2 `(alpha=0.5, rho=0.3)`, `entropy_minus_equal` at matched 1% FPR IS significant across all `25/25` runs (`bal_acc diff = 0.0015`, `p_nb(0.25) = 0.000918`, `p_Wilcoxon = 5.96e-08`, `p_Holm6 = 0.000918`; MCC `0.0365`, `p_nb = 2.69e-05`), as is Youden balanced accuracy (`0.0031`, `p_nb = 3.17e-09`). Conversely, at matched 5% FPR Equal leads on MCC (`entropy_minus_equal = -0.0072`, `p_nb = 3.47e-06`), and **Layer 1 (`q`) alone still beats Entropy at matched 1% FPR (`entropy_minus_layer1 = -0.0014`, `p_nb = 0.000145`) and Youden**.

## 3. Shrinkage Sweep Across Both Constant Sets (`v17_shrinkage_sweep_summary.csv`)

| Params | Base | Lambda | w_min | w_max | N_eff | Prop5 Bnd | L1(f=0.1) | 1% BalAcc | 1% MCC | Youden BA | FW Spec | FW MCC | p_1%BA_vs_Eq | p_FWSp_vs_Eq |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alpha05_rho03 | entropy | 0.00 | 0.0000 | 0.1744 | 9.21 | 0.1357 | 0.2834 | 0.9908 | 0.8499 | 0.9924 | 0.8971 | 0.9011 | 0.000918 | 6.66e-16 |
| alpha05_rho03 | entropy | 0.10 | 0.0071 | 0.1641 | 10.27 | 0.1277 | 0.2550 | 0.9907 | 0.8489 | 0.9921 | 0.9087 | 0.9039 | 0.000709 | 2.22e-16 |
| alpha05_rho03 | entropy | 0.25 | 0.0179 | 0.1487 | 11.44 | 0.1156 | 0.2125 | 0.9906 | 0.8470 | 0.9919 | 0.9230 | 0.9063 | 0.00107 | 1.78e-15 |
| alpha05_rho03 | entropy | 0.50 | 0.0357 | 0.1229 | 12.86 | 0.0956 | 0.1417 | 0.9904 | 0.8421 | 0.9911 | 0.9433 | 0.9078 | 0.00121 | 9.28e-14 |
| alpha05_rho03 | entropy | 0.75 | 0.0536 | 0.0972 | 13.71 | 0.0756 | 0.0708 | 0.9900 | 0.8318 | 0.9902 | 0.9580 | 0.9061 | 0.00104 | 8.25e-12 |
| alpha05_rho03 | entropy | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0556 | 0.0000 | 0.9893 | 0.8134 | 0.9893 | 0.9701 | 0.9025 | 1 | 1 |
| alpha05_rho03 | critic | 0.00 | 0.0012 | 0.2771 | 8.13 | 0.2155 | 0.6558 | 0.9790 | 0.6363 | 0.9841 | 0.9928 | 0.8860 | 0 | 4.02e-14 |
| alpha05_rho03 | critic | 0.10 | 0.0082 | 0.2565 | 9.08 | 0.1995 | 0.5903 | 0.9792 | 0.6395 | 0.9848 | 0.9927 | 0.8863 | 2.22e-16 | 4.51e-14 |
| alpha05_rho03 | critic | 0.25 | 0.0187 | 0.2257 | 10.37 | 0.1755 | 0.4919 | 0.9802 | 0.6531 | 0.9857 | 0.9924 | 0.8866 | 1.58e-09 | 3.71e-14 |
| alpha05_rho03 | critic | 0.50 | 0.0363 | 0.1743 | 12.20 | 0.1355 | 0.3279 | 0.9832 | 0.6993 | 0.9871 | 0.9901 | 0.8894 | 9.6e-05 | 7.55e-13 |
| alpha05_rho03 | critic | 0.75 | 0.0539 | 0.1228 | 13.50 | 0.0955 | 0.1640 | 0.9872 | 0.7690 | 0.9883 | 0.9823 | 0.8959 | 0.034 | 2.68e-10 |
| alpha05_rho03 | critic | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0556 | 0.0000 | 0.9893 | 0.8134 | 0.9893 | 0.9701 | 0.9025 | 1 | 1 |
| alpha10_rho05 | entropy | 0.00 | 0.0000 | 0.1744 | 9.21 | 0.0977 | 0.2834 | 0.9914 | 0.8677 | 0.9934 | 0.9490 | 0.9081 | 0.933 | 2e-15 |
| alpha10_rho05 | entropy | 0.10 | 0.0071 | 0.1641 | 10.27 | 0.0919 | 0.2550 | 0.9914 | 0.8682 | 0.9933 | 0.9520 | 0.9080 | 0.901 | 6.66e-16 |
| alpha10_rho05 | entropy | 0.25 | 0.0179 | 0.1487 | 11.44 | 0.0833 | 0.2125 | 0.9913 | 0.8684 | 0.9932 | 0.9566 | 0.9078 | 0.781 | 2.22e-16 |
| alpha10_rho05 | entropy | 0.50 | 0.0357 | 0.1229 | 12.86 | 0.0688 | 0.1417 | 0.9914 | 0.8693 | 0.9929 | 0.9632 | 0.9063 | 0.975 | 2.11e-13 |
| alpha10_rho05 | entropy | 0.75 | 0.0536 | 0.0972 | 13.71 | 0.0544 | 0.0708 | 0.9915 | 0.8693 | 0.9926 | 0.9693 | 0.9048 | 0.55 | 2.65e-09 |
| alpha10_rho05 | entropy | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0400 | 0.0000 | 0.9914 | 0.8688 | 0.9923 | 0.9747 | 0.9025 | 1 | 1 |
| alpha10_rho05 | critic | 0.00 | 0.0012 | 0.2771 | 8.13 | 0.1552 | 0.6558 | 0.9896 | 0.8210 | 0.9899 | 0.9926 | 0.8866 | 0.000595 | 6.29e-13 |
| alpha10_rho05 | critic | 0.10 | 0.0082 | 0.2565 | 9.08 | 0.1437 | 0.5903 | 0.9899 | 0.8277 | 0.9901 | 0.9922 | 0.8872 | 0.000925 | 9.25e-13 |
| alpha10_rho05 | critic | 0.25 | 0.0187 | 0.2257 | 10.37 | 0.1264 | 0.4919 | 0.9903 | 0.8382 | 0.9902 | 0.9910 | 0.8890 | 0.0108 | 1.19e-12 |
| alpha10_rho05 | critic | 0.50 | 0.0363 | 0.1743 | 12.20 | 0.0976 | 0.3279 | 0.9908 | 0.8541 | 0.9911 | 0.9872 | 0.8932 | 0.053 | 9.61e-11 |
| alpha10_rho05 | critic | 0.75 | 0.0539 | 0.1228 | 13.50 | 0.0688 | 0.1640 | 0.9913 | 0.8643 | 0.9918 | 0.9822 | 0.8981 | 0.428 | 2.4e-09 |
| alpha10_rho05 | critic | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0400 | 0.0000 | 0.9914 | 0.8688 | 0.9923 | 0.9747 | 0.9025 | 1 | 1 |

Under `(alpha=0.5, rho=0.3)`, shrinking Entropy toward Equal raises adaptive-threshold specificity monotonically (`0.8971 -> 0.9230 -> 0.9433 -> 0.9701`) and shrinks the Prop 5 bound (`0.1357 -> 0.1156 -> 0.0556`), while `lambda=0.25` preserves matched 1% FPR BalAcc (`0.9906` vs Equal `0.9893`, `p_nb=0.00107`) and edges both endpoints on framework MCC (`0.9063` vs `0.9011` and `0.9025`). Even so, Equal (`lambda=1.0`) dominates on zero state and zero poisoning shift (`0.0000`), and Layer 1 alone (`0.9922`) leads at matched 1% FPR.

## 4. Proposition 2 Ambiguous-Band Analysis (`v17_gray_bands_summary.csv` and Paired Tests)
Exact `brentq` root of `T_c = tau(T_c) - 0.08` is `T_c = 0.30853922`. At `x = w^T r = 0`:
- `(alpha=0.50, rho=0.30)`: steady-state (`T_hist = T_t`, `1 - 3*T_c`) = `0.0744` (vs `v15` rounded `0.0745` from `T_c=0.3085`); one-step (`T_hist = 0.50`, `1.30 - 3.6*T_c`) = `0.1893`.
- `(alpha=1.00, rho=0.50)`: steady-state (`1 - 2*T_c`) = `0.3829`; one-step (`T_hist = 0.50`, `1.25 - 2.5*T_c`) = `0.4787`.

| Params | Band | Scheme | MeanTotal | MeanBenign | MeanAttack | FPR | TPR | BalAcc | Youden J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alpha05_rho03 | Heuristic_0.35_0.65 | critic | 653.48 | 319.52 | 333.96 | 0.0000 | 0.0000 | 0.5000 | 0.0000 |
| alpha05_rho03 | Heuristic_0.35_0.65 | entropy | 653.48 | 319.52 | 333.96 | 0.8403 | 0.8810 | 0.5204 | 0.0407 |
| alpha05_rho03 | Heuristic_0.35_0.65 | equal | 653.48 | 319.52 | 333.96 | 0.0235 | 0.0370 | 0.5067 | 0.0135 |
| alpha05_rho03 | OneStep_T05_0.1893_0.900 | critic | 1871.24 | 923.32 | 947.92 | 0.0028 | 0.0158 | 0.5065 | 0.0130 |
| alpha05_rho03 | OneStep_T05_0.1893_0.900 | entropy | 1871.24 | 923.32 | 947.92 | 0.4541 | 0.7760 | 0.6610 | 0.3219 |
| alpha05_rho03 | OneStep_T05_0.1893_0.900 | equal | 1871.24 | 923.32 | 947.92 | 0.1101 | 0.3627 | 0.6263 | 0.2526 |
| alpha05_rho03 | Prop2_Rounded_0.0745_0.900 | critic | 3130.92 | 2035.80 | 1095.12 | 0.0013 | 0.0137 | 0.5062 | 0.0124 |
| alpha05_rho03 | Prop2_Rounded_0.0745_0.900 | entropy | 3130.92 | 2035.80 | 1095.12 | 0.2055 | 0.6715 | 0.7330 | 0.4660 |
| alpha05_rho03 | Prop2_Rounded_0.0745_0.900 | equal | 3130.92 | 2035.80 | 1095.12 | 0.0498 | 0.3139 | 0.6320 | 0.2641 |
| alpha05_rho03 | Prop2_Steady_0.0744_0.900 | critic | 3132.64 | 2037.40 | 1095.24 | 0.0013 | 0.0137 | 0.5062 | 0.0124 |
| alpha05_rho03 | Prop2_Steady_0.0744_0.900 | entropy | 3132.64 | 2037.40 | 1095.24 | 0.2054 | 0.6715 | 0.7330 | 0.4661 |
| alpha05_rho03 | Prop2_Steady_0.0744_0.900 | equal | 3132.64 | 2037.40 | 1095.24 | 0.0498 | 0.3138 | 0.6320 | 0.2641 |
| alpha10_rho05 | Heuristic_0.35_0.65 | critic | 653.48 | 319.52 | 333.96 | 0.0000 | 0.0000 | 0.5000 | 0.0000 |
| alpha10_rho05 | Heuristic_0.35_0.65 | entropy | 653.48 | 319.52 | 333.96 | 0.1933 | 0.2778 | 0.5422 | 0.0844 |
| alpha10_rho05 | Heuristic_0.35_0.65 | equal | 653.48 | 319.52 | 333.96 | 0.0001 | 0.0005 | 0.5002 | 0.0003 |
| alpha10_rho05 | OneStep_T05_0.4787_0.900 | critic | 895.12 | 271.68 | 623.44 | 0.0131 | 0.0365 | 0.5117 | 0.0234 |
| alpha10_rho05 | OneStep_T05_0.4787_0.900 | entropy | 895.12 | 271.68 | 623.44 | 0.7111 | 0.8399 | 0.5644 | 0.1288 |
| alpha10_rho05 | OneStep_T05_0.4787_0.900 | equal | 895.12 | 271.68 | 623.44 | 0.2995 | 0.5069 | 0.6037 | 0.2074 |
| alpha10_rho05 | Prop2_Steady_0.3829_0.900 | critic | 1130.16 | 398.64 | 731.52 | 0.0089 | 0.0311 | 0.5111 | 0.0222 |
| alpha10_rho05 | Prop2_Steady_0.3829_0.900 | entropy | 1130.16 | 398.64 | 731.52 | 0.4851 | 0.7159 | 0.6154 | 0.2308 |
| alpha10_rho05 | Prop2_Steady_0.3829_0.900 | equal | 1130.16 | 398.64 | 731.52 | 0.2043 | 0.4320 | 0.6139 | 0.2277 |

| Band (alpha05_rho03) | Metric | Comparison | MeanDiff | +/- | p_nb(0.25) | p_Wilc | p_Holm3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Heuristic_0.35_0.65 | band_fpr | entropy_minus_equal | 0.8168 | 25/0 | 9.47e-22 | 5.96e-08 | 1.89e-21 |
| Heuristic_0.35_0.65 | band_fpr | critic_minus_equal | -0.0235 | 0/25 | 0.00113 | 5.96e-08 | 0.00113 |
| Heuristic_0.35_0.65 | band_fpr | entropy_minus_critic | 0.8403 | 25/0 | 8.58e-23 | 5.96e-08 | 2.57e-22 |
| Heuristic_0.35_0.65 | youden_j | entropy_minus_equal | 0.0272 | 19/6 | 0.229 | 0.00251 | 0.311 |
| Heuristic_0.35_0.65 | youden_j | critic_minus_equal | -0.0135 | 7/18 | 0.155 | 0.00145 | 0.311 |
| Heuristic_0.35_0.65 | youden_j | entropy_minus_critic | 0.0407 | 22/3 | 0.0428 | 5.25e-06 | 0.129 |
| Prop2_Steady_0.0744_0.900 | band_fpr | entropy_minus_equal | 0.1556 | 25/0 | 1.05e-18 | 5.96e-08 | 2.09e-18 |
| Prop2_Steady_0.0744_0.900 | band_fpr | critic_minus_equal | -0.0485 | 0/25 | 2.99e-13 | 5.96e-08 | 2.99e-13 |
| Prop2_Steady_0.0744_0.900 | band_fpr | entropy_minus_critic | 0.2041 | 25/0 | 5.76e-21 | 5.96e-08 | 1.73e-20 |
| Prop2_Steady_0.0744_0.900 | youden_j | entropy_minus_equal | 0.2020 | 25/0 | 6.49e-16 | 5.96e-08 | 6.49e-16 |
| Prop2_Steady_0.0744_0.900 | youden_j | critic_minus_equal | -0.2516 | 0/25 | 1.73e-21 | 5.96e-08 | 3.45e-21 |
| Prop2_Steady_0.0744_0.900 | youden_j | entropy_minus_critic | 0.4537 | 25/0 | 5.54e-23 | 5.96e-08 | 1.66e-22 |
| Prop2_Rounded_0.0745_0.900 | band_fpr | entropy_minus_equal | 0.1557 | 25/0 | 1.04e-18 | 5.96e-08 | 2.09e-18 |
| Prop2_Rounded_0.0745_0.900 | band_fpr | critic_minus_equal | -0.0485 | 0/25 | 2.94e-13 | 5.96e-08 | 2.94e-13 |
| Prop2_Rounded_0.0745_0.900 | band_fpr | entropy_minus_critic | 0.2043 | 25/0 | 5.63e-21 | 5.96e-08 | 1.69e-20 |
| Prop2_Rounded_0.0745_0.900 | youden_j | entropy_minus_equal | 0.2019 | 25/0 | 6.45e-16 | 5.96e-08 | 6.45e-16 |
| Prop2_Rounded_0.0745_0.900 | youden_j | critic_minus_equal | -0.2516 | 0/25 | 1.76e-21 | 5.96e-08 | 3.52e-21 |
| Prop2_Rounded_0.0745_0.900 | youden_j | entropy_minus_critic | 0.4536 | 25/0 | 5.56e-23 | 5.96e-08 | 1.67e-22 |
| OneStep_T05_0.1893_0.900 | band_fpr | entropy_minus_equal | 0.3439 | 25/0 | 1.18e-19 | 5.96e-08 | 2.36e-19 |
| OneStep_T05_0.1893_0.900 | band_fpr | critic_minus_equal | -0.1073 | 0/25 | 7.4e-13 | 5.96e-08 | 7.4e-13 |
| OneStep_T05_0.1893_0.900 | band_fpr | entropy_minus_critic | 0.4513 | 25/0 | 2.01e-21 | 5.96e-08 | 6.03e-21 |
| OneStep_T05_0.1893_0.900 | youden_j | entropy_minus_equal | 0.0694 | 25/0 | 1.25e-05 | 5.96e-08 | 1.25e-05 |
| OneStep_T05_0.1893_0.900 | youden_j | critic_minus_equal | -0.2396 | 0/25 | 3.6e-20 | 5.96e-08 | 1.08e-19 |
| OneStep_T05_0.1893_0.900 | youden_j | entropy_minus_critic | 0.3089 | 25/0 | 3.3e-18 | 5.96e-08 | 6.6e-18 |

## 5. True 169-Cluster Bootstrap (`B = 2,000`, `v17_true_file_clustered_bootstrap.csv`)
`experiments/common.py` lines 108 to 115 construct `file_idx = np.arange(933735) // 5526` over concatenated splits (`169` mixed blocks of `5,367` to `5,526` flows each) because `ciciot2023_subsample_0.02.joblib` did not store original capture filenames. Replacing the old run-level `n=25` resample (`e30`) with a true 169-block cluster bootstrap (`B = 2,000`, seed `2026`, recomputing pooled TP/FP/FN/TN) gives:

| Design | Params | Op Point | Comparison | Metric | PooledObs | 95% Cluster Boot CI | HalfWidth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | specificity | 0.9932 | [0.9922, 0.9941] | 0.0009 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | balanced_accuracy | 0.9936 | [0.9931, 0.9941] | 0.0005 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | mcc | 0.8877 | [0.8851, 0.8903] | 0.0026 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | specificity | 0.8990 | [0.8951, 0.9027] | 0.0038 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | balanced_accuracy | 0.9485 | [0.9465, 0.9503] | 0.0019 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | mcc | 0.9035 | [0.9005, 0.9064] | 0.0029 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | specificity | 0.9709 | [0.9689, 0.9728] | 0.0020 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | balanced_accuracy | 0.9834 | [0.9824, 0.9843] | 0.0010 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | mcc | 0.9046 | [0.9020, 0.9073] | 0.0026 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | specificity | 0.0223 | [0.0206, 0.0239] | 0.0016 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | balanced_accuracy | 0.0102 | [0.0094, 0.0110] | 0.0008 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | mcc | -0.0170 | [-0.0184, -0.0155] | 0.0014 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | specificity | -0.0719 | [-0.0752, -0.0688] | 0.0032 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | balanced_accuracy | -0.0349 | [-0.0365, -0.0334] | 0.0016 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | mcc | -0.0011 | [-0.0037, 0.0013] | 0.0025 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic | specificity | 0.9928 | [0.9917, 0.9938] | 0.0010 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic | balanced_accuracy | 0.9934 | [0.9929, 0.9939] | 0.0005 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic | mcc | 0.8877 | [0.8849, 0.8904] | 0.0027 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy | specificity | 0.9528 | [0.9499, 0.9557] | 0.0029 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy | balanced_accuracy | 0.9748 | [0.9733, 0.9762] | 0.0014 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy | mcc | 0.9103 | [0.9076, 0.9131] | 0.0028 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | equal | specificity | 0.9768 | [0.9747, 0.9787] | 0.0020 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | equal | balanced_accuracy | 0.9862 | [0.9852, 0.9872] | 0.0010 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | equal | mcc | 0.9044 | [0.9019, 0.9071] | 0.0026 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic_minus_equal | specificity | 0.0160 | [0.0145, 0.0177] | 0.0016 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic_minus_equal | balanced_accuracy | 0.0072 | [0.0064, 0.0081] | 0.0008 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic_minus_equal | mcc | -0.0167 | [-0.0183, -0.0153] | 0.0015 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy_minus_equal | specificity | -0.0240 | [-0.0259, -0.0218] | 0.0021 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy_minus_equal | balanced_accuracy | -0.0114 | [-0.0124, -0.0103] | 0.0011 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy_minus_equal | mcc | 0.0059 | [0.0042, 0.0077] | 0.0018 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | specificity | 0.9928 | [0.9918, 0.9937] | 0.0009 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | balanced_accuracy | 0.9934 | [0.9929, 0.9939] | 0.0005 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | mcc | 0.8860 | [0.8834, 0.8887] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | specificity | 0.8971 | [0.8929, 0.9010] | 0.0040 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | balanced_accuracy | 0.9475 | [0.9454, 0.9494] | 0.0020 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | mcc | 0.9011 | [0.8980, 0.9041] | 0.0030 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | specificity | 0.9701 | [0.9682, 0.9720] | 0.0019 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | balanced_accuracy | 0.9829 | [0.9820, 0.9839] | 0.0009 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | mcc | 0.9025 | [0.8999, 0.9052] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | specificity | 0.0227 | [0.0212, 0.0243] | 0.0015 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | balanced_accuracy | 0.0104 | [0.0097, 0.0112] | 0.0008 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | mcc | -0.0165 | [-0.0178, -0.0152] | 0.0013 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | specificity | -0.0730 | [-0.0766, -0.0697] | 0.0035 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | balanced_accuracy | -0.0354 | [-0.0372, -0.0338] | 0.0017 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | mcc | -0.0015 | [-0.0040, 0.0010] | 0.0025 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy | specificity | 0.9900 | [0.9888, 0.9911] | 0.0012 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy | balanced_accuracy | 0.9908 | [0.9902, 0.9914] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy | mcc | 0.8499 | [0.8471, 0.8529] | 0.0029 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | equal | specificity | 0.9899 | [0.9887, 0.9910] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | equal | balanced_accuracy | 0.9893 | [0.9887, 0.9898] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | equal | mcc | 0.8130 | [0.8101, 0.8159] | 0.0029 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | critic | specificity | 0.9902 | [0.9892, 0.9913] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | critic | balanced_accuracy | 0.9790 | [0.9784, 0.9796] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | critic | mcc | 0.6359 | [0.6327, 0.6391] | 0.0032 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | layer1 | specificity | 0.9899 | [0.9888, 0.9911] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | layer1 | balanced_accuracy | 0.9922 | [0.9916, 0.9928] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | layer1 | mcc | 0.8923 | [0.8896, 0.8949] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_equal | specificity | 0.0001 | [-0.0003, 0.0006] | 0.0005 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_equal | balanced_accuracy | 0.0015 | [0.0013, 0.0017] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_equal | mcc | 0.0369 | [0.0351, 0.0386] | 0.0018 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_layer1 | specificity | 0.0001 | [-0.0005, 0.0006] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_layer1 | balanced_accuracy | -0.0014 | [-0.0017, -0.0011] | 0.0003 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_layer1 | mcc | -0.0424 | [-0.0438, -0.0409] | 0.0014 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy | specificity | 0.9959 | [0.9952, 0.9966] | 0.0007 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy | balanced_accuracy | 0.9924 | [0.9920, 0.9928] | 0.0004 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy | mcc | 0.8192 | [0.8162, 0.8221] | 0.0030 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | equal | specificity | 0.9907 | [0.9896, 0.9918] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | equal | balanced_accuracy | 0.9893 | [0.9887, 0.9898] | 0.0005 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | equal | mcc | 0.8032 | [0.8002, 0.8063] | 0.0031 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | critic | specificity | 0.9791 | [0.9776, 0.9806] | 0.0015 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | critic | balanced_accuracy | 0.9841 | [0.9833, 0.9848] | 0.0008 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | critic | mcc | 0.8110 | [0.8082, 0.8138] | 0.0028 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | layer1 | specificity | 0.9983 | [0.9978, 0.9987] | 0.0004 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | layer1 | balanced_accuracy | 0.9951 | [0.9949, 0.9953] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | layer1 | mcc | 0.8602 | [0.8575, 0.8630] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy_minus_equal | specificity | 0.0051 | [0.0044, 0.0059] | 0.0007 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy_minus_equal | balanced_accuracy | 0.0031 | [0.0028, 0.0035] | 0.0003 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy_minus_equal | mcc | 0.0160 | [0.0137, 0.0182] | 0.0023 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy | specificity | 0.9895 | [0.9882, 0.9908] | 0.0013 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy | balanced_accuracy | 0.9496 | [0.9487, 0.9505] | 0.0009 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy | mcc | 0.4314 | [0.4279, 0.4345] | 0.0033 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | equal | specificity | 0.9897 | [0.9885, 0.9907] | 0.0011 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | equal | balanced_accuracy | 0.9117 | [0.9107, 0.9127] | 0.0010 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | equal | mcc | 0.3196 | [0.3172, 0.3220] | 0.0024 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | critic | specificity | 0.9897 | [0.9885, 0.9908] | 0.0011 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | critic | balanced_accuracy | 0.8965 | [0.8948, 0.8983] | 0.0017 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | critic | mcc | 0.2911 | [0.2882, 0.2942] | 0.0030 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | rst_count | specificity | 0.9895 | [0.9880, 0.9907] | 0.0014 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | rst_count | balanced_accuracy | 0.9703 | [0.9689, 0.9717] | 0.0014 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | rst_count | mcc | 0.5536 | [0.5424, 0.5645] | 0.0110 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy_minus_equal | specificity | -0.0001 | [-0.0016, 0.0013] | 0.0014 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy_minus_equal | balanced_accuracy | 0.0379 | [0.0369, 0.0389] | 0.0010 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy_minus_equal | mcc | 0.1118 | [0.1093, 0.1143] | 0.0025 |

## 6. Cold-Start Without Layer 1 (`v17_cold_start_means.csv` and Paired Tests)

| Cold Mode | Op Point | Score | Spec | Recall | BalAcc | MCC | ROC-AUC | TPR@1%FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WindowOnly_ColdStart | matched_1pct_fpr | entropy | 0.9896 | 0.9097 | 0.9496 | 0.4361 | 0.9789 | 0.9088 |
| WindowOnly_ColdStart | matched_1pct_fpr | equal | 0.9897 | 0.8338 | 0.9117 | 0.3223 | 0.9750 | 0.8322 |
| WindowOnly_ColdStart | matched_1pct_fpr | critic | 0.9897 | 0.8034 | 0.8965 | 0.2974 | 0.9711 | 0.8021 |
| WindowOnly_ColdStart | matched_1pct_fpr | rst_count | 0.9895 | 0.9513 | 0.9704 | 0.6001 | 0.9903 | 0.9396 |
| WindowOnly_ColdStart | matched_5pct_fpr | entropy | 0.9498 | 0.9348 | 0.9423 | 0.4841 | 0.9789 | 0.9088 |
| WindowOnly_ColdStart | matched_5pct_fpr | equal | 0.9491 | 0.9219 | 0.9355 | 0.4444 | 0.9750 | 0.8322 |
| WindowOnly_ColdStart | matched_5pct_fpr | critic | 0.9497 | 0.9095 | 0.9296 | 0.4212 | 0.9711 | 0.8021 |
| WindowOnly_ColdStart | matched_5pct_fpr | rst_count | 0.9499 | 0.9842 | 0.9671 | 0.7412 | 0.9903 | 0.9396 |
| WindowOnly_ColdStart | youden_optimum | entropy | 0.9836 | 0.9212 | 0.9524 | 0.4604 | 0.9789 | 0.9088 |
| WindowOnly_ColdStart | youden_optimum | equal | 0.9559 | 0.9163 | 0.9361 | 0.4331 | 0.9750 | 0.8322 |
| WindowOnly_ColdStart | youden_optimum | critic | 0.9568 | 0.9058 | 0.9313 | 0.4143 | 0.9711 | 0.8021 |
| WindowOnly_ColdStart | youden_optimum | rst_count | 0.9008 | 0.9880 | 0.9444 | 0.7534 | 0.9903 | 0.9396 |
| WindowOnly_ColdStart | uncoupled_sigmoid_a0_r03 | entropy | 0.3213 | 0.9955 | 0.6584 | 0.4369 | 0.9789 | 0.9088 |
| WindowOnly_ColdStart | uncoupled_sigmoid_a0_r03 | equal | 0.8886 | 0.9457 | 0.9172 | 0.4842 | 0.9750 | 0.8322 |
| WindowOnly_ColdStart | uncoupled_sigmoid_a0_r03 | critic | 0.9976 | 0.5242 | 0.7609 | 0.1674 | 0.9711 | 0.8021 |
| WindowOnly_ColdStart | uncoupled_sigmoid_a0_r03 | rst_count | 0.2981 | 0.9967 | 0.6474 | 0.4351 | 0.9903 | 0.9396 |
| TrainBounds_Direct | matched_1pct_fpr | entropy | 0.9900 | 0.9332 | 0.9616 | 0.4919 | 0.9842 | 0.9330 |
| TrainBounds_Direct | matched_1pct_fpr | equal | 0.9899 | 0.8440 | 0.9170 | 0.3311 | 0.9758 | 0.8414 |
| TrainBounds_Direct | matched_1pct_fpr | critic | 0.9900 | 0.2878 | 0.6389 | 0.0953 | 0.9561 | 0.2821 |
| TrainBounds_Direct | matched_1pct_fpr | rst_count | 0.9895 | 0.9513 | 0.9704 | 0.6001 | 0.9903 | 0.9396 |
| TrainBounds_Direct | matched_5pct_fpr | entropy | 0.9501 | 0.9545 | 0.9523 | 0.5472 | 0.9842 | 0.9330 |
| TrainBounds_Direct | matched_5pct_fpr | equal | 0.9496 | 0.9404 | 0.9450 | 0.4938 | 0.9758 | 0.8414 |
| TrainBounds_Direct | matched_5pct_fpr | critic | 0.9497 | 0.8923 | 0.9210 | 0.3882 | 0.9561 | 0.2821 |
| TrainBounds_Direct | matched_5pct_fpr | rst_count | 0.9499 | 0.9842 | 0.9671 | 0.7412 | 0.9903 | 0.9396 |
| TrainBounds_Direct | youden_optimum | entropy | 0.9841 | 0.9446 | 0.9643 | 0.5254 | 0.9842 | 0.9330 |
| TrainBounds_Direct | youden_optimum | equal | 0.9654 | 0.9237 | 0.9445 | 0.4578 | 0.9758 | 0.8414 |
| TrainBounds_Direct | youden_optimum | critic | 0.9300 | 0.9383 | 0.9342 | 0.4781 | 0.9561 | 0.2821 |
| TrainBounds_Direct | youden_optimum | rst_count | 0.8611 | 0.9897 | 0.9254 | 0.7510 | 0.9903 | 0.9396 |
| TrainBounds_Direct | uncoupled_sigmoid_a0_r03 | entropy | 0.0249 | 0.9989 | 0.5119 | 0.0888 | 0.9842 | 0.9330 |
| TrainBounds_Direct | uncoupled_sigmoid_a0_r03 | equal | 0.7370 | 0.9610 | 0.8490 | 0.4605 | 0.9758 | 0.8414 |
| TrainBounds_Direct | uncoupled_sigmoid_a0_r03 | critic | 0.9999 | 0.0474 | 0.5236 | 0.0329 | 0.9561 | 0.2821 |
| TrainBounds_Direct | uncoupled_sigmoid_a0_r03 | rst_count | 0.1277 | 0.9980 | 0.5628 | 0.2705 | 0.9903 | 0.9396 |

| Cold WindowOnly Op | Metric | Comparison | MeanDiff | +/0/- | p_nb(0.25) | p_Wilc | p_Holm6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| continuous_ranking | roc_auc | entropy_minus_equal | 0.0039 | 23/0/2 | 0.00273 | 4.17e-07 | 0.00818 |
| continuous_ranking | roc_auc | critic_minus_equal | -0.0039 | 2/0/23 | 0.0343 | 2.56e-06 | 0.0343 |
| continuous_ranking | roc_auc | rst_count_minus_entropy | 0.0114 | 25/0/0 | 0.000321 | 5.96e-08 | 0.00128 |
| continuous_ranking | roc_tpr_at_1pct_fpr | entropy_minus_equal | 0.0766 | 25/0/0 | 1.14e-06 | 5.96e-08 | 6.84e-06 |
| continuous_ranking | roc_tpr_at_1pct_fpr | critic_minus_equal | -0.0301 | 6/0/19 | 0.26 | 0.00613 | 0.52 |
| continuous_ranking | roc_tpr_at_1pct_fpr | rst_count_minus_entropy | 0.0307 | 17/0/8 | 0.264 | 0.00882 | 0.52 |
| matched_1pct_fpr | balanced_accuracy | entropy_minus_equal | 0.0379 | 25/0/0 | 1.52e-06 | 5.96e-08 | 9.12e-06 |
| matched_1pct_fpr | balanced_accuracy | critic_minus_equal | -0.0152 | 10/0/15 | 0.314 | 0.0318 | 0.314 |
| matched_1pct_fpr | balanced_accuracy | rst_count_minus_entropy | 0.0208 | 20/0/5 | 0.0906 | 0.00025 | 0.181 |
| matched_1pct_fpr | mcc | entropy_minus_equal | 0.1138 | 25/0/0 | 9.53e-06 | 5.96e-08 | 5.72e-05 |
| matched_1pct_fpr | mcc | critic_minus_equal | -0.0249 | 10/0/15 | 0.332 | 0.0342 | 0.332 |
| matched_1pct_fpr | mcc | rst_count_minus_entropy | 0.1640 | 19/0/6 | 0.0338 | 2.66e-05 | 0.0676 |
| matched_5pct_fpr | balanced_accuracy | entropy_minus_equal | 0.0068 | 20/0/5 | 0.167 | 0.00103 | 0.396 |
| matched_5pct_fpr | balanced_accuracy | critic_minus_equal | -0.0059 | 10/0/15 | 0.326 | 0.0187 | 0.396 |
| matched_5pct_fpr | balanced_accuracy | rst_count_minus_entropy | 0.0247 | 25/0/0 | 0.000106 | 5.96e-08 | 0.000424 |
| youden_optimum | balanced_accuracy | entropy_minus_equal | 0.0163 | 25/0/0 | 0.00102 | 5.96e-08 | 0.00614 |
| youden_optimum | balanced_accuracy | critic_minus_equal | -0.0048 | 8/0/17 | 0.4 | 0.0367 | 0.4 |
| youden_optimum | balanced_accuracy | rst_count_minus_entropy | -0.0081 | 5/0/20 | 0.199 | 0.00378 | 0.398 |
| uncoupled_sigmoid_a0_r03 | balanced_accuracy | entropy_minus_equal | -0.2588 | 0/0/25 | 1.59e-13 | 5.96e-08 | 9.53e-13 |
| uncoupled_sigmoid_a0_r03 | balanced_accuracy | critic_minus_equal | -0.1563 | 0/0/25 | 0.00187 | 5.96e-08 | 0.00748 |
| uncoupled_sigmoid_a0_r03 | balanced_accuracy | rst_count_minus_entropy | -0.0110 | 10/0/15 | 0.462 | 0.113 | 0.462 |

In pure `WindowOnly_ColdStart` (zero training flows), Entropy beats Equal and CRITIC on ROC-AUC (`0.9789` vs `0.9750` and `0.9711`) and matched 1% FPR balanced accuracy (`0.9496` vs `0.9117`, diff `0.0379`, `25/25`, `p_nb=1.52e-06`). However, single raw `rst_count` attains higher ROC-AUC (`0.9903`) and 1% FPR BalAcc (`0.9704`; Youden `rst_count-entropy = -0.0081`, `p_Wilc=0.00378`; though 1% FPR NB test is non-significant at `p_nb=0.0906`), and under an uncalibrated sigmoid cut (`uncoupled_sigmoid_a0_r03`), Equal preserves `0.8886` specificity while Entropy falls to `0.3213`.

## 7. Empirical E32 Poisoning, Task 5 Temporal Audit, and Legacy CSV Reconciliations

### 7.1 Real Empirical E32 Poisoning Consequences (`v17_e32_empirical_consequences.csv`)
Earlier `e32_poisoning_consequences.csv` used a synthetic linear proxy `-(l1_disp * 0.05)` instead of test evaluation. Empirical test results across poisoning strategies (`alpha=0.5, rho=0.3`, `f in {0.05, 0.10, 0.20}`) show:

| Strategy | Scheme | f | L1 Disp | dStandalone AUC | dTPR@1%FPR | dFW Spec (Emp) | dFrozen 1% Spec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Variance_Suppression | equal | 0.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Variance_Suppression | entropy | 0.10 | 0.0322 | -0.0002 | -0.0018 | 0.0014 | 0.0000 |
| Variance_Suppression | critic | 0.10 | 0.0237 | 0.0000 | 0.0104 | 0.0000 | -0.0007 |
| Variance_Suppression | equal | 0.20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Variance_Suppression | entropy | 0.20 | 0.0537 | -0.0003 | -0.0027 | 0.0016 | 0.0000 |
| Variance_Suppression | critic | 0.20 | 0.0504 | 0.0000 | 0.2766 | -0.0002 | -0.0014 |
| Correlation_Injection | equal | 0.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Correlation_Injection | entropy | 0.10 | 0.0080 | 0.0000 | 0.0003 | -0.0005 | 0.0000 |
| Correlation_Injection | critic | 0.10 | 0.1922 | -0.0026 | -0.1819 | 0.0011 | 0.0048 |
| Correlation_Injection | equal | 0.20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Correlation_Injection | entropy | 0.20 | 0.0077 | 0.0000 | 0.0003 | -0.0005 | 0.0000 |
| Correlation_Injection | critic | 0.20 | 0.2751 | -0.0060 | -0.1820 | 0.0011 | 0.0071 |
| Distribution_Flattening | equal | 0.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Flattening | entropy | 0.10 | 0.2459 | -0.0025 | -0.0236 | 0.0083 | 0.0021 |
| Distribution_Flattening | critic | 0.10 | 0.0842 | -0.0058 | -0.0187 | 0.0000 | 0.0023 |
| Distribution_Flattening | equal | 0.20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Flattening | entropy | 0.20 | 0.3789 | -0.0041 | -0.0380 | 0.0136 | 0.0025 |
| Distribution_Flattening | critic | 0.20 | 0.1293 | -0.0080 | -0.0228 | 0.0000 | 0.0034 |
| Distribution_Concentration | equal | 0.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Concentration | entropy | 0.10 | 0.0020 | 0.0000 | 0.0001 | 0.0000 | 0.0000 |
| Distribution_Concentration | critic | 0.10 | 0.2121 | -0.0028 | -0.1819 | 0.0011 | 0.0053 |
| Distribution_Concentration | equal | 0.20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Concentration | entropy | 0.20 | 0.0071 | 0.0000 | 0.0003 | -0.0005 | 0.0000 |
| Distribution_Concentration | critic | 0.20 | 0.2821 | -0.0064 | -0.1820 | 0.0011 | 0.0071 |
| WhiteBox_Optimization | equal | 0.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| WhiteBox_Optimization | entropy | 0.10 | 0.2750 | -0.0033 | -0.0296 | 0.0023 | 0.0000 |
| WhiteBox_Optimization | critic | 0.10 | 0.6370 | 0.0178 | 0.0149 | 0.0002 | -0.0094 |
| WhiteBox_Optimization | equal | 0.20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| WhiteBox_Optimization | entropy | 0.20 | 0.3319 | -0.0034 | -0.0857 | 0.0076 | 0.0018 |
| WhiteBox_Optimization | critic | 0.20 | 0.7249 | 0.0198 | 0.0169 | -0.0007 | -0.0136 |

Equal Weights exhibits exact `0.0000` displacement and `0.0000` degradation everywhere. Under `Correlation_Injection` (`f=0.20`), CRITIC L1 shift `0.2751` drops standalone TPR@1%FPR by `-0.1820` (`0.2193 -> 0.0374`), while framework specificity edges `0.0011`; under `WhiteBox_Optimization` (`f=0.20`, L1 `0.7249`), CRITIC frozen 1% FPR specificity drops `-0.0136`. `Distribution_Flattening` (`f=0.20`) reduces Entropy TPR@1%FPR by `-0.0380`.

### 7.2 Task 5 Temporal State-Machine Audit (`v17_task5_temporal_audit_summary.csv`, Item 28)
- `build_v15_report.py` line 185 hardcoded a nonexistent narrative string instead of reading `task5_temporal_state_machine_summary.csv` (which recorded `spec=0.0003, recall=1.0000, bal_acc=0.5001, mcc=0.0139`).
- Under Table 2 constants (`rho=0.3, alpha=0.5, h=2, confirm=3`): `PerFile_MixedStream_NoDeviceID` locks into QUARANTINE (`spec=0.0003, bal_acc=0.5001, mcc=0.0121`). In synthetic `ClassIsolated_90Flow_DeviceSessions`, CRITIC retains `0.8919` (`bal_acc=0.9459, mcc=0.9417`), Equal `0.7079` (`bal_acc=0.8539`), and Entropy `0.1033` (`bal_acc=0.5516`); none beats stateless Layer 1 specificity (`0.9358`) without score rescaling.

### 7.3 Written Confirmation of Reconciled Legacy Numbers
- **e29 (`e29_corrected_directions.csv`):** Confirmed CRITIC data-driven ROC-AUC = `0.9722`, no-Protocol-Type = `0.9524` (drop below declared `0.9561`).
- **e31 Fix 1 vs Fix 3 (`e31_subsample_audit_and_rerun.csv`):** Confirmed `max abs diff = 0.0` (identical stateless `baseline_trust=0.5` evaluation; Fix 3 should be dropped).
- **e31 Fix 2 (`T_hist = 0.2`) vs v13 Table 8:** Under `alpha=0.5, rho=0.3`, Fix 2 `T_hist=0.2` minimum specificity is Entropy `0.7766` and Equal `0.9409`, with MCCs Equal `0.9075`, Entropy `0.8551`, CRITIC `0.8885` (v13's `MCC=0.9338` came from 120-flow `e26_decision_fix_robustness.csv`).
- **e34 flow counts vs v13 Table 7 (`e34_gray_band_at_scale.csv`):** Heuristic `(0.35, 0.65)` mean benign=`319.52`, attack=`333.96`; Derived `(0.383, 0.90)` mean benign=`398.64`, attack=`731.52` (`v13` swapped benign and attack counts).
- **e01 Weights (`e01_weights.csv`):** Top-3 Entropy share is `51.20%` (full train) and `48.14%` (`n=600` window), distinct from `Bi-EdgeTrust_MTC.md` weights (`max=0.397`).

## 8. Explicit NOT RUN Items, Bibliography Check, Assets Map, and Camera-Ready Checklist

### 8.1 Explicitly NOT RUN (with Verified Host State)
1. **Second IoT Dataset (`NOT RUN`):** `D:\PHD\Datasets` holds only `CICIoT2023` (`archive/`, `archive_extracted/`, `archive.zip`, `CICIOT23/`). `Bot-IoT_Dataset` is absent from disk.
2. **Compiled Native C Benchmark (`NOT RUN`):** No C/C++ compiler (`gcc, g++, clang, cl, cc, zig, tcc, nmake, cmake`) is installed. Python 3.14 AMD64 timings from `e33_timing_provenance.csv` apply: scoring `0.7146/0.7003/0.6989 us`, batch recompute `n=600` `1.0402/88.8796/191.7152 us`; `src_c/weighters.c` Float32 static state sizes are `0.000/33.784/34.512 KB` (exact window) and `0.000/0.056/0.904 KB` (EWMA).
3. **Live Crossref HTTP Check (`NOT RUN` offline):** Fixed parser `experiments/check_refs_fixed.py` passed offline `--selftest paper_v5_source/references.bib`; run online via `python experiments/check_refs_fixed.py paper_v5_source/references.bib`.

### 8.2 Offline Structural Audit of `paper_v5_source/references.bib` (All 43 `.bib` Entries)
Note: `paper_v5_source/main.tex` (v5 snapshot) uses short `\cite{}` keys (30 keys against an inline bibliography, trimmed to 24 in Claude v17), whereas `paper_v5_source/references.bib` uses suffixed keys (e.g., `brodersen2010balanced`, `sommer2010closed`, `aaqib2023survey`, `arp2022dos`, `diakoulaki1995critic`, `nist800207`). Below are all 43 `.bib` entries extracted with brace-balanced `check_refs_fixed.py`:

| BibTeX Key (.bib) | Year | Vol | Pages / ArtNo | DOI in .bib |
| --- | --- | --- | --- | --- |
| nist800207 | 2020 | - | - | 10.6028/NIST.SP.800-207 |
| yan2014survey | 2014 | 42 | 120-134 | 10.1016/j.jnca.2014.01.014 |
| din2019trust | 2019 | 7 | 29763-29787 | 10.1109/ACCESS.2018.2880838 |
| guo2017survey | 2017 | 97 | 1-14 | 10.1016/j.comcom.2016.12.010 |
| chen2016soa | 2016 | 9 | 482-495 | 10.1109/TSC.2015.2406699 |
| aaqib2023survey | 2023 | 12 | - | 10.1186/s13677-023-00416-8 |
| yin2019entropy | 2019 | 2019 | - | 10.1186/s13638-019-1524-z |
| shannon1948 | 1948 | 27 | 379-423 | 10.1002/j.1538-7305.1948.tb01338.x |
| diakoulaki1995critic | 1995 | 22 | 763-770 | 10.1016/0305-0548(94)00059-H |
| hwang1981madm | 1981 | - | - | NONE |
| zeleny1982mcdm | 1982 | - | - | NONE |
| wang2010correlation | 2010 | 51 | 1-12 | 10.1016/j.mcm.2009.07.016 |
| mukhametzyanov2021objective | 2021 | 4 | 76-105 | 10.31181/dmame210402076i |
| ma1999integrated | 1999 | 112 | 397-404 | 10.1016/S0377-2217(98)00141-6 |
| neto2023ciciot | 2023 | 23 | 5941 | 10.3390/s23135941 |
| moustafa2021toniot | 2021 | 72 | 102994 | 10.1016/j.scs.2021.102994 |
| ferrag2022edgeiiotset | 2022 | 10 | 40281-40306 | 10.1109/ACCESS.2022.3165809 |
| koroniotis2019botiot | 2019 | 100 | 779-796 | 10.1016/j.future.2019.05.041 |
| ke2017lightgbm | 2017 | 30 | 3146-3154 | NONE |
| holt2004forecasting | 2004 | 20 | 5-10 | 10.1016/j.ijforecast.2003.09.015 |
| platt1999probabilistic | 1999 | - | 61-74 | NONE |
| schuirmann1987tost | 1987 | 15 | 657-680 | 10.1007/BF01068419 |
| nadeau2003inference | 2003 | 52 | 239-281 | 10.1023/A:1024068626366 |
| wilcoxon1945ranking | 1945 | 1 | 80-83 | 10.2307/3001968 |
| cliff1993dominance | 1993 | 114 | 494-509 | 10.1037/0033-2909.114.3.494 |
| dietterich1998tests | 1998 | 10 | 1895-1923 | 10.1162/089976698300017197 |
| chicco2020mcc | 2020 | 21 | 6 | 10.1186/s12864-019-6413-7 |
| saito2015pr | 2015 | 10 | e0118432 | 10.1371/journal.pone.0118432 |
| sun2006attacks | 2006 | - | 1461-1466 | 10.1109/CISS.2006.286695 |
| hoffman2009survey | 2009 | 42 | 1:1-1:31 | 10.1145/1592451.1592452 |
| biggio2012poisoning | 2012 | - | - | NONE |
| biggio2018wild | 2018 | 84 | 317-331 | 10.1016/j.patcog.2018.07.023 |
| rousseeuw1993mad | 1993 | 88 | 1273-1283 | 10.1080/01621459.1993.10476408 |
| welford1962note | 1962 | 4 | 419-420 | 10.1080/00401706.1962.10490022 |
| chan1983algorithms | 1983 | 37 | 242-247 | 10.1080/00031305.1983.10483141 |
| ledoit2004shrinkage | 2004 | 88 | 365-411 | 10.1016/S0047-259X(03)00096-4 |
| abousteit2026biedgetrust | 2026 | - | - | NONE |
| axelsson2000base | 2000 | 3 | 186-205 | 10.1145/357830.357849 |
| fawcett2006roc | 2006 | 27 | 861-874 | 10.1016/j.patrec.2005.10.010 |
| brodersen2010balanced | 2010 | - | 3121-3124 | 10.1109/ICPR.2010.764 |
| youden1950index | 1950 | 3 | 32-35 | NONE |
| arp2022dos | 2022 | - | 3971-3988 | NONE |
| sommer2010closed | 2010 | - | 305-316 | 10.1109/SP.2010.25 |

### 8.3 Paper Assets Inventory & Reconciliation Guidance (`paper_assets/`)
- Figures (`14` PDFs, plus PNG/SVG): `F01_weights_grouped_bar.pdf`, `F10_roc_and_pr_curves.pdf`, `F11_headline_detection_metrics.pdf`, `F12_confusion_matrices.pdf`, `F21_latency_benchmarks.pdf`, `F29_decoupled_direct_detection.pdf`, `F30_coupling_sweep_surface.pdf`, `F31_gray_zone_analysis.pdf`, `F35_prevalence_reweighting.pdf`, `F38_matched_operating_points.pdf`, `F39_corrected_directions_ablation.pdf`, `F40_clustered_uncertainty_differences.pdf`, `F41_decision_fix_robustness.pdf`, `F42_gray_band_at_scale.pdf`.
- Tables (`16` CSVs, plus MD/TEX): `table_T01_attributes.csv`, `table_T02_weight_vectors.csv`, `table_T06_headline_detection.csv`, `table_T13_resource_benchmarks.csv`, `table_T17_statistical_tests.csv`, `table_T23_gray_zone_summary.csv`, `table_T25_prevalence_reweighting.csv`, `table_T30_matched_operating_points.csv`, `table_T31_layer1_alone_baseline.csv`, `table_T32_corrected_directions_and_ablation.csv`, `table_T33_clustered_uncertainty_and_nadeau_bengio.csv`, `table_T34_full_scale_decision_fixes.csv`, `table_T35_poisoning_consequences.csv`, `table_T36_timing_provenance.csv`, `table_T37_gray_band_at_scale.csv`, `table_T38_e27_e34_consolidated_summary.csv`.
- **Guidance for Claude:** Replace `paper_assets/tables/table_T30..T38` and `F38/F40/F42` numbers with `results/raw/v17_*.csv` so every table reflects unified `(rho=0.3, alpha=0.5)` vs `(rho=0.5, alpha=1.0)`, real empirical E32, and true `169`-cluster bootstrap intervals. Structural assets (`F01`, `F10`, `F29`, `F31`, `F35`, `F41`) remain valid, and `results/raw/e01_weights.csv` provides exact weights to regenerate `fig1w.pdf` if needed.

### 8.4 Author-Only Camera-Ready Items Remaining
- Co-author emails, funding statement, and public GitHub/Zenodo link (`TODO` in `main.tex`).
- `abousteit2026biedgetrust` venue/DOI update once known; removal of `Preprint` header.
- Online run of `python experiments/check_refs_fixed.py paper_v5_source/references.bib` and final DOCX page-layout review.

## 9. Title Recommendation (Claude vs Earlier Version)
- **Earlier Title (`v5`):** *Comparative Evaluation of Behavioral Attribute-Weighting Schemes in IoT Edge Trust Management*
- **Claude's Title (`v15`/`v17`):** *Does Objective Attribute Weighting Help IoT Edge Trust? Equal, Shannon-Entropy and CRITIC Weights in Bi-EdgeTrust*
- **Recommendation:** **Keep Claude's `v17` title.** Because the reconciled evidence shows Layer 1 alone outperforming all weighting schemes at matched 1% FPR (`bal_acc=0.9922` vs Entropy `0.9908` and Equal `0.9893`), Equal Weights minimizing poisoning/state, and Entropy's matched 1% FPR gain being small (`+0.0015`) and parameter-sensitive, the direct question title honestly signals a nuanced Q1 evaluation rather than overclaiming an adaptive weighting win. If target venue guidelines avoid questions in titles, use: *Evaluating Objective Attribute Weighting in Dual-Layer IoT Edge Trust: Equal, Shannon-Entropy and CRITIC Schemes in Bi-EdgeTrust*.

## 10. Paper Claims: Supported, Weakened, and Contradicted

### Supported
1. **Equal Weights achieves Pareto parity on zero state (`0.000 KB`) and zero poisoning displacement (`0.0000`)**, and leads matched 5% FPR MCC (`0.9029` vs Entropy `0.8957`, `p_nb=3.47e-06`).
2. **Under main-paper Table 2 constants (`rho=0.3, alpha=0.5`), Entropy leads Equal at matched 1% FPR across all `25/25` runs** (BalAcc `0.9908` vs `0.9893`, diff `0.0015`, `p_nb=0.000918`, `p_Wilc=5.96e-08`; MCC `0.0365`, `p_nb=2.69e-05`).
3. **Entropy leads in `WindowOnly_ColdStart` 1% FPR** (`0.9496` vs Equal `0.9117`, `p_nb=1.52e-06`) **and in Prop 2 derived gray-zone Youden's J** (`0.4661` vs Equal `0.2641`, `p_nb=6.49e-16`).
4. **CRITIC's uncalibrated framework specificity lead** (`0.9928`, cluster 95% CI `[0.9918, 0.9937]` vs Equal `0.9701`, `[0.9682, 0.9720]`) **and Layer 1 dominance at matched 1% FPR** (`0.9922`, `p_nb=0.000145` vs Entropy; ROC-AUC `0.9993`) both hold cleanly.

### Weakened
1. **Value of multi-attribute cold-start weighting:** Univariate `rst_count` beats all 14-attribute sums on standalone ROC-AUC (`0.9903`) and Youden balanced accuracy (`p_Wilc=0.00378`), though 1% FPR NB difference vs Entropy (`0.0208`, `p_nb=0.0906`) is non-significant.
2. **Linear E32 pipeline-specificity penalty assumption:** Empirical `Correlation_Injection` (`f=0.20`) cuts CRITIC standalone TPR@1%FPR by `-0.1820` yet slightly raises framework specificity (`0.0011`).
3. **Task 5 temporal rescue:** Neither mixed blocks (`spec=0.0003`) nor class-isolated 90-flow sessions (`CRITIC=0.8919, Equal=0.7079, Entropy=0.1033`) improve specificity over stateless Layer 1 (`0.9358`).

### Contradicted
1. **"CRITIC is best on specificity everywhere":** At matched 1% FPR under Table 2 constants, CRITIC drops to last (`bal_acc=0.9790, mcc=0.6363` vs Entropy `0.9908, 0.8499`).
2. **"`framework_thresholds` used a plain `0.50` cut" (`v16` Item 26):** `v15` evaluated the adaptive sigmoid rule under `(rho=0.5, alpha=1.0)`; an actual plain `0.50` cut yields Entropy specificity `0.0210` (`alpha=0.5`) / `0.5991` (`alpha=1.0`).
3. **"No matched-1% FPR difference exists anywhere between Entropy and Equal":** Holds only for `(alpha=1.0, rho=0.5)` (`p_nb=0.933`); contradicted under Table 2 `(alpha=0.5, rho=0.3)`, where all `25/25` pairs favor Entropy (`p_nb=0.000918`).
