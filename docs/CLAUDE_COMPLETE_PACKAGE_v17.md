# Complete Reconciled Paper Package and Response to Claude (v17)

Attach this single Markdown file (optionally alongside the 7 PNG/PDF figures in `paper_assets/v17_figures/` plus `F10_roc_and_pr_curves` and `F35_prevalence_reweighting`) to generate the final camera-ready paper cleanly without external file-access gaps.

**Integrity Checklist Applied to This Package:**
- All numbers are programmatically formatted directly from CSV exports under `results/raw/` and `paper_assets/tables/`.
- Zero em dashes or en dashes appear anywhere in prose, tables, LaTeX snippets, or filenames.
- Main manuscript `Bi-EdgeTrust_MTC.md` was left completely unmodified.
- External items not present on disk (`Second Dataset`, `Compiled Native C Benchmark`, live Crossref HTTP lookup in offline sandbox) are marked `NOT RUN` with exact host state.

## Part I. Executive Resolution of Claude Audit Items (v7 to v17)

### 1.1 Root Cause of Items 25, 26, 27, 29, and 31 (The Dual-Harness Split)
| Pipeline Script | Split Ratio | Seeds | Layer 2 Params (rho, alpha) | Adaptive Tau Spec (CRITIC / Entropy / Equal) | Matched 1% FPR BalAcc (E / C / Eq) | Pipeline ROC-AUC (E / C / Eq) |
| --- | --- | --- | --- | --- | --- | --- |
| e03 / v17 bridge (Table I) | 80/20 P2 (25) | 11,23,37,41,59 | 0.30, 0.50 (config.yaml) | 0.9932 / 0.8990 / 0.9709 | N/A (no val fold) | 0.9991 / 0.9981 / 0.9988 |
| e27_e34 / v17 alpha05_rho03 | 60/20/20 P2 (25) | 2026..2030 | 0.30, 0.50 (config.yaml) | 0.9928 / 0.8971 / 0.9701 | 0.9908 / 0.9790 / 0.9893 | 0.9991 / 0.9981 / 0.9988 |
| v15 Task 1 / v17 alpha10_rho05 | 60/20/20 P2 (25) | 2026..2030 | 0.50, 1.00 (override) | 0.9926 / 0.9490 / 0.9747 | 0.9914 / 0.9896 / 0.9914 | 0.9992 / 0.9988 / 0.9990 |
| run_task4 / v17 t4 bridge | 80/20 OOF (5) | 2026 | 0.50, 1.00 (override) | 0.9928 / 0.9529 / 0.9768 | N/A (no val fold) | 0.9992 / 0.9988 / 0.9991 |

1. **Item 25 & 27:** `e27_e34_suite.py` accidentally used Table 2 `(rho=0.30, alpha=0.50)` from `results/config.yaml` when `params=None`, while `v15` Task 1/2 forced `(rho=0.50, alpha=1.00)`. That is why `v15` Task 3 duplicated E27/E31 and why `v15` Task 1's 1% FPR diff was null (`0.0000`, `13+/12-`, `p_nb=0.933`), whereas **under main-paper Table 2 `(rho=0.30, alpha=0.50)`, Entropy beats Equal across `25/25` runs** (`bal_acc +0.0015`, `p_nb=0.000918`, `p_Wilcoxon=5.96e-08`; `mcc +0.0365`, `p_nb=2.69e-05`). Layer 1 (`q`) alone still beats all schemes at 1% FPR (`entropy_minus_layer1=-0.0014`, `p_nb=0.000145`).
2. **Item 26 (`framework_thresholds`):** `v15` line 250 evaluated `res_te['predicted_attack']` (adaptive sigmoid `T_t < tau(T_t) - delta | q >= 0.90`) while logging `0.50` (`T_hist`) as column metadata. A true plain `0.50` cut (`plain_cut_050_hb`) drops Entropy specificity to `0.0210` (`alpha=0.5`) / `0.5991` (`alpha=1.0`).
3. **Item 13 (`file_idx` & true cluster bootstrap):** `common.py` constructs `file_idx = np.arange(933735) // 5526` (`169` mixed-class blocks of `5,367` to `5,526` flows) because `ciciot2023_subsample_0.02.joblib` lacks filenames. True `169`-cluster bootstrap (`B=2,000`, Table A7) replaces `e30`'s `n=25` run-level resample.
4. **Item 28 & 38 (`Task 5`, `E32`, `NOT RUN`):** `build_v15_report.py` line 185 hardcoded a nonexistent narrative string; mixed blocks lock into QUARANTINE (`spec=0.0003`), while `ClassIsolated_90Flow_DeviceSessions` yield CRITIC `0.8919` / Equal `0.7079` / Entropy `0.1033` (below Layer 1 `0.9358`). Old E32 `delta_pipeline_specificity = -(l1_disp * 0.05)` is replaced by real empirical measurements (Table A9).

### 1.2 Title Recommendation (User Question)
- **Earlier Title (`v5`):** *Comparative Evaluation of Behavioral Attribute-Weighting Schemes in IoT Edge Trust Management*
- **Claude's Title (`v15`/`v17`):** *Does Objective Attribute Weighting Help IoT Edge Trust? Equal, Shannon-Entropy and CRITIC Weights in Bi-EdgeTrust*
- **Recommendation:** **Adopt Claude's `v17` title.** Because standalone Layer 1 beats all weighting schemes at matched 1% FPR (`0.9922` vs Entropy `0.9908` and Equal `0.9893`), Equal eliminates state/poisoning, and Entropy's Table 2 1% FPR gain (`+0.0015`) disappears under `alpha=1.0`, the direct question framing prevents reviewers from expecting a simple weighting winner. Declarative fallback if a journal bars question marks: *Evaluating Objective Attribute Weighting in Dual-Layer IoT Edge Trust: Equal, Shannon-Entropy and CRITIC Schemes in Bi-EdgeTrust*.

## Part II. Complete Authoritative Experimental Tables (All CSV-Verified)

### Table A1. CIC-IoT-2023 2% Subsample Breakdown (`933,735` Flows across `169` Reconstructed File Blocks)
| Sub-Category | Flows | Prevalence |
| --- | --- | --- |
| DDoS-ICMP_Flood | 144,011 | 0.1542 |
| DDoS-UDP_Flood | 108,763 | 0.1165 |
| DDoS-TCP_Flood | 90,236 | 0.0966 |
| DDoS-PSHACK_Flood | 81,975 | 0.0878 |
| DDoS-SYN_Flood | 81,576 | 0.0874 |
| DDoS-RSTFINFlood | 80,681 | 0.0864 |
| DDoS-SynonymousIP_Flood | 71,547 | 0.0766 |
| DoS-UDP_Flood | 66,608 | 0.0713 |
| DoS-TCP_Flood | 53,339 | 0.0571 |
| DoS-SYN_Flood | 40,792 | 0.0437 |
| BenignTraffic | 21,745 | 0.0233 |
| Mirai-greeth_flood | 19,729 | 0.0211 |
| Mirai-udpplain | 17,494 | 0.0187 |
| Mirai-greip_flood | 14,758 | 0.0158 |
| DDoS-ICMP_Fragmentation | 8,854 | 0.0095 |
| MITM-ArpSpoofing | 6,164 | 0.0066 |
| DDoS-UDP_Fragmentation | 5,809 | 0.0062 |
| DDoS-ACK_Fragmentation | 5,740 | 0.0061 |
| DNS_Spoofing | 3,638 | 0.0039 |
| Recon-HostDiscovery | 2,717 | 0.0029 |
| Recon-OSScan | 1,923 | 0.0021 |
| Recon-PortScan | 1,601 | 0.0017 |
| DoS-HTTP_Flood | 1,391 | 0.0015 |
| VulnerabilityScan | 731 | 0.0008 |
| DDoS-HTTP_Flood | 598 | 0.0006 |
| DDoS-SlowLoris | 456 | 0.0005 |
| DictionaryBruteForce | 291 | 0.0003 |
| BrowserHijacking | 121 | 0.0001 |
| CommandInjection | 119 | 0.0001 |
| SqlInjection | 113 | 0.0001 |
| Backdoor_Malware | 77 | 0.0001 |
| XSS | 69 | 0.0001 |
| Recon-PingSweep | 49 | 0.0001 |
| Uploading_Attack | 20 | 0.0000 |

### Table A2. 14 Behavioral Attributes, Full vs Window Weights (`e01_weights.csv`), & Conflict Metrics (`e26_mechanism_testing.csv`)
| # | Attribute | Dir | Unit | Equal | Ent(Full) | CRITIC(Full) | Ent(n=600) | CRITIC(n=600) | Mean |r| | Conflict M_j |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Rate | cost | packets/s | 0.0714 | 0.0000 | 0.0171 | 0.0000 | 0.0220 | 0.0114 | 12.85 |
| 2 | urg_count | benefit | count | 0.0714 | 0.1601 | 0.0206 | 0.1813 | 0.0319 | 0.1819 | 10.68 |
| 3 | flow_duration | benefit | microseconds | 0.0714 | 0.2001 | 0.0052 | 0.1245 | 0.0002 | 0.0098 | 12.91 |
| 4 | rst_count | benefit | count | 0.0714 | 0.1518 | 0.0329 | 0.1660 | 0.0385 | 0.2758 | 9.41 |
| 5 | IAT | benefit | microseconds | 0.0714 | 0.0011 | 0.1275 | 0.0014 | 0.1385 | 0.0542 | 12.57 |
| 6 | Header_Length | benefit | bytes | 0.0714 | 0.1202 | 0.0446 | 0.1340 | 0.0457 | 0.2699 | 9.62 |
| 7 | Duration | benefit | seconds | 0.0714 | 0.0006 | 0.0569 | 0.0005 | 0.0544 | 0.1755 | 10.74 |
| 8 | Tot size | benefit | bytes | 0.0714 | 0.0678 | 0.0287 | 0.0723 | 0.0283 | 0.3522 | 9.07 |
| 9 | syn_count | benefit | count | 0.0714 | 0.0581 | 0.1039 | 0.0630 | 0.1049 | 0.0438 | 12.61 |
| 10 | Protocol Type | cost | protocol_num | 0.0714 | 0.0017 | 0.2670 | 0.0015 | 0.2451 | 0.1274 | 14.18 |
| 11 | Min | benefit | bytes | 0.0714 | 0.0620 | 0.0371 | 0.0638 | 0.0321 | 0.2808 | 10.81 |
| 12 | Tot sum | benefit | bytes | 0.0714 | 0.0345 | 0.0261 | 0.0377 | 0.0251 | 0.3671 | 8.82 |
| 13 | Variance | benefit | bytes^2 | 0.0714 | 0.0637 | 0.2158 | 0.0701 | 0.2180 | 0.2864 | 9.37 |
| 14 | Max | benefit | bytes | 0.0714 | 0.0783 | 0.0167 | 0.0837 | 0.0153 | 0.3531 | 8.68 |

Weight concentration: `n=600` top-3 Entropy share = `48.14%`, top-5 = `68.95%` (full-train top-3 = `51.20%`; single-split `e26_exact_weight_shares.csv` = `46.97%` / `67.33%`). Note main manuscript `Bi-EdgeTrust_MTC.md` reports `max=0.397` and `91.1%` top-3 on its class-balanced baseline.

Supervised alignment (`e17_alignment_metrics.csv`; `m=14` attributes requires `|rho| > 0.532` for two-sided `p < 0.05`; H13 not supported due to non-significance on independent references and dispersion circularity on univariate AUC):
| Supervised Reference | Scheme | Spearman rho | p (Spearman) | Kendall tau | p (Kendall) | Cosine Sim |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM_Gain | equal | NA | NA | NA | NA | 0.3596 |
| LightGBM_Gain | entropy | 0.1780 | 0.543 | 0.1868 | 0.388 | 0.4228 |
| LightGBM_Gain | critic | -0.2571 | 0.375 | -0.1868 | 0.388 | 0.1600 |
| Permutation_Importance | equal | NA | NA | NA | NA | 0.5498 |
| Permutation_Importance | entropy | 0.4242 | 0.131 | 0.3187 | 0.127 | 0.4684 |
| Permutation_Importance | critic | -0.2703 | 0.35 | -0.0989 | 0.667 | 0.3376 |
| Mutual_Information | equal | NA | NA | NA | NA | 0.9589 |
| Mutual_Information | entropy | 0.4462 | 0.11 | 0.3407 | 0.101 | 0.7772 |
| Mutual_Information | critic | -0.1077 | 0.714 | -0.0769 | 0.747 | 0.6519 |
| ANOVA_F_Statistic | equal | NA | NA | NA | NA | 0.6565 |
| ANOVA_F_Statistic | entropy | 0.2747 | 0.342 | 0.2088 | 0.331 | 0.4929 |
| ANOVA_F_Statistic | critic | 0.0505 | 0.864 | 0.0549 | 0.83 | 0.4374 |
| Univariate_AUC_Dispersion | equal | NA | NA | NA | NA | 0.9029 |
| Univariate_AUC_Dispersion | entropy | 0.8681 | 5.68e-05 | 0.6923 | 0.00026 | 0.8930 |
| Univariate_AUC_Dispersion | critic | -0.4769 | 0.0846 | -0.3846 | 0.0617 | 0.4651 |

### Table A3. Complete Reconciled Operating Points (`v17_reconciled_means.csv`, 60/20/20 25 Runs) + `80/20` Bridges + `e12` Standalone
| Setting & Operating Point | Scheme | Spec | Recall | BalAcc | F1 | MCC | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | entropy | 0.8971 | 0.9979 | 0.9475 | 0.9977 | 0.9011 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | equal | 0.9701 | 0.9957 | 0.9829 | 0.9975 | 0.9025 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Adaptive Tau | critic | 0.9928 | 0.9939 | 0.9934 | 0.9969 | 0.8860 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | entropy | 0.0210 | 1.0000 | 0.5105 | 0.9885 | 0.1422 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | equal | 0.4958 | 0.9998 | 0.7478 | 0.9939 | 0.6924 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Plain 0.50 Cut+HB | critic | 0.9264 | 0.9970 | 0.9617 | 0.9976 | 0.9016 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | layer1 | 0.9899 | 0.9944 | 0.9922 | 0.9971 | 0.8923 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | entropy | 0.9900 | 0.9915 | 0.9908 | 0.9956 | 0.8499 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | equal | 0.9899 | 0.9887 | 0.9893 | 0.9942 | 0.8134 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 1% FPR | critic | 0.9902 | 0.9677 | 0.9790 | 0.9835 | 0.6363 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | layer1 | 0.9497 | 0.9967 | 0.9732 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | entropy | 0.9495 | 0.9960 | 0.9727 | 0.9974 | 0.8957 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | equal | 0.9502 | 0.9964 | 0.9733 | 0.9976 | 0.9029 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Matched 5% FPR | critic | 0.9499 | 0.9960 | 0.9729 | 0.9974 | 0.8954 | 0.9981 | 0.9999 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | layer1 | 0.9983 | 0.9920 | 0.9951 | 0.9959 | 0.8603 | 0.9993 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | entropy | 0.9959 | 0.9889 | 0.9924 | 0.9944 | 0.8194 | 0.9991 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | equal | 0.9907 | 0.9878 | 0.9893 | 0.9938 | 0.8044 | 0.9988 | 1.0000 |
| Table2 (rho=0.3, a=0.5) Youden Optimum | critic | 0.9791 | 0.9890 | 0.9841 | 0.9942 | 0.8110 | 0.9981 | 0.9999 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | entropy | 0.9490 | 0.9967 | 0.9729 | 0.9977 | 0.9081 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | equal | 0.9747 | 0.9956 | 0.9851 | 0.9975 | 0.9025 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Adaptive Tau | critic | 0.9926 | 0.9940 | 0.9933 | 0.9969 | 0.8866 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | layer1 | 0.9358 | 0.9971 | 0.9665 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | entropy | 0.5991 | 0.9997 | 0.7994 | 0.9951 | 0.7615 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | equal | 0.8504 | 0.9985 | 0.9245 | 0.9975 | 0.8874 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Plain 0.50 Cut+HB | critic | 0.9349 | 0.9971 | 0.9660 | 0.9978 | 0.9077 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | layer1 | 0.9899 | 0.9944 | 0.9922 | 0.9971 | 0.8923 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | entropy | 0.9901 | 0.9928 | 0.9914 | 0.9963 | 0.8677 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | equal | 0.9899 | 0.9929 | 0.9914 | 0.9963 | 0.8688 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 1% FPR | critic | 0.9900 | 0.9892 | 0.9896 | 0.9945 | 0.8210 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | layer1 | 0.9497 | 0.9967 | 0.9732 | 0.9978 | 0.9085 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | entropy | 0.9494 | 0.9967 | 0.9731 | 0.9977 | 0.9080 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | equal | 0.9498 | 0.9967 | 0.9732 | 0.9977 | 0.9083 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Matched 5% FPR | critic | 0.9497 | 0.9966 | 0.9732 | 0.9977 | 0.9072 | 0.9988 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | layer1 | 0.9983 | 0.9920 | 0.9951 | 0.9959 | 0.8603 | 0.9993 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | entropy | 0.9972 | 0.9896 | 0.9934 | 0.9948 | 0.8291 | 0.9992 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | equal | 0.9946 | 0.9900 | 0.9923 | 0.9949 | 0.8326 | 0.9990 | 1.0000 |
| Harness (rho=0.5, a=1.0) Youden Optimum | critic | 0.9905 | 0.9893 | 0.9899 | 0.9945 | 0.8216 | 0.9988 | 1.0000 |
| Bridge 80/20 (Table I, a=0.5) | entropy | 0.8990 | 0.9979 | 0.9485 | 0.9978 | 0.9035 | 0.9991 | - |
| Bridge 80/20 (Table I, a=0.5) | equal | 0.9709 | 0.9958 | 0.9834 | 0.9976 | 0.9047 | 0.9988 | - |
| Bridge 80/20 (Table I, a=0.5) | critic | 0.9932 | 0.9940 | 0.9936 | 0.9969 | 0.8877 | 0.9981 | - |
| Bridge 80/20 (task4, a=1.0) | entropy | 0.9529 | 0.9967 | 0.9748 | 0.9978 | 0.9103 | 0.9992 | - |
| Bridge 80/20 (task4, a=1.0) | equal | 0.9768 | 0.9956 | 0.9862 | 0.9975 | 0.9044 | 0.9991 | - |
| Bridge 80/20 (task4, a=1.0) | critic | 0.9928 | 0.9940 | 0.9934 | 0.9969 | 0.8877 | 0.9988 | - |
| Legacy e12 Standalone Youden (seeds 11..59) | entropy | 0.9828 | 0.9460 | 0.9644 | 0.9720 | 0.5301 | 0.9843 | 0.9996 |
| Legacy e12 Standalone Youden (seeds 11..59) | equal | 0.9522 | 0.9385 | 0.9453 | 0.9677 | 0.4889 | 0.9758 | 0.9993 |
| Legacy e12 Standalone Youden (seeds 11..59) | critic | 0.9296 | 0.9395 | 0.9346 | 0.9680 | 0.4821 | 0.9572 | 0.9986 |

### Table A4. Paired Statistical Tests Across 25 Runs (`v17_reconciled_paired_tests.csv`, Nadeau-Bengio & Holm-Adjusted)
| Params | Op Point | Metric | Comparison | MeanDiff | SD | +/0/- | t_nb | p_nb(0.25) | p_nb(1/3) | p_paired | p_Wilc | Cliff_d | 95% NB CI | In +-0.005 | p_TOST | p_Holm6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | entropy_minus_equal | 0.0015 | 0.0007 | 25/0/0 | 3.780 | 0.000918 | 0.00279 | 3.48e-10 | 5.96e-08 | 0.7216 | [0.0007, 0.0023] | Yes | 2.23e-09 | 0.000918 |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | critic_minus_equal | -0.0103 | 0.0009 | 0/0/25 | -21.548 | 0 | 4.44e-16 | 0 | 5.96e-08 | -1.0000 | [-0.0113, -0.0093] | No | 1 | 0 |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | entropy_minus_critic | 0.0118 | 0.0012 | 25/0/0 | 19.013 | 4.44e-16 | 9.55e-15 | 0 | 5.96e-08 | 1.0000 | [0.0105, 0.0131] | No | 1 | 2.22e-15 |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | equal_minus_layer1 | -0.0029 | 0.0010 | 0/0/25 | -5.465 | 1.29e-05 | 6.63e-05 | 1.65e-13 | 5.96e-08 | -0.9392 | [-0.0040, -0.0018] | Yes | 0.000304 | 3.86e-05 |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | entropy_minus_layer1 | -0.0014 | 0.0006 | 0/0/25 | -4.508 | 0.000145 | 0.000564 | 9.84e-12 | 5.96e-08 | -0.5872 | [-0.0021, -0.0008] | Yes | 1.72e-11 | 0.00029 |
| alpha05_rho03 | matched_1pct_fpr | balanced_accuracy | critic_minus_layer1 | -0.0132 | 0.0015 | 0/0/25 | -16.787 | 9.1e-15 | 1.47e-13 | 0 | 5.96e-08 | -1.0000 | [-0.0148, -0.0116] | No | 1 | 3.64e-14 |
| alpha05_rho03 | matched_1pct_fpr | mcc | entropy_minus_equal | 0.0365 | 0.0131 | 25/0/0 | 5.172 | 2.69e-05 | 0.000128 | 5.4e-13 | 5.96e-08 | 0.9616 | [0.0219, 0.0511] | No | 1 | 2.69e-05 |
| alpha05_rho03 | matched_1pct_fpr | mcc | critic_minus_equal | -0.1771 | 0.0145 | 0/0/25 | -22.662 | 0 | 2.22e-16 | 0 | 5.96e-08 | -1.0000 | [-0.1933, -0.1610] | No | 1 | 0 |
| alpha05_rho03 | matched_1pct_fpr | mcc | entropy_minus_critic | 0.2136 | 0.0136 | 25/0/0 | 29.219 | 0 | 0 | 0 | 5.96e-08 | 1.0000 | [0.1985, 0.2287] | No | 1 | 0 |
| alpha05_rho03 | matched_1pct_fpr | mcc | equal_minus_layer1 | -0.0789 | 0.0154 | 0/0/25 | -9.530 | 1.25e-09 | 1.32e-08 | 0 | 5.96e-08 | -1.0000 | [-0.0960, -0.0618] | No | 1 | 2.5e-09 |
| alpha05_rho03 | matched_1pct_fpr | mcc | entropy_minus_layer1 | -0.0424 | 0.0050 | 0/0/25 | -15.846 | 3.26e-14 | 5.09e-13 | 0 | 5.96e-08 | -1.0000 | [-0.0479, -0.0368] | No | 1 | 9.79e-14 |
| alpha05_rho03 | matched_1pct_fpr | mcc | critic_minus_layer1 | -0.2560 | 0.0145 | 0/0/25 | -32.682 | 0 | 0 | 0 | 5.96e-08 | -1.0000 | [-0.2722, -0.2398] | No | 1 | 0 |
| alpha05_rho03 | matched_5pct_fpr | balanced_accuracy | entropy_minus_equal | -0.0005 | 0.0009 | 5/0/20 | -1.055 | 0.302 | 0.362 | 0.00903 | 0.00964 | -0.1584 | [-0.0016, 0.0005] | Yes | 2.9e-09 | 1 |
| alpha05_rho03 | matched_5pct_fpr | balanced_accuracy | critic_minus_equal | -0.0004 | 0.0010 | 8/0/17 | -0.667 | 0.511 | 0.562 | 0.0851 | 0.127 | -0.1328 | [-0.0015, 0.0008] | Yes | 8.51e-09 | 1 |
| alpha05_rho03 | matched_5pct_fpr | balanced_accuracy | entropy_minus_critic | -0.0002 | 0.0015 | 14/0/11 | -0.203 | 0.841 | 0.86 | 0.59 | 0.596 | -0.0976 | [-0.0018, 0.0015] | Yes | 1.69e-06 | 1 |
| alpha05_rho03 | matched_5pct_fpr | balanced_accuracy | entropy_minus_layer1 | -0.0005 | 0.0010 | 11/0/14 | -0.821 | 0.419 | 0.476 | 0.0367 | 0.0851 | -0.1296 | [-0.0016, 0.0007] | Yes | 1.16e-08 | 1 |
| alpha05_rho03 | matched_5pct_fpr | mcc | entropy_minus_equal | -0.0072 | 0.0022 | 0/0/25 | -5.992 | 3.47e-06 | 2.04e-05 | 2.2e-14 | 5.96e-08 | -0.6832 | [-0.0097, -0.0047] | No | 0.961 | 1.74e-05 |
| alpha05_rho03 | matched_5pct_fpr | mcc | critic_minus_equal | -0.0075 | 0.0057 | 2/0/23 | -2.438 | 0.0225 | 0.0419 | 8.64e-07 | 1.49e-06 | -0.5840 | [-0.0139, -0.0012] | No | 0.789 | 0.0451 |
| alpha05_rho03 | matched_5pct_fpr | mcc | entropy_minus_critic | 0.0003 | 0.0067 | 13/0/12 | 0.086 | 0.932 | 0.94 | 0.819 | 0.853 | 0.0240 | [-0.0071, 0.0077] | No | 0.102 | 0.932 |
| alpha05_rho03 | matched_5pct_fpr | mcc | entropy_minus_layer1 | -0.0128 | 0.0035 | 0/0/25 | -6.788 | 5.07e-07 | 3.55e-06 | 1.33e-15 | 5.96e-08 | -0.8912 | [-0.0167, -0.0089] | No | 1 | 3.04e-06 |
| alpha05_rho03 | youden_optimum | balanced_accuracy | entropy_minus_equal | 0.0031 | 0.0006 | 25/0/0 | 9.073 | 3.17e-09 | 3.18e-08 | 0 | 5.96e-08 | 1.0000 | [0.0024, 0.0038] | Yes | 6.59e-06 | 6.35e-09 |
| alpha05_rho03 | youden_optimum | balanced_accuracy | critic_minus_equal | -0.0052 | 0.0011 | 0/0/25 | -8.533 | 9.89e-09 | 9.26e-08 | 0 | 5.96e-08 | -1.0000 | [-0.0065, -0.0039] | No | 0.627 | 9.89e-09 |
| alpha05_rho03 | youden_optimum | balanced_accuracy | entropy_minus_critic | 0.0083 | 0.0014 | 25/0/0 | 11.124 | 5.9e-11 | 7.22e-10 | 0 | 5.96e-08 | 1.0000 | [0.0068, 0.0099] | No | 1 | 1.77e-10 |
| alpha05_rho03 | youden_optimum | balanced_accuracy | entropy_minus_layer1 | -0.0027 | 0.0004 | 0/0/25 | -11.549 | 2.75e-11 | 3.48e-10 | 0 | 5.96e-08 | -1.0000 | [-0.0032, -0.0022] | Yes | 4.49e-10 | 1.1e-10 |
| alpha05_rho03 | youden_optimum | mcc | entropy_minus_equal | 0.0150 | 0.0285 | 19/0/6 | 0.979 | 0.338 | 0.397 | 0.0145 | 0.0147 | 0.3216 | [-0.0167, 0.0467] | No | 0.74 | 0.708 |
| alpha05_rho03 | youden_optimum | mcc | critic_minus_equal | 0.0066 | 0.0248 | 13/0/12 | 0.497 | 0.624 | 0.665 | 0.193 | 0.275 | 0.0144 | [-0.0209, 0.0342] | No | 0.549 | 0.708 |
| alpha05_rho03 | youden_optimum | mcc | entropy_minus_critic | 0.0084 | 0.0128 | 19/0/6 | 1.215 | 0.236 | 0.295 | 0.00323 | 0.0046 | 0.4048 | [-0.0058, 0.0226] | No | 0.685 | 0.708 |
| alpha05_rho03 | youden_optimum | mcc | entropy_minus_layer1 | -0.0409 | 0.0116 | 0/0/25 | -6.535 | 9.29e-07 | 6.18e-06 | 3.33e-15 | 5.96e-08 | -0.9936 | [-0.0538, -0.0280] | No | 1 | 4.65e-06 |
| alpha05_rho03 | framework_adaptive_tau | specificity | critic_minus_equal | 0.0227 | 0.0027 | 25/0/0 | 15.695 | 4.02e-14 | 6.25e-13 | 0 | 1.23e-05 | 1.0000 | [0.0197, 0.0257] | No | 1 | 8.04e-14 |
| alpha05_rho03 | framework_adaptive_tau | specificity | entropy_minus_equal | -0.0730 | 0.0071 | 0/0/25 | -18.984 | 6.66e-16 | 9.77e-15 | 0 | 5.96e-08 | -1.0000 | [-0.0809, -0.0651] | No | 1 | 2.66e-15 |
| alpha05_rho03 | framework_adaptive_tau | specificity | entropy_minus_critic | -0.0957 | 0.0074 | 0/0/25 | -24.161 | 0 | 0 | 0 | 5.96e-08 | -1.0000 | [-0.1038, -0.0875] | No | 1 | 0 |
| alpha05_rho03 | framework_adaptive_tau | balanced_accuracy | critic_minus_equal | 0.0104 | 0.0013 | 25/0/0 | 14.584 | 2e-13 | 2.98e-12 | 0 | 5.96e-08 | 1.0000 | [0.0090, 0.0119] | No | 1 | 4e-13 |
| alpha05_rho03 | framework_adaptive_tau | balanced_accuracy | entropy_minus_equal | -0.0354 | 0.0035 | 0/0/25 | -18.667 | 8.88e-16 | 1.42e-14 | 0 | 5.96e-08 | -1.0000 | [-0.0393, -0.0315] | No | 1 | 3.55e-15 |
| alpha05_rho03 | framework_adaptive_tau | balanced_accuracy | entropy_minus_critic | -0.0459 | 0.0036 | 0/0/25 | -23.492 | 0 | 0 | 0 | 5.96e-08 | -1.0000 | [-0.0499, -0.0418] | No | 1 | 0 |
| alpha05_rho03 | framework_adaptive_tau | mcc | critic_minus_equal | -0.0165 | 0.0022 | 0/0/25 | -13.995 | 4.86e-13 | 7.06e-12 | 0 | 5.96e-08 | -0.9968 | [-0.0189, -0.0141] | No | 1 | 2.92e-12 |
| alpha05_rho03 | framework_adaptive_tau | mcc | entropy_minus_equal | -0.0015 | 0.0037 | 6/0/19 | -0.739 | 0.467 | 0.521 | 0.0582 | 0.0342 | -0.2416 | [-0.0056, 0.0026] | No | 0.0452 | 0.467 |
| alpha05_rho03 | framework_adaptive_tau | mcc | entropy_minus_critic | 0.0150 | 0.0047 | 25/0/0 | 5.963 | 3.73e-06 | 2.18e-05 | 2.44e-14 | 5.96e-08 | 0.9488 | [0.0098, 0.0202] | No | 1 | 1.49e-05 |
| alpha05_rho03 | framework_adaptive_tau | f1 | critic_minus_equal | -0.0006 | 0.0001 | 0/0/25 | -16.643 | 1.11e-14 | 1.77e-13 | 0 | 5.96e-08 | -1.0000 | [-0.0007, -0.0006] | Yes | 0 | 6.66e-14 |
| alpha05_rho03 | framework_adaptive_tau | f1 | entropy_minus_equal | 0.0002 | 0.0001 | 25/0/0 | 4.372 | 0.000205 | 0.000764 | 1.86e-11 | 5.96e-08 | 0.7632 | [0.0001, 0.0003] | Yes | 0 | 0.000411 |
| alpha05_rho03 | framework_adaptive_tau | f1 | entropy_minus_critic | 0.0008 | 0.0001 | 25/0/0 | 12.112 | 1.03e-11 | 1.35e-10 | 0 | 5.96e-08 | 1.0000 | [0.0007, 0.0010] | Yes | 0 | 4.12e-11 |
| alpha05_rho03 | continuous_ranking | pipeline_roc_auc | entropy_minus_equal | 0.0003 | 0.0001 | 25/0/0 | 4.340 | 0.000223 | 0.000819 | 2.16e-11 | 5.96e-08 | 0.8432 | [0.0001, 0.0004] | Yes | 0 | 0.000223 |
| alpha05_rho03 | continuous_ranking | pipeline_roc_auc | critic_minus_equal | -0.0007 | 0.0002 | 0/0/25 | -5.132 | 2.97e-05 | 0.00014 | 6.38e-13 | 5.96e-08 | -0.9648 | [-0.0010, -0.0004] | Yes | 0 | 5.95e-05 |
| alpha05_rho03 | continuous_ranking | pipeline_roc_auc | entropy_minus_critic | 0.0010 | 0.0002 | 25/0/0 | 7.265 | 1.66e-07 | 1.28e-06 | 2.22e-16 | 5.96e-08 | 1.0000 | [0.0007, 0.0012] | Yes | 0 | 6.65e-07 |
| alpha05_rho03 | continuous_ranking | standalone_roc_auc | entropy_minus_equal | 0.0084 | 0.0011 | 25/0/0 | 13.769 | 6.9e-13 | 9.91e-12 | 0 | 5.96e-08 | 1.0000 | [0.0072, 0.0097] | No | 1 | 2.76e-12 |
| alpha05_rho03 | continuous_ranking | standalone_roc_auc | critic_minus_equal | -0.0197 | 0.0059 | 0/0/25 | -6.151 | 2.35e-06 | 1.44e-05 | 1.24e-14 | 5.96e-08 | -1.0000 | [-0.0263, -0.0131] | No | 1 | 2.35e-06 |
| alpha05_rho03 | continuous_ranking | standalone_roc_auc | entropy_minus_critic | 0.0281 | 0.0061 | 25/0/0 | 8.539 | 9.77e-09 | 9.15e-08 | 0 | 5.96e-08 | 1.0000 | [0.0213, 0.0349] | No | 1 | 1.95e-08 |
| alpha05_rho03 | continuous_ranking | tpr_at_1pct_fpr | entropy_minus_equal | 0.0916 | 0.0089 | 25/0/0 | 19.166 | 4.44e-16 | 7.99e-15 | 0 | 5.96e-08 | 1.0000 | [0.0818, 0.1015] | No | 1 | 2.22e-15 |
| alpha05_rho03 | continuous_ranking | tpr_at_1pct_fpr | critic_minus_equal | -0.5593 | 0.1155 | 0/0/25 | -8.992 | 3.75e-09 | 3.73e-08 | 0 | 5.96e-08 | -1.0000 | [-0.6876, -0.4309] | No | 1 | 3.75e-09 |
| alpha05_rho03 | continuous_ranking | tpr_at_1pct_fpr | entropy_minus_critic | 0.6509 | 0.1154 | 25/0/0 | 10.471 | 1.99e-10 | 2.3e-09 | 0 | 5.96e-08 | 1.0000 | [0.5226, 0.7792] | No | 1 | 3.97e-10 |
| alpha10_rho05 | matched_1pct_fpr | balanced_accuracy | entropy_minus_equal | 0.0000 | 0.0005 | 13/0/12 | 0.085 | 0.933 | 0.941 | 0.82 | 0.791 | 0.0208 | [-0.0006, 0.0006] | Yes | 4.33e-15 | 0.933 |
| alpha10_rho05 | matched_1pct_fpr | balanced_accuracy | critic_minus_equal | -0.0018 | 0.0008 | 0/0/25 | -3.952 | 0.000595 | 0.00192 | 1.44e-10 | 5.96e-08 | -0.7632 | [-0.0027, -0.0008] | Yes | 7.34e-08 | 0.00298 |
| alpha10_rho05 | matched_1pct_fpr | balanced_accuracy | entropy_minus_layer1 | -0.0008 | 0.0005 | 2/0/23 | -2.684 | 0.013 | 0.0264 | 1.81e-07 | 1.13e-06 | -0.3184 | [-0.0013, -0.0002] | Yes | 5.35e-14 | 0.0389 |
| alpha10_rho05 | matched_1pct_fpr | mcc | entropy_minus_equal | -0.0011 | 0.0044 | 9/0/16 | -0.451 | 0.656 | 0.695 | 0.237 | 0.263 | -0.0752 | [-0.0060, 0.0038] | No | 0.0563 | 0.656 |
| alpha10_rho05 | matched_1pct_fpr | mcc | critic_minus_equal | -0.0478 | 0.0189 | 0/0/25 | -4.701 | 8.88e-05 | 0.000367 | 4.1e-12 | 5.96e-08 | -0.9360 | [-0.0687, -0.0268] | No | 1 | 0.000266 |
| alpha10_rho05 | matched_1pct_fpr | mcc | entropy_minus_layer1 | -0.0246 | 0.0050 | 0/0/25 | -9.202 | 2.43e-09 | 2.47e-08 | 0 | 5.96e-08 | -0.9744 | [-0.0301, -0.0191] | No | 1 | 1.46e-08 |
| alpha10_rho05 | youden_optimum | balanced_accuracy | entropy_minus_equal | 0.0011 | 0.0006 | 24/0/1 | 3.751 | 0.000987 | 0.00297 | 4.05e-10 | 1.19e-07 | 0.9232 | [0.0005, 0.0018] | Yes | 1.7e-12 | 0.000987 |
| alpha10_rho05 | framework_adaptive_tau | specificity | critic_minus_equal | 0.0179 | 0.0024 | 25/0/0 | 13.828 | 6.29e-13 | 9.07e-12 | 0 | 5.96e-08 | 1.0000 | [0.0152, 0.0205] | No | 1 | 1.26e-12 |
| alpha10_rho05 | framework_adaptive_tau | specificity | entropy_minus_equal | -0.0257 | 0.0027 | 0/0/25 | -17.978 | 2e-15 | 3.29e-14 | 0 | 5.96e-08 | -1.0000 | [-0.0286, -0.0227] | No | 1 | 6e-15 |
| alpha10_rho05 | framework_adaptive_tau | balanced_accuracy | critic_minus_equal | 0.0081 | 0.0012 | 25/0/0 | 12.688 | 3.91e-12 | 5.31e-11 | 0 | 5.96e-08 | 1.0000 | [0.0068, 0.0095] | No | 1 | 7.82e-12 |
| alpha10_rho05 | framework_adaptive_tau | balanced_accuracy | entropy_minus_equal | -0.0123 | 0.0013 | 0/0/25 | -17.303 | 4.66e-15 | 7.57e-14 | 0 | 5.96e-08 | -1.0000 | [-0.0137, -0.0108] | No | 1 | 1.4e-14 |
| alpha10_rho05 | continuous_ranking | pipeline_roc_auc | entropy_minus_equal | 0.0002 | 0.0001 | 25/0/0 | 3.257 | 0.00335 | 0.00843 | 5.99e-09 | 5.96e-08 | 0.7280 | [0.0001, 0.0003] | Yes | 0 | 0.00374 |
| alpha10_rho05 | continuous_ranking | pipeline_roc_auc | critic_minus_equal | -0.0003 | 0.0001 | 1/0/24 | -3.494 | 0.00187 | 0.00513 | 1.59e-09 | 1.19e-07 | -0.7600 | [-0.0004, -0.0001] | Yes | 0 | 0.00374 |

### Table A5. Convex Shrinkage Sweep `w_lambda = (1-lambda)w + lambda(1/14)` Across Both Constant Sets (`v17_shrinkage_sweep_summary.csv`)
| Params | Base | Lam | w_min | w_max | N_eff | Prop5Bnd | L1(f=0.1) | 1% BA | 1% MCC | 5% BA | 5% MCC | Youden BA | FW Spec | FW MCC | p_1%BA_vsEq | p_FWSp_vsEq |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alpha05_rho03 | entropy | 0.00 | 0.0000 | 0.1744 | 9.21 | 0.1357 | 0.2834 | 0.9908 | 0.8499 | 0.9727 | 0.8957 | 0.9924 | 0.8971 | 0.9011 | 0.000918 | 6.66e-16 |
| alpha05_rho03 | entropy | 0.10 | 0.0071 | 0.1641 | 10.27 | 0.1277 | 0.2550 | 0.9907 | 0.8489 | 0.9729 | 0.8969 | 0.9921 | 0.9087 | 0.9039 | 0.000709 | 2.22e-16 |
| alpha05_rho03 | entropy | 0.25 | 0.0179 | 0.1487 | 11.44 | 0.1156 | 0.2125 | 0.9906 | 0.8470 | 0.9729 | 0.8984 | 0.9919 | 0.9230 | 0.9063 | 0.00107 | 1.78e-15 |
| alpha05_rho03 | entropy | 0.50 | 0.0357 | 0.1229 | 12.86 | 0.0956 | 0.1417 | 0.9904 | 0.8421 | 0.9731 | 0.9007 | 0.9911 | 0.9433 | 0.9078 | 0.00121 | 9.28e-14 |
| alpha05_rho03 | entropy | 0.75 | 0.0536 | 0.0972 | 13.71 | 0.0756 | 0.0708 | 0.9900 | 0.8318 | 0.9732 | 0.9022 | 0.9902 | 0.9580 | 0.9061 | 0.00104 | 8.25e-12 |
| alpha05_rho03 | entropy | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0556 | 0.0000 | 0.9893 | 0.8134 | 0.9733 | 0.9029 | 0.9893 | 0.9701 | 0.9025 | 1 | 1 |
| alpha05_rho03 | critic | 0.00 | 0.0012 | 0.2771 | 8.13 | 0.2155 | 0.6558 | 0.9790 | 0.6363 | 0.9729 | 0.8954 | 0.9841 | 0.9928 | 0.8860 | 0 | 4.02e-14 |
| alpha05_rho03 | critic | 0.10 | 0.0082 | 0.2565 | 9.08 | 0.1995 | 0.5903 | 0.9792 | 0.6395 | 0.9729 | 0.8973 | 0.9848 | 0.9927 | 0.8863 | 2.22e-16 | 4.51e-14 |
| alpha05_rho03 | critic | 0.25 | 0.0187 | 0.2257 | 10.37 | 0.1755 | 0.4919 | 0.9802 | 0.6531 | 0.9730 | 0.8990 | 0.9857 | 0.9924 | 0.8866 | 1.58e-09 | 3.71e-14 |
| alpha05_rho03 | critic | 0.50 | 0.0363 | 0.1743 | 12.20 | 0.1355 | 0.3279 | 0.9832 | 0.6993 | 0.9732 | 0.9013 | 0.9871 | 0.9901 | 0.8894 | 9.6e-05 | 7.55e-13 |
| alpha05_rho03 | critic | 0.75 | 0.0539 | 0.1228 | 13.50 | 0.0955 | 0.1640 | 0.9872 | 0.7690 | 0.9733 | 0.9025 | 0.9883 | 0.9823 | 0.8959 | 0.034 | 2.68e-10 |
| alpha05_rho03 | critic | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0556 | 0.0000 | 0.9893 | 0.8134 | 0.9733 | 0.9029 | 0.9893 | 0.9701 | 0.9025 | 1 | 1 |
| alpha10_rho05 | entropy | 0.00 | 0.0000 | 0.1744 | 9.21 | 0.0977 | 0.2834 | 0.9914 | 0.8677 | 0.9731 | 0.9080 | 0.9934 | 0.9490 | 0.9081 | 0.933 | 2e-15 |
| alpha10_rho05 | entropy | 0.10 | 0.0071 | 0.1641 | 10.27 | 0.0919 | 0.2550 | 0.9914 | 0.8682 | 0.9730 | 0.9080 | 0.9933 | 0.9520 | 0.9080 | 0.901 | 6.66e-16 |
| alpha10_rho05 | entropy | 0.25 | 0.0179 | 0.1487 | 11.44 | 0.0833 | 0.2125 | 0.9913 | 0.8684 | 0.9730 | 0.9082 | 0.9932 | 0.9566 | 0.9078 | 0.781 | 2.22e-16 |
| alpha10_rho05 | entropy | 0.50 | 0.0357 | 0.1229 | 12.86 | 0.0688 | 0.1417 | 0.9914 | 0.8693 | 0.9732 | 0.9083 | 0.9929 | 0.9632 | 0.9063 | 0.975 | 2.11e-13 |
| alpha10_rho05 | entropy | 0.75 | 0.0536 | 0.0972 | 13.71 | 0.0544 | 0.0708 | 0.9915 | 0.8693 | 0.9731 | 0.9083 | 0.9926 | 0.9693 | 0.9048 | 0.55 | 2.65e-09 |
| alpha10_rho05 | entropy | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0400 | 0.0000 | 0.9914 | 0.8688 | 0.9732 | 0.9083 | 0.9923 | 0.9747 | 0.9025 | 1 | 1 |
| alpha10_rho05 | critic | 0.00 | 0.0012 | 0.2771 | 8.13 | 0.1552 | 0.6558 | 0.9896 | 0.8210 | 0.9732 | 0.9072 | 0.9899 | 0.9926 | 0.8866 | 0.000595 | 6.29e-13 |
| alpha10_rho05 | critic | 0.10 | 0.0082 | 0.2565 | 9.08 | 0.1437 | 0.5903 | 0.9899 | 0.8277 | 0.9732 | 0.9074 | 0.9901 | 0.9922 | 0.8872 | 0.000925 | 9.25e-13 |
| alpha10_rho05 | critic | 0.25 | 0.0187 | 0.2257 | 10.37 | 0.1264 | 0.4919 | 0.9903 | 0.8382 | 0.9732 | 0.9077 | 0.9902 | 0.9910 | 0.8890 | 0.0108 | 1.19e-12 |
| alpha10_rho05 | critic | 0.50 | 0.0363 | 0.1743 | 12.20 | 0.0976 | 0.3279 | 0.9908 | 0.8541 | 0.9732 | 0.9079 | 0.9911 | 0.9872 | 0.8932 | 0.053 | 9.61e-11 |
| alpha10_rho05 | critic | 0.75 | 0.0539 | 0.1228 | 13.50 | 0.0688 | 0.1640 | 0.9913 | 0.8643 | 0.9733 | 0.9082 | 0.9918 | 0.9822 | 0.8981 | 0.428 | 2.4e-09 |
| alpha10_rho05 | critic | 1.00 | 0.0714 | 0.0714 | 14.00 | 0.0400 | 0.0000 | 0.9914 | 0.8688 | 0.9732 | 0.9083 | 0.9923 | 0.9747 | 0.9025 | 1 | 1 |

### Table A6. Proposition 2 Gray-Zone Band Evaluation (`T_c = 0.30853922`, `v17_gray_bands_summary.csv` & Paired Tests)
| Params | Band | Scheme | Total | Benign | Attack | FPR | TPR | BalAcc | Youden J |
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
| Heuristic_0.35_0.65 | band_tpr | entropy_minus_equal | 0.8440 | 25/0 | 1.82e-24 | 5.96e-08 | 3.65e-24 |
| Heuristic_0.35_0.65 | band_tpr | critic_minus_equal | -0.0370 | 0/25 | 5.47e-06 | 5.96e-08 | 5.47e-06 |
| Heuristic_0.35_0.65 | band_tpr | entropy_minus_critic | 0.8810 | 25/0 | 2.03e-26 | 5.96e-08 | 6.08e-26 |
| Heuristic_0.35_0.65 | youden_j | entropy_minus_equal | 0.0272 | 19/6 | 0.229 | 0.00251 | 0.311 |
| Heuristic_0.35_0.65 | youden_j | critic_minus_equal | -0.0135 | 7/18 | 0.155 | 0.00145 | 0.311 |
| Heuristic_0.35_0.65 | youden_j | entropy_minus_critic | 0.0407 | 22/3 | 0.0428 | 5.25e-06 | 0.129 |
| Heuristic_0.35_0.65 | balanced_accuracy | entropy_minus_equal | 0.0136 | 19/6 | 0.229 | 0.00251 | 0.311 |
| Heuristic_0.35_0.65 | balanced_accuracy | critic_minus_equal | -0.0067 | 7/18 | 0.155 | 0.00145 | 0.311 |
| Heuristic_0.35_0.65 | balanced_accuracy | entropy_minus_critic | 0.0204 | 22/3 | 0.0428 | 5.25e-06 | 0.129 |
| Prop2_Steady_0.0744_0.900 | band_fpr | entropy_minus_equal | 0.1556 | 25/0 | 1.05e-18 | 5.96e-08 | 2.09e-18 |
| Prop2_Steady_0.0744_0.900 | band_fpr | critic_minus_equal | -0.0485 | 0/25 | 2.99e-13 | 5.96e-08 | 2.99e-13 |
| Prop2_Steady_0.0744_0.900 | band_fpr | entropy_minus_critic | 0.2041 | 25/0 | 5.76e-21 | 5.96e-08 | 1.73e-20 |
| Prop2_Steady_0.0744_0.900 | band_tpr | entropy_minus_equal | 0.3576 | 25/0 | 1.07e-21 | 5.96e-08 | 1.07e-21 |
| Prop2_Steady_0.0744_0.900 | band_tpr | critic_minus_equal | -0.3001 | 0/25 | 3.49e-22 | 5.96e-08 | 6.98e-22 |
| Prop2_Steady_0.0744_0.900 | band_tpr | entropy_minus_critic | 0.6578 | 25/0 | 3.36e-28 | 5.96e-08 | 1.01e-27 |
| Prop2_Steady_0.0744_0.900 | youden_j | entropy_minus_equal | 0.2020 | 25/0 | 6.49e-16 | 5.96e-08 | 6.49e-16 |
| Prop2_Steady_0.0744_0.900 | youden_j | critic_minus_equal | -0.2516 | 0/25 | 1.73e-21 | 5.96e-08 | 3.45e-21 |
| Prop2_Steady_0.0744_0.900 | youden_j | entropy_minus_critic | 0.4537 | 25/0 | 5.54e-23 | 5.96e-08 | 1.66e-22 |
| Prop2_Steady_0.0744_0.900 | balanced_accuracy | entropy_minus_equal | 0.1010 | 25/0 | 6.49e-16 | 5.96e-08 | 6.49e-16 |
| Prop2_Steady_0.0744_0.900 | balanced_accuracy | critic_minus_equal | -0.1258 | 0/25 | 1.73e-21 | 5.96e-08 | 3.45e-21 |
| Prop2_Steady_0.0744_0.900 | balanced_accuracy | entropy_minus_critic | 0.2268 | 25/0 | 5.54e-23 | 5.96e-08 | 1.66e-22 |
| Prop2_Rounded_0.0745_0.900 | band_fpr | entropy_minus_equal | 0.1557 | 25/0 | 1.04e-18 | 5.96e-08 | 2.09e-18 |
| Prop2_Rounded_0.0745_0.900 | band_fpr | critic_minus_equal | -0.0485 | 0/25 | 2.94e-13 | 5.96e-08 | 2.94e-13 |
| Prop2_Rounded_0.0745_0.900 | band_fpr | entropy_minus_critic | 0.2043 | 25/0 | 5.63e-21 | 5.96e-08 | 1.69e-20 |
| Prop2_Rounded_0.0745_0.900 | band_tpr | entropy_minus_equal | 0.3577 | 25/0 | 1.08e-21 | 5.96e-08 | 1.08e-21 |
| Prop2_Rounded_0.0745_0.900 | band_tpr | critic_minus_equal | -0.3002 | 0/25 | 3.6e-22 | 5.96e-08 | 7.2e-22 |
| Prop2_Rounded_0.0745_0.900 | band_tpr | entropy_minus_critic | 0.6578 | 25/0 | 3.62e-28 | 5.96e-08 | 1.09e-27 |
| Prop2_Rounded_0.0745_0.900 | youden_j | entropy_minus_equal | 0.2019 | 25/0 | 6.45e-16 | 5.96e-08 | 6.45e-16 |
| Prop2_Rounded_0.0745_0.900 | youden_j | critic_minus_equal | -0.2516 | 0/25 | 1.76e-21 | 5.96e-08 | 3.52e-21 |
| Prop2_Rounded_0.0745_0.900 | youden_j | entropy_minus_critic | 0.4536 | 25/0 | 5.56e-23 | 5.96e-08 | 1.67e-22 |
| Prop2_Rounded_0.0745_0.900 | balanced_accuracy | entropy_minus_equal | 0.1010 | 25/0 | 6.45e-16 | 5.96e-08 | 6.45e-16 |
| Prop2_Rounded_0.0745_0.900 | balanced_accuracy | critic_minus_equal | -0.1258 | 0/25 | 1.76e-21 | 5.96e-08 | 3.52e-21 |
| Prop2_Rounded_0.0745_0.900 | balanced_accuracy | entropy_minus_critic | 0.2268 | 25/0 | 5.56e-23 | 5.96e-08 | 1.67e-22 |
| OneStep_T05_0.1893_0.900 | band_fpr | entropy_minus_equal | 0.3439 | 25/0 | 1.18e-19 | 5.96e-08 | 2.36e-19 |
| OneStep_T05_0.1893_0.900 | band_fpr | critic_minus_equal | -0.1073 | 0/25 | 7.4e-13 | 5.96e-08 | 7.4e-13 |
| OneStep_T05_0.1893_0.900 | band_fpr | entropy_minus_critic | 0.4513 | 25/0 | 2.01e-21 | 5.96e-08 | 6.03e-21 |
| OneStep_T05_0.1893_0.900 | band_tpr | entropy_minus_equal | 0.4133 | 25/0 | 1.04e-22 | 5.96e-08 | 2.08e-22 |
| OneStep_T05_0.1893_0.900 | band_tpr | critic_minus_equal | -0.3469 | 0/25 | 1.15e-22 | 5.96e-08 | 2.08e-22 |
| OneStep_T05_0.1893_0.900 | band_tpr | entropy_minus_critic | 0.7602 | 25/0 | 3.64e-31 | 5.96e-08 | 1.09e-30 |
| OneStep_T05_0.1893_0.900 | youden_j | entropy_minus_equal | 0.0694 | 25/0 | 1.25e-05 | 5.96e-08 | 1.25e-05 |
| OneStep_T05_0.1893_0.900 | youden_j | critic_minus_equal | -0.2396 | 0/25 | 3.6e-20 | 5.96e-08 | 1.08e-19 |
| OneStep_T05_0.1893_0.900 | youden_j | entropy_minus_critic | 0.3089 | 25/0 | 3.3e-18 | 5.96e-08 | 6.6e-18 |
| OneStep_T05_0.1893_0.900 | balanced_accuracy | entropy_minus_equal | 0.0347 | 25/0 | 1.25e-05 | 5.96e-08 | 1.25e-05 |
| OneStep_T05_0.1893_0.900 | balanced_accuracy | critic_minus_equal | -0.1198 | 0/25 | 3.6e-20 | 5.96e-08 | 1.08e-19 |
| OneStep_T05_0.1893_0.900 | balanced_accuracy | entropy_minus_critic | 0.1545 | 25/0 | 3.3e-18 | 5.96e-08 | 6.6e-18 |

### Table A7. True 169-Capture-Block Clustered Bootstrap (`B = 2,000`, Seed 2026, `v17_true_file_clustered_bootstrap.csv`)
| Design | Params | Op Point | Comparison | Metric | PooledObs | 95% Cluster Boot CI | HalfWidth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | specificity | 0.9932 | [0.9922, 0.9941] | 0.0009 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | recall | 0.9940 | [0.9939, 0.9942] | 0.0001 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | balanced_accuracy | 0.9936 | [0.9931, 0.9941] | 0.0005 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | mcc | 0.8877 | [0.8851, 0.8903] | 0.0026 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | specificity | 0.8990 | [0.8951, 0.9027] | 0.0038 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | recall | 0.9979 | [0.9979, 0.9980] | 0.0001 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | balanced_accuracy | 0.9485 | [0.9465, 0.9503] | 0.0019 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | mcc | 0.9035 | [0.9005, 0.9064] | 0.0029 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | specificity | 0.9709 | [0.9689, 0.9728] | 0.0020 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | recall | 0.9958 | [0.9957, 0.9960] | 0.0001 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | balanced_accuracy | 0.9834 | [0.9824, 0.9843] | 0.0010 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | mcc | 0.9046 | [0.9020, 0.9073] | 0.0026 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | specificity | 0.0223 | [0.0206, 0.0239] | 0.0016 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | recall | -0.0018 | [-0.0019, -0.0017] | 0.0001 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | balanced_accuracy | 0.0102 | [0.0094, 0.0110] | 0.0008 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | mcc | -0.0170 | [-0.0184, -0.0155] | 0.0014 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | specificity | -0.0719 | [-0.0752, -0.0688] | 0.0032 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | recall | 0.0021 | [0.0020, 0.0022] | 0.0001 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | balanced_accuracy | -0.0349 | [-0.0365, -0.0334] | 0.0016 |
| e03_80_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | mcc | -0.0011 | [-0.0037, 0.0013] | 0.0025 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic | specificity | 0.9928 | [0.9917, 0.9938] | 0.0010 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic | recall | 0.9940 | [0.9939, 0.9942] | 0.0002 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic | balanced_accuracy | 0.9934 | [0.9929, 0.9939] | 0.0005 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic | mcc | 0.8877 | [0.8849, 0.8904] | 0.0027 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy | specificity | 0.9528 | [0.9499, 0.9557] | 0.0029 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy | recall | 0.9967 | [0.9966, 0.9968] | 0.0001 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy | balanced_accuracy | 0.9748 | [0.9733, 0.9762] | 0.0014 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy | mcc | 0.9103 | [0.9076, 0.9131] | 0.0028 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | equal | specificity | 0.9768 | [0.9747, 0.9787] | 0.0020 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | equal | recall | 0.9956 | [0.9955, 0.9958] | 0.0001 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | equal | balanced_accuracy | 0.9862 | [0.9852, 0.9872] | 0.0010 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | equal | mcc | 0.9044 | [0.9019, 0.9071] | 0.0026 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic_minus_equal | specificity | 0.0160 | [0.0145, 0.0177] | 0.0016 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic_minus_equal | recall | -0.0016 | [-0.0017, -0.0015] | 0.0001 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic_minus_equal | balanced_accuracy | 0.0072 | [0.0064, 0.0081] | 0.0008 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | critic_minus_equal | mcc | -0.0167 | [-0.0183, -0.0153] | 0.0015 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy_minus_equal | specificity | -0.0240 | [-0.0259, -0.0218] | 0.0021 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy_minus_equal | recall | 0.0011 | [0.0010, 0.0012] | 0.0001 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy_minus_equal | balanced_accuracy | -0.0114 | [-0.0124, -0.0103] | 0.0011 |
| task4_80_20_s2026_cluster | alpha10_rho05 | framework_adaptive_tau | entropy_minus_equal | mcc | 0.0059 | [0.0042, 0.0077] | 0.0018 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | specificity | 0.9928 | [0.9918, 0.9937] | 0.0009 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | recall | 0.9939 | [0.9938, 0.9941] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | balanced_accuracy | 0.9934 | [0.9929, 0.9939] | 0.0005 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic | mcc | 0.8860 | [0.8834, 0.8887] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | specificity | 0.8971 | [0.8929, 0.9010] | 0.0040 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | recall | 0.9979 | [0.9978, 0.9980] | 0.0001 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | balanced_accuracy | 0.9475 | [0.9454, 0.9494] | 0.0020 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy | mcc | 0.9011 | [0.8980, 0.9041] | 0.0030 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | specificity | 0.9701 | [0.9682, 0.9720] | 0.0019 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | recall | 0.9957 | [0.9956, 0.9959] | 0.0001 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | balanced_accuracy | 0.9829 | [0.9820, 0.9839] | 0.0009 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | equal | mcc | 0.9025 | [0.8999, 0.9052] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | specificity | 0.0227 | [0.0212, 0.0243] | 0.0015 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | recall | -0.0018 | [-0.0019, -0.0017] | 0.0001 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | balanced_accuracy | 0.0104 | [0.0097, 0.0112] | 0.0008 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | critic_minus_equal | mcc | -0.0165 | [-0.0178, -0.0152] | 0.0013 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | specificity | -0.0730 | [-0.0766, -0.0697] | 0.0035 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | recall | 0.0021 | [0.0021, 0.0022] | 0.0001 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | balanced_accuracy | -0.0354 | [-0.0372, -0.0338] | 0.0017 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | framework_adaptive_tau | entropy_minus_equal | mcc | -0.0015 | [-0.0040, 0.0010] | 0.0025 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy | specificity | 0.9900 | [0.9888, 0.9911] | 0.0012 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy | recall | 0.9915 | [0.9914, 0.9917] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy | balanced_accuracy | 0.9908 | [0.9902, 0.9914] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy | mcc | 0.8499 | [0.8471, 0.8529] | 0.0029 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | equal | specificity | 0.9899 | [0.9887, 0.9910] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | equal | recall | 0.9887 | [0.9885, 0.9889] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | equal | balanced_accuracy | 0.9893 | [0.9887, 0.9898] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | equal | mcc | 0.8130 | [0.8101, 0.8159] | 0.0029 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | critic | specificity | 0.9902 | [0.9892, 0.9913] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | critic | recall | 0.9677 | [0.9673, 0.9681] | 0.0004 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | critic | balanced_accuracy | 0.9790 | [0.9784, 0.9796] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | critic | mcc | 0.6359 | [0.6327, 0.6391] | 0.0032 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | layer1 | specificity | 0.9899 | [0.9888, 0.9911] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | layer1 | recall | 0.9944 | [0.9943, 0.9946] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | layer1 | balanced_accuracy | 0.9922 | [0.9916, 0.9928] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | layer1 | mcc | 0.8923 | [0.8896, 0.8949] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_equal | specificity | 0.0001 | [-0.0003, 0.0006] | 0.0005 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_equal | recall | 0.0029 | [0.0027, 0.0030] | 0.0001 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_equal | balanced_accuracy | 0.0015 | [0.0013, 0.0017] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_equal | mcc | 0.0369 | [0.0351, 0.0386] | 0.0018 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_layer1 | specificity | 0.0001 | [-0.0005, 0.0006] | 0.0006 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_layer1 | recall | -0.0029 | [-0.0030, -0.0028] | 0.0001 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_layer1 | balanced_accuracy | -0.0014 | [-0.0017, -0.0011] | 0.0003 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | matched_1pct_fpr | entropy_minus_layer1 | mcc | -0.0424 | [-0.0438, -0.0409] | 0.0014 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy | specificity | 0.9959 | [0.9952, 0.9966] | 0.0007 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy | recall | 0.9889 | [0.9887, 0.9891] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy | balanced_accuracy | 0.9924 | [0.9920, 0.9928] | 0.0004 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy | mcc | 0.8192 | [0.8162, 0.8221] | 0.0030 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | equal | specificity | 0.9907 | [0.9896, 0.9918] | 0.0011 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | equal | recall | 0.9878 | [0.9876, 0.9880] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | equal | balanced_accuracy | 0.9893 | [0.9887, 0.9898] | 0.0005 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | equal | mcc | 0.8032 | [0.8002, 0.8063] | 0.0031 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | critic | specificity | 0.9791 | [0.9776, 0.9806] | 0.0015 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | critic | recall | 0.9890 | [0.9888, 0.9892] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | critic | balanced_accuracy | 0.9841 | [0.9833, 0.9848] | 0.0008 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | critic | mcc | 0.8110 | [0.8082, 0.8138] | 0.0028 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | layer1 | specificity | 0.9983 | [0.9978, 0.9987] | 0.0004 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | layer1 | recall | 0.9920 | [0.9918, 0.9921] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | layer1 | balanced_accuracy | 0.9951 | [0.9949, 0.9953] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | layer1 | mcc | 0.8602 | [0.8575, 0.8630] | 0.0027 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy_minus_equal | specificity | 0.0051 | [0.0044, 0.0059] | 0.0007 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy_minus_equal | recall | 0.0011 | [0.0009, 0.0013] | 0.0002 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy_minus_equal | balanced_accuracy | 0.0031 | [0.0028, 0.0035] | 0.0003 |
| P2_60_20_20_5rep_cluster | alpha05_rho03 | youden_optimum | entropy_minus_equal | mcc | 0.0160 | [0.0137, 0.0182] | 0.0023 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy | specificity | 0.9895 | [0.9882, 0.9908] | 0.0013 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy | recall | 0.9097 | [0.9085, 0.9108] | 0.0011 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy | balanced_accuracy | 0.9496 | [0.9487, 0.9505] | 0.0009 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy | mcc | 0.4314 | [0.4279, 0.4345] | 0.0033 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | equal | specificity | 0.9897 | [0.9885, 0.9907] | 0.0011 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | equal | recall | 0.8338 | [0.8321, 0.8355] | 0.0017 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | equal | balanced_accuracy | 0.9117 | [0.9107, 0.9127] | 0.0010 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | equal | mcc | 0.3196 | [0.3172, 0.3220] | 0.0024 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | critic | specificity | 0.9897 | [0.9885, 0.9908] | 0.0011 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | critic | recall | 0.8034 | [0.7999, 0.8068] | 0.0035 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | critic | balanced_accuracy | 0.8965 | [0.8948, 0.8983] | 0.0017 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | critic | mcc | 0.2911 | [0.2882, 0.2942] | 0.0030 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | rst_count | specificity | 0.9895 | [0.9880, 0.9907] | 0.0014 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | rst_count | recall | 0.9512 | [0.9485, 0.9538] | 0.0026 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | rst_count | balanced_accuracy | 0.9703 | [0.9689, 0.9717] | 0.0014 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | rst_count | mcc | 0.5536 | [0.5424, 0.5645] | 0.0110 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy_minus_equal | specificity | -0.0001 | [-0.0016, 0.0013] | 0.0014 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy_minus_equal | recall | 0.0759 | [0.0743, 0.0775] | 0.0016 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy_minus_equal | balanced_accuracy | 0.0379 | [0.0369, 0.0389] | 0.0010 |
| ColdStart_WindowOnly_NoL1_5rep_cluster | no_layer1 | matched_1pct_fpr | entropy_minus_equal | mcc | 0.1118 | [0.1093, 0.1143] | 0.0025 |

### Table A8. Cold-Start Evaluation Without Layer 1 (`v17_cold_start_means.csv` & `v17_cold_start_paired_tests.csv`)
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
| WindowOnly_ColdStart | fixed_cut_050 | entropy | 0.0212 | 0.9992 | 0.5102 | 0.0756 | 0.9789 | 0.9088 |
| WindowOnly_ColdStart | fixed_cut_050 | equal | 0.1194 | 0.9982 | 0.5588 | 0.2534 | 0.9750 | 0.8322 |
| WindowOnly_ColdStart | fixed_cut_050 | critic | 0.3508 | 0.9946 | 0.6727 | 0.4539 | 0.9711 | 0.8021 |
| WindowOnly_ColdStart | fixed_cut_050 | rst_count | 0.1258 | 0.9981 | 0.5619 | 0.2568 | 0.9903 | 0.9396 |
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
| TrainBounds_Direct | fixed_cut_050 | entropy | 0.0000 | 1.0000 | 0.5000 | -0.0007 | 0.9842 | 0.9330 |
| TrainBounds_Direct | fixed_cut_050 | equal | 0.0002 | 0.9999 | 0.5000 | 0.0005 | 0.9758 | 0.8414 |
| TrainBounds_Direct | fixed_cut_050 | critic | 0.6095 | 0.9671 | 0.7883 | 0.4136 | 0.9561 | 0.2821 |
| TrainBounds_Direct | fixed_cut_050 | rst_count | 0.0277 | 0.9993 | 0.5135 | 0.1124 | 0.9903 | 0.9396 |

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

### Table A9. Real Empirical E32 Poisoning Consequences Under Table 2 Constants (`v17_e32_empirical_consequences.csv`)
| Strategy | Scheme | f | L1 Disp | Clean AUC | Pois AUC | dAUC | dTPR@1%FPR | dFW Spec | dFW Rec | dFrozen 1% Spec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Variance_Suppression | equal | 0.05 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Variance_Suppression | entropy | 0.05 | 0.0159 | 0.9835 | 0.9834 | -0.0001 | -0.0008 | 0.0011 | -0.0000 | 0.0000 |
| Variance_Suppression | critic | 0.05 | 0.0033 | 0.9551 | 0.9551 | 0.0000 | 0.0017 | 0.0000 | 0.0000 | 0.0000 |
| Variance_Suppression | equal | 0.10 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Variance_Suppression | entropy | 0.10 | 0.0322 | 0.9835 | 0.9833 | -0.0002 | -0.0018 | 0.0014 | -0.0000 | 0.0000 |
| Variance_Suppression | critic | 0.10 | 0.0237 | 0.9551 | 0.9551 | 0.0000 | 0.0104 | 0.0000 | 0.0000 | -0.0007 |
| Variance_Suppression | equal | 0.20 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Variance_Suppression | entropy | 0.20 | 0.0537 | 0.9835 | 0.9832 | -0.0003 | -0.0027 | 0.0016 | -0.0000 | 0.0000 |
| Variance_Suppression | critic | 0.20 | 0.0504 | 0.9551 | 0.9551 | 0.0000 | 0.2766 | -0.0002 | 0.0000 | -0.0014 |
| Correlation_Injection | equal | 0.05 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Correlation_Injection | entropy | 0.05 | 0.0001 | 0.9835 | 0.9835 | -0.0000 | -0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Correlation_Injection | critic | 0.05 | 0.1177 | 0.9551 | 0.9543 | -0.0008 | -0.0471 | 0.0009 | -0.0000 | 0.0034 |
| Correlation_Injection | equal | 0.10 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Correlation_Injection | entropy | 0.10 | 0.0080 | 0.9835 | 0.9836 | 0.0000 | 0.0003 | -0.0005 | 0.0000 | 0.0000 |
| Correlation_Injection | critic | 0.10 | 0.1922 | 0.9551 | 0.9525 | -0.0026 | -0.1819 | 0.0011 | -0.0001 | 0.0048 |
| Correlation_Injection | equal | 0.20 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Correlation_Injection | entropy | 0.20 | 0.0077 | 0.9835 | 0.9836 | 0.0000 | 0.0003 | -0.0005 | 0.0000 | 0.0000 |
| Correlation_Injection | critic | 0.20 | 0.2751 | 0.9551 | 0.9491 | -0.0060 | -0.1820 | 0.0011 | -0.0001 | 0.0071 |
| Distribution_Flattening | equal | 0.05 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Flattening | entropy | 0.05 | 0.1491 | 0.9835 | 0.9820 | -0.0016 | -0.0133 | 0.0048 | -0.0001 | 0.0009 |
| Distribution_Flattening | critic | 0.05 | 0.0396 | 0.9551 | 0.9525 | -0.0026 | -0.0089 | 0.0000 | 0.0000 | 0.0018 |
| Distribution_Flattening | equal | 0.10 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Flattening | entropy | 0.10 | 0.2459 | 0.9835 | 0.9810 | -0.0025 | -0.0236 | 0.0083 | -0.0002 | 0.0021 |
| Distribution_Flattening | critic | 0.10 | 0.0842 | 0.9551 | 0.9493 | -0.0058 | -0.0187 | 0.0000 | 0.0000 | 0.0023 |
| Distribution_Flattening | equal | 0.20 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Flattening | entropy | 0.20 | 0.3789 | 0.9835 | 0.9794 | -0.0041 | -0.0380 | 0.0136 | -0.0003 | 0.0025 |
| Distribution_Flattening | critic | 0.20 | 0.1293 | 0.9551 | 0.9471 | -0.0080 | -0.0228 | 0.0000 | 0.0000 | 0.0034 |
| Distribution_Concentration | equal | 0.05 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Concentration | entropy | 0.05 | 0.0059 | 0.9835 | 0.9836 | 0.0000 | 0.0002 | -0.0005 | 0.0000 | 0.0000 |
| Distribution_Concentration | critic | 0.05 | 0.1305 | 0.9551 | 0.9541 | -0.0010 | -0.0536 | 0.0009 | -0.0000 | 0.0039 |
| Distribution_Concentration | equal | 0.10 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Concentration | entropy | 0.10 | 0.0020 | 0.9835 | 0.9835 | 0.0000 | 0.0001 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Concentration | critic | 0.10 | 0.2121 | 0.9551 | 0.9523 | -0.0028 | -0.1819 | 0.0011 | -0.0001 | 0.0053 |
| Distribution_Concentration | equal | 0.20 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Distribution_Concentration | entropy | 0.20 | 0.0071 | 0.9835 | 0.9836 | 0.0000 | 0.0003 | -0.0005 | 0.0000 | 0.0000 |
| Distribution_Concentration | critic | 0.20 | 0.2821 | 0.9551 | 0.9487 | -0.0064 | -0.1820 | 0.0011 | -0.0001 | 0.0071 |
| WhiteBox_Optimization | equal | 0.05 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| WhiteBox_Optimization | entropy | 0.05 | 0.2510 | 0.9835 | 0.9802 | -0.0033 | -0.0147 | -0.0007 | 0.0000 | -0.0005 |
| WhiteBox_Optimization | critic | 0.05 | 0.5345 | 0.9551 | 0.9664 | 0.0113 | 0.2767 | 0.0000 | 0.0000 | -0.0071 |
| WhiteBox_Optimization | equal | 0.10 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| WhiteBox_Optimization | entropy | 0.10 | 0.2750 | 0.9835 | 0.9802 | -0.0033 | -0.0296 | 0.0023 | -0.0001 | 0.0000 |
| WhiteBox_Optimization | critic | 0.10 | 0.6370 | 0.9551 | 0.9729 | 0.0178 | 0.0149 | 0.0002 | 0.0000 | -0.0094 |
| WhiteBox_Optimization | equal | 0.20 | 0.0000 | 0.9764 | 0.9764 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| WhiteBox_Optimization | entropy | 0.20 | 0.3319 | 0.9835 | 0.9801 | -0.0034 | -0.0857 | 0.0076 | -0.0002 | 0.0018 |
| WhiteBox_Optimization | critic | 0.20 | 0.7249 | 0.9551 | 0.9749 | 0.0198 | 0.0169 | -0.0007 | 0.0001 | -0.0136 |

### Table A10. Corrected Attribute Directions & Protocol-Type Ablation (`e29_corrected_directions.csv`, 25-Run Means)
| Variant | Scheme | Attrs | Standalone AUC | Pipe Spec | Pipe Rec | Pipe BalAcc | Pipe MCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DataDriven_Directions_14 | critic | 14 | 0.9722 | 0.9933 | 0.9939 | 0.9936 | 0.8853 |
| DataDriven_Directions_14 | entropy | 14 | 0.9843 | 0.8973 | 0.9979 | 0.9476 | 0.9011 |
| DataDriven_Directions_14 | equal | 14 | 0.9824 | 0.9780 | 0.9953 | 0.9866 | 0.8995 |
| Declared_Directions_14 | critic | 14 | 0.9561 | 0.9928 | 0.9939 | 0.9934 | 0.8860 |
| Declared_Directions_14 | entropy | 14 | 0.9842 | 0.8971 | 0.9979 | 0.9475 | 0.9011 |
| Declared_Directions_14 | equal | 14 | 0.9758 | 0.9701 | 0.9957 | 0.9829 | 0.9025 |
| Remove_Protocol_Type_13 | critic | 13 | 0.9524 | 0.9846 | 0.9946 | 0.9896 | 0.8928 |
| Remove_Protocol_Type_13 | entropy | 13 | 0.9842 | 0.8962 | 0.9979 | 0.9470 | 0.9008 |
| Remove_Protocol_Type_13 | equal | 13 | 0.9754 | 0.9576 | 0.9963 | 0.9769 | 0.9058 |

### Table A11. Decision-Fix Sensitivity & `T_hist` Sweep Under Table 2 Constants (`v17_e31_fixes_summary.csv`)
| Design (alpha05_rho03) | Scheme | Spec | Recall | BalAcc | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- |
| Fix4_Decoupled_Linear_T0.5 | critic | 0.9264 | 0.9970 | 0.9617 | 0.9976 | 0.9004 |
| Fix4_Decoupled_Linear_T0.5 | entropy | 0.0210 | 1.0000 | 0.5105 | 0.9885 | 0.1422 |
| Fix4_Decoupled_Linear_T0.5 | equal | 0.4958 | 0.9998 | 0.7478 | 0.9939 | 0.6924 |
| Fix_Baseline_Thist_0.2 | critic | 0.9907 | 0.9942 | 0.9924 | 0.9970 | 0.8885 |
| Fix_Baseline_Thist_0.2 | entropy | 0.7766 | 0.9990 | 0.8878 | 0.9968 | 0.8551 |
| Fix_Baseline_Thist_0.2 | equal | 0.9409 | 0.9969 | 0.9689 | 0.9978 | 0.9075 |
| Fix_Baseline_Thist_0.4 | critic | 0.9924 | 0.9940 | 0.9932 | 0.9969 | 0.8864 |
| Fix_Baseline_Thist_0.4 | entropy | 0.8729 | 0.9982 | 0.9355 | 0.9976 | 0.8941 |
| Fix_Baseline_Thist_0.4 | equal | 0.9618 | 0.9961 | 0.9790 | 0.9976 | 0.9052 |
| Fix_Baseline_Thist_0.5 | critic | 0.9928 | 0.9939 | 0.9934 | 0.9969 | 0.8860 |
| Fix_Baseline_Thist_0.5 | entropy | 0.8971 | 0.9979 | 0.9475 | 0.9977 | 0.9011 |
| Fix_Baseline_Thist_0.5 | equal | 0.9701 | 0.9957 | 0.9829 | 0.9975 | 0.9025 |
| Fix_Baseline_Thist_0.6 | critic | 0.9932 | 0.9939 | 0.9935 | 0.9969 | 0.8857 |
| Fix_Baseline_Thist_0.6 | entropy | 0.9157 | 0.9975 | 0.9566 | 0.9978 | 0.9048 |
| Fix_Baseline_Thist_0.6 | equal | 0.9770 | 0.9953 | 0.9861 | 0.9974 | 0.8987 |
| Fix_Baseline_Thist_0.8 | critic | 0.9934 | 0.9938 | 0.9936 | 0.9968 | 0.8852 |
| Fix_Baseline_Thist_0.8 | entropy | 0.9448 | 0.9968 | 0.9708 | 0.9977 | 0.9075 |
| Fix_Baseline_Thist_0.8 | equal | 0.9877 | 0.9945 | 0.9911 | 0.9971 | 0.8918 |

### Table A12. Prevalence Reweighting (`table_T25_prevalence_reweighting.csv`, 50% / 90% / 99% Benign)
| Benign Prev | Scheme | FW BalAcc | FW F1 | FW MCC | FW PR-AUC | Dec PR-AUC | Dec TPR@1%FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50% | equal | 0.9841 | 0.9843 | 0.9685 | 0.9992 | 0.9794 | 0.8609 |
| 50% | entropy | 0.9508 | 0.9530 | 0.9055 | 0.9993 | 0.9877 | 0.9336 |
| 50% | critic | 0.9935 | 0.9935 | 0.9869 | 0.9983 | 0.9485 | 0.2334 |
| 90% | equal | 0.9843 | 0.8897 | 0.8823 | 0.9958 | 0.9067 | 0.8637 |
| 90% | entropy | 0.9504 | 0.6952 | 0.6930 | 0.9967 | 0.9555 | 0.9333 |
| 90% | critic | 0.9935 | 0.9676 | 0.9644 | 0.9888 | 0.7235 | 0.2326 |
| 99% | equal | 0.9840 | 0.4283 | 0.5140 | 0.9829 | 0.5985 | 0.8606 |
| 99% | entropy | 0.9504 | 0.1719 | 0.2910 | 0.9899 | 0.8758 | 0.9347 |
| 99% | critic | 0.9933 | 0.7531 | 0.7736 | 0.9355 | 0.3176 | 0.2347 |

### Table A13. Task 5 Temporal State-Machine Audit Under Table 2 (`v17_task5_temporal_audit_summary.csv`)
| Mode | Scheme | Spec | Recall | BalAcc | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- |
| ClassIsolated_90Flow_DeviceSessions | critic | 0.8919 | 0.9999 | 0.9459 | 0.9987 | 0.9417 |
| ClassIsolated_90Flow_DeviceSessions | entropy | 0.1033 | 0.9999 | 0.5516 | 0.9894 | 0.3125 |
| ClassIsolated_90Flow_DeviceSessions | equal | 0.7079 | 0.9999 | 0.8539 | 0.9965 | 0.8359 |
| PerFile_MixedStream_NoDeviceID | critic | 0.0003 | 1.0000 | 0.5001 | 0.9882 | 0.0121 |
| PerFile_MixedStream_NoDeviceID | entropy | 0.0003 | 1.0000 | 0.5001 | 0.9882 | 0.0121 |
| PerFile_MixedStream_NoDeviceID | equal | 0.0003 | 1.0000 | 0.5001 | 0.9882 | 0.0121 |

### Table A14. Computational Timing Provenance & ANSI C Memory Layout (`e33_timing_provenance.csv` & `table_T13`)
| Component | Language / Env | Equal | Entropy | CRITIC | C Compiler Status / Complexity |
| --- | --- | --- | --- | --- | --- |
| On_Path_Scoring_Dot_Product | Windows_11_AMD64_CPython_3.14 | 0.7146 | 0.7003 | 0.6989 | NOT RUN: native C compiler (gcc, clang, cl) unavailable on host system | O(m) |
| Batch_Recomputation_n600 | Windows_11_AMD64_CPython_3.14 | 1.0402 | 88.8796 | 191.7152 | NOT RUN: native C compiler (gcc, clang, cl) unavailable on host system | Equal: O(1), Entropy: O(nm), CRITIC: O(nm + m^2) |
| State_Memory_Exact_Window_Float32 | Struct_Aligned_32bit | 0.0000 | 33.7840 | 34.5120 | Verified in src_c/weighters.c layout | O(nm) |
| State_Memory_Bufferless_EWMA_Float32 | Struct_Aligned_32bit | 0.0000 | 0.0560 | 0.9040 | Verified in src_c/weighters.c layout | O(m^2) |

Note vs legacy `table_T13_resource_benchmarks.csv`: T13 timed Python per-device wrapper loops (`2.0055 / 2.0610 / 2.1453 us` scoring; `3.8777 / 174.3571 / 448.9436 us` batch; `0.8811 / 17.1233 / 68.7912 us` streaming), whereas canonical `e33` timed raw NumPy vector scoring (`~0.70 us`) and recompute (`1.0402 / 88.8796 / 191.7152 us`, 85x ratio).

### Table A15. Multi-Criteria Decision Analysis: Borda & 10,000 Dirichlet Draws (`mcda_monte_carlo_sensitivity.csv`)
| Scheme | Borda Points (of 33) | Win Rate MinMax | Win Rate VectorNorm | P(Rank 1) | P(Rank 2) | P(Rank 3) |
| --- | --- | --- | --- | --- | --- | --- |
| equal | 16 | 0.9630 | 0.9998 | 0.9630 | 0.0370 | 0.0000 |
| entropy | 12 | 0.0370 | 0.0002 | 0.0370 | 0.9034 | 0.0596 |
| critic | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0596 | 0.9404 |

## Part III. Ready-to-Paste IEEEtran LaTeX Tables and Figure Selection Guide

### 3.1 LaTeX `booktabs` Tables Updated to Authoritative `v17` Numbers

**LaTeX Table I (Framework Adaptive-Tau with True 169-Cluster 95% CIs Across Both Splits & Constants):**
```latex
\begin{table}[!t]
\centering
\caption{Full-Pipeline Adaptive-Threshold Performance with 169-Cluster Bootstrap 95\% CIs ($B=2{,}000$).}
\label{tab:v17_framework}
\begin{tabular}{llcccc}
\toprule
Setting & Scheme & Specificity [95\% CI] & Recall & Bal.\ Acc. & MCC \\
\midrule
80/20 Table~2 ($\rho{=}0.3,\alpha{=}0.5$) & CRITIC & 0.9932 [0.9922, 0.9941] & 0.9940 & 0.9936 & 0.8877 \\
80/20 Table~2 ($\rho{=}0.3,\alpha{=}0.5$) & Equal & 0.9709 [0.9689, 0.9728] & 0.9958 & 0.9834 & 0.9046 \\
80/20 Table~2 ($\rho{=}0.3,\alpha{=}0.5$) & Entropy & 0.8990 [0.8951, 0.9027] & 0.9979 & 0.9485 & 0.9035 \\
\midrule
60/20/20 Table~2 ($\rho{=}0.3,\alpha{=}0.5$) & CRITIC & 0.9928 [0.9918, 0.9937] & 0.9939 & 0.9934 & 0.8860 \\
60/20/20 Table~2 ($\rho{=}0.3,\alpha{=}0.5$) & Equal & 0.9701 [0.9682, 0.9720] & 0.9957 & 0.9829 & 0.9025 \\
60/20/20 Table~2 ($\rho{=}0.3,\alpha{=}0.5$) & Entropy & 0.8971 [0.8929, 0.9010] & 0.9979 & 0.9475 & 0.9011 \\
\midrule
80/20 Harness ($\rho{=}0.5,\alpha{=}1.0$) & CRITIC & 0.9928 [0.9917, 0.9938] & 0.9940 & 0.9934 & 0.8877 \\
80/20 Harness ($\rho{=}0.5,\alpha{=}1.0$) & Equal & 0.9768 [0.9747, 0.9787] & 0.9956 & 0.9862 & 0.9044 \\
80/20 Harness ($\rho{=}0.5,\alpha{=}1.0$) & Entropy & 0.9528 [0.9499, 0.9557] & 0.9967 & 0.9748 & 0.9103 \\
\bottomrule
\end{tabular}
\end{table}
```

**LaTeX Table II (Matched Operating Points Under Main-Paper Table 2 Constants, 25 Paired Runs):**
```latex
\begin{table}[!t]
\centering
\caption{Matched-Threshold Pipeline Evaluation ($\rho{=}0.30,\alpha{=}0.50$, 60/20/20 P2, 25 Runs).}
\label{tab:v17_matched}
\begin{tabular}{llcccc}
\toprule
Operating Point & Scheme & Bal.\ Acc. & MCC & $\Delta$ vs.\ Equal ($p_{\mathrm{NB}}$) & 25-Run Signs \\
\midrule
1\% Val FPR & Layer 1 ($q$) & 0.9922 & 0.8923 & +0.0014 vs.\ Ent (0.000145) & 25/0 \\
1\% Val FPR & Entropy & 0.9908 & 0.8499 & +0.0015 (0.000918) & 25/0 \\
1\% Val FPR & Equal & 0.9893 & 0.8134 & 0.0000 (ref) & -- \\
1\% Val FPR & CRITIC & 0.9790 & 0.6363 & -0.0103 (0) & 0/25 \\
\midrule
5\% Val FPR & Layer 1 ($q$) & 0.9732 & 0.9085 & +0.0005 vs.\ Ent (0.419) & 14/11 \\
5\% Val FPR & Entropy & 0.9727 & 0.8957 & -0.0005 (0.302) & 5/20 \\
5\% Val FPR & Equal & 0.9733 & 0.9029 & 0.0000 (ref) & -- \\
5\% Val FPR & CRITIC & 0.9729 & 0.8954 & -0.0004 (0.511) & 8/17 \\
\midrule
Val Youden $J$ & Layer 1 ($q$) & 0.9951 & 0.8603 & +0.0027 vs.\ Ent (2.75e-11) & 25/0 \\
Val Youden $J$ & Entropy & 0.9924 & 0.8194 & +0.0031 (3.17e-09) & 25/0 \\
Val Youden $J$ & Equal & 0.9893 & 0.8044 & 0.0000 (ref) & -- \\
Val Youden $J$ & CRITIC & 0.9841 & 0.8110 & -0.0052 (9.89e-09) & 0/25 \\
\bottomrule
\end{tabular}
\end{table}
```

### 3.2 Recommended Paper Figures, Visual Upgrades, & Backing Plot Values
Visual audit of earlier `paper_assets/figures/` revealed overlapping legends on `F01`, `F11`, `F31`, `F40`, `F41` and stale pre-reconciliation bars in `F42`. Seven repaired/new publication figures (`300 DPI PNG` + `vector PDF`) were generated cleanly under `paper_assets/v17_figures/`:

| Paper Slot | Path | Justification & Enhancement Over Earlier Drafts |
| --- | --- | --- |
| Fig. 1 (Main) | paper_assets/v17_figures/F01_v17_weights_and_alignment.pdf | Replaces old F01 + replaces stale H13 story; shows exact n=600 attribute weights (top-3=48.14%) beside supervised Spearman rho vs |rho|=0.532 cutoff (proving H13 non-significance and univariate-AUC circularity). |
| Fig. 2 (Main) | paper_assets/v17_figures/F02_v17_operating_points_comparison.pdf | Replaces buggy F11; compares Layer 1, Entropy, Equal, and CRITIC across Adaptive Tau, Plain 0.50 Cut (Entropy=0.5105 BalAcc), Matched 1%/5% FPR, and Youden under Table 2 vs Harness constants, making the threshold-effect reversal immediately visible. |
| Fig. 3 (Main) | paper_assets/v17_figures/F03_v17_clustered_ci_and_pairs.pdf | Replaces old F40; plots true 169-cluster bootstrap pooled 95% CIs (B=2,000) and paired differences against the +-0.005 equivalence margin with zero legend overlap. |
| Fig. 4 (Main) | paper_assets/v17_figures/F04_v17_shrinkage_tradeoff.pdf | New for v17; plots Table 2 (alpha=0.5, rho=0.3) shrinkage sweep (lambda=0 to 1): shows framework specificity recovery, MCC peak at lambda=0.50 (0.9078), and linear reduction in Prop. 5 tampering bound (0.1357 -> 0.0556). |
| Fig. 5 (Main) | paper_assets/v17_figures/F05_v17_gray_zones_reconciled.pdf | Fixes broken F42; shows reconciled in-band FPR and Youden's J across Heuristic (0.35,0.65), OneStep [0.1893,0.90), Prop 2 Table 2 [0.0744,0.90) (Entropy J=0.4661, Equal 0.2641, CRITIC 0.0124), and Harness [0.3829,0.90). |
| Fig. 6 (Main/App) | paper_assets/v17_figures/F06_v17_coldstart_without_layer1.pdf | New for Item 32/38; evaluates zero-training WindowOnly_ColdStart across Equal, Entropy, CRITIC, and univariate rst_count, showing Entropy beats Equal (+0.0379 at 1% FPR) while rst_count leads ROC-AUC (0.9903), and uncalibrated sigmoid hurts Entropy (spec=0.3213). |
| Fig. 7 (Main) | paper_assets/v17_figures/F07_v17_empirical_e32_and_prevalence.pdf | New for E32 empirical + E22; combines real empirical f=0.20 poisoning dTPR@1%FPR (-0.1820 for CRITIC Corr_Inject vs exact 0 for Equal) with 50%-99% benign prevalence MCC collapse (CRITIC 0.7736 vs Equal 0.5140 vs Entropy 0.2910). |
| Optional Keep (App) | paper_assets/figures/F10_roc_and_pr_curves.pdf | Clean legacy ROC/PR curve plot (AUC 0.9991 / 0.9988 / 0.9981 from Table A3); zero visual overlap. |

Every coordinate plotted in `F01_v17` through `F07_v17` corresponds 1-to-1 to Tables `A2`, `A3`, `A5`, `A6`, `A7`, `A8`, `A9`, and `A12` above (and `F10` corresponds to `e03_summary_group_aware.csv`: pipeline ROC-AUC `0.9991 / 0.9988 / 0.9981`, PR-AUC `1.0000 / 1.0000 / 0.9999`).

## Part IV. NOT RUN Declarations, Structural Bibliography Audit, and Final Claims Verdict

### 4.1 Explicitly NOT RUN (Verified Host Diagnostics)
1. **Second IoT Dataset (`NOT RUN`):** `D:\PHD\Datasets` contains only `CICIoT2023` (`archive/`, `archive_extracted/`, `archive.zip`, `CICIOT23/`). `Bot-IoT_Dataset` is not on disk.
2. **Compiled Native C Benchmark (`NOT RUN`):** Host has no C/C++ compiler (`gcc`, `g++`, `clang`, `cl`, `cc`, `zig`, `tcc`, `nmake`, `cmake` all absent). Table A14 gives CPython 3.14 Windows AMD64 timings and `src_c/weighters.c` static struct sizes.
3. **Live Crossref HTTP Lookup (`NOT RUN` in offline sandbox):** Run `python experiments/check_refs_fixed.py paper_v5_source/references.bib` online before submission.

### 4.2 Structural BibTeX Audit (`paper_v5_source/references.bib`: 43 entries vs 30 `v5` TeX keys)
Note: `paper_v5_source/main.tex` uses an inline bibliography with un-suffixed citation keys (`aaqib2023`, `arp2022`, `brodersen2010`, etc.), while `references.bib` uses suffixed keys (`aaqib2023survey`, `arp2022dos`, `brodersen2010balanced`, etc.).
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

### 4.3 Author-Only Camera-Ready Checklist
- Confirm co-author e-mails, funding statement, and public GitHub/Zenodo repository URL (`TODO` in `main.tex`).
- Update `abousteit2026biedgetrust` citation once the main manuscript venue/DOI is assigned; remove `Preprint` running head.
- Run `python experiments/check_refs_fixed.py paper_v5_source/references.bib` with internet access; verify final DOCX page breaks in Microsoft Word.

### 4.4 Final Verdict on Paper Claims (Supported, Weakened, Contradicted)
- **Supported:** Equal Weights achieves zero state (`0.000 KB`), zero poisoning shift (`0.0000`), and leads matched 5% FPR MCC (`0.9029 vs 0.8957`, `p_nb=3.47e-06`). Under main-paper Table 2 (`rho=0.3, alpha=0.5`), Entropy beats Equal at matched 1% FPR across `25/25` runs (`+0.0015`, `p_nb=0.000918`), in `WindowOnly_ColdStart` (`0.9496 vs 0.9117`, `p_nb=1.52e-06`), and in Prop 2 derived band Youden's J (`0.4661 vs 0.2641`, `p_nb=6.49e-16`). CRITIC's uncalibrated adaptive-threshold specificity lead (`0.9928`, 169-cluster CI `[0.9918, 0.9937]`) and Layer 1 dominance at matched 1% FPR (`0.9922`, `p_nb=0.000145`) both hold.
- **Weakened:** Univariate `rst_count` surpasses all 14-attribute sums in cold-start ROC-AUC (`0.9903`, `p_nb=0.000321` vs Entropy) and Youden (`p_Wilc=0.00378`, non-significant at 1% FPR `p_nb=0.0906`); empirical E32 `Correlation_Injection` (`f=0.20`) collapses CRITIC standalone TPR@1%FPR (`-0.1820`) while shifting framework specificity `0.0011` instead of `-0.05 * L1`; Task 5 temporal state (`spec=0.0003` mixed; `0.8919 / 0.7079 / 0.1033` class-isolated) does not improve benign admission over stateless Layer 1 (`0.9358`).
- **Contradicted:** `CRITIC wins specificity everywhere` reverses at matched 1% FPR (`bal_acc=0.9790, mcc=0.6363` vs Entropy `0.9908, 0.8499`); `framework_thresholds used plain 0.50` is false (true plain `0.50` yields Entropy spec `0.0210` under `alpha=0.5`); `No matched 1% FPR gap exists` holds only for `alpha=1.0, rho=0.5` (`p_nb=0.933`), and fails under Table 2 (`alpha=0.5, rho=0.3`, `p_nb=0.000918`).
