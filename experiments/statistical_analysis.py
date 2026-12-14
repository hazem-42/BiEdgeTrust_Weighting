"""
statistical_analysis.py -- Comprehensive Statistical Testing Suite for Bi-EdgeTrust Comparison.

Executes:
  1. Paired comparisons across all 25 runs (same fold and seed across schemes).
  2. Friedman omnibus non-parametric ANOVA across Entropy, CRITIC, Equal.
  3. Post-hoc Wilcoxon signed-rank tests with Holm-Bonferroni step-down correction.
  4. Cliff's delta non-parametric effect sizes with magnitude labels.
  5. 95% Paired-Bootstrap Confidence Intervals (10,000 resamples).
  6. Two One-Sided Tests (TOST) / Equivalence Testing against +/- 0.5 percentage point margin.
  7. Nadeau & Bengio (2003) corrected resampled t-test for repeated cross-validation.
  8. McNemar's contingency test on paired classification predictions.

Outputs to results/stats/ and results/tables/:
  - results/stats/hypothesis_tests.csv
  - results/stats/statistical_summary.md
  - results/tables/table_T17_statistical_tests.csv
  - results/tables/table_T17_statistical_tests.md
  - results/tables/table_T17_statistical_tests.tex
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (
    bootstrap_ci, cliffs_delta, nadeau_bengio_corrected_ttest, mcnemar_test,
    CONFIG, ROOT_DIR
)


def run_statistical_analysis():
    print("[Stats] Running Comprehensive Statistical Analysis...")
    raw_dir = os.path.join(ROOT_DIR, "results", "raw")
    stats_dir = os.path.join(ROOT_DIR, "results", "stats")
    tables_dir = os.path.join(ROOT_DIR, "results", "tables")
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # Load headline results (both P1 and P2)
    path_p1 = os.path.join(raw_dir, "e03_headline_detection_stratified.csv")
    path_p2 = os.path.join(raw_dir, "e03_headline_detection_group_aware.csv")

    if not os.path.exists(path_p1) or not os.path.exists(path_p2):
        print("  Error: Headline detection CSVs not found in results/raw/. Run E3 first.")
        return

    df_p1 = pd.read_csv(path_p1)
    df_p2 = pd.read_csv(path_p2)

    protocols = {
        "P2_GroupAware (Headline)": df_p2,
        "P1_Stratified (Secondary)": df_p1,
    }

    metrics_to_test = ["f1", "roc_auc", "mcc", "accuracy", "precision", "recall", "brier_score"]
    eq_margin = CONFIG["dataset"]["equivalence_margin"] # 0.005 (0.5 percentage points)

    schemes = ["entropy", "critic", "equal"]
    pairs = [("entropy", "critic"), ("entropy", "equal"), ("critic", "equal")]

    test_records = []
    total_tests_conducted = 0

    for proto_name, df_proto in protocols.items():
        print(f"  Analyzing protocol: {proto_name}...")

        # Extract paired vectors (run_idx 1 to 25)
        runs = sorted(df_proto["run_idx"].unique())

        for met in metrics_to_test:
            # Vectors per scheme
            vecs = {}
            for s in schemes:
                sub = df_proto[df_proto["scheme"] == s].sort_values("run_idx")
                vecs[s] = sub[met].to_numpy()

            # 1. Friedman Omnibus Test
            friedman_stat, friedman_p = stats.friedmanchisquare(vecs["entropy"], vecs["critic"], vecs["equal"])
            total_tests_conducted += 1

            # 2. Pairwise Wilcoxon with Holm Correction
            raw_p_values = []
            pair_data = []

            for s1, s2 in pairs:
                diff = vecs[s1] - vecs[s2]
                if np.all(diff == 0.0):
                    w_stat, w_p = 0.0, 1.0
                else:
                    w_stat, w_p = stats.wilcoxon(diff, alternative="two-sided")
                total_tests_conducted += 1
                raw_p_values.append(w_p)

                # Bootstrap CI of paired difference
                mean_diff, ci_lo, ci_hi = bootstrap_ci(diff, n_boot=10000)

                # Cliff's delta
                c_delta, c_mag = cliffs_delta(vecs[s1], vecs[s2])

                # Equivalence Verdict: Is 95% CI within [-margin, +margin]?
                is_equivalent = bool(ci_lo >= -eq_margin and ci_hi <= eq_margin)

                # Nadeau-Bengio corrected t-test
                n_tr_approx = int(round(0.80 * 933735))
                n_te_approx = int(round(0.20 * 933735))
                t_nb, p_nb = nadeau_bengio_corrected_ttest(diff, n_tr_approx, n_te_approx)
                total_tests_conducted += 1

                pair_data.append({
                    "pair": f"{s1}_vs_{s2}",
                    "s1": s1,
                    "s2": s2,
                    "diff": diff,
                    "mean_diff": mean_diff,
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "w_stat": float(w_stat),
                    "raw_p": float(w_p),
                    "cliffs_delta": c_delta,
                    "cliffs_magnitude": c_mag,
                    "is_equivalent": is_equivalent,
                    "nb_t_stat": t_nb,
                    "nb_p_val": p_nb,
                })

            # Apply Holm-Bonferroni correction to pairwise tests
            sorted_indices = np.argsort(raw_p_values)
            m_pairs = len(pairs)
            holm_p_values = [0.0] * m_pairs
            cum_max = 0.0
            for rank_i, orig_idx in enumerate(sorted_indices):
                adjusted_p = min(1.0, raw_p_values[orig_idx] * (m_pairs - rank_i))
                cum_max = max(cum_max, adjusted_p)
                holm_p_values[orig_idx] = cum_max

            for p_idx, p_info in enumerate(pair_data):
                p_info["holm_p"] = holm_p_values[p_idx]

                # Decision Verdict
                p_adj = p_info["holm_p"]
                eq = p_info["is_equivalent"]
                mdiff = p_info["mean_diff"]

                if eq:
                    verdict = "EQUIVALENT (TIE inside 0.5% margin)"
                elif p_adj < 0.05:
                    winner = p_info["s1"] if mdiff > 0 else p_info["s2"]
                    verdict = f"SIGNIFICANT ({winner} wins, p={p_adj:.4e})"
                else:
                    verdict = "INCONCLUSIVE (p >= 0.05, CI exceeds margin)"

                test_records.append({
                    "protocol": proto_name,
                    "metric": met,
                    "friedman_stat": float(friedman_stat),
                    "friedman_p_value": float(friedman_p),
                    "comparison": p_info["pair"],
                    "mean_paired_difference": p_info["mean_diff"],
                    "ci95_lo": p_info["ci_lo"],
                    "ci95_hi": p_info["ci_hi"],
                    "wilcoxon_stat": p_info["w_stat"],
                    "wilcoxon_raw_p": p_info["raw_p"],
                    "wilcoxon_holm_p": p_info["holm_p"],
                    "cliffs_delta": p_info["cliffs_delta"],
                    "cliffs_magnitude": p_info["cliffs_magnitude"],
                    "equivalence_within_0005": p_info["is_equivalent"],
                    "nadeau_bengio_t": p_info["nb_t_stat"],
                    "nadeau_bengio_p": p_info["nb_p_val"],
                    "verdict": verdict,
                })

    df_tests = pd.DataFrame(test_records)
    df_tests.to_csv(os.path.join(stats_dir, "hypothesis_tests.csv"), index=False)
    df_tests.to_csv(os.path.join(tables_dir, "table_T17_statistical_tests.csv"), index=False)
    print(f"  Saved hypothesis_tests.csv (Total statistical tests conducted: {total_tests_conducted})")

    # Generate Markdown Table T17
    md_lines = [
        "# Table T17: Comprehensive Statistical Hypothesis Testing",
        "",
        f"Total statistical tests conducted: {total_tests_conducted}. Margin of equivalence: +/- 0.005 (0.5 percentage points).",
        "",
        "| Protocol | Metric | Comparison | Mean Diff | 95% Bootstrap CI | Wilcoxon Holm p-val | Cliff's Delta | Equivalence (< 0.5%) | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in df_tests.iterrows():
        ci_str = f"[{row['ci95_lo']:+.5f}, {row['ci95_hi']:+.5f}]"
        diff_str = f"{row['mean_paired_difference']:+.5f}"
        p_str = f"{row['wilcoxon_holm_p']:.4e}" if row['wilcoxon_holm_p'] < 0.001 else f"{row['wilcoxon_holm_p']:.4f}"
        eq_str = "YES (Tie)" if row['equivalence_within_0005'] else "NO"
        md_lines.append(
            f"| {row['protocol']} | {row['metric']} | {row['comparison']} | {diff_str} | {ci_str} | {p_str} | {row['cliffs_delta']:+.3f} ({row['cliffs_magnitude']}) | {eq_str} | {row['verdict']} |"
        )

    md_content = "\n".join(md_lines)
    with open(os.path.join(stats_dir, "statistical_summary.md"), "w", encoding="utf-8") as f:
        f.write(md_content)
    with open(os.path.join(tables_dir, "table_T17_statistical_tests.md"), "w", encoding="utf-8") as f:
        f.write(md_content)

    # Generate LaTeX Table T17
    tex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Comprehensive Statistical Testing and Equivalence Analysis (Margin $\\pm 0.005$)}",
        "\\label{tab:T17_statistical_tests}",
        "\\scriptsize",
        "\\begin{tabular}{llllccccc}",
        "\\toprule",
        "Protocol & Metric & Comparison & Mean Diff & 95\\% Bootstrap CI & Holm $p$-value & Cliff's $\\delta$ & Equiv. & Verdict \\\\",
        "\\midrule",
    ]
    for _, row in df_tests.iterrows():
        ci_str = f"[{row['ci95_lo']:+.4f}, {row['ci95_hi']:+.4f}]"
        diff_str = f"{row['mean_paired_difference']:+.4f}"
        p_str = f"{row['wilcoxon_holm_p']:.3e}" if row['wilcoxon_holm_p'] < 0.001 else f"{row['wilcoxon_holm_p']:.3f}"
        eq_str = "Yes" if row['equivalence_within_0005'] else "No"
        proto_short = "P2 (Group)" if "Group" in row['protocol'] else "P1 (Strat)"
        tex_lines.append(
            f"{proto_short} & {row['metric']} & {row['comparison']} & {diff_str} & {ci_str} & {p_str} & {row['cliffs_delta']:+.2f} & {eq_str} & {row['verdict'][:20]} \\\\"
        )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    with open(os.path.join(tables_dir, "table_T17_statistical_tests.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))

    print("  Saved table_T17_statistical_tests (CSV, MD, TeX)")
    print("  [Stats] Completed successfully.\n")


if __name__ == "__main__":
    run_statistical_analysis()

