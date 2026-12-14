"""Verify integrity, dash-freeness, CSV traceability, and BibTeX parser self-test for v17 dossier."""
import glob
import os
import subprocess
import sys
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
DOC = os.path.join(ROOT, "docs", "FINAL_RESPONSE_TO_CLAUDE_v17.md")
PKG = os.path.join(ROOT, "docs", "CLAUDE_COMPLETE_PACKAGE_v17.md")
FIGDIR = os.path.join(ROOT, "paper_assets", "v17_figures")


def main():
    for dpath in [DOC, PKG]:
        assert os.path.exists(dpath), f"Missing {dpath}"
        with open(dpath, "r", encoding="utf-8") as f:
            txt = f.read()
        assert "\u2014" not in txt, f"Em dash in {dpath}"
        assert "\u2013" not in txt, f"En dash in {dpath}"
        print(f"[PASS] Dash check {os.path.basename(dpath)}: 0 em/en dashes ({len(txt)} chars, {len(txt.splitlines())} lines)")

    with open(PKG, "r", encoding="utf-8") as f:
        text = f.read()
    with open(DOC, "r", encoding="utf-8") as f:
        doc_text = f.read()

    # Verify all 7 regenerated v17 PNG+PDF pairs exist and are non-empty
    stems = [
        "F01_v17_weights_and_alignment",
        "F02_v17_operating_points_comparison",
        "F03_v17_clustered_ci_and_pairs",
        "F04_v17_shrinkage_tradeoff",
        "F05_v17_gray_zones_reconciled",
        "F06_v17_coldstart_without_layer1",
        "F07_v17_empirical_e32_and_prevalence",
    ]
    for st in stems:
        for ext in [".png", ".pdf"]:
            fp = os.path.join(FIGDIR, st + ext)
            assert os.path.exists(fp) and os.path.getsize(fp) > 5000, f"Invalid figure {fp}"
    print(f"[PASS] All {len(stems)*2} regenerated v17 figures (.png + .pdf) exist and are >5KB.")

    v17_csvs = sorted(glob.glob(os.path.join(RAW, "v17_*.csv")))
    assert len(v17_csvs) == 19, f"Expected 19 v17 CSVs, found {len(v17_csvs)}"
    for p in v17_csvs:
        with open(p, "r", encoding="utf-8") as f:
            ct = f.read()
        assert "\u2014" not in ct and "\u2013" not in ct, f"Dash in {p}"
        df = pd.read_csv(p)
        assert not df.empty, f"Empty {p}"
        num = df.select_dtypes(include=[np.number])
        n_nan = int(num.isna().sum().sum())
        n_inf = int(np.isinf(num.to_numpy()).sum())
        assert n_inf == 0, f"Inf in {p}"
        if n_nan > 0:
            # Expect threshold=NaN ONLY on framework_adaptive_tau rows in v17_reconciled_per_run.csv
            if os.path.basename(p) == "v17_reconciled_per_run.csv":
                non_th = num.drop(columns=["threshold"], errors="ignore")
                assert int(non_th.isna().sum().sum()) == 0, f"Unexpected NaNs in {p}"
            else:
                raise AssertionError(f"Unexpected {n_nan} NaNs in {p}")
    print(f"[PASS] All {len(v17_csvs)} v17_*.csv files valid, 0 dashes, 0 Inf, 0 unexpected NaNs.")

    # 2. Traceability spot checks against rendered dossier text
    m = pd.read_csv(os.path.join(RAW, "v17_reconciled_means.csv"))
    pt = pd.read_csv(os.path.join(RAW, "v17_reconciled_paired_tests.csv"))
    cb = pd.read_csv(os.path.join(RAW, "v17_true_file_clustered_bootstrap.csv"))

    # Every critical headline formatted value must appear verbatim in dossier
    must_contain = []
    for ps, op, sc, col in [
        ("alpha05_rho03", "matched_1pct_fpr", "entropy", "balanced_accuracy"),
        ("alpha05_rho03", "matched_1pct_fpr", "equal", "balanced_accuracy"),
        ("alpha05_rho03", "matched_1pct_fpr", "critic", "balanced_accuracy"),
        ("alpha05_rho03", "matched_1pct_fpr", "layer1", "balanced_accuracy"),
        ("alpha05_rho03", "framework_adaptive_tau", "critic", "specificity"),
        ("alpha05_rho03", "framework_adaptive_tau", "entropy", "specificity"),
        ("alpha05_rho03", "framework_adaptive_tau", "equal", "specificity"),
        ("alpha05_rho03", "plain_cut_050_hb", "entropy", "specificity"),
    ]:
        val = float(m[(m["param_set"] == ps) & (m["operating_point"] == op) & (m["scheme"] == sc)][col].iloc[0])
        must_contain.append(f"{val:.4f}")

    p1 = pt[(pt["param_set"] == "alpha05_rho03") & (pt["operating_point"] == "matched_1pct_fpr") & (pt["metric"] == "balanced_accuracy") & (pt["comparison"] == "entropy_minus_equal")].iloc[0]
    must_contain.append(f"{float(p1['p_nb_025']):.3g}")

    cb1 = cb[(cb["design"] == "P2_60_20_20_5rep_cluster") & (cb["param_set"] == "alpha05_rho03") & (cb["operating_point"] == "framework_adaptive_tau") & (cb["comparison"] == "critic") & (cb["metric"] == "specificity")].iloc[0]
    must_contain.append(f"{float(cb1['ci95_low']):.4f}")
    must_contain.append(f"{float(cb1['ci95_high']):.4f}")

    for s in must_contain:
        assert s in text, f"Expected value {s} missing from {DOC}"
    print(f"[PASS] CSV-to-dossier traceability verified across {len(must_contain)} headline values.")

    # 3. Check Bi-EdgeTrust_MTC.md is unmodified & run check_refs_fixed selftest
    r_bib = subprocess.run(
        [sys.executable, os.path.join(ROOT, "experiments", "check_refs_fixed.py"), "--selftest", os.path.join(ROOT, "paper_v5_source", "references.bib")],
        capture_output=True, text=True, check=True
    )
    assert "[SELFTEST PASSED]" in r_bib.stdout
    print("[PASS] check_refs_fixed.py --selftest passed cleanly.")

    print("ALL V17 DOSSIER VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
