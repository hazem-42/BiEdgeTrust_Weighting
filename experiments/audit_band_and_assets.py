import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import check_refs_fixed as crf


def cliffs_delta(x, y):
    diffs = x[:, None] - y[None, :]
    n = len(x) * len(y)
    return float((np.sum(diffs > 0) - np.sum(diffs < 0)) / n)


def holm_adjust(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_vals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def nadeau_bengio(d, rho=0.25):
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    var_d = float(np.var(d, ddof=1))
    se_nb = float(np.sqrt((1.0 / n + rho) * var_d)) if var_d > 0 else 0.0
    if se_nb > 0:
        t_nb = mean_d / se_nb
        p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=n - 1))
    else:
        t_nb = 0.0
        p_nb = 1.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_low = mean_d - t_crit * se_nb
    ci_high = mean_d + t_crit * se_nb
    _, p_paired = stats.ttest_rel(d, np.zeros_like(d)) if sd_d > 0 else (0.0, 1.0)
    nz = d[d != 0]
    if len(nz) > 0:
        p_wil = float(stats.wilcoxon(d, zero_method="wilcox", method="exact").pvalue)
    else:
        p_wil = 1.0
    return {
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "n_pos": int(np.sum(d > 0)),
        "n_zero": int(np.sum(d == 0)),
        "n_neg": int(np.sum(d < 0)),
        "t_nb": t_nb,
        "p_nb_025": p_nb,
        "p_paired": float(p_paired),
        "p_wilcoxon": p_wil,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def main():
    print("=== 1. Gray Band Paired Tests from v17_gray_bands_per_run.csv ===")
    df_gb = pd.read_csv(os.path.join(RAW, "v17_gray_bands_per_run.csv"))
    print("Gray band columns:", list(df_gb.columns))
    print("Param sets / bands:", df_gb[["param_set", "band"]].drop_duplicates().to_dict("records"))

    rows = []
    comparisons = [
        ("entropy_minus_equal", "entropy", "equal"),
        ("critic_minus_equal", "critic", "equal"),
        ("entropy_minus_critic", "entropy", "critic"),
    ]
    for (param_set, band), sub in df_gb.groupby(["param_set", "band"], sort=False):
        for metric in ["band_fpr", "band_tpr", "youden_j", "balanced_accuracy"]:
            family_rows = []
            for comp_name, a, b in comparisons:
                da = sub[sub["scheme"] == a].sort_values(["run_idx"])
                db = sub[sub["scheme"] == b].sort_values(["run_idx"])
                assert len(da) == 25 and len(db) == 25
                assert np.array_equal(da[["run_idx"]].values, db[["run_idx"]].values)
                xa = da[metric].to_numpy(dtype=float)
                xb = db[metric].to_numpy(dtype=float)
                res = nadeau_bengio(xa - xb, rho=0.25)
                res["cliffs_delta"] = cliffs_delta(xa, xb)
                res["param_set"] = param_set
                res["band"] = band
                res["metric"] = metric
                res["comparison"] = comp_name
                family_rows.append(res)
            p_adj = holm_adjust([r["p_nb_025"] for r in family_rows])
            for r, ph in zip(family_rows, p_adj):
                r["p_holm3"] = float(ph)
                rows.append(r)

    out_gb = pd.DataFrame(rows)
    out_gb_path = os.path.join(RAW, "v17_gray_bands_paired_tests.csv")
    out_gb.to_csv(out_gb_path, index=False)
    print(f"Saved {out_gb_path} ({len(out_gb)} rows).")
    print(out_gb[out_gb["metric"].isin(["youden_j", "band_fpr"])][["param_set", "band", "metric", "comparison", "mean_diff", "n_pos", "n_neg", "p_nb_025", "p_wilcoxon", "p_holm3"]].to_string(index=False))

    print("\n=== 2. Clustered Bootstrap Key Checks ===")
    df_cb = pd.read_csv(os.path.join(RAW, "v17_true_file_clustered_bootstrap.csv"))
    print("Designs & param sets:", df_cb[["design", "param_set", "operating_point"]].drop_duplicates().to_string(index=False))
    print("\nBridge 80/20 clustered CIs (framework_adaptive_tau):")
    print(df_cb[(df_cb["design"].str.contains("80_20")) & (df_cb["metric"].isin(["specificity", "balanced_accuracy", "mcc", "f1"]))][["design", "param_set", "comparison", "metric", "observed_pooled", "ci95_low", "ci95_high", "ci95_half_width"]].to_string(index=False))

    print("\n60/20/20 alpha05_rho03 clustered CIs (framework & matched_1pct & youden, key metrics):")
    sub_cb = df_cb[
        (df_cb["design"] == "P2_60_20_20_5rep_cluster")
        & (df_cb["param_set"].isin(["alpha05_rho03", "layer1_common"]))
        & (df_cb["operating_point"].isin(["framework_adaptive_tau", "matched_1pct_fpr", "youden_optimum"]))
        & (df_cb["metric"].isin(["specificity", "recall", "balanced_accuracy", "mcc"]))
        & (~df_cb["comparison"].str.contains("minus_critic|minus_layer1"))
    ]
    print(sub_cb[["param_set", "operating_point", "comparison", "metric", "observed_pooled", "ci95_low", "ci95_high", "ci95_half_width"]].to_string(index=False))

    print("\n=== 3. Weights & E01 Check ===")
    w_path = os.path.join(RAW, "e01_weights.csv")
    if os.path.exists(w_path):
        print(pd.read_csv(w_path).to_string(index=False))
    else:
        print("e01_weights.csv missing!")

    print("\n=== 4. Paper Assets Inventory ===")
    for sub in ["figures", "tables"]:
        p = os.path.join(ROOT, "paper_assets", sub)
        if os.path.exists(p):
            files = sorted(os.listdir(p))
            print(f"paper_assets/{sub} ({len(files)}):", files)

    print("\n=== 5. BibTeX & Compilers & Datasets Check ===")
    import shutil
    compilers = {c: shutil.which(c) for c in ["gcc", "g++", "clang", "cl", "cc", "zig", "tcc", "nmake", "cmake"]}
    print("Compilers on PATH:", compilers)
    ds_env = os.environ.get("CICIOT_ROOT", os.path.join(ROOT, "bi_edgetrust_pipeline", "data"))
    d_roots = os.listdir(ds_env) if os.path.exists(ds_env) else []
    print("D:\\PHD\\Datasets contents:", d_roots)
    for bib in [os.path.join(ROOT, "paper_v5_source", "references.bib"), os.path.join(ROOT, "paper", "references.bib")]:
        if os.path.exists(bib):
            with open(bib, "r", encoding="utf-8", errors="replace") as f:
                bib_text = f.read()
            entries = crf.parse_bibtex_entries(bib_text)
            with_doi = sum(1 for _, body in entries if crf.extract_field(body, "doi"))
            print(f"{bib}: {len(entries)} entries, {with_doi} with DOI")
            for k, body in entries:
                if k in {"ullah2024", "abousteit2026biedgetrust", "arp2022", "brodersen2010", "sommer2010", "aaqib2023", "diakoulaki1995"}:
                    print(
                        f"  {k}: doi={crf.extract_field(body, 'doi')!r} "
                        f"year={crf.extract_field(body, 'year')!r} "
                        f"volume={crf.extract_field(body, 'volume')!r} "
                        f"number={crf.extract_field(body, 'number')!r} "
                        f"pages={crf.extract_field(body, 'pages')!r}"
                    )


if __name__ == "__main__":
    main()
