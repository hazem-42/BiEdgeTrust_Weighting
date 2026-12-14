# Bi-EdgeTrust Weighting Scheme Evaluation

Empirical and statistical evaluation of **Equal Weights**, **Shannon Entropy**, and **CRITIC** behavioral attribute-weighting schemes inside the **Bi-EdgeTrust** dual-layer IoT edge trust architecture (`CIC-IoT-2023`, 933,735 flows, 169 capture-file blocks, 5-fold capture-file cross-validation x 5 seeds).

## Key Verified Findings (`v17` Reconciled Suite)

- **No Universal Winner:** Weighting schemes induce an operating-point and robustness trade-off rather than a universal ranking.
- **Matched Operating Points (`rho = 0.30, alpha = 0.50`, Table 2 constants):** At validation-calibrated 1% FPR, Entropy leads Equal across all 25/25 paired runs (Balanced Accuracy `0.9908` vs `0.9893`, diff `+0.0015`, Nadeau-Bengio `p = 0.000918`; MCC `0.8499` vs `0.8134`), and at Youden's optimum (`0.9924` vs `0.9893`, `p = 3.17e-09`), whereas CRITIC falls behind (`0.9790`, MCC `0.6363`). At matched 5% FPR, Equal leads MCC (`0.9029` vs `0.8957`, `p = 3.47e-06`). **Standalone Layer 1 (`q`)** still outperforms all three weighted pipelines at matched 1% FPR (`0.9922`, `p = 0.000145`) and Youden (`0.9951`).
- **Parameter Sensitivity (`rho = 0.50, alpha = 1.00` Harness vs `0.30, 0.50` Table 2):** Earlier discrepancies came from two different parameter bindings across harness scripts. Reconciled per-run exports and 169-cluster bootstrap CIs (`B = 2,000`) cover both sets side by side.
- **Cold-Start Without Layer 1 (`WindowOnly_ColdStart`, zero training flows):** Entropy beats Equal at 1% FPR (`0.9496` vs `0.9117`, `p = 1.52e-06`), though univariate `rst_count` attains higher standalone ROC-AUC (`0.9903` vs `0.9789`) and Equal retains superior uncalibrated threshold specificity (`0.8886` vs `0.3213`).
- **Adversarial & Resource Trade-Offs:** Empirical E32 poisoning leaves Equal Weights completely invariant (`0.0000` L1 shift, `0.0000` degradation), while `Correlation_Injection` (`f = 0.20`) reduces CRITIC standalone TPR@1%FPR by `-0.1820` (`L1 = 0.2751`). Equal requires `0.000 KB` state and `1.0402 us` recomputation vs `33.784 KB` / `88.88 us` (Entropy) and `34.512 KB` / `191.72 us` (CRITIC) in CPython 3.14.

## Repository Layout

| Path | Contents |
| --- | --- |
| `weighters/` | Pluggable batch and streaming Equal, Shannon-Entropy, and CRITIC weighters |
| `tests/` | Unit tests for simplex validity, edge cases, streaming equivalence, and leakage prevention |
| `src_c/` | ANSI C reference structs and Float32/64 memory layout audit (`weighters.c`) |
| `bi_edgetrust_pipeline/` | Core Bi-EdgeTrust Layer 1 + Layer 2 evaluator, normalization, Holt controller, and metrics (`data/` and `outputs/` excluded) |
| `experiments/` | Full E01 to E34 scripts, `v15` verification, `v17` reconciled CV/cold-start/bootstrap/E32/Task-5 suites, and plotting scripts |
| `revision/` | Reviewer-letter response verification experiments (`00` to `07`, rescaling, clean no-Holt, TTL ablation, perturbation) |
| `results/` | Authoritative exported CSVs (`raw/`, `letter/`, `revision/`, `stats/`), `config.yaml`, and `MANIFEST.json` |
| `paper_assets/` | Publication tables and regenerated `v17` colorblind-safe figures (`paper_assets/v17_figures/`, 300 DPI PNG + PDF) |
| `paper_v5_source/` | LaTeX baseline snapshot (`main.tex`, `references.bib`) and brace-balanced Crossref checker `check_refs_fixed.py` |
| `docs/` | Consolidated technical package `CLAUDE_COMPLETE_PACKAGE_v17.md` and `FINAL_RESPONSE_TO_CLAUDE_v17.md` |

## Quick Verification

```bash
pip install -r requirements.txt
pytest tests/test_weighters.py -v
python experiments/verify_v17_dossier.py
python experiments/generate_v17_publication_figures.py
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dataset setup, full experiment reruns, and explicit `NOT RUN` items.

## Notes Before Publishing

- Add your preferred open-source license file (`LICENSE`) if distributing publicly.
- Populate author e-mails, grant/funding acknowledgment, and repository URL in the camera-ready LaTeX header.
- Note that the unpublished companion main manuscript (`Bi-EdgeTrust_MTC.md`) is intentionally excluded from this staged repository folder.
