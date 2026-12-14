# Reproducibility Guide

## 1. Environment Setup

Tested on Windows 11 AMD64 with Python 3.14 and the exact package versions pinned in `requirements.txt`:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Dataset Acquisition (CIC-IoT-2023)

Raw CIC-IoT-2023 CSV files (`933,735` stratified 2.0% sample flows across `169` capture blocks) are omitted from this repository due to file size limits (`~13 GB` including cached splits).

1. Obtain CIC-IoT-2023 from the Canadian Institute for Cybersecurity (`doi:10.3390/s23135941`).
2. Place the raw CSV files under `bi_edgetrust_pipeline/data/CICIoT2023/` (or copy the generated `ciciot2023_subsample_0.02.joblib` cache into `bi_edgetrust_pipeline/data/`).
3. All precomputed CSV experiment exports (`results/raw/`, `results/letter/`, `results/revision/`, `results/stats/`) and regenerated publication figures (`paper_assets/v17_figures/`) are already included so statistical tests, bootstrap tables, dossiers, and plots can be audited and regenerated without re-running raw training.

## 3. Offline Verification Checks (No Dataset Download Required)

Run directly from the repository root:

```bash
# Unit tests for batch & streaming Equal, Entropy, and CRITIC weighters
pytest tests/test_weighters.py -v

# Verify dossier traceability, zero em/en dashes, CSV sanity, and BibTeX parser self-test
python experiments/verify_v17_dossier.py

# Regenerate all 7 reconciled v17 publication figures (PNG + PDF) from CSVs
python experiments/generate_v17_publication_figures.py

# Regenerate complete attachable package and verification dossier in docs/
python experiments/build_v17_claude_dossier.py
python experiments/build_claude_complete_package.py

# Online Crossref DOI verification (requires internet access)
python experiments/check_refs_fixed.py paper_v5_source/references.bib
```

## 4. Full End-to-End Pipeline & v17 Reconciliation Reruns (Dataset Required)

Once `bi_edgetrust_pipeline/data/ciciot2023_subsample_0.02.joblib` is in place:

```bash
# Reconciled 25-run (5-fold P2 x 5 seeds [2026..2030]) Table 2 vs Harness suite, shrinkage, cold-start, & 80/20 bridges
python experiments/reconcile_part1_cv_and_coldstart.py

# True 169-cluster bootstrap (B=2,000), empirical E32 poisoning, & Task 5 temporal audit
python experiments/reconcile_part2_bootstrap_and_temporal.py

# Full E01 to E11 benchmark orchestrator
python run_all.py

# Reviewer-revision response suite
python revision/run_letter_compile.py
```

## 5. Non-Run Items (Explicitly Disclosed)

- **Second IoT Dataset (`NOT RUN`):** Only CIC-IoT-2023 is available in the study workspace; no external second dataset (`Bot-IoT_Dataset`) is included.
- **Native Compiled C Benchmark (`NOT RUN`):** `src_c/weighters.c` provides the ANSI C structs (`0.000 / 33.784 / 34.512 KB` Float32 exact-window state; `0.000 / 0.056 / 0.904 KB` bufferless EWMA), while host runtime timings (`results/raw/e33_timing_provenance.csv`) were measured under CPython 3.14 Windows AMD64 without a native C compiler installed.
