"""Assemble CLAUDE_MASTER_VERIFICATION_BUNDLE.md combining Phase 1 and Phase 2."""
import os
import json

base_dir = r"D:\PHD\Implementation\bi_edgetrust_pipeline"
reports_dir = os.path.join(base_dir, "reports")
phase2_dir = os.path.join(base_dir, "outputs", "phase2")

p1_bundle_file = os.path.join(reports_dir, "CLAUDE_VERIFICATION_BUNDLE.md")
with open(p1_bundle_file, "r", encoding="utf-8") as f:
    p1_content = f.read()

# Read Phase 2 artifacts
with open(os.path.join(phase2_dir, "REPORT.md"), "r", encoding="utf-8") as f:
    p2_report = f.read()

with open(os.path.join(phase2_dir, "manuscript_patch.md"), "r", encoding="utf-8") as f:
    p2_patch = f.read()

with open(os.path.join(phase2_dir, "decision_table.md"), "r", encoding="utf-8") as f:
    p2_decision = f.read()

with open(os.path.join(phase2_dir, "claims_ledger.json"), "r", encoding="utf-8") as f:
    p2_claims_ledger = f.read()

with open(os.path.join(phase2_dir, "baselines_footprint.csv"), "r", encoding="utf-8") as f:
    p2_baselines_csv = f.read()

with open(os.path.join(phase2_dir, "state_scaling.csv"), "r", encoding="utf-8") as f:
    p2_state_csv = f.read()

with open(os.path.join(phase2_dir, "latency_summary.json"), "r", encoding="utf-8") as f:
    p2_latency_json = f.read()

with open(os.path.join(phase2_dir, "latency_projection.json"), "r", encoding="utf-8") as f:
    p2_latency_proj = f.read()

with open(os.path.join(phase2_dir, "leakage_audit.json"), "r", encoding="utf-8") as f:
    p2_leakage_json = f.read()

master_content = f"""# Bi-EdgeTrust Complete Master Verification & Empirical Bundle for Claude

This standalone document compiles the complete, end-to-end empirical verification, ablation benchmarks, resource profiling, claims audits, contradiction resolutions, equivalence proofs, and real-data session construction code for **Bi-EdgeTrust** (referenced as **EdgeTrust (Bi-EdgeTrust)** in manuscript drafts).

It covers both:
- **Phase 1**: Pipeline verification, 5-family session ablations, break-even boundary, fast-path gate decomposition, propositions checks, and ART proxy equivalence.
- **Phase 2 (ANTIGRAVITY PROMPT 2)**: Fresh-process multi-stage memory benchmarking (replaces unverified 64 MB / 42 MB / 22 MB claims), microsecond decision latency profiling, Raspberry Pi 4B Geekbench 6 hardware projection (replaces 4.0x factor), entity state scaling, exact-duplicate data leakage audit, pre-registered Layer 1 optimization protocol, decision table, and claims ledger.

All numbers are grounded directly in output JSON and CSV files. Strict styling rules (zero em dashes, zero en dashes) have been enforced throughout.

---

## Master Table of Contents

### Part I: Core Pipeline, Ablations, Equivalence, and Contradiction Audits (Phase 1)
1. [Ablation Verdict (ABLATION_VERDICT.md)](#1-ablation-verdict)
2. [Objective-Driven Ablation Benchmark (table_ablation_v2.csv)](#2-objective-driven-ablation-benchmark-table_ablation_v2csv)
3. [Break-Even Analysis Grid (table_breakeven.csv)](#3-break-even-analysis-grid-table_breakevencsv)
4. [Component Isolation Table (table_t6_ablations.csv)](#4-component-isolation-table-table_t6_ablationscsv)
5. [Fast-Path Gate Decomposition (table_t8_gate_decomposition.csv)](#5-fast-path-gate-decomposition-table_t8_gate_decompositioncsv)
6. [Edge Gateway Historical Resource Profiling (table_t9_edge_resources.csv)](#6-edge-gateway-historical-resource-profiling-table_t9_edge_resourcescsv)
7. [Audited Initial Resource Measurements (resource_measurements.json)](#7-audited-initial-resource-measurements-resource_measurementsjson)
8. [Claims at Risk Audit (CLAIMS_AT_RISK.md)](#8-claims-at-risk-audit)
9. [Contradictions Resolution Log (CONTRADICTIONS_LOG.md)](#9-contradictions-resolution-log)
10. [Unified Controller Equivalence Output (test_controller_equivalence.py)](#10-unified-controller-equivalence-output)
11. [Real-Flow Session Pipeline Source Code (run_ablation_v2.py)](#11-real-flow-session-pipeline-source-code-run_ablation_v2py)

### Part II: Empirical Footprint Profiling and Pre-Registered Layer 1 Optimization (Phase 2)
12. [Comprehensive Empirical Report (outputs/phase2/REPORT.md)](#12-comprehensive-empirical-report)
13. [Pre-Registered Layer 1 Optimization Decision Table (decision_table.md)](#13-pre-registered-layer-1-optimization-decision-table)
14. [Baselines Footprint Benchmark: 11 Models (baselines_footprint.csv)](#14-baselines-footprint-benchmark-11-models)
15. [Entity Memory Scaling: Devices vs Flow Table (state_scaling.csv)](#15-entity-memory-scaling-devices-vs-flow-table)
16. [Measured Decision Latency and Geekbench 6 Hardware Projection](#16-measured-decision-latency-and-geekbench-6-hardware-projection)
17. [Exact-Duplicate Dataset Leakage Audit (leakage_audit.json)](#17-exact-duplicate-dataset-leakage-audit)
18. [Manuscript Patch Document: Text Replacements (manuscript_patch.md)](#18-manuscript-patch-document-text-replacements)
19. [Claims Ledger: Audited Entries (claims_ledger.json)](#19-claims-ledger-audited-entries)

---

{p1_content.replace("# Bi-EdgeTrust Complete Evaluation and Verification Bundle for Claude", "## Part I: Verification Bundle (Phase 1 Archive)")}

---

# Part II: Empirical Footprint Profiling and Pre-Registered Layer 1 Optimization (Phase 2)

---

## 12. Comprehensive Empirical Report

{p2_report}

---

## 13. Pre-Registered Layer 1 Optimization Decision Table

{p2_decision}

---

## 14. Baselines Footprint Benchmark: 11 Models

```csv
{p2_baselines_csv.strip()}
```

---

## 15. Entity Memory Scaling: Devices vs Flow Table

```csv
{p2_state_csv.strip()}
```

---

## 16. Measured Decision Latency and Geekbench 6 Hardware Projection

### 16.1 Host Latency Breakdown (100,000 Real Flows, Pinned Core 0)
```json
{p2_latency_json.strip()}
```

### 16.2 Raspberry Pi 4B Projection & Break-Even Factor
```json
{p2_latency_proj.strip()}
```

---

## 17. Exact-Duplicate Dataset Leakage Audit

```json
{p2_leakage_json.strip()}
```

---

## 18. Manuscript Patch Document: Text Replacements

{p2_patch}

---

## 19. Claims Ledger: Audited Entries

```json
{p2_claims_ledger.strip()}
```

---
"""

# Replace any accidental em dash or en dash
master_content = master_content.replace("\u2014", ", ")
master_content = master_content.replace("\u2013", " to ")

out_master_path = os.path.join(reports_dir, "CLAUDE_MASTER_VERIFICATION_BUNDLE.md")
with open(out_master_path, "w", encoding="utf-8") as f:
    f.write(master_content)

print(f"Master bundle written to: {out_master_path}")
print(f"Total bytes: {len(master_content.encode('utf-8'))}")
print(f"Total lines: {len(master_content.splitlines())}")

# Check dashes
print(f"Em dashes: {master_content.count(chr(8212))}")
print(f"En dashes: {master_content.count(chr(8211))}")
