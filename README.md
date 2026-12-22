# SQL Harness Compute Audit — PVLDB Vol. 20 (EA&B) Reproducibility Package

> **Where to Spend Test-Time Compute in Frozen-Weight SQL Agent Harnesses: Execution-Gated Repair, Diversity Trade-Offs, and Protocol-Aware Verification [Experiment, Analysis & Benchmark]**
>
> *Jiaheng Huang, Dingfeng Wang, Huck Boon Soon (NVIDIA, Shenzhen, China)*

This repository is the complete, self-contained **zero-API-cost reproducibility artifact** for our PVLDB Vol. 20 Research Track (**Experiment, Analysis & Benchmark**) submission. It contains all `16` frozen prospective per-item JSONL caches (`12,227` policy-condition rows across `822` distinct tasks / `837` literal UIDs and `134` database identifiers), the frozen unmodified-official-comparator score map (`8,420` distinct `(domain, task, SQL)` triples), the manifest anonymization bridge, the read-only SQLite `EXPLAIN QUERY PLAN` diagnostic ledger, and deterministic replay scripts that regenerate every reported table, exact dynamic-programming source-cluster permutation $p$-value ($p_c$), LaTeX macro, and publication figure.

---

## Repository Structure

```text
.
├── cache/                       # All 16 frozen prospective JSONL caches (12,227 rows)
├── data/                        # Task manifests, preregistration specs, & MANIFEST_ANONYMIZATION_BRIDGE.json
├── results/
│   ├── c1_official_sql_score_map.json                 # 8,420 distinct (domain, uid, SQL) official scores + wall ms
│   ├── c1_full_official_rescore_audit.json            # Full 8-stratum rescore audit (904.8 s)
│   ├── c1_canonical_official_metrics.json             # Canonical metrics, CIs, exact DP cluster p_c, 36-arm frontier
│   ├── c1_sp1_keep_distinct_false_sensitivity.json    # Spider 1.0 CLI-default sensitivity (keep_distinct=False)
│   ├── c1_dbms_diagnostics.json                       # Read-only SQLite EXPLAIN QUERY PLAN & comparator-tail audit
│   └── consistency_manifest.json                      # Numeric/method consistency registry (0 errors, 0 warnings)
├── scripts/
│   ├── recompute_c1_official_metrics.py               # Replays exact DP cluster p_c, CIs, & all tables ($0 API, ~3 s)
│   ├── build_c1_tables_and_figures.py                 # Regenerates paper/c1_official_macros.tex & 4 Type-42 figures
│   ├── rescore_c1_all_official.py                     # Full official-comparator re-scorer (requires external SQLite DBs)
│   └── compute_c1_dbms_diagnostics.py                 # Read-only SQLite EXPLAIN diagnostic (requires external SQLite DBs)
├── figures/                     # Generated TrueType Type-42 PDF figures (fig1..fig4)
└── paper/                       # PVLDB Vol. 20 LaTeX source (main_pvldb.tex, pvldb.sty, macros, references.bib)
```

---

## Quick Reproduction (Zero API Cost, ~5 Seconds)

### Prerequisites
- Python 3.10+ with `numpy`, `scipy`, and `matplotlib`:
  ```bash
  pip install numpy scipy matplotlib
  ```

### Step 1 — Recompute All Metrics, Exact DP Cluster $p_c$, and 36-Arm Frontier
```bash
python3 scripts/recompute_c1_official_metrics.py
```
This reads all `16` JSONL caches in `cache/`, joins every `final_sql`, `rep1_sql`, and routing `fallback_sql` against `results/c1_official_sql_score_map.json`, merges verified shared-table source families (`28` core families, `47/45` held-out families, `39` strictly unseen Spider 1.0 Test DBs, `51/46` unfiltered-gold clusters), computes exact dynamic-programming two-sided cluster sign-flip $p$-values over all $2^K$ sign assignments, and writes `results/c1_canonical_official_metrics.json`.

### Step 2 — Regenerate All LaTeX Macros and Publication Figures
```bash
python3 scripts/build_c1_tables_and_figures.py
```
This deterministically regenerates `paper/c1_official_macros.tex` and all 4 TrueType Type-42 PDF figures (`figures/fig1_c1_axis1_official.pdf` through `figures/fig4_c1_axis3_verify_risk.pdf`).

### Step 3 — Compile the PVLDB Vol. 20 Manuscript (Optional)
Using TeX Live (`pdflatex` + `bibtex`) or `tectonic` with standard `acmart.cls` (v2.x) and `ACM-Reference-Format.bst`:
```bash
cd paper && tectonic main_pvldb.tex
```

---

## Optional Full Re-Scoring & SQLite `EXPLAIN` From Raw Public Databases

All five benchmarks are unmodified third-party public SQLite datasets and official comparison functions (not redistributed here due to upstream licenses/size):
- **BIRD-Dev & BIRD-Train**: `AlibabaResearch/DAMO-ConvAI@dec31ae3` (bare `execute_sql`, `35 s` parent kill)
- **Spider 1.0 Dev/Test & KaggleDBQA**: `taoyds/test-suite-sql-eval@14784c3546` (`eval_exec_match`, nominal `60 s` helper, `65 s` parent kill; `keep_distinct=True` primary + CLI-default `False` sensitivity)
- **Spider 2.0-Lite**: Official `evaluate_single_sql_instance` (single execution, `65 s` parent kill)
- **EHRSQL-2024 MIMIC-IV**: Official `scoring_utils.py` via project adapter (`35 s` parent kill; no separate inner `30 s` timeout)

Once the public SQLite databases and unmodified official evaluator repositories are placed locally, set the environment variables and run the self-contained rescorer (zero external author helper modules required):
```bash
export C1_OFFICIAL_EVAL_DIR=/path/to/official_evaluators
export C1_BIRD_DEV_DIR=/path/to/bird_dev_data
export C1_SPIDER2_DIR=/path/to/Spider2/spider2-lite
export C1_EHRSQL_DIR=/path/to/ehrsql-2024
export C1_DATA_ROOT=/path/to/exp5_and_spider1_root

# Primary score map (keep_distinct=True)
python3 scripts/rescore_c1_all_official.py --keep-distinct true

# Spider 1.0 CLI-default sensitivity (keep_distinct=False)
python3 scripts/rescore_c1_all_official.py --keep-distinct false --domains spider1_test_unseen,spider1_dev_unseen

# Read-only SQLite EXPLAIN QUERY PLAN & comparator-tail diagnostics
export C1_SPIDER2_ROOT=/path/to/parent_of_Spider2
python3 scripts/compute_c1_dbms_diagnostics.py
```

Manifest path anonymization provenance is documented in `data/MANIFEST_ANONYMIZATION_BRIDGE.json` (`0` non-`db_path` differences from the preregistered manifests).

## License
Code, scripts, and analysis ledgers are released under the MIT License (see `LICENSE`). Underlying benchmark schemas, questions, and official evaluators retain their respective upstream licenses.
