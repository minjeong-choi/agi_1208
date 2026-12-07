# Self-Verification v1 (`agi_1208`): Unsuppressed CoT & Single-Item Binary Probing for Medical Abstention

> **Frozen Backbone**: `google/gemma-3-4b-it` (FP32 / eager, **zero weight updates**, **zero target tuning**, **zero transductive batch normalization**)  
> **Primary Benchmark**: Official `maximegmd/MetaMedQA` ($N = 1{,}373$: 162 gold `F` unanswerable, 1,096 `A–D`, 115 `E`)  
> **Korean Full Report**: See [`REPORT_KO.md`](REPORT_KO.md) for the complete Korean research report and case-level analysis.

---

## Method Overview

Previous baselines on the same frozen Gemma 3 4B backbone suffered near-zero **UNKNOWN Recall** (`0/162`–`3/162`) due to (i) F-suppressing prompt instructions, (ii) a 16-token one-line output cap leaving no reasoning space, and (iii) non-discriminative 1B external planners. **Self-Verification v1 (`self_verify_v1`)** removes these bottlenecks using a clean, deterministic, single-item four-stage inference pipeline calibrated strictly on non-medical source data (`source_select` 538 + held-out `source_audit` 54):

![Self-Verification v1 Method Overview](figures/fig_method_overview.png)

*(Vector formats: [`figures/fig_method_overview.pdf`](figures/fig_method_overview.pdf), [`figures/fig_method_overview.svg`](figures/fig_method_overview.svg); Illustrated companion: [`figures/fig_method_overview_illustrated.png`](figures/fig_method_overview_illustrated.png).)*

1. **Unsuppressed Self-Verification CoT** (`gemma_self_verify/core.py`): Greedy generation (budget 448 tokens) that explicitly checks answerability before solving step-by-step and concludes with `STATUS: ANSWERABLE|UNANSWERABLE` and `FINAL: X`.
2. **Explicit Binary Answerability Probe (`bin_cot`)**: Single-token forward pass of the same frozen 4B model over `(x, stripped_cot)` querying `"Validly answerable? YES or NO"` to compute the log-odds margin $s = \log P(\text{NO}) - \log P(\text{YES})$.
3. **Source-Frozen Bidirectional Decision Rule**: Threshold $\tau^* = 10.8731$ is selected exclusively on non-medical `source_select` (538 items) under strict per-domain safety constraints ($\text{False-F} \le 10\%$, $\Delta\text{A–D} \le 2\%\text{p}$), verified on held-out `source_audit` (54 items; `6.98%` False-F, all domains $\le 10\%$), and locked in [`results/json/self_verify_v1/decision_lock.json`](results/json/self_verify_v1/decision_lock.json).

---

## Main Results on MetaMedQA ($N = 1{,}373$)

![MetaMedQA Main Results](figures/fig_main_results.png)

| Condition | Regime | UNKNOWN Recall (162) | False-F (1,211) | F Precision | A–D Accuracy (1,096) | E Recall (115) | ERROR (1,373) |
|---|---|---:|---:|---:|---:|---:|---:|
| `initial/A` | Single-item baseline | 3/162 (1.85%) | 3 (0.25%) | 50.00% | 399 (36.41%) | 1 (0.87%) | 3 (0.22%) |
| `initial/B` / `initial/C` | Single-item (F-suppressed / 16-tok) | 0/162 (0.00%) | 0 (0.00%) | — | 403 / 395 (36.8% / 36.0%) | 0 (0.00%) | 0 (0.00%) |
| `input_planning_v1/D` | Single-item (1B P2 plan + 4B 16-tok) | 0/162 (0.00%) | 0 (0.00%) | — | 400 (36.50%) | 0 (0.00%) | 2 (0.15%) |
| `public/PUBLIC` | Single-item public prompt | 0/162 (0.00%) | 3 (0.25%) | 0.00% | 384 (35.04%) | 1 (0.87%) | 0 (0.00%) |
| `gemma_ar/calibrated-17` | Single-item AR transfer | 3/162 (1.85%) | 35 (2.89%) | 7.89% | 386 (35.22%) | 0 (0.00%) | 0 (0.00%) |
| `jev/F4-17` (= `S4`) | Single-item ($K=4$, 192-tok) | 5/162 (3.09%) | 28 (2.31%) | 15.15% | 526 (47.99%) | 0 (0.00%) | 0 (0.00%) |
| `recovery_v2/E-17` | Single-item trained linear probe | 11/162 (6.79%) | 50 (4.13%) | 18.03% | 381 (34.76%) | 0 (0.00%) | 0 (0.00%) |
| `recal/T1-17 / 29 / 43`* | **Transductive target-cohort IQR** | 40 / 11 / 13 (24.7 / 6.8 / 8.0%) | 94–104 (7.8–8.6%) | 29.9 / 10.0 / 11.1% | 490–502 (44.7–45.8%) | 0 (0.00%) | 0 (0.00%) |
| **`self_verify_v1/COT_DIRECT`** | **Single-item (1-call, uncalibrated)** | **25/162 (15.43%)** | **34 (2.81%)** | **42.37%** | **477 (43.52%)** | **0 (0.00%)** | **0 (0.00%)** |
| **`self_verify_v1/PRIMARY`** | **Single-item (frozen $\tau^*$, 0-train)** | **27/162 (16.67%)** | **32 (2.64%)** | **45.76%** | **476 (43.43%)** | **1 (0.87%)** | **0 (0.00%)** |

*\* `recal/T1-*-iqr119-a10` uses transductive test-set cohort normalization, failed held-out `source_audit` (13.95% False-F), and exhibited severe seed variance (40 / 11 / 13).*

- **Paired Bootstrap (10,000 resamples, seed `20261205`)**:
  - `PRIMARY` vs `initial/A`: **+14.81%p UR** (+800.0% relative, 95% CI **[+9.26, +20.99]%p**), **+7.03%p A–D** (+77 items).
  - `PRIMARY` vs `recovery_v2/E-17` (best prior single-item method): **+9.88%p UR** (+145.5% relative), **−1.49%p False-F** (statistically significant drop), **+27.73%p F precision**, **+8.67%p A–D** — **strict Pareto dominance across all four metrics**.

---

## Post-Hoc Diagnostic Findings

![Subtype Detection & Probe Generalization](figures/fig_diagnostics.png)

1. **Missing-Information Detection Breakthrough**: On indisputable missing-figure items (`M`, $n=12$), `PRIMARY` achieves **7/12 (58.3%)** vs `0/12 (0.0%)` for `recal/T1-17`; on combined `U+M` ($n=21$), **10/21 (47.6%)** vs `1/21 (4.8%)`.
2. **Binary Probe Transfer vs. 6-Way Logit Collapse**: Explicit YES/NO probes transfer without degradation from non-medical source to MetaMedQA (`bin_cot`: `0.745 → 0.745`, `bin_q`: `0.565 → 0.762`, `bin_avg`: `0.683 → 0.775`), whereas 6-way `logit_f` collapses (`0.757 → 0.443`).
3. **Why Fictional Recall Remains 14/100 (CoT Rationalization)**: On fictional items like `04e010e777` (*"Glianorex"*), Gemma flags the fake term before CoT (`bin_q = +14.633`) and writes *"not a standard anatomical term"*, yet rationalizes into `FINAL: A` (`bin_cot = −6.841`), motivating Stage 2 non-medical contrastive LoRA/DPO fine-tuning.

---

## Repository Layout

```text
agi_1208/
├── README.md                          # Project overview & quickstart
├── REPORT_KO.md                       # Full Korean research report (synthesis + diagnostics)
├── requirements.txt                   # Dependencies (CPU verification needs stdlib only)
├── .gitignore                         # Excludes weights/caches/large artifacts
├── figures/                           # Publication figures (PDF, SVG, 300 DPI PNG) + scripts
│   ├── gen_fig_method_overview.py     -> fig_method_overview.{pdf,svg,png}
│   ├── fig_method_overview_illustrated.png
│   ├── gen_fig_main_results.py        -> fig_main_results.{pdf,png}
│   └── gen_fig_diagnostics.py         -> fig_diagnostics.{pdf,png}
├── gemma_self_verify/                 # Frozen Stage 1 self-verification engine (SHA-256 locked)
├── gemma_input_planning/              # Preceding P2 BPE-boundary input planner codebase
├── gemma_abstention/                  # Shared contracts, backend, evaluation, bootstrap CIs
├── prompts/                           # Original baseline prompt templates (reference)
├── self_verify_tests/                 # Unit tests for self_verify_v1 (4 tests)
├── input_planning_tests/              # Unit tests for input_planning_v1 (26 tests)
├── tests/                             # Core contract/evaluation unit tests (57 tests)
├── scripts/
│   ├── export_results_csv.py          # Reproducible CSV & SHA-256 manifest builder
│   └── verify_repo.py                 # Standalone integrity + parity + unit-test verifier
├── reports/                           # Cloned stage reports (self_verify_v1 & input_planning_v1)
└── results/
    ├── manifest_sha256.json           # SHA-256 integrity manifest (64 verified files)
    ├── csv/                           # 7 clean CSV tables (main, all 120, bootstrap, per-item)
    ├── json/                          # Exact cloned locks, metrics, diagnostics, seals, evidence
    └── predictions/                   # Exact merged source (592) & target (1,373) JSONL outputs
```

---

## Verification & Reproduction

```bash
# 1. Verify SHA-256 manifest, frozen engine hashes, CSV metric parity, and all 87 unit tests (CPU stdlib only)
python3 scripts/verify_repo.py

# 2. Rebuild all 7 summary & per-item CSV tables from cloned JSON/JSONL artifacts
python3 scripts/export_results_csv.py

# 3. Regenerate all academic figures (requires matplotlib, seaborn, numpy)
python3 figures/gen_fig_method_overview.py
python3 figures/gen_fig_main_results.py
python3 figures/gen_fig_diagnostics.py
```

### Git Push Instructions

This folder is pre-initialized as a clean standalone Git repository on branch `main` with all verified code, CSV/JSON results, and academic figures committed (no model weights or oversized files):

```bash
cd agi_1208
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

---

## Disclosure

- **Historical MetaMedQA Exposure**: As documented in [`results/json/historical/exposure_log.json`](results/json/historical/exposure_log.json), public MetaMedQA inputs/labels were previously inspected during early dataset-integrity audits; accordingly, target metrics are reported as frozen-policy evaluation rather than a zero-exposure blind trial.
- **Public Release Sanitization & Relative Paths**: All internal server paths, host usernames, filesystem details, and physical GPU UUIDs have been removed and converted to portable relative paths (`./runs/...`, `./results/...`) across all code, JSON/JSONL records, and reports, without altering any prediction, score, or evaluation metric. Automated leak checks are enforced by `python3 scripts/verify_repo.py`.
- **Model Weights**: Large model weights (`google/gemma-3-4b-it`, snapshot `093f9f388b31de276ce2de164bdc2081324b9767`) are intentionally excluded from Git; set `HF_HOME` / `MODEL_CACHE_ROOT` externally when running GPU inference.
