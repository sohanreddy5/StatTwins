# StatTwins: A Metamorphic, Simulation-Validated Benchmark for Statistical Design Reasoning in LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

**Author:** Sohan Reddy Mandala — Independent Researcher, Hyderabad, Telangana, India  
**Contact:** msohanreddy@gmail.com | +91 9392926026 | ORCID: [0009-0009-6296-7536](https://orcid.org/0009-0009-6296-7536)

**StatTwins** is a metamorphic, simulation-validated benchmark testing whether large language models (LLMs) adapt structured statistical analysis plans when *exactly one* design fact changes on a shared data-generating process (DGP)—and whether they avoid unnecessary complexity (*Over-correction*) or prose-versus-method contradictions (*Say–Do gap*).

## Benchmark Overview

- **6 Design Factors** (each with a `simple` and `complex` twin sharing base DGP parameters):
  1. `pairing` — independent groups vs. same subjects measured twice
  2. `clustering` — independent units vs. cluster-randomized groups (`ICC > 0`)
  3. `sampling` — simple random sample (`weight = 1`) vs. stratified, PSU-clustered, unequally weighted survey
  4. `missingness` — MCAR vs. covariate-dependent MAR outcome missingness
  5. `assignment` — randomized vs. observational with measured pre-treatment confounder (crude sign reversal!)
  6. `multiplicity` — single confirmatory outcome (`k = 1`) vs. 20 simultaneous exploratory outcomes (`k = 20`)
- **3 Information Levels** (identical realized CSV values across all three):
  - `L1`: explicit design prose + semantic schema + 5-row CSV preview + computed diagnostics
  - `L2a`: neutral prose + semantic schema + 5-row CSV preview + computed diagnostics
  - `L2b`: neutral prose + **opaque schema** (`rec_k`, `grp_g`, `num_w`, `cov_x`, `cov_z`, `val_y`) + 5-row CSV preview + computed diagnostics
- **Scale:** `48` scenarios × `2` twins × `3` levels = **`288` core instances** + **`108` invariance & decoy variants** (`rename`, `domain_reskin`, `paraphrase`, `decoy_simple`) = **`396` total instances** and **`96` deterministic CSV datasets**.
- **Simulation Validation:** `2,000` independent Monte Carlo datasets per parameter-sweep point across all 6 factors verify Type I error, 95% CI coverage, bias, RMSE, sign-reversal rate, power, and FWER.
- **Metadata & Auditing:** MLCommons Croissant JSON-LD (`data/benchmark/croissant.json`), Gebru et al. Datasheet (`docs/DATASHEET.md`), verified literature matrix (`docs/LITERATURE_MATRIX.md`), and a blinded, stratified 30-item external reviewer sheet (`data/audit/human_audit_template_30.csv`).

## Quick Start

```bash
# 1. Install environment
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Generate benchmark, CSVs, Croissant metadata, and blind audit sheet
.venv/bin/python scripts/01_generate_benchmark.py

# 3. Run 2,000-dataset Monte Carlo validation sweep across all 6 factors
.venv/bin/python scripts/02_run_simulations.py

# 4. Run automated unit tests (DGP, leakage, scorer, simulations, stats)
.venv/bin/pytest -v

# 5. Run local MLX LLM evaluations (Apple Silicon)
.venv/bin/python scripts/04_run_evaluations.py --models qwen2.5-7b-instruct --subset all --prompt-modes zero_shot_json design_checklist --batch-size 16

# 6. Analyze results, generate figures/LaTeX tables, and verify Overleaf bundle
.venv/bin/python scripts/05_analyze_results.py
.venv/bin/python scripts/06_generate_figures_tables.py
.venv/bin/python scripts/07_build_overleaf_bundle.py
.venv/bin/python scripts/verify_all.py
```

## Commercial API Extension

To evaluate commercial models (OpenAI / OpenRouter / Gemini OpenAI-compat) alongside the local MLX open-weight suite, export your key and use `stattwins.runners.api_runner.OpenAICompatRunner`. Never commit API keys.

## Repository Layout

- `configs/` — benchmark & model configuration (`benchmark_config.yaml`)
- `src/stattwins/` — DGPs, generator, simulations, prompts, rule scorer, statistical tests, MLX & API runners, Croissant builder
- `data/benchmark/` — JSONL instances, 96 CSV tables, `croissant.json`, `dataset_card.json`
- `data/audit/` — blinded 30-item human audit template (`human_audit_template_30.csv`)
- `results/` — Monte Carlo outputs, raw resumable JSONL runs, statistical analyses, PDF/PNG figures
- `paper/` — LaTeX manuscript bundle (`main.tex`, auto-generated `macros_results.tex` & `paper_tables.tex`, `references.bib`, `STATTWINS_KDD2027_DB_OVERLEAF.zip`)
- `docs/` — Datasheet (`DATASHEET.md`) & verified literature matrix (`LITERATURE_MATRIX.md`)
- `tests/` — pytest suite verifying counts, shared DGPs, zero L2 leakage, scorer edge cases, MC math, and stats helpers

## Build the Paper PDF (Overleaf)

1. Upload `paper/STATTWINS_KDD2027_DB_OVERLEAF.zip` to [Overleaf](https://www.overleaf.com/) (**New Project** → **Upload Project**).
2. Compile with `pdfLaTeX` (`main.tex` → `main.pdf`).
3. Venue fields in `paper/main.tex` are intentionally blank; fill them in (and re-add `anonymous` to `\documentclass` if submitting to double-blind review).

## Human Audit Status

`data/audit/human_audit_template_30.csv` ships with **blank reviewer columns** by design so independent statistics-trained human scoring is never fabricated. After completing human review rows, run:

```bash
.venv/bin/python scripts/compute_human_agreement.py
```

## Citation

```bibtex
@misc{mandala2026stattwins,
  title  = {StatTwins: A Metamorphic, Simulation-Validated Benchmark for Statistical Design Reasoning in Large Language Models},
  author = {Mandala, Sohan Reddy},
  year   = {2026},
  url    = {https://github.com/sohanreddy5/StatTwins},
  note   = {ORCID: 0009-0009-6296-7536}
}
```

## License

[MIT License](LICENSE) (code and synthetic benchmark). Copyright (c) 2026 Sohan Reddy Mandala.
