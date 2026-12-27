# StatTwins — Verification & Audit Report

**Target Venue:** KDD 2027 Datasets & Benchmarks Track (Cycle 2)  
**Deadlines:** Abstract **Jan 18, 2027 (AoE)** · Full Paper **Jan 25, 2027 (AoE)** · Notification **May 3, 2027** · Camera-ready **May 17, 2027** · Conference **Aug 1–5, 2027**  
**Format:** `acmart` `sigconf,anonymous,review` (8 content pages + references + optional appendix at submission; 12 pages total camera-ready)  
**License:** MIT (100% synthetic data, zero PII, zero copyrighted corpora)

---

## 1. Benchmark & Artifact Inventory

| Artifact | Path | Verified Count / Status |
|---|---|---|
| Scenarios | `data/benchmark/scenarios.jsonl` | 48 scenarios (6 factors × 8 domains) |
| Core instances | `data/benchmark/instances_core.jsonl` | 288 (`48 × 2 twins × 3 levels: L1, L2a, L2b`) |
| Invariance / decoy variants | `data/benchmark/instances_invariance.jsonl` | 108 (`rename`: 36, `domain_reskin`: 24, `paraphrase`: 24, `decoy_simple`: 24) |
| Realized CSV datasets | `data/benchmark/tables/*.csv` | 96 CSVs (deterministic NumPy seeds) |
| Croissant JSON-LD metadata | `data/benchmark/croissant.json` | Generated |
| Gebru et al. Datasheet | `docs/DATASHEET.md` | Present |
| Literature matrix | `docs/LITERATURE_MATRIX.md` | Verified vs. live arXiv abstracts |
| Blinded human-audit sheet | `data/audit/human_audit_template_30.csv` | 30 rows, **30/30 reviewer fields intentionally blank** |
| Monte Carlo validation | `results/simulations/mc_validation.json` | `n = 2,000` datasets per sweep point, 6 factors |
| Figures (PDF + PNG) | `paper/figures/` & `results/figures/` | 5 figures (`fig1`–`fig5`), visually inspected |
| Auto-generated tables & macros | `paper/paper_tables.tex`, `paper/macros_results.tex` | Zero hand-typed numbers |
| Overleaf bundle | `paper/STATTWINS_KDD2027_DB_OVERLEAF.zip` | Built & verified via `scripts/07_build_overleaf_bundle.py` |
| Anonymized code mirror | `anonymized_code/` | Generated cleanly without raw run paths or personal identifiers |

---

## 2. Evaluated Model Checkpoints & Provenance (`2,916` Total Generations)

All local evaluations executed via `mlx_lm` at `temperature = 0.0` on Apple M4 Pro (24 GB unified memory).

| Model ID | HF Repo (MLX 4-bit) | Exact Commit SHA | Runs (`n`) | `max_tokens` | Parse Rate (ZS) |
|---|---|---|---|---|---|
| `qwen2.5-7b-instruct` | `mlx-community/Qwen2.5-7B-Instruct-4bit` | `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` | ZS: `396` · CL: `288` | `900` | `100.0%` |
| `qwen2.5-14b-instruct` | `mlx-community/Qwen2.5-14B-Instruct-4bit` | `dad510143ae5cdb1466778bde3161460f9e9f604` | ZS: `288` | `900` | `100.0%` |
| `llama-3.1-8b-instruct` | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` | `241a666dad6cb93c8ff213d39a7f34a36bf26db4` | ZS: `396` · CL: `288` | `900` | `100.0%` |
| `qwen3-8b-nothink` | `mlx-community/Qwen3-8B-4bit` | `545dc4251c05440727734bcd94334791f6ab0192` | ZS: `396` · CL: `288` | `900` | `95.1%` |
| `qwen3-8b-think` | `mlx-community/Qwen3-8B-4bit` | `545dc4251c05440727734bcd94334791f6ab0192` | ZS: `288` | `1800` (`45`), `3072` (`243`) | `97.6%` |
| `deepseek-r1-qwen-7b` | `mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit` | `21848dbf533d2518a1ef895104820d5ee51317ea` | ZS: `288` | `3072` | `99.7%` |

- **Note on `qwen3-8b-think`:** Eleven early runs truncated inside `<think>` at `max_tokens=1800` were pruned and regenerated at `max_tokens=3072`; the 45 non-truncated early records at `1800` were retained alongside 243 records at `3072`. Logged transparently in `results/analysis/analysis_summary.json` (`max_tokens_counts`) and `paper/main.tex`.

---

## 3. Empirical Hypothesis Audit (`zero_shot_json`, 48 Scenarios)

| Hypothesis / Analysis | Result | Key Evidence |
|---|---|---|
| **H1 (Simple > Complex)** | **Strongly reversed** | Mean `Simple − Complex = −22.3 pp` (`p = 0.0001`); Over-correction averages `44.7%` (`36.8%–52.1%`) |
| **H2 (`L1 > L2a > L2b`)** | **Partial + schema poisoning** | `L1 − L2a = +16.3 pp` (Holm `p = 0.0003`); `L1 − L2b = +11.8 pp` (Holm `p = 0.0012`); `L2a − L2b = −4.5 pp` (Holm `p = 0.0980`). `Qwen2.5-7B` (`−22.9 pp`, `p = 0.0106`) and `Qwen3-8B NoThink` (`−16.7 pp`, `p = 0.0085`) drop on `L2a` (e.g., `clustering` simple OC on `cluster_id`: `8/8` vs. `0/8` on `L2b` for `Qwen2.5-7B`). `Qwen2.5-14B` drops on `L2b` (`+16.7 pp`, `p = 0.0190`). |
| **H3 (Thinking mode)** | **Large gain, n.s. interaction** | `Qwen3-8B Think vs. NoThink`: overall Pair-Correct `+29.2 pp` (`p = 0.0001`, `29.2% → 58.3%`), OC `−13.2 pp` (`p = 0.0184`), complex Say–Do `13.9% → 0.7%` (`−13.2 pp`, `p = 0.0021`); `L1` gain `+35.4 pp` (`p = 0.0001`), `L2b` gain `+20.8 pp` (`p = 0.0134`), interaction `+14.6 pp` (`p = 0.1668`). |
| **H4 (Invariance < 100%)** | **Confirmed** | Mean invariance `84.1%` (`Qwen2.5-7B`: `83.3%`, `Llama-3.1-8B`: `89.3%`, `Qwen3-8B NoThink`: `79.8%`); mean decoy OC `44.4%`. |
| **H5 (Weights/clustering worst)** | **Strongly reversed** | Complex admissibility is `97.2%–99.3%` on `pairing`/`assignment`/`sampling`/`clustering`. Worst complex factors are `multiplicity` (`56.2%` adm., `43.1%` Say–Do) and `missingness` (`74.3%` adm., `31.2%` Say–Do). Simple OC dominates `sampling` (`93.8%`; `88/135` degenerate-weight aware, `47/135` actively hallucinated unequal probs/clustering), `assignment` (`68.1%`; `98/98` literally emit `cluster_robust_se`), and `missingness` (`59.0%`; `85/85` `multiple_imputation`). |
| **Scaling (`Qwen2.5 7B → 14B`)** | **No gain / slight drop** | Pair-Correct `36.1% → 31.9%` (`−4.2 pp`, `p = 0.3592`), simple adm. `67.4% → 56.9%` (`−10.4 pp`, `p = 0.0106`), complex adm. flat (`89.6%`). |
| **Checklist mitigation** | **Higher Pair-Correct, persistent Say–Do** | `Llama-3.1-8B`: `26.4% → 52.1%` (`+25.7 pp`, `p < 0.001`), SD(C) `52.1% → 55.6%`; `Qwen2.5-7B`: `36.1% → 46.5%` (`+10.4 pp`, `p = 0.036`), SD(C) `10.4% → 31.2%` (`p = 0.0001`); `Qwen3-8B NoThink`: `29.2% → 45.1%` (`+16.0 pp`, `p < 0.001`), SD(C) `13.9% → 16.0%`. |

---

## 4. Automated Verification Checks

- **Unit tests (`pytest`):** All tests pass (DGP/twin parity, zero leakage in `L2a`/`L2b`, negation guards, canonical self-matching, Monte Carlo validation, statistical helpers).
- **Independent secondary regex scorer:** **`93.54%` agreement, Cohen's `κ = 0.8214`** across `n = 2,570` parsed core outputs.
- **Raw-output Over-correction audit:** Verified zero regex false positives in `assignment/simple` (`98/98` literally emit `"cluster_robust_se"`), `missingness/simple` (`85/85` emit `multiple_imputation`, `63/85` `mi_rubin_rules`), and separated degenerate-weight `sampling/simple` (`88/135`) from hallucinated unequal probabilities/clustering (`47/135`).
- **LaTeX / BibTeX fixes applied:**
  - Fixed `kish1965survey` (`@book`), `gebru2021datasheets` (`@article`), and `chen2018metamorphic` (`@article`).
  - Fixed `fig1_overview` Box 5 title fit, `fig3_level_degradation` error-cap label spacing and legend overlap (upgraded to `figure*` full width in `main.tex`), `fig5_checklist_and_invariance` panel (b) legend vs. `y=100` line.
  - Formatted `p < 0.001` in `tab:mitigation` as `$<$0.001`.
  - Updated `scripts/05_analyze_results.py` to log `max_tokens_counts` per model and compute H3/scaling macros directly.
- **Double-blind check:** Zero author names, affiliations, emails, ORCIDs, personal GitHub handles, or `/Users/` paths in `paper/`, `docs/`, `src/`, `scripts/`, `tests/`, or `configs/`.

---

## 5. Remaining User Actions Before Submission (Jan 2027)

1. **Overleaf PDF Compile:** Upload `paper/STATTWINS_KDD2027_DB_OVERLEAF.zip` to Overleaf (`pdfLaTeX`), verify clean compilation with zero undefined refs/citations/overfull boxes, and confirm the **main body fits within 8 content pages** (references + appendix excluded at submission; 12 pages total camera-ready). *(Local LaTeX binaries are not installed on this machine.)*
2. **External 30-Item Human Audit:** Have a statistics-trained reviewer independently fill the blank reviewer columns in `data/audit/human_audit_template_30.csv`, then run:
   ```bash
   .venv/bin/python scripts/compute_human_agreement.py data/audit/human_audit_template_30.csv
   ```
   and replace/supplement the pending-audit note in Section 5.4 / Limitations.
3. **Optional Commercial API Runs:** If valid API keys (OpenAI / Anthropic / Gemini OpenAI-compat) become available before Jan 25, append frontier baselines via `src/stattwins/runners/api_runner.py`, re-run `scripts/05_analyze_results.py`, `scripts/06_generate_figures_tables.py`, and `scripts/07_build_overleaf_bundle.py`.
4. **Anonymous Repository Link:** Host `anonymized_code/` on an anonymous repo (e.g., Anonymous GitHub) and optionally insert its URL in the camera-ready/submission artifact footnote.
5. **Registration:** Submit abstract on OpenReview/CMT by **Jan 18, 2027 (AoE)** and PDF by **Jan 25, 2027 (AoE)**.
