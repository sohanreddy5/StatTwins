# Datasheet for Datasets: StatTwins (v0.1.0)

Following Gebru et al. (*Datasheets for Datasets*, CACM 2021) and KDD 2027 Datasets & Benchmarks Track documentation standards.

## 1. Motivation
- **Purpose:** Evaluate whether LLMs adapt statistical analysis plans appropriately when *exactly one* study-design fact changes on a shared data-generating process (DGP), without being fooled by missing explicit prose (`L2a`/`L2b`), opaque column names (`L2b`), or colloquial decoy wording (`decoy_simple`).
- **Creators:** Anonymous Authors (Double-Blind KDD 2027 Submission).
- **Funding:** None.

## 2. Composition
- **Instances:**
  - `scenarios.jsonl`: 48 base scenarios (8 diverse applied domains × 6 design factors: `pairing`, `clustering`, `sampling`, `missingness`, `assignment`, `multiplicity`).
  - `instances_core.jsonl`: 288 core items (`48 scenarios × 2 twins [simple, complex] × 3 information levels [L1, L2a, L2b]`).
  - `instances_invariance.jsonl`: 108 variants (`18 per factor`: 6 schema renames, 4 domain re-skins, 4 neutral paraphrases, 4 decoy-phrasing simple twins).
  - `tables/*.csv`: 96 realized deterministic synthetic datasets (`48 scenarios × 2 twins`).
- **Personal / Sensitive Data:** **None.** 100% synthetic data generated via deterministic NumPy seeds. No PII, no human-subjects records, no copyrighted text.
- **Gold Labels:** Property-based admissibility checklists (`GoldChecklist`) accepting multiple statistically valid estimators/SEs rather than one brittle test string.
- **Human Audit Template:** `data/audit/human_audit_template_30.csv` provides a blinded, stratified 30-item sheet (5 items/factor across L1/L2a/L2b and simple/complex) with blank reviewer fields for independent statistics-trained auditing via `scripts/compute_human_agreement.py`.

## 3. Collection & Preprocessing
- **Generation:** Deterministically generated from `src/stattwins/dgp.py` and `src/stattwins/generator.py` with master seed `20270125`.
- **Simulation Validation:** `src/stattwins/simulations.py` executes 2,000 Monte Carlo realizations per parameter-sweep point across all 6 factors (seed `20270101`), verifying Type I error, 95% CI coverage, bias, RMSE, sign-reversal rate, power, and FWER.
- **Leakage Controls:** Automated pytest assertions enforce zero explicit design-keyword leakage in `L2a`/`L2b` prose, zero semantic column-name leakage in `L2b`, and exact diagnostic/value parity across `L1`, `L2a`, and `L2b`.

## 4. Uses & Limitations
- **Intended Uses:** Benchmarking statistical reasoning, plan-vs-recognition consistency (`Say–Do gap`), sensitivity/over-correction trade-offs, thinking-mode scaling, and prompt mitigations in LLMs and data-science agents.
- **Out-of-Scope Uses:** Does not replace execution-based code verification (e.g., `CausalVerify`) or long-document codebook retrieval (e.g., `LongDA`). Single-factor synthetic designs omit simultaneous compound violations (e.g., clustered + MAR + complex weights) and MNAR sensitivity analysis.

## 5. Distribution & Maintenance
- **Format:** JSONL (`instances_core.jsonl`, `instances_invariance.jsonl`, `scenarios.jsonl`), CSV (`tables/*.csv`), and MLCommons Croissant JSON-LD (`croissant.json`).
- **License:** MIT License for code, synthetic datasets, and benchmark schemas.
- **Maintenance:** Fully script-reproducible via `scripts/01_generate_benchmark.py` and `scripts/02_run_simulations.py`.
