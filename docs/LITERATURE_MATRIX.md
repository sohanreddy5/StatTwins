# StatTwins — Verified Literature Matrix

All entries below were verified directly against primary arXiv abstracts and published descriptions on December 20, 2026.

| Benchmark | Source / Venue | Scale & Domains | Primary Evaluation Target | Paired Single-Factor Twins (Shared DGP)? | Explicit vs Implicit (`L1/L2a/L2b`)? | Simulation-Validated Consequences? | Over-correction Metric? | Say–Do Gap Metric? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **StatQA** | NeurIPS 2024 (`arXiv:2406.07815`) | 11,623 examples, tabular hypothesis tests | Method applicability & test execution (GPT-4o best: 64.83%) | No (single static items) | No | No | No | No |
| **BLADE** | `arXiv:2408.09667` (2024) | 12 datasets & open-ended RQs | Open-ended agent analytical decision diversity vs experts | No | No | No | No | No |
| **CausalPitfalls** | `arXiv` / ICLR-era | 6 categories, 15 challenges, 75 Qs/datasets | Causal paradoxes (Simpson's, selection bias); direct vs code | No (uses label swaps only as secondary control) | No | No | No | No |
| **LongDA** | `arXiv:2601.02598` (2026) | 505 queries, 17 US surveys (avg 263k doc tokens) | Long-document codebook retrieval & execution (`LongTA`) | No | No (long prose manuals) | No | No | No |
| **CausalVerify** | `arXiv:2609.07944` (2026) | 259 paper contexts, 100 synthetic (DID/ES/IV/RDD), **23 paper-twin pairs** | Execution-grounded causal estimand recovery (`L2b+`); 15.5% of runnable scripts fail | **Partial** (23 paper-twin pairs compare committed vs reference design on realized quasi-experimental data, not single-factor elementary statistical flips on shared DGP) | No | Partial (fixed-seed causal recovery, no simple-twin over-correction sweep) | No | No (tracks committed design vs recovery, not Say–Do inside one plan) |
| **StatEval** | `arXiv` (2025/2026) | Large-scale UG/grad/research stats problems | Mathematical statistics proofs, asymptotics, probability | No | No | No | No | No |
| **StatTwins (Ours)** | KDD 2027 D&B (target) | **48 scenarios × 2 twins × 3 levels = 288 core + 108 invariance/decoy = 396 instances** (96 CSVs) | Analysis-plan adaptation across 6 classical design factors (pairing, clustering, sampling, missingness, assignment, multiplicity) | **Yes** (single-factor counterfactual flip sharing base DGP) | **Yes** (`L1` prose, `L2a` semantic schema, `L2b` opaque schema + diagnostics) | **Yes** (2,000-dataset Monte Carlo sweep per factor) | **Yes** (simple-twin unwarranted complexity) | **Yes** (`design_recognized` vs admissible method/SE) |

## Explicit One-Line Positioning Notes
- **vs. StatQA:** StatQA measures single-instance hypothesis-test selection on static tables; StatTwins measures paired adaptation when one design fact flips, penalizing both missed complexity and simple-twin over-correction.
- **vs. BLADE:** BLADE scores open-ended analytical exploration against expert branches; StatTwins isolates controlled, single-factor design switches with Monte Carlo–verified error consequences.
- **vs. CausalVerify:** CausalVerify already introduced 23 *paper-twin pairs* for quasi-experimental causal execution (DID/ES/IV/RDD), so StatTwins does **not** claim novelty for paired twins in general; StatTwins specifically isolates **six classical statistical-design flips on identical DGPs**, adds **L1 vs L2a vs L2b information-level ablation**, and introduces **Over-correction** and **Say–Do gap** scoring on structured JSON plans.
- **vs. LongDA:** LongDA tests navigating 263k–735k tokens of US survey codebooks; StatTwins removes retrieval length entirely to test whether models detect design assumptions from concise text, column names, or opaque tabular diagnostics alone.
