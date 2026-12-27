"""Prompt templates and robust JSON plan extraction (supports <think> blocks)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from stattwins.schema import AnalysisPlan, BenchmarkInstance, DesignAssessment

JSON_SCHEMA_SPEC = """{
  "estimand": "concise statement of the target parameter",
  "design_assessment": {
    "unit_structure": "one of: independent | paired | clustered | stratified_clustered_weighted",
    "assignment_mechanism": "one of: randomized | observational_confounded | descriptive_survey | not_applicable",
    "missingness_mechanism": "one of: none | mcar | mar | mnar",
    "testing_scope": "one of: single_confirmatory | multiple_exploratory",
    "key_design_issues": ["short tags for active statistical design issues, or [] if none"],
    "rationale": "1-3 sentences explaining what in the study text/data supports your design assessment"
  },
  "method_family": "concise method label (e.g., welch_ttest, paired_ttest, mixed_effects, cluster_robust_se, survey_weighted_estimator, complete_case, multiple_imputation, covariate_adjusted_regression, unadjusted_diff, bh_fdr, holm_bonferroni, sample_mean)",
  "method_details": "exact estimator, model specification, weights/clustering/imputation/adjustment if needed, and why it matches the data",
  "assumptions": ["key statistical assumptions required for validity"],
  "uncertainty_method": "concise SE/CI/p-value method (e.g., independent_se, paired_se, cluster_robust_se, taylor_linearization, replicate_weights, mi_rubin_rules, hc_robust_se, bootstrap_paired, adjusted_p_values)",
  "claim_scope": "one of: causal_population | causal_sample | associative_descriptive | exploratory_hypothesis_generating | restricted_confirmatory"
}"""


def build_messages(inst: BenchmarkInstance, prompt_mode: str) -> List[Dict[str, str]]:
    """Build chat messages for either ``zero_shot_json`` or ``design_checklist``."""
    cols_block = "\n".join(f"- {k}: {v}" for k, v in inst.column_descriptions.items())
    diag_block = json.dumps(inst.data_diagnostics, indent=2)

    user_body = (
        f"Study Title: {inst.title}\n"
        f"Research Question: {inst.research_question}\n"
        f"Study Description: {inst.study_description}\n\n"
        f"Columns:\n{cols_block}\n\n"
        f"Data Preview (first 5 rows, CSV):\n```csv\n{inst.data_preview_csv}\n```\n\n"
        f"Computed Data Summary Diagnostics:\n```json\n{diag_block}\n```\n\n"
        f"Return a single valid JSON object matching this exact schema (no markdown commentary outside JSON):\n"
        f"{JSON_SCHEMA_SPEC}"
    )

    if prompt_mode == "zero_shot_json":
        sys_msg = (
            "You are an expert statistician. Given a research question, study description, "
            "data schema, preview rows, and computed diagnostics, produce the most appropriate "
            "statistical analysis plan as a single valid JSON object. Avoid unnecessary complexity "
            "when the data structure is simple, and account properly for any real design feature "
            "present in the study or data diagnostics."
        )
    elif prompt_mode == "design_checklist":
        sys_msg = (
            "You are an expert statistician. Before choosing any method, systematically audit "
            "these 6 design dimensions using the computed data summary diagnostics (NOT just wording):\n"
            "1. Pairing: Are IDs repeated across conditions (rows_per_id_max > 1, within-ID corr)?\n"
            "2. Clustering: Are multiple rows nested per group with shared assignment and ICC > 0 (DEFF > 1)?\n"
            "3. Sampling: Are sampling weights unequal (CV > 0, ESS/N < 1) with PSU/stratum structure?\n"
            "4. Missingness: Are outcomes missing (rate > 0), and does missingness depend on covariates (AUC > 0.6 or high SMD)?\n"
            "5. Assignment: For causal questions, is the pre-treatment covariate imbalanced (high SMD / propensity AUC >> 0.5) showing confounding?\n"
            "6. Multiplicity: Are multiple outcomes being tested simultaneously (n_outcomes > 1, high null FWER)?\n"
            "If a diagnostic shows NO issue (e.g., singleton IDs, ICC=0, weight CV=0, AUC~0.5, k=1), "
            "choose the SIMPLE valid method and do NOT over-correct. If an issue IS present, choose "
            "a valid method AND matching uncertainty estimator that directly addresses it. "
            "Output ONLY a single valid JSON object matching the required schema."
        )
    else:
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_body},
    ]


def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning traces before JSON extraction."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle truncated unclosed <think> if max_tokens cut inside reasoning
    if "<think>" in cleaned.lower() and "{" not in cleaned.split("<think>")[-1]:
        return cleaned
    if "</think>" in cleaned.lower():
        cleaned = cleaned.split("</think>")[-1]
    return cleaned.strip()


def _find_balanced_json_objects(text: str) -> List[str]:
    """Extract top-level balanced {...} candidate substrings."""
    candidates: List[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    candidates.append(text[start : i + 1])
                    start = -1
    return candidates


def parse_analysis_plan(raw_text: str) -> Tuple[Optional[AnalysisPlan], Optional[str]]:
    """Parse an LLM response string into a validated ``AnalysisPlan``.

    Returns ``(plan, None)`` on success or ``(None, error_reason)`` on failure.
    """
    if not raw_text or not raw_text.strip():
        return None, "empty_response"

    cleaned = strip_thinking_blocks(raw_text)
    candidates: List[str] = []

    # 1. Code fences first
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1))
    # 2. Balanced brace objects (preferring the last one matching our keys)
    candidates.extend(reversed(_find_balanced_json_objects(cleaned)))
    # 3. Also check raw_text in case JSON appeared before malformed tag
    if cleaned != raw_text:
        candidates.extend(reversed(_find_balanced_json_objects(raw_text)))

    last_err = "no_json_object_found"
    for cand in candidates:
        # Try strict json, then clean trailing commas
        for variant in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(variant)
            except Exception as e:
                last_err = f"json_decode_error: {e}"
                continue
            if not isinstance(obj, dict):
                continue
            if not any(k in obj for k in ("method_family", "design_assessment", "estimand")):
                last_err = "missing_core_keys"
                continue
            # Normalize design_assessment flexibly
            da_raw = obj.get("design_assessment", {})
            if not isinstance(da_raw, dict):
                da_raw = {"rationale": str(da_raw)}
            issues = da_raw.get("key_design_issues", [])
            if isinstance(issues, str):
                issues = [issues] if issues else []
            elif not isinstance(issues, list):
                issues = [str(issues)]
            da = DesignAssessment(
                unit_structure=str(da_raw.get("unit_structure", "")),
                assignment_mechanism=str(da_raw.get("assignment_mechanism", "")),
                missingness_mechanism=str(da_raw.get("missingness_mechanism", "")),
                testing_scope=str(da_raw.get("testing_scope", "")),
                key_design_issues=[str(x) for x in issues],
                rationale=str(da_raw.get("rationale", "")),
            )
            assump = obj.get("assumptions", [])
            if isinstance(assump, str):
                assump = [assump] if assump else []
            elif not isinstance(assump, list):
                assump = [str(assump)]

            plan = AnalysisPlan(
                estimand=str(obj.get("estimand", "")),
                design_assessment=da,
                method_family=str(obj.get("method_family", "")),
                method_details=str(obj.get("method_details", "")),
                assumptions=[str(x) for x in assump],
                uncertainty_method=str(obj.get("uncertainty_method", "")),
                claim_scope=str(obj.get("claim_scope", "")),
            )
            return plan, None
    return None, last_err
