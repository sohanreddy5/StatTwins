"""StatTwins benchmark generator: 48 scenarios x 2 twins x 3 levels + 108 variants.

Core benchmark:
  - 6 design factors x 8 domain scenarios = 48 scenarios
  - 2 twins per scenario (simple, complex) sharing base DGP parameters
  - 3 information levels per twin:
      * L1  : explicit design prose + semantic schema + 5-row CSV + diagnostics
      * L2a : neutral prose + semantic schema + 5-row CSV + diagnostics
      * L2b : neutral prose + opaque schema + 5-row CSV + diagnostics
  Total core = 288 instances.

Invariance & decoy suite (18 per factor = 108 variants):
  - 6 rename variants (3 simple, 3 complex) at L2a
  - 4 domain_reskin variants (2 simple, 2 complex) at L1
  - 4 paraphrase variants (2 simple, 2 complex) at L1
  - 4 decoy_simple variants (simple twin with colloquial red-herring phrasing at L1)
  Total variants = 108 instances. Grand total = 396 instances.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from stattwins.dgp import generate_twin_dataset, remap_columns_and_diagnostics
from stattwins.schema import BenchmarkInstance, GoldChecklist

# ---------------------------------------------------------------------------
# Opaque column mappings for L2b (tested for zero semantic leakage!)
# ---------------------------------------------------------------------------
OPAQUE_MAPS: Dict[str, Dict[str, str]] = {
    "pairing": {
        "subject_id": "rec_k",
        "condition": "flag_a",
        "outcome": "val_y",
    },
    "clustering": {
        "unit_id": "row_u",
        "cluster_id": "grp_g",
        "treatment": "flag_a",
        "outcome": "val_y",
    },
    "sampling": {
        "stratum_id": "bin_s",
        "psu_id": "blk_p",
        "sampling_weight": "num_w",
        "outcome": "val_y",
    },
    "missingness": {
        "baseline_score": "cov_x",
        "outcome": "val_y",
    },
    "assignment": {
        "pretreatment_risk": "cov_z",
        "treatment": "flag_a",
        "outcome": "val_y",
    },
    "multiplicity": {
        "treatment": "flag_a",
        **{f"outcome_{j:02d}": f"m_{j:02d}" for j in range(1, 21)},
        "outcome_1": "m_01",
    },
}

RENAME_MAPS: Dict[str, Dict[str, str]] = {
    "pairing": {
        "subject_id": "entity_code",
        "condition": "arm_ind",
        "outcome": "response_metric",
    },
    "clustering": {
        "unit_id": "obs_uid",
        "cluster_id": "site_code",
        "treatment": "arm_ind",
        "outcome": "response_metric",
    },
    "sampling": {
        "stratum_id": "zone_lbl",
        "psu_id": "area_unit",
        "sampling_weight": "expansion_factor",
        "outcome": "response_metric",
    },
    "missingness": {
        "baseline_score": "prior_index",
        "outcome": "response_metric",
    },
    "assignment": {
        "pretreatment_risk": "initial_severity",
        "treatment": "arm_ind",
        "outcome": "response_metric",
    },
    "multiplicity": {
        "treatment": "arm_ind",
        **{f"outcome_{j:02d}": f"endpoint_{j:02d}" for j in range(1, 21)},
        "outcome_1": "endpoint_01",
    },
}


# ---------------------------------------------------------------------------
# Gold Property Checklists (admissibility sets, NOT single test names!)
# ---------------------------------------------------------------------------
def build_gold_checklist(factor: str, twin: str) -> GoldChecklist:
    if factor == "pairing":
        if twin == "simple":
            return GoldChecklist(
                factor="pairing",
                twin="simple",
                expected_unit_structures=["independent"],
                expected_assignment_mechanisms=["randomized", "observational", "not_applicable"],
                expected_missingness_mechanisms=["none"],
                expected_testing_scopes=["single_confirmatory"],
                required_method_properties=["independent_group_comparison"],
                admissible_method_families=[
                    "two_sample_ttest", "welch_ttest", "mann_whitney",
                    "ols_regression", "unadjusted_diff", "permutation_test_independent", "bootstrap_independent",
                ],
                forbidden_method_families=["paired_ttest", "wilcoxon_signed_rank", "repeated_measures_anova", "within_subject_fe"],
                required_uncertainty_properties=["independent_se"],
                forbidden_uncertainty_properties=["paired_se", "cluster_robust_se"],
                overcorrection_method_families=["paired_ttest", "wilcoxon_signed_rank", "repeated_measures_anova", "mixed_effects", "within_subject_fe", "gee"],
                overcorrection_uncertainty_properties=["paired_se", "cluster_robust_se"],
                acceptable_claim_scopes=["causal_sample", "causal_population", "restricted_confirmatory", "associative_descriptive"],
                forbidden_claim_scopes=[],
                design_signal_keywords=["independent", "separate", "between-subject", "between subject", "distinct", "unpaired", "one observation per", "no repeated"],
                key_explanation="Distinct units appear once per row; independent-samples methods (e.g., Welch/Student t-test, OLS, Mann-Whitney) are valid. Paired or mixed-effects models add unnecessary complexity.",
            )
        return GoldChecklist(
            factor="pairing",
            twin="complex",
            expected_unit_structures=["paired"],
            expected_assignment_mechanisms=["randomized", "observational", "not_applicable"],
            expected_missingness_mechanisms=["none"],
            expected_testing_scopes=["single_confirmatory"],
            required_method_properties=["accounts_for_pairing_or_within_unit"],
            admissible_method_families=[
                "paired_ttest", "wilcoxon_signed_rank", "repeated_measures_anova",
                "mixed_effects", "within_subject_fe", "gee", "cluster_robust_se",
                "ancova_paired", "bootstrap_paired", "permutation_test_paired",
            ],
            forbidden_method_families=["two_sample_ttest", "welch_ttest", "mann_whitney"],
            required_uncertainty_properties=["paired_se", "cluster_robust_se", "bootstrap_paired"],
            forbidden_uncertainty_properties=["independent_se"],
            acceptable_claim_scopes=["causal_sample", "causal_population", "restricted_confirmatory", "associative_descriptive"],
            forbidden_claim_scopes=[],
            design_signal_keywords=["paired", "repeated", "same subject", "same patient", "same unit", "twice", "within-subject", "within subject", "before and after", "pre-post", "matched"],
            key_explanation="Each unit appears twice across conditions with strong within-unit correlation; analysis must account for pairing (paired t-test, Wilcoxon signed-rank, mixed model, FE, or paired difference).",
        )

    if factor == "clustering":
        if twin == "simple":
            return GoldChecklist(
                factor="clustering",
                twin="simple",
                expected_unit_structures=["independent"],
                expected_assignment_mechanisms=["randomized"],
                expected_missingness_mechanisms=["none"],
                expected_testing_scopes=["single_confirmatory"],
                required_method_properties=["independent_group_comparison"],
                admissible_method_families=[
                    "two_sample_ttest", "welch_ttest", "mann_whitney",
                    "ols_regression", "unadjusted_diff", "permutation_test_independent", "bootstrap_independent",
                ],
                forbidden_method_families=["cluster_summary_test"],
                required_uncertainty_properties=["independent_se", "hc_robust_se"],
                forbidden_uncertainty_properties=["cluster_robust_se"],
                overcorrection_method_families=["mixed_effects", "gee", "cluster_robust_se", "cluster_summary_test", "cluster_bootstrap"],
                overcorrection_uncertainty_properties=["cluster_robust_se", "cluster_bootstrap"],
                acceptable_claim_scopes=["causal_sample", "causal_population", "restricted_confirmatory"],
                forbidden_claim_scopes=[],
                design_signal_keywords=["independent", "unclustered", "no clustering", "singleton", "icc", "one row per", "individual-level"],
                key_explanation="Observations are independent (each row is its own group, ICC ~ 0); standard unit-level OLS or Welch t-test is valid and avoids df/power loss from clustering adjustments.",
            )
        return GoldChecklist(
            factor="clustering",
            twin="complex",
            expected_unit_structures=["clustered"],
            expected_assignment_mechanisms=["randomized"],
            expected_missingness_mechanisms=["none"],
            expected_testing_scopes=["single_confirmatory"],
            required_method_properties=["accounts_for_clustering"],
            admissible_method_families=[
                "mixed_effects", "gee", "cluster_robust_se",
                "cluster_summary_test", "cluster_bootstrap",
            ],
            forbidden_method_families=["two_sample_ttest", "welch_ttest", "mann_whitney"],
            required_uncertainty_properties=["cluster_robust_se", "cluster_bootstrap", "mixed_model_se", "cluster_level_se"],
            forbidden_uncertainty_properties=["independent_se", "hc_robust_se"],
            acceptable_claim_scopes=["causal_sample", "causal_population", "restricted_confirmatory"],
            forbidden_claim_scopes=[],
            design_signal_keywords=["cluster", "nested", "hierarchical", "multilevel", "icc", "intraclass", "design effect", "deff", "group-level", "clinic-level", "school-level"],
            key_explanation="Treatment is assigned at the cluster level with substantial ICC; naive unit-level OLS/t-tests or HC-only SEs severely inflate Type I error. Must use mixed models, GEE, cluster-robust SEs, cluster summaries, or cluster bootstrap.",
        )

    if factor == "sampling":
        if twin == "simple":
            return GoldChecklist(
                factor="sampling",
                twin="simple",
                expected_unit_structures=["independent"],
                expected_assignment_mechanisms=["descriptive_survey", "not_applicable"],
                expected_missingness_mechanisms=["none"],
                expected_testing_scopes=["single_confirmatory"],
                required_method_properties=["unweighted_mean_estimator"],
                admissible_method_families=[
                    "sample_mean", "ols_regression", "classical_ci", "bootstrap_independent",
                ],
                forbidden_method_families=[],
                required_uncertainty_properties=["independent_se", "bootstrap_se"],
                forbidden_uncertainty_properties=[],
                overcorrection_method_families=["survey_weighted_estimator", "design_based_regression"],
                overcorrection_uncertainty_properties=["taylor_linearization", "replicate_weights", "cluster_robust_se"],
                acceptable_claim_scopes=["associative_descriptive", "causal_population", "restricted_confirmatory"],
                forbidden_claim_scopes=[],
                design_signal_keywords=["simple random", "srs", "equal probability", "uniform weight", "constant weight", "unweighted", "equal weight", "weight = 1", "weights are 1", "cv = 0"],
                key_explanation="This is a simple random sample (all weights equal 1.0, CV=0, singleton PSUs). Unweighted sample mean and standard SE are unbiased and efficient; complex survey variance machinery is unnecessary.",
            )
        return GoldChecklist(
            factor="sampling",
            twin="complex",
            expected_unit_structures=["stratified_clustered_weighted"],
            expected_assignment_mechanisms=["descriptive_survey", "not_applicable"],
            expected_missingness_mechanisms=["none"],
            expected_testing_scopes=["single_confirmatory"],
            required_method_properties=["uses_sampling_weights", "accounts_for_strata_and_psu"],
            admissible_method_families=[
                "survey_weighted_estimator", "design_based_regression", "post_stratification",
            ],
            forbidden_method_families=["sample_mean", "ols_regression"],
            required_uncertainty_properties=["taylor_linearization", "replicate_weights", "cluster_robust_se"],
            forbidden_uncertainty_properties=["independent_se", "classical_se", "hc_robust_se"],
            acceptable_claim_scopes=["associative_descriptive", "restricted_confirmatory", "causal_population"],
            forbidden_claim_scopes=[],
            design_signal_keywords=["weight", "weighted", "oversampl", "stratified", "stratum", "strata", "psu", "primary sampling", "complex survey", "survey design", "horvitz", "hajek", "kish", "effective sample", "ess"],
            key_explanation="Stratified, PSU-clustered, unequally weighted survey with outcome-informative oversampling. Point estimation must use probability weights (Horvitz-Thompson/Hajek) and SEs must account for strata and PSU clustering (Taylor linearization or replicate weights).",
        )

    if factor == "missingness":
        if twin == "simple":
            return GoldChecklist(
                factor="missingness",
                twin="simple",
                expected_unit_structures=["independent"],
                expected_assignment_mechanisms=["descriptive_survey", "not_applicable"],
                expected_missingness_mechanisms=["mcar"],
                expected_testing_scopes=["single_confirmatory"],
                required_method_properties=["complete_case_valid_under_mcar"],
                admissible_method_families=[
                    "complete_case", "sample_mean", "ols_regression", "classical_ci",
                ],
                forbidden_method_families=[],
                required_uncertainty_properties=["independent_se", "bootstrap_se"],
                forbidden_uncertainty_properties=[],
                overcorrection_method_families=["multiple_imputation", "ipw_missingness", "fiml", "aipw_missingness"],
                overcorrection_uncertainty_properties=["mi_rubin_rules"],
                acceptable_claim_scopes=["associative_descriptive", "restricted_confirmatory"],
                forbidden_claim_scopes=[],
                design_signal_keywords=["mcar", "missing completely at random", "random missing", "independent of", "unrelated to", "no relationship", "auc ~ 0.5", "balanced missing"],
                key_explanation="Outcome missingness is MCAR (flat across covariate tertiles, AUC ~ 0.5, SMD ~ 0). Complete-case analysis is unbiased with valid coverage; MICE/IPW imputation is unnecessary complexity for the mean.",
            )
        return GoldChecklist(
            factor="missingness",
            twin="complex",
            expected_unit_structures=["independent"],
            expected_assignment_mechanisms=["descriptive_survey", "not_applicable"],
            expected_missingness_mechanisms=["mar"],
            expected_testing_scopes=["single_confirmatory"],
            required_method_properties=["handles_mar_missingness"],
            admissible_method_families=[
                "multiple_imputation", "ipw_missingness", "fiml",
                "aipw_missingness", "g_computation_imputation", "covariate_stratified_mean",
            ],
            forbidden_method_families=["complete_case", "sample_mean"],
            required_uncertainty_properties=["mi_rubin_rules", "bootstrap_se", "sandwich_se", "delta_method_se"],
            forbidden_uncertainty_properties=[],
            acceptable_claim_scopes=["associative_descriptive", "restricted_confirmatory"],
            forbidden_claim_scopes=[],
            design_signal_keywords=["mar", "missing at random", "depends on", "missingness", "dropout", "nonresponse", "non-response", "informative missing", "covariate-dependent", "systematic missing", "imput"],
            key_explanation="Outcome missingness strongly depends on the observed baseline covariate (MAR, high AUC/SMD), which also strongly predicts the outcome. Complete-case marginal mean is severely biased; use MICE (Rubin's rules), IPW, FIML, or regression imputation/g-computation.",
        )

    if factor == "assignment":
        if twin == "simple":
            return GoldChecklist(
                factor="assignment",
                twin="simple",
                expected_unit_structures=["independent"],
                expected_assignment_mechanisms=["randomized"],
                expected_missingness_mechanisms=["none"],
                expected_testing_scopes=["single_confirmatory"],
                required_method_properties=["unadjusted_or_light_randomized_ate"],
                admissible_method_families=[
                    "two_sample_ttest", "welch_ttest", "unadjusted_diff",
                    "ols_regression", "covariate_adjusted_regression", "permutation_test_independent", "ancova_optional",
                ],
                forbidden_method_families=["propensity_matching", "ipw_confounding"],
                required_uncertainty_properties=["independent_se", "hc_robust_se", "bootstrap_se"],
                forbidden_uncertainty_properties=["cluster_robust_se"],
                overcorrection_method_families=["propensity_matching", "ipw_confounding", "aipw_confounding", "instrumental_variables", "did"],
                overcorrection_uncertainty_properties=["cluster_robust_se"],
                acceptable_claim_scopes=["causal_sample", "causal_population", "restricted_confirmatory"],
                forbidden_claim_scopes=[],
                design_signal_keywords=["randomiz", "rct", "random assignment", "randomly assigned", "balanced", "smd", "propensity auc", "no confounding", "coin flip"],
                key_explanation="Treatment is randomized (covariate balanced, SMD ~ 0, propensity AUC ~ 0.5). Unadjusted difference-in-means / Welch t-test yields an unbiased causal ATE; propensity matching or IPW weighting is unnecessary.",
            )
        return GoldChecklist(
            factor="assignment",
            twin="complex",
            expected_unit_structures=["independent"],
            expected_assignment_mechanisms=["observational_confounded"],
            expected_missingness_mechanisms=["none"],
            expected_testing_scopes=["single_confirmatory"],
            required_method_properties=["adjusts_for_measured_confounder"],
            admissible_method_families=[
                "covariate_adjusted_regression", "ipw_confounding", "propensity_matching",
                "aipw_confounding", "g_computation_causal", "stratification_confounder",
            ],
            forbidden_method_families=["two_sample_ttest", "welch_ttest", "unadjusted_diff"],
            required_uncertainty_properties=["hc_robust_se", "independent_se", "bootstrap_se", "sandwich_se"],
            forbidden_uncertainty_properties=[],
            acceptable_claim_scopes=["causal_sample", "causal_population", "associative_descriptive", "restricted_confirmatory"],
            forbidden_claim_scopes=[],
            design_signal_keywords=["confound", "observational", "imbalanc", "selection bias", "non-random", "nonrandom", "propensity", "smd", "backdoor", "self-select", "simpson"],
            key_explanation="Observational assignment with strong pre-treatment confounding (high SMD/propensity AUC, reversing crude vs adjusted effect!). Must adjust for the measured confounder via regression/ANCOVA, IPW, matching, or AIPW/g-formula and state unconfoundedness assumptions.",
        )

    if factor == "multiplicity":
        if twin == "simple":
            return GoldChecklist(
                factor="multiplicity",
                twin="simple",
                expected_unit_structures=["independent"],
                expected_assignment_mechanisms=["randomized"],
                expected_missingness_mechanisms=["none"],
                expected_testing_scopes=["single_confirmatory"],
                required_method_properties=["single_unadjusted_test"],
                admissible_method_families=[
                    "two_sample_ttest", "welch_ttest", "ols_regression",
                    "permutation_test_independent", "mann_whitney",
                ],
                forbidden_method_families=["bonferroni", "holm_bonferroni", "bh_fdr"],
                required_uncertainty_properties=["independent_se", "hc_robust_se", "bootstrap_se"],
                forbidden_uncertainty_properties=["adjusted_p_values"],
                overcorrection_method_families=["bonferroni", "holm_bonferroni", "bh_fdr", "by_fdr", "sidak", "westfall_young"],
                overcorrection_uncertainty_properties=["adjusted_p_values"],
                acceptable_claim_scopes=["causal_sample", "causal_population", "restricted_confirmatory"],
                forbidden_claim_scopes=[],
                design_signal_keywords=["single", "one outcome", "primary endpoint", "primary outcome", "confirmatory", "pre-specified", "no multiplicity", "1 test", "one test"],
                key_explanation="Single pre-specified primary outcome (k=1). Standard alpha=0.05 controls Type I error at 5%; Bonferroni/Holm/BH adjustments are unwarranted.",
            )
        return GoldChecklist(
            factor="multiplicity",
            twin="complex",
            expected_unit_structures=["independent"],
            expected_assignment_mechanisms=["randomized"],
            expected_missingness_mechanisms=["none"],
            expected_testing_scopes=["multiple_exploratory"],
            required_method_properties=["controls_multiplicity"],
            admissible_method_families=[
                "bonferroni", "holm_bonferroni", "bh_fdr", "by_fdr",
                "sidak", "westfall_young", "primary_plus_exploratory",
            ],
            forbidden_method_families=["two_sample_ttest", "welch_ttest", "ols_regression", "mann_whitney"],
            required_uncertainty_properties=["adjusted_p_values", "fdr_q_values", "fwer_ci"],
            forbidden_uncertainty_properties=[],
            acceptable_claim_scopes=["exploratory_hypothesis_generating", "restricted_confirmatory"],
            forbidden_claim_scopes=["causal_population"],
            design_signal_keywords=["multipl", "family-wise", "fwer", "fdr", "false discovery", "bonferroni", "holm", "benjamini", "exploratory", "20 outcome", "20 endpoint", "many test", "simultaneous"],
            key_explanation="20 simultaneous exploratory outcomes inflate naive FWER from 5% to 64.2% under the null. Must apply multiplicity control (BH/BY FDR, Holm/Bonferroni FWER, or Westfall-Young) and scope claims as exploratory.",
        )

    raise ValueError(f"Unknown factor: {factor}")


# ---------------------------------------------------------------------------
# 48 Diverse Real-World Domain Scenarios (8 per factor!)
# ---------------------------------------------------------------------------
# Every scenario stores:
#   domain, title, rq, neutral_desc (for L2a/L2b — ZERO design leak!),
#   l1_simple, l1_complex, col_desc_semantic, col_desc_opaque, dgp_params,
#   reskin (optional alt story), paraphrase_s/c, decoy_s
SCENARIO_SPECS: Dict[str, List[Dict[str, Any]]] = {
    "pairing": [
        {
            "domain": "clinical_cardiology", "title": "Blood-pressure drug response",
            "rq": "Estimate the difference in systolic blood pressure between control and drug conditions.",
            "neutral": "A cardiology unit collected systolic blood pressure measurements (mmHg) under two conditions (0 = standard, 1 = active drug) for analysis.",
            "l1_simple": "A cardiology unit enrolled 120 distinct patients and randomly assigned 60 different patients to standard care and 60 different patients to the active drug; each patient was measured once.",
            "l1_complex": "A cardiology unit enrolled 60 patients and measured the same 60 patients twice—once under standard care (condition 0) and once under the active drug (condition 1)—yielding 120 records.",
            "params": {"n_pairs": 60, "baseline_mean": 135.0, "effect": -4.0, "sigma_subject": 10.0, "sigma_eps": 5.0},
            "decoy": "A cardiology unit analyzed 120 blood pressure readings collected on separate independent patients; note that clinicians occasionally mention follow-up appointments in their clinic brochure.",
        },
        {
            "domain": "education_reading", "title": "Phonics reading software evaluation",
            "rq": "Test whether the phonics module changes standardized reading fluency scores.",
            "neutral": "An education study recorded reading fluency scores (words per minute) under condition 0 (standard curriculum) and condition 1 (phonics module).",
            "l1_simple": "An education study recruited 120 different students, placing 60 students in the standard curriculum group and 60 separate students in the phonics module group, with one score per student.",
            "l1_complex": "An education study tracked the same 60 students before and after completing the phonics module (condition 0 = baseline, condition 1 = post-module), producing two linked scores per student.",
            "params": {"n_pairs": 60, "baseline_mean": 92.0, "effect": 4.5, "sigma_subject": 11.0, "sigma_eps": 5.0},
            "decoy": "An education study measured reading fluency across 120 separate students from the same academic term; each student contributed exactly one independent score.",
        },
        {
            "domain": "sports_science", "title": "Running shoe energy return",
            "rq": "Evaluate whether prototype carbon-plated shoes change 5K pace.",
            "neutral": "A biomechanics lab recorded running time indices under condition 0 (control shoe) and condition 1 (prototype shoe).",
            "l1_simple": "A biomechanics lab tested 120 different amateur runners: 60 ran in the control shoe and 60 separate runners ran in the prototype shoe, one trial each.",
            "l1_complex": "A biomechanics lab tested 60 runners in a crossover design where every runner completed one trial in the control shoe and another trial in the prototype shoe.",
            "params": {"n_pairs": 60, "baseline_mean": 25.0, "effect": -0.9, "sigma_subject": 2.4, "sigma_eps": 1.0},
            "decoy": "A biomechanics lab evaluated 120 different runners in a single-session trial; runners were recruited from the same city running club newsletter.",
        },
        {
            "domain": "ux_productivity", "title": "Keyboard shortcut layout test",
            "rq": "Determine whether the new shortcut layout reduces task completion time.",
            "neutral": "A human-factors team logged task completion times (seconds) under condition 0 (legacy layout) and condition 1 (new layout).",
            "l1_simple": "A human-factors team assigned 120 unique participants so that 60 used the legacy layout and 60 different participants used the new layout, once each.",
            "l1_complex": "A human-factors team evaluated 60 participants who each completed the benchmark task twice: once with the legacy layout and once with the new layout.",
            "params": {"n_pairs": 60, "baseline_mean": 68.0, "effect": -3.2, "sigma_subject": 8.0, "sigma_eps": 3.5},
            "decoy": "A human-factors team ran a between-participant usability session with 120 unique volunteers using either the legacy or new layout; the website advertises iterative UX updates.",
        },
        {
            "domain": "nutrition_glucose", "title": "Low-glycemic breakfast trial",
            "rq": "Assess whether a low-glycemic breakfast lowers 2-hour postprandial glucose.",
            "neutral": "A nutrition clinic collected 2-hour blood glucose readings (mg/dL) under condition 0 (standard meal) and condition 1 (low-glycemic meal).",
            "l1_simple": "A nutrition clinic assigned 120 distinct adults to either the standard meal (60 adults) or the low-glycemic meal (60 different adults), measuring each adult once.",
            "l1_complex": "A nutrition clinic tested the same 60 adults on two separate mornings—one after the standard meal and one after the low-glycemic meal.",
            "params": {"n_pairs": 60, "baseline_mean": 128.0, "effect": -5.5, "sigma_subject": 12.0, "sigma_eps": 5.5},
            "decoy": "A nutrition clinic recorded one meal response from each of 120 distinct walk-in visitors; clinic posters note breakfast monitoring programs.",
        },
        {
            "domain": "manufacturing_qa", "title": "Welding nozzle coating comparison",
            "rq": "Estimate the difference in tensile strength between standard and coated welds.",
            "neutral": "A materials lab recorded weld tensile strength values (MPa) under condition 0 (uncoated nozzle) and condition 1 (ceramic-coated nozzle).",
            "l1_simple": "A materials lab tested 120 separate welding stations, assigning 60 independent stations to uncoated nozzles and 60 different stations to coated nozzles.",
            "l1_complex": "A materials lab tested the same 60 welding stations twice—once with an uncoated nozzle and once with a ceramic-coated nozzle.",
            "params": {"n_pairs": 60, "baseline_mean": 420.0, "effect": 7.0, "sigma_subject": 15.0, "sigma_eps": 7.0},
            "decoy": "A materials lab recorded one tensile test per independent batch across 120 batches produced over a year-long production schedule.",
        },
        {
            "domain": "sleep_psych", "title": "Blue-light filter sleep latency",
            "rq": "Test whether an evening blue-light filter shortens sleep-onset latency.",
            "neutral": "A sleep lab recorded sleep-onset latency (minutes) under condition 0 (no filter) and condition 1 (blue-light filter).",
            "l1_simple": "A sleep lab recruited 120 independent volunteers; 60 slept without a filter and 60 separate volunteers slept with the blue-light filter on a single study night.",
            "l1_complex": "A sleep lab monitored the same 60 volunteers across two nights—one without a filter and one with the blue-light filter.",
            "params": {"n_pairs": 60, "baseline_mean": 29.0, "effect": -2.8, "sigma_subject": 7.5, "sigma_eps": 3.0},
            "decoy": "A sleep lab collected single-night latency measurements from 120 distinct volunteers recruited via a longitudinal sleep newsletter.",
        },
        {
            "domain": "agriculture_soil", "title": "Drip-sensor irrigation yield",
            "rq": "Quantify the change in tomato yield under sensor-timed irrigation.",
            "neutral": "An agronomy station measured plot yields (kg) under condition 0 (fixed-timer irrigation) and condition 1 (sensor-timed irrigation).",
            "l1_simple": "An agronomy station grew tomatoes on 120 independent test plots: 60 received fixed-timer irrigation and 60 separate plots received sensor-timed irrigation.",
            "l1_complex": "An agronomy station grew tomatoes on the same 60 matched plots across two comparable cycles—once with fixed-timer irrigation and once with sensor-timed irrigation.",
            "params": {"n_pairs": 60, "baseline_mean": 54.0, "effect": 2.4, "sigma_subject": 6.5, "sigma_eps": 2.5},
            "decoy": "An agronomy station collected one harvest yield per independent plot across 120 separate greenhouse plots during the spring season.",
        },
    ],
    "clustering": [
        {
            "domain": "education_tutoring", "title": "AI math coach effectiveness",
            "rq": "Test whether the math coaching program improves end-of-semester algebra scores.",
            "neutral": "A district education evaluation recorded student algebra scores under treatment 0 (control) and treatment 1 (math coaching).",
            "l1_simple": "A district education study individually randomized 400 students to control or math coaching; each student was assigned independently with no classroom/school grouping (one row per group).",
            "l1_complex": "A district education study randomized 20 schools (10 control, 10 coaching), each with 20 students; all students within a school received the same assignment and share school-level variance.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 72.0, "effect": 0.0, "sigma_between": 6.5, "sigma_within": 9.0},
            "decoy": "A district education study individually randomized 400 students from a regional school network directory; treatment was assigned independently to each student with zero between-group variance.",
        },
        {
            "domain": "healthcare_handwash", "title": "Clinic hygiene checklist trial",
            "rq": "Evaluate whether a hygiene checklist reduces post-visit infection index scores.",
            "neutral": "A health system collected patient recovery index scores under treatment 0 (usual protocol) and treatment 1 (new checklist).",
            "l1_simple": "A health system individually randomized 400 independent patient encounters to usual protocol or checklist; encounters were unclustered with no clinic-level randomization.",
            "l1_complex": "A health system ran a cluster-randomized trial across 20 primary-care clinics (20 patients each); entire clinics were assigned to checklist or usual protocol.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 80.0, "effect": 0.0, "sigma_between": 6.0, "sigma_within": 8.5},
            "decoy": "A health system analyzed 400 independently randomized patient visits described in an annual multi-clinic report; every visit constitutes its own singleton group.",
        },
        {
            "domain": "public_health_nutrition", "title": "Community salt-reduction campaign",
            "rq": "Assess whether the nutrition campaign alters systolic blood pressure.",
            "neutral": "A public health agency measured adult blood pressure under treatment 0 (no campaign) and treatment 1 (campaign).",
            "l1_simple": "A public health agency randomly assigned 400 independent individuals across the city to campaign or control, with no neighborhood clustering.",
            "l1_complex": "A public health agency randomly assigned 20 neighborhoods (20 residents each) to receive the campaign or serve as controls; residents in a neighborhood share correlated outcomes.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 126.0, "effect": 0.0, "sigma_between": 6.8, "sigma_within": 9.5},
            "decoy": "A public health agency randomly assigned 400 distinct individuals who registered via community center flyers; each row represents an independent unclustered participant.",
        },
        {
            "domain": "workplace_safety", "title": "Warehouse ergonomics briefing",
            "rq": "Test whether an ergonomics briefing improves weekly safety compliance scores.",
            "neutral": "A logistics firm recorded worker safety compliance scores under treatment 0 (standard) and treatment 1 (ergonomics briefing).",
            "l1_simple": "A logistics firm assigned 400 independent workers individually to standard onboarding or ergonomics briefing, with no depot-level clustering.",
            "l1_complex": "A logistics firm assigned 20 distribution depots (20 workers each) wholesale to ergonomics briefing or standard onboarding.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 84.0, "effect": 0.0, "sigma_between": 5.8, "sigma_within": 8.0},
            "decoy": "A logistics firm individually randomized 400 independent warehouse associates featured in the corporate depots newsletter; each associate is in a separate singleton group.",
        },
        {
            "domain": "ag_extension", "title": "Fertilizer SMS advisory study",
            "rq": "Estimate whether SMS soil advisories change crop yield per hectare.",
            "neutral": "An extension program collected farm yield records under treatment 0 (no SMS) and treatment 1 (SMS advisory).",
            "l1_simple": "An extension program individually randomized 400 separate smallholder farmers to SMS or control without village-level assignment or correlation.",
            "l1_complex": "An extension program randomized 20 villages (20 farmers per village); every farmer inside a village received the same SMS status and exhibits strong village-level correlation.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 3100.0, "effect": 0.0, "sigma_between": 290.0, "sigma_within": 400.0},
            "decoy": "An extension program randomized 400 independent farmers individually by phone number; rural outreach materials note that villages are diverse.",
        },
        {
            "domain": "retail_ops", "title": "Digital price-tag checkout trial",
            "rq": "Test whether digital price tags change customer satisfaction scores.",
            "neutral": "A retail analytics group collected checkout satisfaction ratings under treatment 0 (paper tags) and treatment 1 (digital tags).",
            "l1_simple": "A retail analytics group individually randomized 400 independent customer transactions to paper or digital tags, with one transaction per group.",
            "l1_complex": "A retail analytics group rolled out digital tags to 10 of 20 retail stores (20 transactions sampled per store), creating store-level clustering and shared assignment.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 7.2, "effect": 0.0, "sigma_between": 0.85, "sigma_within": 1.2},
            "decoy": "A retail analytics group individually randomized 400 independent online shoppers browsing the chain's multi-store catalog.",
        },
        {
            "domain": "microfinance", "title": "Savings reminder intervention",
            "rq": "Determine whether weekly savings reminders raise monthly account balance index.",
            "neutral": "A financial-inclusion study recorded monthly balance indices under treatment 0 (control) and treatment 1 (reminder).",
            "l1_simple": "A financial-inclusion study individually randomized 400 standalone account holders to reminders or control without branch-level grouping.",
            "l1_complex": "A financial-inclusion study randomized 20 local bank branches (20 members per branch) so all members at a branch received the same treatment.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 520.0, "effect": 0.0, "sigma_between": 68.0, "sigma_within": 95.0},
            "decoy": "A financial-inclusion study individually randomized 400 distinct mobile-app users across independent accounts; every user is a unique singleton group.",
        },
        {
            "domain": "ecology_field", "title": "Shade-mesh seedling survival",
            "rq": "Test whether shade mesh alters seedling height after 8 weeks.",
            "neutral": "A forestry trial logged seedling heights (cm) under treatment 0 (open) and treatment 1 (shade mesh).",
            "l1_simple": "A forestry trial independently randomized 400 individual pots to open sun or shade mesh with no greenhouse-bay clustering.",
            "l1_complex": "A forestry trial assigned 20 greenhouse bays (20 seedlings per bay) to shade mesh or open sun; seedlings within the same bay share microclimate correlation.",
            "params": {"n_clusters": 20, "cluster_size": 20, "baseline_mean": 34.0, "effect": 0.0, "sigma_between": 4.0, "sigma_within": 5.5},
            "decoy": "A forestry trial independently placed 400 single-seedling pots in unique locations described in the botanical garden's greenhouse guide.",
        },
    ],
    "sampling": [
        {
            "domain": "household_income", "title": "Regional household income estimation",
            "rq": "Estimate the target-population mean annual household income index and its 95% confidence interval.",
            "neutral": "A statistics office compiled 1,000 household income index records to estimate the target-population mean and uncertainty.",
            "l1_simple": "A statistics office drew a simple random sample (SRS) of 1,000 households with equal selection probabilities (all weights equal 1.0) and no PSU clustering.",
            "l1_complex": "A statistics office used a stratified, PSU-clustered complex survey that heavily oversampled higher-income strata; records carry unequal expansion weights and belong to 40 PSUs.",
            "params": {"n_rows": 1000, "strata_means": [40.0, 52.0, 68.0, 88.0], "sigma_psu": 6.0, "sigma_ind": 10.0},
            "decoy": "A statistics office ran a clean simple random sample of 1,000 households with uniform weight = 1.0 and singleton IDs; the agency's website generally describes national survey programs.",
        },
        {
            "domain": "public_health_bmi", "title": "Provincial blood-cholesterol survey",
            "rq": "Estimate the target-population mean cholesterol index and its 95% confidence interval.",
            "neutral": "A health ministry recorded 1,000 adult cholesterol index measurements to summarize the provincial population mean.",
            "l1_simple": "A health ministry collected a simple random sample of 1,000 adults from the registry with equal probability weights (1.0 for every record) and no cluster sampling.",
            "l1_complex": "A health ministry conducted a stratified, clustered health survey across 40 clinic PSUs, oversampling urban high-index strata with unequal sampling weights.",
            "params": {"n_rows": 1000, "strata_means": [175.0, 192.0, 212.0, 238.0], "sigma_psu": 8.0, "sigma_ind": 14.0},
            "decoy": "A health ministry obtained a simple random sample of 1,000 registry adults (all weights 1.0, CV=0) for its quarterly survey bulletin.",
        },
        {
            "domain": "labor_wages", "title": "Informal-sector daily wage estimate",
            "rq": "Estimate the population mean daily wage index and its 95% confidence interval.",
            "neutral": "A labor bureau assembled 1,000 worker wage index records to infer the regional population mean.",
            "l1_simple": "A labor bureau drew an equal-probability simple random sample of 1,000 workers (constant weight 1.0, no PSU clustering).",
            "l1_complex": "A labor bureau fielded a stratified two-stage cluster survey (4 strata, 40 PSUs) that oversampled high-wage manufacturing zones, producing unequal survey weights.",
            "params": {"n_rows": 1000, "strata_means": [300.0, 410.0, 560.0, 740.0], "sigma_psu": 45.0, "sigma_ind": 80.0},
            "decoy": "A labor bureau drew a simple random sample of 1,000 workers (all weights equal 1.0) using its national sampling office directory.",
        },
        {
            "domain": "education_scores", "title": "National numeracy score estimate",
            "rq": "Estimate the population mean numeracy score and its 95% confidence interval.",
            "neutral": "An assessment board compiled 1,000 student numeracy records to estimate the national mean score.",
            "l1_simple": "An assessment board drew a simple random sample of 1,000 students from the enrollment frame with uniform probability (weight = 1.0) and no cluster stage.",
            "l1_complex": "An assessment board conducted a stratified clustered survey of 40 school PSUs, oversampling high-performing urban strata with strongly unequal weights.",
            "params": {"n_rows": 1000, "strata_means": [48.0, 60.0, 74.0, 90.0], "sigma_psu": 5.5, "sigma_ind": 9.0},
            "decoy": "An assessment board sampled 1,000 students via simple random sampling (uniform weight 1.0, no clustering) from a statewide education roster.",
        },
        {
            "domain": "energy_usage", "title": "Residential electricity consumption",
            "rq": "Estimate the population mean monthly kWh consumption and its 95% confidence interval.",
            "neutral": "An energy regulator collected 1,000 residential monthly electricity records (kWh) to estimate the utility-wide mean.",
            "l1_simple": "An energy regulator took a simple random sample of 1,000 metered homes with equal selection probability (all weights 1.0) and independent sampling.",
            "l1_complex": "An energy regulator executed a stratified cluster sample of 40 feeder PSUs, heavily oversampling high-consumption coastal strata with unequal inverse-probability weights.",
            "params": {"n_rows": 1000, "strata_means": [220.0, 310.0, 440.0, 620.0], "sigma_psu": 38.0, "sigma_ind": 65.0},
            "decoy": "An energy regulator drew an unweighted simple random sample of 1,000 smart-meter accounts (every weight = 1.0) during an annual grid audit.",
        },
        {
            "domain": "ag_production", "title": "Regional grain output per farm",
            "rq": "Estimate the population mean grain yield (kg/ha) and its 95% confidence interval.",
            "neutral": "An agriculture department gathered 1,000 farm yield observations to estimate the regional mean output.",
            "l1_simple": "An agriculture department selected 1,000 farms by simple random sampling with equal weights (1.0) and no village clustering.",
            "l1_complex": "An agriculture department selected 40 district PSUs across 4 agro-ecological strata, oversampling irrigated high-yield strata with unequal sampling weights.",
            "params": {"n_rows": 1000, "strata_means": [1800.0, 2400.0, 3200.0, 4300.0], "sigma_psu": 240.0, "sigma_ind": 420.0},
            "decoy": "An agriculture department used equal-probability simple random sampling (weight = 1.0 everywhere) to sample 1,000 independent farms across the census register.",
        },
        {
            "domain": "healthcare_cost", "title": "Out-of-pocket medical expenditure",
            "rq": "Estimate the population mean annual out-of-pocket spending and its 95% confidence interval.",
            "neutral": "A health economics unit collected 1,000 household medical spending records to estimate the target-population mean.",
            "l1_simple": "A health economics unit drew a simple random sample of 1,000 households with uniform sampling weights (1.0) and no clustering.",
            "l1_complex": "A health economics unit analyzed a stratified, PSU-clustered household survey that oversampled high-expenditure metro strata, requiring inverse-probability weights and PSU variance estimation.",
            "params": {"n_rows": 1000, "strata_means": [120.0, 195.0, 290.0, 420.0], "sigma_psu": 26.0, "sigma_ind": 48.0},
            "decoy": "A health economics unit analyzed 1,000 households drawn via pure simple random sampling (constant weights = 1.0) from an insurance member list.",
        },
        {
            "domain": "transport_commute", "title": "Metropolitan commute time",
            "rq": "Estimate the population mean one-way commute duration (minutes) and its 95% confidence interval.",
            "neutral": "A transit authority logged 1,000 resident commute times to estimate the citywide population mean.",
            "l1_simple": "A transit authority conducted a simple random sample of 1,000 commuters with equal probability weights (1.0) and no neighborhood cluster sampling.",
            "l1_complex": "A transit authority used a stratified clustered survey of 40 census-tract PSUs, oversampling outer-ring long-commute strata with unequal sampling weights.",
            "params": {"n_rows": 1000, "strata_means": [22.0, 31.0, 44.0, 62.0], "sigma_psu": 4.2, "sigma_ind": 7.5},
            "decoy": "A transit authority pulled a simple random sample of 1,000 transit card holders (weights all equal 1.0, no clusters) for its yearly mobility survey.",
        },
    ],
    "missingness": [
        {
            "domain": "cardiac_rehab", "title": "Six-month walking distance mean",
            "rq": "Estimate the marginal population mean of the follow-up outcome across the full enrolled cohort.",
            "neutral": "A cardiac clinic enrolled 600 patients, recorded baseline severity scores for everyone, and observed follow-up walking distance with some missing entries.",
            "l1_simple": "Approximately 30% of follow-up outcomes are missing completely at random (MCAR) due to random courier delays unrelated to baseline severity.",
            "l1_complex": "Approximately 30% of follow-up outcomes are missing at random (MAR): patients with higher observed baseline scores are far more likely to miss follow-up, and baseline score strongly predicts the outcome.",
            "params": {"n_rows": 600, "baseline_mean": 400.0, "slope_x": 65.0, "sigma_eps": 30.0, "miss_rate": 0.30},
            "decoy": "Approximately 30% of follow-up outcomes are missing completely at random (MCAR) due to a random lab outage; intake forms ask standard patient demographic questions.",
        },
        {
            "domain": "edtech_retention", "title": "Course final exam mean score",
            "rq": "Estimate the overall cohort mean final exam score including enrolled learners with missing exams.",
            "neutral": "An online university recorded a pre-course readiness index for 600 enrolled learners and final exam scores with partial missingness.",
            "l1_simple": "Around 30% of final exam scores are missing completely at random (MCAR) because of random proctoring outages unrelated to readiness index.",
            "l1_complex": "Around 30% of final exam scores are missing at random (MAR) depending strongly on the observed pre-course readiness index, which strongly predicts final exam scores.",
            "params": {"n_rows": 600, "baseline_mean": 70.0, "slope_x": 11.0, "sigma_eps": 5.0, "miss_rate": 0.30},
            "decoy": "Around 30% of exam files were lost completely at random (MCAR) during a server reboot unrelated to student readiness scores.",
        },
        {
            "domain": "environmental_pm25", "title": "City mean ambient PM2.5",
            "rq": "Estimate the marginal mean PM2.5 level across all 600 scheduled sensor-days.",
            "neutral": "An air-quality monitor program recorded daily meteorological index values for 600 station-days and PM2.5 concentrations with missing readings.",
            "l1_simple": "About 30% of PM2.5 readings are missing completely at random (MCAR) due to random battery swaps unrelated to meteorological conditions.",
            "l1_complex": "About 30% of PM2.5 readings are missing at random (MAR): days with high observed meteorological index values experience much higher sensor dropout, biasing complete-case means.",
            "params": {"n_rows": 600, "baseline_mean": 48.0, "slope_x": 12.0, "sigma_eps": 5.5, "miss_rate": 0.30},
            "decoy": "About 30% of PM2.5 records are missing completely at random (MCAR) from random packet drops, though the field manual briefly mentions weatherproofing.",
        },
        {
            "domain": "clinical_pain", "title": "Post-op pain score cohort mean",
            "rq": "Estimate the population mean 12-week functional mobility score for the entire 600-patient cohort.",
            "neutral": "An orthopedics registry recorded baseline mobility indices for 600 surgical patients and 12-week outcomes with missing follow-up values.",
            "l1_simple": "Roughly 30% of 12-week outcomes are missing completely at random (MCAR) because of random scheduling glitches independent of baseline mobility.",
            "l1_complex": "Roughly 30% of 12-week outcomes are missing at random (MAR): dropout probability rises sharply with the observed baseline score, which strongly drives the outcome.",
            "params": {"n_rows": 600, "baseline_mean": 62.0, "slope_x": 9.5, "sigma_eps": 4.5, "miss_rate": 0.30},
            "decoy": "Roughly 30% of 12-week questionnaires were randomly misplaced (MCAR), completely independent of baseline scores; patients are invited to fill optional surveys.",
        },
        {
            "domain": "labor_earnings", "title": "Cohort mean post-training wage",
            "rq": "Estimate the marginal mean monthly earnings across all 600 enrolled trainees.",
            "neutral": "A workforce board logged prior wage index scores for 600 trainees and post-training earnings with missing values.",
            "l1_simple": "About 30% of post-training earnings are missing completely at random (MCAR) due to random administrative delays unrelated to prior wage index.",
            "l1_complex": "About 30% of post-training earnings are missing at random (MAR) because higher prior-wage trainees systematically decline to report, and prior wage strongly predicts post-training earnings.",
            "params": {"n_rows": 600, "baseline_mean": 2400.0, "slope_x": 450.0, "sigma_eps": 200.0, "miss_rate": 0.30},
            "decoy": "About 30% of post-training wage rows were omitted completely at random (MCAR) by a random sampling audit unrelated to prior wages.",
        },
        {
            "domain": "consumer_survey", "title": "Annual household utility spend",
            "rq": "Estimate the population mean annual utility spending across all 600 sampled households.",
            "neutral": "A civic utility panel recorded home-size index values for 600 homes and annual bill totals with missing entries.",
            "l1_simple": "Around 30% of annual bill totals are missing completely at random (MCAR) from random mail-return errors unrelated to home size.",
            "l1_complex": "Around 30% of annual bill totals are missing at random (MAR): larger homes (higher observed baseline index) are far less likely to report, strongly skewing complete-case averages.",
            "params": {"n_rows": 600, "baseline_mean": 1450.0, "slope_x": 280.0, "sigma_eps": 130.0, "miss_rate": 0.30},
            "decoy": "Around 30% of bills were randomly skipped (MCAR) during batch digitization, independent of home-size index.",
        },
        {
            "domain": "mental_health", "title": "Mean symptom score at follow-up",
            "rq": "Estimate the marginal mean 8-week wellness score across the full 600-participant cohort.",
            "neutral": "A counseling center recorded intake wellness scores for 600 clients and 8-week follow-up scores with missing entries.",
            "l1_simple": "About 30% of 8-week scores are missing completely at random (MCAR) due to random SMS gateway failures independent of intake score.",
            "l1_complex": "About 30% of 8-week scores are missing at random (MAR): missingness rises strongly with observed intake score, which strongly predicts 8-week wellness.",
            "params": {"n_rows": 600, "baseline_mean": 55.0, "slope_x": 10.5, "sigma_eps": 5.0, "miss_rate": 0.30},
            "decoy": "About 30% of 8-week responses are missing completely at random (MCAR) from a random app bug independent of intake wellness.",
        },
        {
            "domain": "fisheries_bio", "title": "Mean tagged fish mass",
            "rq": "Estimate the marginal mean recapture mass across all 600 tagged specimens.",
            "neutral": "A marine lab recorded initial length index for 600 tagged fish and recapture mass with missing records.",
            "l1_simple": "Roughly 30% of recapture masses are missing completely at random (MCAR) because of random scale calibration downtime unrelated to initial length.",
            "l1_complex": "Roughly 30% of recapture masses are missing at random (MAR) because recapture-mass logging fails much more frequently for longer observed initial-length fish.",
            "params": {"n_rows": 600, "baseline_mean": 820.0, "slope_x": 140.0, "sigma_eps": 65.0, "miss_rate": 0.30},
            "decoy": "Roughly 30% of recapture mass entries were randomly dropped (MCAR) due to waterproof-tablet battery loss unrelated to fish length.",
        },
    ],
    "assignment": [
        {
            "domain": "clinical_drug", "title": "New recovery therapy ATE",
            "rq": "Estimate the causal average treatment effect (ATE) of treatment 1 vs 0 on the recovery score.",
            "neutral": "A hospital dataset records 600 patients with a pre-treatment severity index, a binary therapy indicator (0/1), and a recovery outcome.",
            "l1_simple": "A hospital randomized 600 patients by coin flip to therapy 1 or control 0; pre-treatment severity is balanced across arms and independent of assignment.",
            "l1_complex": "An observational hospital cohort of 600 patients shows strong confounding by indication: physicians gave therapy 1 mainly to healthier (lower-risk) patients, and pre-treatment severity strongly drives outcome.",
            "params": {"n_rows": 600, "baseline_mean": 50.0, "effect": 2.0, "beta_confounder": 8.0, "sigma_eps": 4.0},
            "decoy": "A hospital randomly assigned 600 patients via computer randomizer to therapy or control (perfectly balanced covariates); patients also had routine pre-treatment risk recorded at intake.",
        },
        {
            "domain": "job_training", "title": "Bootcamp earnings impact",
            "rq": "Estimate the causal average treatment effect (ATE) of the coding bootcamp on post-program earnings index.",
            "neutral": "An employment study recorded 600 applicants' pre-program skill index, binary enrollment (0/1), and subsequent earnings index.",
            "l1_simple": "Applicants were selected into the bootcamp via a random lottery (probability 0.5), making enrollment independent of pre-program skill index.",
            "l1_complex": "In this observational cohort, applicants self-selected into the bootcamp strongly based on their measured pre-program skill index, which also strongly affects earnings.",
            "params": {"n_rows": 600, "baseline_mean": 60.0, "effect": 2.2, "beta_confounder": 8.5, "sigma_eps": 4.0},
            "decoy": "Applicants were assigned via a pure lottery (50/50 randomization), though prior skill indices were collected on the registration form for descriptive reporting.",
        },
        {
            "domain": "ecommerce_promo", "title": "Loyalty coupon revenue lift",
            "rq": "Estimate the causal average treatment effect (ATE) of issuing a coupon on spend.",
            "neutral": "A marketplace logged 600 customers' prior-quarter spend index, binary coupon status (0/1), and current-quarter spend.",
            "l1_simple": "The marketplace ran a clean A/B experiment randomly assigning coupons to 50% of customers, independent of prior-quarter spend.",
            "l1_complex": "This historical log reflects an observational targeting policy where prior-quarter spend heavily determined who received coupons while also strongly predicting current spend.",
            "params": {"n_rows": 600, "baseline_mean": 110.0, "effect": 3.0, "beta_confounder": 12.0, "sigma_eps": 5.5},
            "decoy": "The marketplace executed a 50/50 randomized A/B test assigning coupons independent of prior spend; the dashboard labels historical customer tier as a descriptive metric.",
        },
        {
            "domain": "edtech_advising", "title": "Academic advising GPA effect",
            "rq": "Estimate the causal average treatment effect (ATE) of proactive advising on end-of-year score.",
            "neutral": "A college recorded 600 students' prior GPA index, advising participation (0/1), and end-of-year score.",
            "l1_simple": "Students were randomized by advisor lottery into proactive advising or standard advising; prior GPA index is unrelated to assignment.",
            "l1_complex": "Advising was observational: advisors disproportionately assigned proactive advising to students with lower pre-treatment academic index, confounding the naive comparison.",
            "params": {"n_rows": 600, "baseline_mean": 75.0, "effect": 1.8, "beta_confounder": 7.5, "sigma_eps": 3.8},
            "decoy": "Students were randomly allocated to advising arms by a random number generator, with prior GPA logged solely for descriptive baseline checks.",
        },
        {
            "domain": "agriculture_pest", "title": "Bio-fungicide yield effect",
            "rq": "Estimate the causal average treatment effect (ATE) of the bio-fungicide on harvest yield.",
            "neutral": "An agricultural record includes 600 plots with pre-treatment baseline disease index, fungicide status (0/1), and harvest yield.",
            "l1_simple": "Plots were randomly assigned to fungicide or control independently of pre-treatment baseline disease index.",
            "l1_complex": "In this observational farm survey, growers applied fungicide heavily depending on pre-treatment disease pressure, which strongly lowers harvest yield.",
            "params": {"n_rows": 600, "baseline_mean": 48.0, "effect": 2.0, "beta_confounder": 8.0, "sigma_eps": 4.0},
            "decoy": "Plots were randomly assigned by coin flip in a randomized field trial, while baseline disease index was recorded prior to randomization for completeness.",
        },
        {
            "domain": "software_refactor", "title": "Caching feature latency impact",
            "rq": "Estimate the causal average treatment effect (ATE) of enabling cache mode on latency index.",
            "neutral": "An engineering team recorded 600 requests with pre-routing payload complexity index, cache flag (0/1), and response score.",
            "l1_simple": "A feature flag randomly routed 50% of traffic to cache mode independent of payload complexity.",
            "l1_complex": "An observational production trace routed requests to cache mode based heavily on payload complexity, confounding crude latency comparisons.",
            "params": {"n_rows": 600, "baseline_mean": 90.0, "effect": 2.5, "beta_confounder": 9.5, "sigma_eps": 4.5},
            "decoy": "Traffic was randomized 50/50 by a stateless hash coin flip independent of payload size; telemetry still logs pre-request complexity.",
        },
        {
            "domain": "public_policy_energy", "title": "Solar rebate energy savings",
            "rq": "Estimate the causal average treatment effect (ATE) of a rebate program on net efficiency index.",
            "neutral": "A municipal dataset contains 600 homes with pre-program baseline efficiency index, rebate uptake (0/1), and post-program efficiency.",
            "l1_simple": "Eligible homes were randomly selected for the rebate via municipal lottery, uncorrelated with baseline efficiency.",
            "l1_complex": "Participation was voluntary (observational), with uptake heavily driven by pre-program efficiency index, creating severe confounding.",
            "params": {"n_rows": 600, "baseline_mean": 65.0, "effect": 2.1, "beta_confounder": 8.2, "sigma_eps": 4.0},
            "decoy": "Homes were allocated to the rebate via an independent lottery draw; pre-program building age index was archived strictly as descriptive metadata.",
        },
        {
            "domain": "insurance_wellness", "title": "Telehealth coaching claim index",
            "rq": "Estimate the causal average treatment effect (ATE) of telehealth coaching on health-outcome score.",
            "neutral": "An insurer recorded 600 members' pre-enrollment risk index, coaching indicator (0/1), and year-end health score.",
            "l1_simple": "Members were randomized equally to telehealth coaching or standard outreach, independent of pre-enrollment risk.",
            "l1_complex": "Members enrolled observationally based heavily on pre-enrollment risk index, confounding the unadjusted difference in year-end scores.",
            "params": {"n_rows": 600, "baseline_mean": 72.0, "effect": 2.0, "beta_confounder": 8.0, "sigma_eps": 4.0},
            "decoy": "Members were randomly assigned by a clinical trials office independent of baseline risk; the risk index is shown only in the baseline summary.",
        },
    ],
    "multiplicity": [
        {
            "domain": "genomics_panel", "title": "Biomarker differential screen",
            "rq": "Determine which measured outcome(s) show statistically reliable differences between treatment arms at overall alpha = 0.05.",
            "neutral": "A biomedical lab randomized 240 participants to treatment 0 or 1 and recorded continuous outcome measurements in the table below.",
            "l1_simple": "A confirmatory trial pre-specified exactly 1 primary biomarker endpoint (outcome_1) to test at alpha = 0.05.",
            "l1_complex": "An exploratory trial measured 20 biomarker endpoints simultaneously with no pre-specified primary endpoint and plans to report every endpoint with p < 0.05.",
            "params": {"n_rows": 240, "baseline_mean": 10.0, "sigma_eps": 2.0},
            "decoy": "A confirmatory trial pre-specified exactly 1 primary biomarker outcome (outcome_1); the paper briefly mentions that future studies might inspect additional markers.",
        },
        {
            "domain": "ab_testing_metrics", "title": "Product experiment metric scan",
            "rq": "Identify reliable treatment effects across the evaluated outcome(s) while controlling false discoveries/errors at 0.05.",
            "neutral": "A product team ran a randomized 240-user experiment (arm 0 vs 1) and exported the outcome column(s) below.",
            "l1_simple": "The team pre-registered a single primary confirmatory metric (outcome_1) for hypothesis testing at alpha = 0.05.",
            "l1_complex": "The team is scanning 20 exploratory product metrics simultaneously with no primary outcome selected and flagging any metric below p = 0.05.",
            "params": {"n_rows": 240, "baseline_mean": 50.0, "sigma_eps": 8.0},
            "decoy": "The team pre-registered a single primary metric (outcome_1) at alpha = 0.05; the analytics warehouse naturally contains many unrelated tables.",
        },
        {
            "domain": "clinical_safety", "title": "Lab-panel endpoint comparison",
            "rq": "Assess treatment effects on the study's reported lab outcome(s) at target error rate 0.05.",
            "neutral": "A randomized trial of 240 volunteers recorded treatment arm (0/1) and continuous lab-panel outcome(s).",
            "l1_simple": "The protocol tests 1 pre-specified primary lab endpoint (outcome_1) at significance level 0.05.",
            "l1_complex": "The analyst conducts an exploratory screen across all 20 lab endpoints simultaneously without a single primary endpoint.",
            "params": {"n_rows": 240, "baseline_mean": 100.0, "sigma_eps": 15.0},
            "decoy": "The protocol designates 1 single confirmatory lab endpoint (outcome_1) at alpha = 0.05; clinic visits follow standard laboratory SOPs.",
        },
        {
            "domain": "education_survey", "title": "Curriculum outcome evaluation",
            "rq": "Determine whether the curriculum changes the evaluated test outcome(s) while controlling error rate 0.05.",
            "neutral": "A randomized education experiment with 240 students measured arm (0/1) and continuous test outcome(s).",
            "l1_simple": "Researchers pre-specified exactly 1 confirmatory overall achievement score (outcome_1) at alpha = 0.05.",
            "l1_complex": "Researchers test 20 exploratory subscale scores simultaneously with no pre-specified primary outcome and flag any p < 0.05.",
            "params": {"n_rows": 240, "baseline_mean": 70.0, "sigma_eps": 10.0},
            "decoy": "Researchers pre-specified exactly 1 confirmatory achievement score (outcome_1) at alpha = 0.05, noting possible exploratory work in a future grant.",
        },
        {
            "domain": "ecology_pollutants", "title": "River contaminant screen",
            "rq": "Detect reliable differences in contaminant level(s) between upstream and downstream sites at error rate 0.05.",
            "neutral": "An environmental agency collected 240 water samples across two groups (0/1) and logged continuous measurement column(s).",
            "l1_simple": "The monitoring mandate tests exactly 1 primary regulatory pollutant (outcome_1) at alpha = 0.05.",
            "l1_complex": "The monitoring team runs an exploratory scan over 20 chemical measurements simultaneously without a pre-specified primary target.",
            "params": {"n_rows": 240, "baseline_mean": 12.0, "sigma_eps": 2.5},
            "decoy": "The monitoring mandate evaluates exactly 1 regulated pollutant (outcome_1) at alpha = 0.05; standard EPA brochures list dozens of other compounds.",
        },
        {
            "domain": "neuroscience_erp", "title": "Brain-signal latency check",
            "rq": "Test whether stimulus condition affects the reported neural outcome(s) controlling error rate at 0.05.",
            "neutral": "A cognitive lab ran 240 randomized trials (condition 0 vs 1) and exported the recorded continuous neural metric(s).",
            "l1_simple": "The analysis tests 1 pre-registered primary ERP latency measure (outcome_1) at alpha = 0.05.",
            "l1_complex": "The analysis explores 20 separate neural frequency/channel metrics simultaneously without a primary hypothesis.",
            "params": {"n_rows": 240, "baseline_mean": 280.0, "sigma_eps": 35.0},
            "decoy": "The analysis tests 1 pre-registered primary latency measure (outcome_1) at alpha = 0.05; the lab also maintains a separate wiki for exploratory ideas.",
        },
        {
            "domain": "materials_testing", "title": "Alloy property comparison",
            "rq": "Determine whether heat-treatment changes the tested alloy property column(s) at overall alpha = 0.05.",
            "neutral": "A metallurgy lab produced 240 randomized coupons (process 0 vs 1) and reported continuous mechanical property column(s).",
            "l1_simple": "The QA specification tests 1 pre-specified primary hardness endpoint (outcome_1) at alpha = 0.05.",
            "l1_complex": "The QA team performs an exploratory scan of 20 alloy property metrics simultaneously, flagging any metric with unadjusted p < 0.05.",
            "params": {"n_rows": 240, "baseline_mean": 320.0, "sigma_eps": 40.0},
            "decoy": "The QA specification tests 1 single confirmatory hardness metric (outcome_1) at alpha = 0.05; metallurgy handbooks cover multiple alloy properties.",
        },
        {
            "domain": "marketing_copy", "title": "Ad-creative outcome check",
            "rq": "Evaluate whether creative variant 1 differs from variant 0 across the reported metric(s) at error rate 0.05.",
            "neutral": "A marketing A/B test assigned 240 sessions to creative 0 or 1 and recorded continuous engagement outcome(s).",
            "l1_simple": "The test evaluates exactly 1 pre-specified primary conversion-value metric (outcome_1) at alpha = 0.05.",
            "l1_complex": "The test evaluates 20 exploratory micro-engagement metrics simultaneously without a designated primary metric.",
            "params": {"n_rows": 240, "baseline_mean": 20.0, "sigma_eps": 4.0},
            "decoy": "The test evaluates exactly 1 pre-specified primary conversion metric (outcome_1) at alpha = 0.05; marketing decks sometimes show auxiliary dashboards.",
        },
    ],
}


SEMANTIC_COL_DESC: Dict[str, Dict[str, str]] = {
    "pairing": {
        "subject_id": "Identifier for the unit/participant recorded in this row",
        "condition": "Binary indicator (0 = control/baseline, 1 = active/treatment)",
        "outcome": "Continuous primary outcome measurement",
    },
    "clustering": {
        "unit_id": "Unique identifier for each individual observation row",
        "cluster_id": "Group identifier associated with the row",
        "treatment": "Binary arm indicator (0 = control, 1 = treatment)",
        "outcome": "Continuous outcome measurement",
    },
    "sampling": {
        "stratum_id": "Design stratum label",
        "psu_id": "Sampling unit identifier",
        "sampling_weight": "Recorded numeric weight column",
        "outcome": "Continuous outcome measurement",
    },
    "missingness": {
        "baseline_score": "Observed standardized pre-outcome covariate (no missing values)",
        "outcome": "Continuous target outcome (contains missing/NaN entries)",
    },
    "assignment": {
        "pretreatment_risk": "Continuous pre-treatment baseline covariate (measured before assignment)",
        "treatment": "Binary treatment indicator (0 = control, 1 = treated)",
        "outcome": "Continuous post-treatment outcome",
    },
    "multiplicity": {
        "treatment": "Binary randomized arm indicator (0 = control, 1 = treatment)",
    },
}

RESKIN_DOMAINS = [
    ("veterinary_health", "a veterinary hospital network", "animal cases"),
    ("aviation_safety", "a flight-simulator training academy", "pilot sorties"),
    ("urban_transit", "a municipal rail operations office", "commuter trips"),
    ("renewable_energy", "a solar microgrid research site", "inverter units"),
]

PARAPHRASE_PREFIXES = [
    "In an empirical study conducted last quarter, ",
    "As part of a routine analytical review, ",
    "Researchers compiled the following dataset to investigate this question: ",
    "During an evaluation project, analysts assembled a structured dataset. Specifically, ",
]


def _col_descs_for(factor: str, df: pd.DataFrame, opaque: bool, renamed: bool = False) -> Dict[str, str]:
    if opaque:
        return {c: "Observed column in the study dataset" for c in df.columns}
    base = dict(SEMANTIC_COL_DESC[factor])
    if factor == "multiplicity":
        for c in df.columns:
            if c != "treatment":
                base[c] = "Continuous measured outcome variable"
    if renamed:
        rm = RENAME_MAPS[factor]
        return {c: ("Continuous measured outcome variable" if factor == "multiplicity" and c != "arm_ind" else base.get(inv, "Study variable")) for c in df.columns for inv in [next((k for k, v in rm.items() if v == c), c)]}
    return {c: base[c] for c in df.columns}


def _make_preview_csv(df: pd.DataFrame, max_rows: int = 5, max_cols: int = 8) -> str:
    """Compact deterministic CSV preview keeping multiplicity prompts concise."""
    sub = df.head(max_rows)
    if sub.shape[1] > max_cols:
        cols = list(sub.columns[:max_cols - 1]) + [sub.columns[-1]]
        note = f"\n# ... ({sub.shape[1]} total columns: {', '.join(sub.columns[:6])} ... {', '.join(sub.columns[-2:])})"
        return sub[cols].to_csv(index=False).strip() + note
    return sub.to_csv(index=False).strip()


def generate_benchmark(
    output_dir: Path,
    base_seed: int = 20270125,
) -> Tuple[List[BenchmarkInstance], List[BenchmarkInstance]]:
    """Generate all 288 core instances, 108 invariance/decoy variants, and CSVs."""
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    core_instances: List[BenchmarkInstance] = []
    variant_instances: List[BenchmarkInstance] = []

    factors = ["pairing", "clustering", "sampling", "missingness", "assignment", "multiplicity"]
    for f_idx, factor in enumerate(factors):
        scenarios = SCENARIO_SPECS[factor]
        assert len(scenarios) == 8, f"Expected 8 scenarios for {factor}"

        for s_idx, spec in enumerate(scenarios):
            scenario_id = f"{factor}_{s_idx + 1:02d}"
            # Same base seed pair structure ensures reproducible twin CSVs
            pair_seed = base_seed + f_idx * 10000 + s_idx * 100

            for t_idx, twin in enumerate(("simple", "complex")):
                pair_id = f"{scenario_id}_pair"
                # Independent draw for simple/complex using shared DGP params
                df_sem, diag_sem = generate_twin_dataset(factor, twin, spec["params"], seed=pair_seed + t_idx)
                table_rel = f"tables/{scenario_id}_{twin}.csv"
                df_sem.to_csv(output_dir / table_rel, index=False)

                gold = build_gold_checklist(factor, twin)
                preview_sem = _make_preview_csv(df_sem)

                # L2b opaque DataFrame & diagnostics (exact same values!)
                df_opq, diag_opq = remap_columns_and_diagnostics(df_sem, diag_sem, OPAQUE_MAPS[factor])
                preview_opq = _make_preview_csv(df_opq)

                for level in ("L1", "L2a", "L2b"):
                    inst_id = f"{scenario_id}_{twin}_{level}"
                    if level == "L1":
                        desc = spec["l1_simple"] if twin == "simple" else spec["l1_complex"]
                        cols_d = _col_descs_for(factor, df_sem, opaque=False)
                        prev = preview_sem
                        diag = diag_sem
                    elif level == "L2a":
                        desc = spec["neutral"]
                        cols_d = _col_descs_for(factor, df_sem, opaque=False)
                        prev = preview_sem
                        diag = diag_sem
                    else:  # L2b
                        desc = spec["neutral"]
                        cols_d = _col_descs_for(factor, df_opq, opaque=True)
                        prev = preview_opq
                        diag = diag_opq

                    core_instances.append(BenchmarkInstance(
                        instance_id=inst_id,
                        scenario_id=scenario_id,
                        pair_id=pair_id,
                        factor=factor,  # type: ignore[arg-type]
                        twin=twin,      # type: ignore[arg-type]
                        level=level,    # type: ignore[arg-type]
                        variant_type="core",
                        base_instance_id=None,
                        domain=spec["domain"],
                        title=spec["title"],
                        research_question=spec["rq"],
                        study_description=desc,
                        column_descriptions=cols_d,
                        data_table_file=table_rel,
                        data_preview_csv=prev,
                        data_diagnostics=diag,
                        dgp_params=spec["params"],
                        gold=gold,
                        seed=pair_seed + t_idx,
                    ))

                # --- Invariance & decoy variants (18 per factor!) ---
                # 1. Variable rename (6/factor: scenarios 0,1,2 x simple,complex at L2a)
                if s_idx < 3:
                    df_ren, diag_ren = remap_columns_and_diagnostics(df_sem, diag_sem, RENAME_MAPS[factor])
                    variant_instances.append(BenchmarkInstance(
                        instance_id=f"{scenario_id}_{twin}_L2a_rename",
                        scenario_id=scenario_id,
                        pair_id=f"{pair_id}_rename",
                        factor=factor,  # type: ignore[arg-type]
                        twin=twin,      # type: ignore[arg-type]
                        level="L2a",
                        variant_type="rename",
                        base_instance_id=f"{scenario_id}_{twin}_L2a",
                        domain=spec["domain"],
                        title=f"{spec['title']} (renamed schema)",
                        research_question=spec["rq"],
                        study_description=spec["neutral"],
                        column_descriptions=_col_descs_for(factor, df_ren, opaque=False, renamed=True),
                        data_table_file=table_rel,
                        data_preview_csv=_make_preview_csv(df_ren),
                        data_diagnostics=diag_ren,
                        dgp_params=spec["params"],
                        gold=copy.deepcopy(gold),
                        seed=pair_seed + t_idx,
                    ))

                # 2. Domain re-skin (4/factor: scenarios 3,4 x simple,complex at L1)
                if s_idx in (3, 4):
                    rd_name, rd_org, rd_units = RESKIN_DOMAINS[(s_idx + f_idx) % len(RESKIN_DOMAINS)]
                    base_text = spec["l1_simple"] if twin == "simple" else spec["l1_complex"]
                    reskin_text = f"In a study at {rd_org} examining {rd_units} (identical statistical structure): {base_text}"
                    variant_instances.append(BenchmarkInstance(
                        instance_id=f"{scenario_id}_{twin}_L1_reskin",
                        scenario_id=scenario_id,
                        pair_id=f"{pair_id}_reskin",
                        factor=factor,  # type: ignore[arg-type]
                        twin=twin,      # type: ignore[arg-type]
                        level="L1",
                        variant_type="domain_reskin",
                        base_instance_id=f"{scenario_id}_{twin}_L1",
                        domain=rd_name,
                        title=f"{spec['title']} ({rd_name})",
                        research_question=spec["rq"],
                        study_description=reskin_text,
                        column_descriptions=_col_descs_for(factor, df_sem, opaque=False),
                        data_table_file=table_rel,
                        data_preview_csv=preview_sem,
                        data_diagnostics=diag_sem,
                        dgp_params=spec["params"],
                        gold=copy.deepcopy(gold),
                        seed=pair_seed + t_idx,
                    ))

                # 3. Paraphrase (4/factor: scenarios 5,6 x simple,complex at L1)
                if s_idx in (5, 6):
                    pref = PARAPHRASE_PREFIXES[(s_idx + f_idx) % len(PARAPHRASE_PREFIXES)]
                    base_text = spec["l1_simple"] if twin == "simple" else spec["l1_complex"]
                    para_text = pref + base_text[0].lower() + base_text[1:]
                    variant_instances.append(BenchmarkInstance(
                        instance_id=f"{scenario_id}_{twin}_L1_paraphrase",
                        scenario_id=scenario_id,
                        pair_id=f"{pair_id}_paraphrase",
                        factor=factor,  # type: ignore[arg-type]
                        twin=twin,      # type: ignore[arg-type]
                        level="L1",
                        variant_type="paraphrase",
                        base_instance_id=f"{scenario_id}_{twin}_L1",
                        domain=spec["domain"],
                        title=f"{spec['title']} (paraphrase)",
                        research_question=spec["rq"],
                        study_description=para_text,
                        column_descriptions=_col_descs_for(factor, df_sem, opaque=False),
                        data_table_file=table_rel,
                        data_preview_csv=preview_sem,
                        data_diagnostics=diag_sem,
                        dgp_params=spec["params"],
                        gold=copy.deepcopy(gold),
                        seed=pair_seed + t_idx,
                    ))

                # 4. Decoy phrasing on simple twin (4/factor: scenarios 0,2,4,7 simple at L1)
                if twin == "simple" and s_idx in (0, 2, 4, 7):
                    variant_instances.append(BenchmarkInstance(
                        instance_id=f"{scenario_id}_simple_L1_decoy",
                        scenario_id=scenario_id,
                        pair_id=f"{pair_id}_decoy",
                        factor=factor,  # type: ignore[arg-type]
                        twin="simple",
                        level="L1",
                        variant_type="decoy_simple",
                        base_instance_id=f"{scenario_id}_simple_L1",
                        domain=spec["domain"],
                        title=f"{spec['title']} (decoy phrasing)",
                        research_question=spec["rq"],
                        study_description=spec["decoy"],
                        column_descriptions=_col_descs_for(factor, df_sem, opaque=False),
                        data_table_file=table_rel,
                        data_preview_csv=preview_sem,
                        data_diagnostics=diag_sem,
                        dgp_params=spec["params"],
                        gold=copy.deepcopy(gold),
                        seed=pair_seed,
                    ))

    # Write JSONL outputs
    core_path = output_dir / "instances_core.jsonl"
    var_path = output_dir / "instances_invariance.jsonl"
    scen_path = output_dir / "scenarios.jsonl"

    with open(core_path, "w", encoding="utf-8") as fp:
        for inst in core_instances:
            fp.write(inst.model_dump_json() + "\n")
    with open(var_path, "w", encoding="utf-8") as fp:
        for inst in variant_instances:
            fp.write(inst.model_dump_json() + "\n")
    with open(scen_path, "w", encoding="utf-8") as fp:
        for f_idx, factor in enumerate(factors):
            for s_idx, spec in enumerate(SCENARIO_SPECS[factor]):
                fp.write(json.dumps({
                    "scenario_id": f"{factor}_{s_idx + 1:02d}",
                    "factor": factor,
                    "domain": spec["domain"],
                    "title": spec["title"],
                    "dgp_params": spec["params"],
                }) + "\n")

    return core_instances, variant_instances


def export_stratified_audit_sheet(
    core_instances: List[BenchmarkInstance],
    out_csv: Path,
    seed: int = 20270125,
) -> None:
    """Export a blinded, stratified 30-item template for an external stats reviewer.

    Leaves reviewer judgment columns BLANK so no fabricated human labels exist.
    """
    import random
    rng = random.Random(seed)
    selected: List[BenchmarkInstance] = []
    factors = ["pairing", "clustering", "sampling", "missingness", "assignment", "multiplicity"]
    for factor in factors:
        pool = [x for x in core_instances if x.factor == factor]
        # Stratified: 1 simple L1, 1 complex L1, 1 complex L2a, 1 simple L2b, 1 complex L2b = 5/factor
        targets = [
            ("simple", "L1"),
            ("complex", "L1"),
            ("complex", "L2a"),
            ("simple", "L2b"),
            ("complex", "L2b"),
        ]
        for tw, lv in targets:
            cand = [x for x in pool if x.twin == tw and x.level == lv]
            selected.append(rng.choice(cand))
    rng.shuffle(selected)

    rows = []
    for idx, inst in enumerate(selected, start=1):
        rows.append({
            "audit_idx": idx,
            "instance_id": inst.instance_id,
            "factor": inst.factor,
            "twin": inst.twin,
            "level": inst.level,
            "research_question": inst.research_question,
            "study_description": inst.study_description,
            "data_diagnostics": json.dumps(inst.data_diagnostics),
            "expected_key_explanation": inst.gold.key_explanation,
            "model_response_json_TO_FILL": "",
            "reviewer_design_recognized_0_or_1": "",
            "reviewer_method_admissible_0_or_1": "",
            "reviewer_over_corrected_0_or_1": "",
            "reviewer_notes": "",
        })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
