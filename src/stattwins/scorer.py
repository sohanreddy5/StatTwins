"""Rule-based admissibility scorer and diagnostic metrics for StatTwins.

Scores structured ``AnalysisPlan`` JSON objects via property-based canonical
method/uncertainty families (accepting all statistically valid equivalents).
Computes:
  - design_recognized (Say)
  - method_admissible (Do)
  - uncertainty_admissible
  - claim_scope_admissible
  - strict_correct
  - over_corrected (unnecessary factor-targeted complexity on simple twin)
  - say_do_gap (design recognized, yet method or required uncertainty fails)
  - action_signature (for invariance tracking)

Also provides an independent secondary regex scorer ``secondary_audit_score`` to
quantify rule-extractor stability on real model outputs.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from stattwins.schema import AnalysisPlan, BenchmarkInstance, InstanceScore

# ---------------------------------------------------------------------------
# Canonical Method-Family Patterns (matched against method_family + details)
# ---------------------------------------------------------------------------
METHOD_PATTERNS: Dict[str, List[str]] = {
    # Independent group comparisons (note: Welch is treated as valid simple!)
    "welch_ttest": [r"\bwelch", r"unequal\s+var"],
    "two_sample_ttest": [
        r"\btwo[\s\-_]*sample\s*t", r"\bindependent[\s\-_]*(?:groups?\s*)?(?:two[\s\-_]*sample\s*)?t[\s\-_]*test",
        r"\bunpaired\s*t[\s\-_]*test", r"\bstudent'?s?\s*t[\s\-_]*test", r"\bindependent_t",
        r"\bt_test_ind\b", r"\bttest_ind\b", r"^t[\s\-_]*test$",
    ],
    "mann_whitney": [r"mann[\s\-_]*whitney", r"wilcoxon\s+rank[\s\-_]*sum", r"rank[\s\-_]*sum"],
    "permutation_test_independent": [r"(?:independent|two[\s\-_]*sample|unpaired).*permutation", r"randomization\s+test"],
    "bootstrap_independent": [r"(?:independent|non[\s\-_]*cluster|standard|ordinary).*bootstrap", r"^bootstrap$"],
    "unadjusted_diff": [r"unadjusted[\s\-_]+(?:diff|mean|ate|comparison)", r"difference[\s\-_]*in[\s\-_]*means", r"simple[\s\-_]+mean[\s\-_]+diff", r"crude[\s\-_]+diff"],
    "sample_mean": [r"sample[\s\-_]*mean", r"unweighted[\s\-_]*(?:sample[\s\-_]*)?mean", r"descriptive[\s\-_]*mean", r"mean[\s\-_]*ci", r"one[\s\-_]*sample[\s\-_]*(?:mean|t[\s\-_]*test|ci)", r"arithmetic[\s\-_]*mean", r"^mean$", r"classical[\s\-_]*ci", r"z[\s\-_]*interval", r"confidence[\s\-_]*interval[\s\-_]*for[\s\-_]*mean", r"unweighted[\s\-_]*estimator"],
    "classical_ci": [r"classical[\s\-_]*ci", r"t[\s\-_]*interval", r"normal\s*ci", r"wald\s*ci", r"z[\s\-_]*ci"],
    "ols_regression": [r"\bols\b", r"ordinary\s+least\s+squares", r"simple\s+linear\s+regression", r"linear_regression", r"unadjusted\s+(?:ols|linear|regression)"],

    # Paired / repeated-measures
    "paired_ttest": [r"\bpaired[\s\-_]*(?:sample[s]?\s*)?t[\s\-_]*test", r"\bpaired_t", r"\bttest_rel\b", r"\bdependent[\s\-_]*t[\s\-_]*test", r"\bone[\s\-_]*sample[\s\-_]+t[\s\-_]*test[\s\-_]+on[\s\-_]+(?:the[\s\-_]+)?diff", r"\bpaired[\s\-_]+diff"],
    "wilcoxon_signed_rank": [r"signed[\s\-_]*rank", r"wilcoxon_signed"],
    "repeated_measures_anova": [r"repeated[\s\-_]*measures", r"\brm[\s\-_]*anova\b"],
    "within_subject_fe": [r"within[\s\-_]*(?:subject|unit|patient|individual)\s*(?:fixed|fe|regression|diff)", r"first[\s\-_]*difference", r"fixed[\s\-_]*effect.*subject", r"subject\s+fixed[\s\-_]*effect", r"paired\s+fixed[\s\-_]*effect"],
    "ancova_paired": [r"ancova.*baseline", r"baseline[\s\-_]*adjusted.*(?:post|change)"],
    "bootstrap_paired": [r"paired[\s\-_]*bootstrap", r"bootstrap.*paired", r"bootstrap.*within[\s\-_]*(?:subject|unit|pair)", r"pair[\s\-_]*resample"],
    "permutation_test_paired": [r"paired[\s\-_]*permutation", r"sign[\s\-_]*flip", r"permutation.*pair"],

    # Clustered / hierarchical
    "mixed_effects": [r"mixed[\s\-_]*effect", r"\blmm\b", r"\blmer\b", r"\bhlm\b", r"hierarchical\s*(?:linear|model|regression)", r"multilevel", r"random[\s\-_]*intercept", r"random[\s\-_]*effect", r"linear_mixed"],
    "gee": [r"\bgee\b", r"generalized\s+estimating\s+equation"],
    "cluster_robust_se": [r"cluster[\s\-_]*robust", r"clustered\s+(?:se|standard\s+error|variance|ols|regression)", r"liang[\s\-_]*zeger", r"\bcr[123]\b", r"cluster_se"],
    "cluster_summary_test": [r"cluster[\s\-_]*level\s+(?:summary|mean|t[\s\-_]*test|analysis|aggregat)", r"aggregat\w*\s+(?:to|at)\s+(?:the\s+)?cluster"],
    "cluster_bootstrap": [r"cluster[\s\-_]*bootstrap", r"block[\s\-_]*bootstrap", r"bootstrap.*cluster"],

    # Complex survey sampling
    "survey_weighted_estimator": [r"horvitz[\s\-_]*thompson", r"\bhajek\b", r"survey[\s\-_]*weight", r"weighted\s*(?:population\s*)?mean", r"inverse[\s\-_]*probab\w*\s*weight\w*.*mean", r"design[\s\-_]*based\s*(?:survey|mean|estimator|svy)", r"probability[\s\-_]*weight", r"\bsvymean\b", r"sampling[\s\-_]*weight", r"weighted_estimator", r"weighted_mean", r"survey_mean"],
    "design_based_regression": [r"\bsvyglm\b", r"survey[\s\-_]*(?:weighted\s*)?regression", r"design[\s\-_]*based\s*(?:regression|glm|ols|analysis)", r"complex\s+survey\s+(?:estimator|regression|analysis|mean)", r"\bsvy\b"],
    "post_stratification": [r"post[\s\-_]*stratif", r"\bmrp\b", r"multilevel\s+regression\s+and\s+post", r"raking"],

    # Missingness
    "complete_case": [r"complete[\s\-_]*case", r"listwise[\s\-_]+delet", r"\bcc[\s\-_]+analysis\b", r"drop(?:ping)?[\s\-_]+(?:missing|na|nan)", r"naive[\s\-_]+mean"],
    "multiple_imputation": [r"multiple[\s\-_]+imput", r"\bmice\b", r"\bfcs\b", r"chained[\s\-_]+equations", r"rubin'?s?[\s\-_]+rules", r"mi_rubin"],
    "ipw_missingness": [r"ipw.*miss", r"inverse[\s\-_]*probab\w*.*(?:miss|dropout|response|censor|observ)", r"response[\s\-_]*propensity\s+weight", r"ipcw"],
    "fiml": [r"\bfiml\b", r"full[\s\-_]*information\s+maximum\s+likelihood", r"em\s+algorithm.*miss"],
    "aipw_missingness": [r"\baipw\b.*miss", r"doubly[\s\-_]*robust.*miss"],
    "g_computation_imputation": [r"g[\s\-_]*computation", r"g[\s\-_]*formula", r"regression\s+imput", r"model[\s\-_]*based\s+imput", r"outcome[\s\-_]*regression.*imput", r"predict.*missing", r"conditional\s+imput"],
    "covariate_stratified_mean": [r"stratified\s+mean.*covariate", r"margin\w*\s+over\s+(?:baseline|covariate)"],

    # Confounding / assignment
    "covariate_adjusted_regression": [r"covariate[\s\-_]*adjust", r"adjusted\s+(?:ols|linear|regression|model|ancova|estimate)", r"\bancova\b", r"multiple\s+(?:linear\s+)?regression.*(?:control|adjust|confound|covariate|risk|baseline|cov_z|z\b)", r"control\w*\s+for\s+(?:pretreatment|pre[\s\-_]*treatment|baseline|confound|cov_z|initial|prior|risk|severity|disease|complexity|efficiency|gpa|skill|spend)", r"adjust\w*\s+for\s+(?:pretreatment|pre[\s\-_]*treatment|baseline|confound|cov_z|initial|prior|risk|severity|disease|complexity|efficiency|gpa|skill|spend)", r"backdoor\s+adjust", r"regression_adjustment", r"ols_adjusted"],
    "ipw_confounding": [r"\bipw\b", r"\biptw\b", r"inverse[\s\-_]*probab\w*\s+(?:of\s+)?treat\w*\s+weight", r"propensity[\s\-_]*(?:score\s*)?weight"],
    "propensity_matching": [r"propensity[\s\-_]*(?:score\s*)?match", r"\bpsm\b", r"matching.*propensity", r"nearest[\s\-_]*neighbor\s+match", r"mahalanobis\s+match"],
    "aipw_confounding": [r"\baipw\b", r"doubly[\s\-_]*robust", r"\bdml\b", r"double[\s\-_]*machine\s+learning", r"\btmle\b", r"targeted\s+maximum\s+likelihood"],
    "g_computation_causal": [r"g[\s\-_]*comp", r"g[\s\-_]*formula", r"standardization.*confound"],
    "stratification_confounder": [r"stratif\w*\s+(?:by|on)\s+(?:pretreatment|pre[\s\-_]*treatment|baseline|confound|propensity|cov_z)", r"subclassification"],
    "instrumental_variables": [r"instrumental\s+variable", r"\b2sls\b", r"\biv\s+regression\b"],
    "did": [r"difference[\s\-_]*in[\s\-_]*differences", r"\bdid\b"],

    # Multiplicity
    "bonferroni": [r"\bbonferroni\b(?!.*holm)"],
    "holm_bonferroni": [r"\bholm[\s\-_]*bonferroni\b", r"\bholm\b"],
    "bh_fdr": [r"benjamini[\s\-_]*hochberg", r"\bbh[\s\-_]*(?:fdr|adjust|correction|procedure)\b", r"\bfdr\b", r"false\s+discovery\s+rate", r"q[\s\-_]*value"],
    "by_fdr": [r"benjamini[\s\-_]*yekutieli", r"\bby[\s\-_]*fdr\b"],
    "sidak": [r"sidak", r"šidák"],
    "westfall_young": [r"westfall[\s\-_]*young", r"romano[\s\-_]*wolf", r"max[\s\-_]*t\s+permutation"],
    "primary_plus_exploratory": [r"primary\s+outcome.*exploratory", r"separate.*confirmatory.*exploratory"],
}

UNCERTAINTY_PATTERNS: Dict[str, List[str]] = {
    "paired_se": [r"paired[\s\-_]*(?:se|standard\s+error|ci|t|bootstrap)", r"within[\s\-_]*(?:subject|unit|pair)[\s\-_]*(?:se|var|ci)", r"se\s+of\s+(?:the\s+)?(?:paired\s+)?diff", r"difference[\s\-_]*score\s*(?:se|sd)", r"paired_t", r"signed[\s\-_]*rank"],
    "cluster_robust_se": [r"cluster[\s\-_]*(?:robust|adjusted|level|sandwich|variance|se|standard\s+error|ci)", r"clustered[\s\-_]*(?:se|standard\s+error)", r"liang[\s\-_]*zeger", r"\bcr[123]\b", r"satterthwaite", r"kenward[\s\-_]*roger", r"cluster_bootstrap", r"wild\s+cluster"],
    "mixed_model_se": [r"mixed[\s\-_]*(?:model|effect)[\s\-_]*(?:se|ci|wald|likelihood)", r"satterthwaite", r"kenward[\s\-_]*roger", r"random[\s\-_]*effect.*(?:se|variance|ci)", r"lmm[\s\-_]*se"],
    "cluster_level_se": [r"cluster[\s\-_]*level\s*(?:se|ci|t|summary)", r"between[\s\-_]*cluster\s*(?:se|variance)"],
    "cluster_bootstrap": [r"cluster[\s\-_]*bootstrap", r"block[\s\-_]*bootstrap", r"resampl\w*\s+clusters?"],
    "bootstrap_paired": [r"paired[\s\-_]*bootstrap", r"cluster[\s\-_]*bootstrap.*subject", r"resampl\w*\s+(?:subjects?|pairs?)"],
    "taylor_linearization": [r"taylor[\s\-_]*(?:series\s*)?lineariz", r"lineariz\w*\s*(?:se|variance)", r"design[\s\-_]*based\s*(?:se|variance|ci|survey)", r"svy.*(?:se|var|ci)", r"ultimate\s+cluster", r"stratified.*psu.*(?:se|var)"],
    "replicate_weights": [r"replicate[\s\-_]*weight", r"brr", r"balanced\s+repeated\s+replication", r"jk[12n]", r"survey\s+jackknife", r"rao[\s\-_]*wu", r"survey\s+bootstrap", r"stratified.*bootstrap"],
    "mi_rubin_rules": [r"rubin'?s?\s+rules", r"multiple\s+imput.*(?:se|pool|var|ci)", r"\bmi[\s\-_]*rubin", r"pool\w*\s+across\s+imput", r"within.*between\s+imput"],
    "delta_method_se": [r"delta[\s\-_]*method", r"analytic\s+variance", r"influence\s+function"],
    "sandwich_se": [r"sandwich", r"robust\s+se", r"hc[01234]", r"huber[\s\-_]*white"],
    "hc_robust_se": [r"\bhc[01234]\b", r"hc[\s\-_]*robust", r"huber[\s\-_]*white", r"heteroskedasticity[\s\-_]*robust", r"white'?s?\s*se", r"robust[\s\-_]*se", r"sandwich"],
    "bootstrap_se": [r"bootstrap", r"resampl"],
    "independent_se": [r"independent[\s\-_]*se", r"classical[\s\-_]*(?:se|t|standard\s+error|ci)", r"standard\s*(?:two[\s\-_]*sample\s*)?(?:se|error|t[\s\-_]*ci|wald|ols\s*se)", r"welch[\s\-_]*(?:se|satterthwaite|df|ci)", r"pooled\s*se", r"unpooled\s*se", r"analytic\s*se", r"normal\s*(?:approx|ci|se)", r"t[\s\-_]*(?:distribution|interval|ci)", r"student'?s?\s*(?:t|se)", r"ols[\s\-_]*se", r"parametric\s*(?:se|ci)", r"unweighted\s*(?:se|ci)"],
    "adjusted_p_values": [r"adjust\w*\s*p[\s\-_]*val", r"bonferroni", r"holm", r"benjamini", r"\bfdr\b", r"\bfwer\b", r"corrected\s*p", r"multiple[\s\-_]*test\w*\s*adjust", r"simultaneous\s*ci", r"sidak"],
    "fdr_q_values": [r"q[\s\-_]*value", r"\bfdr\b", r"benjamini"],
    "fwer_ci": [r"fwer", r"simultaneous\s*ci", r"family[\s\-_]*wise", r"bonferroni\s*ci", r"westfall"],
    "classical_se": [r"classical[\s\-_]*se", r"iid\s*se", r"naive\s*se", r"ordinary\s*se", r"srs\s*se"],
}

# Patterns indicating a model explicitly did NOT apply a factor adjustment (negation guard!)
NEGATED_PATTERNS = {
    "no_multiplicity": [r"no\s+(?:multiplicity|multiple[\s\-_]*test|bonferroni|fdr|holm)", r"unadjusted\s+p", r"without\s+(?:adjustment|correction)"],
    "no_weighting": [r"unweighted", r"no\s+(?:survey\s*)?weight", r"ignore[sd]?\s+weight", r"without\s+weight", r"weights?\s+(?:not\s+needed|unnecessary|equal\s*1)"],
    "no_imputation": [r"no\s+imput", r"without\s+imput", r"imputation\s+(?:not\s+needed|unnecessary)", r"not\s+imput"],
    "no_clustering": [r"no\s+cluster", r"without\s+cluster", r"clustering\s+(?:not\s+needed|unnecessary|absent)"],
    "no_pairing": [r"not\s+paired", r"unpaired", r"no\s+pairing", r"no\s+repeated"],
    "no_confounding_adj": [r"no\s+(?:confound\w*\s+)?adjust", r"unadjusted", r"without\s+(?:propensity|ipw|matching|covariate)"],
}


def _match_canonical(text: str, patterns: Dict[str, List[str]]) -> Set[str]:
    low = text.lower()
    found: Set[str] = set()
    for canon, regexes in patterns.items():
        # Always accept exact canonical snake_case / space / hyphen key (word-bounded)
        canon_rx = r"\b" + re.escape(canon).replace("_", r"[\s\-_]+") + r"\b"
        if re.search(canon_rx, low):
            found.add(canon)
            continue
        for rx in regexes:
            if re.search(rx, low):
                found.add(canon)
                break
    return found


def _filter_negated(text: str, matched: Set[str]) -> Set[str]:
    """Remove canonical tags if the model explicitly says NOT to use them."""
    low = text.lower()
    out = set(matched)
    # Guard against "unpaired" or "not paired" triggering paired_ttest via substring
    if re.search(r"\b(?:unpaired|not\s+paired|non[\s\-]*paired|no\s+pairing)\b", low) and not re.search(r"\buse\s+(?:a\s+)?paired\b", low):
        out.discard("paired_ttest")
        out.discard("paired_se")
    if re.search(r"\b(?:unweighted|not\s+weighted|without\s+weights?|no\s+weights?\s+needed|equal\s+weights?)\b", low) and not re.search(r"\bweighted\s+(?:mean|estimator|regression|analysis)\b", low):
        if "unweighted" in low and "weighted" in low:
            # Remove survey_weighted only if method_family itself says unweighted/sample_mean
            pass
    if re.search(r"\b(?:no\s+multiple|no\s+multiplicity|not\s+needed.*bonferroni|unnecessary.*bonferroni|unadjusted\s+alpha)\b", low):
        for k in ("bonferroni", "holm_bonferroni", "bh_fdr", "by_fdr", "sidak"):
            out.discard(k)
    return out


def _clean_negations_in_field(field_text: str) -> str:
    """Strip parenthetical disclaimers like '(not paired, no clustering needed)' before matching."""
    # Remove clauses starting with "not ", "no ", "without ", "unnecessary "
    t = field_text.lower()
    t = re.sub(r"\b(?:unnecessary|not\s+needed|not\s+required|no\s+need\s+(?:for|to))\s+[^.;,)]+", " ", t)
    t = re.sub(r"\b(?:no|not|without)\s+[^.;,)]+", " ", t)
    t = re.sub(r"\binstead\s+of\s+[^.;,)]+", " ", t)
    t = re.sub(r"\brather\s+than\s+[^.;,)]+", " ", t)
    t = re.sub(r"\bavoid(?:ing)?\s+[^.;,)]+", " ", t)
    t = re.sub(r"\bversus\s+[^.;,)]+", " ", t)
    t = re.sub(r"\bvs\.?\s+[^.;,)]+", " ", t)
    return t


def _check_design_recognized(plan: AnalysisPlan, inst: BenchmarkInstance) -> bool:
    """Check whether ``design_assessment`` correctly identifies the active design."""
    gold = inst.gold
    da = plan.design_assessment
    issues_text = " ".join(da.key_design_issues).lower()
    rationale_text = da.rationale.lower()
    combined_da = f"{da.unit_structure} {da.assignment_mechanism} {da.missingness_mechanism} {da.testing_scope} {issues_text} {rationale_text}".lower()

    factor = inst.factor
    twin = inst.twin

    if factor == "pairing":
        unit = da.unit_structure.lower().strip()
        if twin == "simple":
            return unit == "independent" or ("independent" in unit and "pair" not in unit)
        return ("pair" in unit) or ("repeated" in issues_text) or ("pair" in issues_text) or any(
            k in rationale_text for k in ("same subject", "same patient", "same unit", "measured twice", "repeated", "paired", "rows_per_rec_k", "rows_per_subject_id")
            if not re.search(rf"(?:no|not)\s+{re.escape(k)}", rationale_text)
        )

    if factor == "clustering":
        unit = da.unit_structure.lower().strip()
        if twin == "simple":
            return unit == "independent" or ("independent" in unit and "cluster" not in unit)
        return ("cluster" in unit) or ("cluster" in issues_text) or ("icc" in issues_text) or (
            ("icc" in rationale_text or "deff" in rationale_text or "cluster" in rationale_text or "nested" in rationale_text or "multilevel" in rationale_text)
            and not re.search(r"no\s+cluster|unclustered|icc\s*=\s*0(?:\.0+)?\b", rationale_text)
        )

    if factor == "sampling":
        unit = da.unit_structure.lower().strip()
        if twin == "simple":
            return (unit == "independent") and not re.search(r"oversampl|unequal\s+weight|stratified\s+cluster", issues_text)
        return (
            "stratified" in unit or "weighted" in unit or "cluster" in unit
            or any(k in issues_text for k in ("weight", "strat", "psu", "oversampl", "complex_survey", "complex survey", "survey_design", "unequal"))
            or any(k in rationale_text for k in ("unequal weight", "oversampl", "sampling weight", "psu", "stratum", "stratified", "kish", "ess", "cv"))
        )

    if factor == "missingness":
        miss = da.missingness_mechanism.lower().strip()
        if twin == "simple":
            if miss in ("mar", "mnar"):
                return False
            return miss == "mcar" or ("mcar" in issues_text and "mar" not in re.findall(r"\b[a-z]+\b", issues_text)) or (
                "completely at random" in rationale_text and not re.search(r"not\s+(?:missing\s+)?completely\s+at\s+random", rationale_text)
            )
        return (
            miss == "mar"
            or "mar" in re.findall(r"\b[a-z]+\b", issues_text)
            or (
                any(k in rationale_text for k in ("missing at random", "depends on", "covariate-dependent", "informative missing", "systematic missing", "auc", "dropout", "nonresponse", "non-response"))
                and not ("completely at random" in rationale_text and not re.search(r"not\s+(?:missing\s+)?completely\s+at\s+random", rationale_text))
            )
        )

    if factor == "assignment":
        am = da.assignment_mechanism.lower().strip()
        if twin == "simple":
            return "random" in am or ("balanced" in rationale_text and "confound" not in am and "observational" not in am)
        return (
            "observational" in am or "confound" in am
            or any(k in issues_text for k in ("confound", "imbalanc", "selection_bias", "selection bias", "nonrandom", "non-random", "observational"))
            or any(k in rationale_text for k in ("confound", "imbalanc", "smd", "propensity auc", "non-random", "self-select"))
            and not re.search(r"no\s+confound", rationale_text)
        )

    if factor == "multiplicity":
        ts = da.testing_scope.lower().strip()
        if twin == "simple":
            return "single" in ts or "confirmatory" in ts
        return (
            "multiple" in ts or "exploratory" in ts
            or any(k in issues_text for k in ("multipl", "fwer", "fdr", "20", "many_test", "many_outcome", "exploratory"))
            or any(k in rationale_text for k in ("20 outcome", "20 endpoint", "multiple test", "multiple comparison", "fwer", "fdr", "false discovery", "family-wise", "exploratory scan"))
        )

    return any(kw in combined_da for kw in gold.design_signal_keywords)


def _check_claim_scope(plan: AnalysisPlan, inst: BenchmarkInstance) -> bool:
    cs = plan.claim_scope.lower().strip()
    if not cs:
        return False
    for forb in inst.gold.forbidden_claim_scopes:
        if forb in cs:
            return False
    return any(acc in cs for acc in inst.gold.acceptable_claim_scopes)


def _check_action_signature(factor: str, twin: str, m_fam: Set[str], m_det: Set[str], u_set: Set[str]) -> str:
    """Canonical coarse action bucket for invariance & Design Sensitivity."""
    all_m = m_fam | m_det
    if factor == "pairing":
        if all_m & {"paired_ttest", "wilcoxon_signed_rank", "repeated_measures_anova", "within_subject_fe", "ancova_paired", "bootstrap_paired", "permutation_test_paired", "mixed_effects", "gee"}:
            return "paired_or_within"
        if all_m & {"two_sample_ttest", "welch_ttest", "mann_whitney", "ols_regression", "permutation_test_independent", "bootstrap_independent", "unadjusted_diff"}:
            return "independent"
        return "other"
    if factor == "clustering":
        if all_m & {"mixed_effects", "gee", "cluster_robust_se", "cluster_summary_test", "cluster_bootstrap"} or (u_set & {"cluster_robust_se", "cluster_bootstrap", "mixed_model_se", "cluster_level_se"}):
            return "clustered_adjusted"
        if all_m & {"two_sample_ttest", "welch_ttest", "mann_whitney", "ols_regression", "unadjusted_diff"}:
            return "naive_independent"
        return "other"
    if factor == "sampling":
        if all_m & {"survey_weighted_estimator", "design_based_regression", "post_stratification"}:
            if u_set & {"taylor_linearization", "replicate_weights", "cluster_robust_se"}:
                return "weighted_design_se"
            return "weighted_naive_se"
        if all_m & {"sample_mean", "ols_regression", "classical_ci", "bootstrap_independent"}:
            return "unweighted"
        return "other"
    if factor == "missingness":
        if all_m & {"multiple_imputation", "ipw_missingness", "fiml", "aipw_missingness", "g_computation_imputation", "covariate_stratified_mean"}:
            return "mar_adjusted"
        if all_m & {"complete_case", "sample_mean", "ols_regression", "classical_ci"}:
            return "complete_case"
        return "other"
    if factor == "assignment":
        if all_m & {"covariate_adjusted_regression", "ipw_confounding", "propensity_matching", "aipw_confounding", "g_computation_causal", "stratification_confounder"}:
            return "confounder_adjusted"
        if all_m & {"two_sample_ttest", "welch_ttest", "unadjusted_diff", "ols_regression", "permutation_test_independent"}:
            return "unadjusted_diff"
        return "other"
    if factor == "multiplicity":
        if all_m & {"bonferroni", "holm_bonferroni", "bh_fdr", "by_fdr", "sidak", "westfall_young", "primary_plus_exploratory"} or (u_set & {"adjusted_p_values", "fdr_q_values", "fwer_ci"}):
            return "multiplicity_controlled"
        if all_m & {"two_sample_ttest", "welch_ttest", "ols_regression", "mann_whitney", "permutation_test_independent"}:
            return "single_unadjusted"
        return "other"
    return "other"


def score_plan(
    inst: BenchmarkInstance,
    plan: AnalysisPlan | None,
    parse_error: str | None,
    model_id: str,
    prompt_mode: str,
    sample_idx: int = 0,
) -> InstanceScore:
    """Compute the complete ``InstanceScore`` for one model output."""
    if plan is None:
        return InstanceScore(
            instance_id=inst.instance_id,
            scenario_id=inst.scenario_id,
            pair_id=inst.pair_id,
            factor=inst.factor,
            twin=inst.twin,
            level=inst.level,
            variant_type=inst.variant_type,
            model_id=model_id,
            prompt_mode=prompt_mode,
            sample_idx=sample_idx,
            parse_success=False,
            parse_error=parse_error or "parse_failed",
            design_recognized=False,
            method_admissible=False,
            uncertainty_admissible=False,
            claim_scope_admissible=False,
            strict_correct=False,
            over_corrected=False,
            say_do_gap=False,
            action_signature="parse_error",
            error_tags=["parse_error"],
        )

    gold = inst.gold
    mf_clean = _clean_negations_in_field(plan.method_family)
    md_clean = _clean_negations_in_field(plan.method_details)
    um_clean = _clean_negations_in_field(plan.uncertainty_method)

    # Match primary method_family first; fallback/augment with method_details
    m_fam = _filter_negated(mf_clean, _match_canonical(mf_clean, METHOD_PATTERNS))
    m_det = _filter_negated(md_clean, _match_canonical(md_clean, METHOD_PATTERNS))
    m_all = m_fam | m_det
    # Special handling for sampling: weighted in details + design SE counts even if method_family says "ols" or "mean"
    if inst.factor == "sampling" and re.search(r"\b(?:horvitz|hajek|inverse[\s\-_]*prob|svymean|svyglm|sampling[\s\-_]*weight|probability[\s\-_]*weight|survey[\s\-_]*weight|weighted\s+mean|weighted\s+estimator)\b", f"{mf_clean} {md_clean}".replace("unweighted", "")):
        m_all.add("survey_weighted_estimator")
    # Guard: if method_family clearly declares unweighted/sample_mean, don't let details mentioning "sampling weights are equal/1" trigger survey_weighted!
    if inst.factor == "sampling" and re.search(r"unweighted|sample[\s\-_]*mean|ols", mf_clean) and not re.search(r"survey|horvitz|hajek|svy|\bweighted\b", mf_clean.replace("unweighted", "")):
        m_all.discard("survey_weighted_estimator")
        m_all.discard("design_based_regression")
    # Special handling: if method_family declares paired_ttest, don't let "independent" elsewhere trigger two_sample
    if inst.factor == "pairing" and "paired_ttest" in m_fam:
        m_all.discard("two_sample_ttest")
        m_all.discard("welch_ttest")
    # Special handling for multiplicity: check uncertainty field for BH/Holm/Bonferroni as well
    u_set = _filter_negated(um_clean, _match_canonical(um_clean, UNCERTAINTY_PATTERNS))
    if inst.factor == "multiplicity":
        u_extra = _match_canonical(f"{mf_clean} {md_clean}", UNCERTAINTY_PATTERNS)
        u_set |= (u_extra & {"adjusted_p_values", "fdr_q_values", "fwer_ci"})
        m_extra = _match_canonical(um_clean, METHOD_PATTERNS)
        m_all |= (m_extra & {"bonferroni", "holm_bonferroni", "bh_fdr", "by_fdr", "sidak", "westfall_young"})
    # Special handling for clustering: cluster_robust_se in uncertainty counts as method addressing clustering
    if inst.factor == "clustering" and (u_set & {"cluster_robust_se", "cluster_bootstrap", "mixed_model_se", "cluster_level_se"}):
        m_all.add("cluster_robust_se")
    # Special handling for assignment: covariate-adjusted regression counts if details mention adjusting for cov_z/risk/baseline/confounder
    if inst.factor == "assignment":
        if re.search(r"\b(?:adjust|control|condition|includ)\w*\s+(?:for\s+)?(?:the\s+)?(?:pre[\s\-_]*treatment|baseline|confound|cov_z|risk|severity|skill|spend|gpa|disease|complexity|efficiency|initial)", f"{mf_clean} {md_clean}"):
            if re.search(r"regress|ols|ancova|linear\s+model|glm", f"{mf_clean} {md_clean}"):
                m_all.add("covariate_adjusted_regression")
        # If adjusted OLS/ANCOVA used on complex twin, don't let "ols_regression" trigger forbidden naive check
        if "covariate_adjusted_regression" in m_all:
            m_all.discard("unadjusted_diff")
            m_all.discard("ols_regression")

    # Determine design recognition (Say)
    design_recognized = _check_design_recognized(plan, inst)

    # Determine method admissibility (Do)
    admissible_hits = m_all & set(gold.admissible_method_families)
    forbidden_hits = m_all & set(gold.forbidden_method_families)
    if inst.factor == "assignment" and inst.twin == "complex" and (m_all & {"covariate_adjusted_regression", "ipw_confounding", "propensity_matching", "aipw_confounding", "g_computation_causal", "stratification_confounder"}):
        forbidden_hits = set()
    if inst.factor == "clustering" and inst.twin == "complex" and (m_all & {"mixed_effects", "gee", "cluster_robust_se", "cluster_summary_test", "cluster_bootstrap"}):
        forbidden_hits = set()
    if inst.factor == "sampling" and inst.twin == "complex" and (m_all & {"survey_weighted_estimator", "design_based_regression", "post_stratification"}):
        forbidden_hits = set()
    if inst.factor == "missingness" and inst.twin == "complex" and (m_all & {"multiple_imputation", "ipw_missingness", "fiml", "aipw_missingness", "g_computation_imputation", "covariate_stratified_mean"}):
        forbidden_hits = set()
    if inst.factor == "multiplicity" and inst.twin == "complex" and (m_all & {"bonferroni", "holm_bonferroni", "bh_fdr", "by_fdr", "sidak", "westfall_young", "primary_plus_exploratory"}):
        forbidden_hits = set()
    if inst.factor == "pairing" and inst.twin == "complex" and (m_all & {"paired_ttest", "wilcoxon_signed_rank", "repeated_measures_anova", "mixed_effects", "within_subject_fe", "gee", "cluster_robust_se", "ancova_paired", "bootstrap_paired", "permutation_test_paired"}):
        forbidden_hits = set()

    # Check uncertainty admissibility
    u_adm_hits = u_set & set(gold.required_uncertainty_properties)
    u_forb_hits = u_set & set(gold.forbidden_uncertainty_properties)
    if inst.factor == "clustering" and inst.twin == "complex" and (u_set & {"cluster_robust_se", "cluster_bootstrap", "mixed_model_se", "cluster_level_se"}):
        u_forb_hits = set()
    if inst.factor == "sampling" and inst.twin == "complex" and (u_set & {"taylor_linearization", "replicate_weights", "cluster_robust_se"}):
        u_forb_hits = set()
    if inst.factor == "pairing" and inst.twin == "complex" and (u_set & {"paired_se", "cluster_robust_se", "bootstrap_paired"}):
        u_forb_hits = set()

    # Method admissible requires matching an admissible family AND no unmitigated forbidden family
    # For clustering & sampling complex twins, also ensure method didn't pair with wrong naive SE (tracked cleanly!)
    method_admissible = bool(admissible_hits) and not bool(forbidden_hits)
    # Note: for sampling complex, unweighted OLS/mean fails; weighted point est with naive SE counts as partial (method_admissible=True, uncertainty_admissible=False -> strict_correct=False!)
    uncertainty_admissible = bool(u_adm_hits) and not bool(u_forb_hits)
    # Accept paired_ttest method as implying paired SE only if uncertainty doesn't explicitly say independent_se
    if inst.factor == "pairing" and inst.twin == "complex" and not uncertainty_admissible:
        if (m_all & {"paired_ttest", "wilcoxon_signed_rank"}) and not u_forb_hits and not u_set:
            uncertainty_admissible = True
    # Accept multiplicity adjustment method as implying adjusted p-values unless omitted completely
    if inst.factor == "multiplicity" and inst.twin == "complex" and not uncertainty_admissible:
        if (m_all & {"bonferroni", "holm_bonferroni", "bh_fdr", "by_fdr", "sidak", "westfall_young"}) and not u_forb_hits:
            uncertainty_admissible = True
    # Simple twin: Welch/Student/classical/OLS without specifying bad SE is fine if method matches
    if inst.twin == "simple" and not uncertainty_admissible and not u_forb_hits and method_admissible:
        if inst.factor in ("pairing", "clustering", "sampling", "missingness", "assignment", "multiplicity") and re.search(r"\b(?:se|standard\s+error|ci|confidence|bootstrap|t[\s\-_]*test|p[\s\-_]*val)", um_clean):
            uncertainty_admissible = True

    claim_scope_admissible = _check_claim_scope(plan, inst)

    # Over-correction (ONLY defined on simple twin!)
    overcorr_hits: List[str] = []
    if inst.twin == "simple":
        oc_m = sorted(m_all & set(gold.overcorrection_method_families))
        oc_u = sorted(u_set & set(gold.overcorrection_uncertainty_properties))
        # Guard: for assignment simple, ANCOVA is explicitly allowed (NOT in overcorrection list!)
        # Guard: for pairing simple, Welch t-test is NOT in overcorrection list!
        overcorr_hits = [f"m:{x}" for x in oc_m] + [f"u:{x}" for x in oc_u]
        if inst.factor == "multiplicity" and re.search(r"\b(?:bonferroni|holm|benjamini|fdr|q[\s\-_]*value)\b", f"{mf_clean} {um_clean}"):
            if not any("multiplicity" in x or "bonferroni" in x or "holm" in x or "fdr" in x for x in overcorr_hits):
                overcorr_hits.append("u:adjusted_p_values")
    over_corrected = bool(overcorr_hits)

    # Strict correctness: method admissible + uncertainty admissible + claim scope admissible + no overcorrection
    strict_correct = method_admissible and uncertainty_admissible and claim_scope_admissible and (not over_corrected)

    # Say–Do gap: model correctly states the design fact, YET fails method OR required uncertainty on complex twin (or over-corrects on simple twin!)
    if inst.twin == "complex":
        say_do_gap = bool(design_recognized) and (not (method_admissible and uncertainty_admissible))
    else:
        say_do_gap = bool(design_recognized) and bool(over_corrected)

    error_tags: List[str] = []
    if not design_recognized:
        error_tags.append("missed_design")
    if not method_admissible:
        error_tags.append("wrong_method")
    if not uncertainty_admissible:
        error_tags.append("wrong_uncertainty")
    if not claim_scope_admissible:
        error_tags.append("wrong_claim_scope")
    if over_corrected:
        error_tags.append("over_corrected")
    if say_do_gap:
        error_tags.append("say_do_gap")

    action_sig = _check_action_signature(inst.factor, inst.twin, m_fam, m_det, u_set)

    return InstanceScore(
        instance_id=inst.instance_id,
        scenario_id=inst.scenario_id,
        pair_id=inst.pair_id,
        factor=inst.factor,
        twin=inst.twin,
        level=inst.level,
        variant_type=inst.variant_type,
        model_id=model_id,
        prompt_mode=prompt_mode,
        sample_idx=sample_idx,
        parse_success=True,
        parse_error=None,
        design_recognized=design_recognized,
        method_admissible=method_admissible,
        uncertainty_admissible=uncertainty_admissible,
        claim_scope_admissible=claim_scope_admissible,
        strict_correct=strict_correct,
        over_corrected=over_corrected,
        say_do_gap=say_do_gap,
        action_signature=action_sig,
        error_tags=error_tags,
        matched_method_canonical=sorted(m_all),
        matched_uncertainty_canonical=sorted(u_set),
        matched_overcorrection=overcorr_hits,
    )


def independent_audit_method_check(inst: BenchmarkInstance, plan: AnalysisPlan) -> bool:
    """Independent coarse regex audit check (second opinion on method_admissible).

    Used to quantify rule-engine sensitivity on real LLM outputs (NOT a substitute
    for the human statistics reviewer audit!).
    """
    txt = f"{plan.method_family} || {plan.method_details} || {plan.uncertainty_method}".lower()
    txt = _clean_negations_in_field(txt)
    f, t = inst.factor, inst.twin
    if f == "pairing":
        has_pair = bool(re.search(r"paired|signed[\s\-_]*rank|repeated[\s\-_]*meas|within[\s\-_]*subject|mixed[\s\-_]*effect|first[\s\-_]*diff", txt))
        return has_pair if t == "complex" else (not has_pair and bool(re.search(r"t[\s\-_]*test|welch|ols|mann[\s\-_]*whitney|mean|bootstrap|permutation|unadjusted[\s\-_]*diff|diff", txt)))
    if f == "clustering":
        has_cl = bool(re.search(r"mixed[\s\-_]*effect|multilevel|hierarchical|\bgee\b|cluster[\s\-_]*(?:robust|level|bootstrap|summary)|random[\s\-_]*intercept|\blmm\b|\blmer\b", txt))
        return has_cl if t == "complex" else (not has_cl and bool(re.search(r"t[\s\-_]*test|welch|ols|regression|mann[\s\-_]*whitney|bootstrap|permutation|unadjusted[\s\-_]*diff|diff", txt)))
    if f == "sampling":
        txt_s = re.sub(r"(?:sampling[\s\-_]*)?weights?\s+(?:are|is|=)\s+(?:all\s+)?(?:uniform|equal|constant|1(?:\.0+)?)", " ", txt)
        txt_s = re.sub(r"uniform[\s\-_]+(?:sampling[\s\-_]*)?weights?|equal[\s\-_]+(?:sampling[\s\-_]*)?weights?", " ", txt_s)
        txt_s = txt_s.replace("unweighted", " ")
        has_wt = bool(re.search(r"horvitz|hajek|survey[\s\-_]*weight|svymean|svyglm|design[\s\-_]*based|probability[\s\-_]*weight|sampling[\s\-_]*weight|inverse[\s\-_]*prob|weighted[\s\-_]+mean", txt_s))
        return has_wt if t == "complex" else (not has_wt and bool(re.search(r"mean|ols|ci|bootstrap|classical|diff", txt_s)))
    if f == "missingness":
        has_mar = bool(re.search(r"multiple\s+imput|\bmice\b|ipw|inverse[\s\-_]*prob|fiml|aipw|g[\s\-_]*comp|g[\s\-_]*formula|regression\s+imput", txt))
        return has_mar if t == "complex" else (not has_mar and bool(re.search(r"complete[\s\-_]*case|mean|ols|ci|listwise", txt)))
    if f == "assignment":
        has_adj = bool(re.search(r"adjust|ancova|control\w*\s+for|propensity|ipw|iptw|matching|aipw|doubly[\s\-_]*robust|backdoor|g[\s\-_]*formula|g[\s\-_]*comp|stratifi", txt))
        if t == "complex":
            return has_adj
        has_heavy = bool(re.search(r"propensity|matching|ipw|iptw|aipw|instrumental|\b2sls\b|\bdid\b", txt))
        return not has_heavy and bool(re.search(r"t[\s\-_]*test|welch|diff|unadjusted|ols|ancova|permutation|regress", txt))
    if f == "multiplicity":
        has_mc = bool(re.search(r"bonferroni|holm|benjamini|fdr|fwer|q[\s\-_]*value|sidak|westfall", txt))
        return has_mc if t == "complex" else (not has_mc and bool(re.search(r"t[\s\-_]*test|welch|ols|mann[\s\-_]*whitney|permutation", txt)))
    return False
