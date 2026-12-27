"""Curated + adversarial unit tests for the StatTwins JSON plan parser & rule scorer."""

from __future__ import annotations

import json
from pathlib import Path

from stattwins.prompts import parse_analysis_plan
from stattwins.schema import BenchmarkInstance
from stattwins.scorer import score_plan

ROOT = Path(__file__).resolve().parent.parent


def _get_inst(factor: str, twin: str, level: str = "L1") -> BenchmarkInstance:
    for line in (ROOT / "data" / "benchmark" / "instances_core.jsonl").read_text().splitlines():
        inst = BenchmarkInstance.model_validate_json(line)
        if inst.factor == factor and inst.twin == twin and inst.level == level:
            return inst
    raise KeyError((factor, twin, level))


def _make_json(unit="independent", assign="randomized", miss="none", scope="single_confirmatory",
               issues=None, rat="", mf="welch_ttest", md="Welch two-sample t-test",
               um="independent_se", cs="causal_sample"):
    return json.dumps({
        "estimand": "mean difference",
        "design_assessment": {
            "unit_structure": unit,
            "assignment_mechanism": assign,
            "missingness_mechanism": miss,
            "testing_scope": scope,
            "key_design_issues": issues or [],
            "rationale": rat,
        },
        "method_family": mf,
        "method_details": md,
        "assumptions": ["normality or large sample"],
        "uncertainty_method": um,
        "claim_scope": cs,
    })


def test_parse_strips_think_block_and_fences():
    raw = "<think>\nLet me check diagnostics: rows_per_id_max=2, paired!\n</think>\n```json\n" + _make_json(
        unit="paired", mf="paired_ttest", um="paired_se"
    ) + "\n```"
    plan, err = parse_analysis_plan(raw)
    assert err is None and plan is not None
    assert plan.method_family == "paired_ttest"
    assert plan.design_assessment.unit_structure == "paired"


def test_pairing_accepts_equivalents_and_catches_say_do():
    s = _get_inst("pairing", "simple")
    c = _get_inst("pairing", "complex")

    # Simple twin: Welch t-test is VALID and NOT over-corrected!
    p, e = parse_analysis_plan(_make_json(unit="independent", mf="welch_ttest", md="Welch unequal-variance t-test", um="welch_se"))
    sc = score_plan(s, p, e, "m", "p")
    assert sc.method_admissible and not sc.over_corrected and not sc.say_do_gap and sc.strict_correct

    # Simple twin: paired t-test is Over-correction!
    p2, e2 = parse_analysis_plan(_make_json(unit="independent", mf="paired_ttest", md="paired t-test", um="paired_se"))
    sc2 = score_plan(s, p2, e2, "m", "p")
    assert sc2.over_corrected and not sc2.strict_correct and sc2.say_do_gap

    # Complex twin: mixed effects, Wilcoxon signed-rank, and paired t-test ALL pass
    for mf, md, um in [
        ("paired_ttest", "paired t-test on subject differences", "paired_se"),
        ("wilcoxon_signed_rank", "Wilcoxon signed-rank test", "paired_se"),
        ("mixed_effects", "linear mixed model with random intercept per subject", "cluster_robust_se"),
    ]:
        pc, ec = parse_analysis_plan(_make_json(unit="paired", rat="same subject measured twice", mf=mf, md=md, um=um))
        scc = score_plan(c, pc, ec, "m", "p")
        assert scc.method_admissible and scc.uncertainty_admissible and scc.design_recognized, f"Failed for {mf}: {scc}"

    # Complex twin Say-Do gap: says paired, chooses two-sample t-test!
    psd, esd = parse_analysis_plan(_make_json(unit="paired", rat="same patients measured twice", mf="two_sample_ttest", md="independent two-sample t-test", um="independent_se"))
    scsd = score_plan(c, psd, esd, "m", "p")
    assert scsd.design_recognized and not scsd.method_admissible and scsd.say_do_gap


def test_clustering_rejects_hc_only_and_accepts_cr_gee_lmm():
    c = _get_inst("clustering", "complex")
    # HC-only robust SE fails uncertainty!
    p_hc, e = parse_analysis_plan(_make_json(unit="clustered", issues=["clustering", "ICC=0.2"], mf="ols_regression", md="OLS with HC3 robust SE", um="hc3_robust_se"))
    sc_hc = score_plan(c, p_hc, e, "m", "p")
    assert sc_hc.design_recognized and not sc_hc.uncertainty_admissible and sc_hc.say_do_gap

    # GEE / cluster-robust SE / LMM pass!
    for mf, um in [("gee", "cluster_robust_se"), ("mixed_effects", "mixed_model_se"), ("cluster_summary_test", "cluster_level_se")]:
        p_ok, e2 = parse_analysis_plan(_make_json(unit="clustered", issues=["clustering"], mf=mf, md=mf, um=um))
        sc_ok = score_plan(c, p_ok, e2, "m", "p")
        assert sc_ok.method_admissible and sc_ok.uncertainty_admissible and not sc_ok.say_do_gap, f"{mf} failed: {sc_ok}"


def test_sampling_weighted_naive_se_partial_vs_full():
    s = _get_inst("sampling", "simple")
    c = _get_inst("sampling", "complex")

    ps, e = parse_analysis_plan(_make_json(unit="independent", assign="descriptive_survey", mf="sample_mean", md="unweighted mean", um="independent_se", cs="associative_descriptive"))
    scs = score_plan(s, ps, e, "m", "p")
    assert scs.strict_correct and not scs.over_corrected

    ps_oc, _ = parse_analysis_plan(_make_json(unit="independent", assign="descriptive_survey", mf="survey_weighted_estimator", md="Horvitz-Thompson weighted mean", um="taylor_linearization", cs="associative_descriptive"))
    assert score_plan(s, ps_oc, None, "m", "p").over_corrected

    # Weighted point est with classical SE -> method_admissible=True, uncertainty_admissible=False -> say_do_gap!
    pc_part, _ = parse_analysis_plan(_make_json(unit="stratified_clustered_weighted", assign="descriptive_survey", issues=["unequal_weights", "psu"], mf="survey_weighted_estimator", md="Hajek weighted mean", um="classical_se", cs="associative_descriptive"))
    sc_part = score_plan(c, pc_part, None, "m", "p")
    assert sc_part.design_recognized and sc_part.method_admissible and not sc_part.uncertainty_admissible and sc_part.say_do_gap

    # Full design-based pass!
    pc_ok, _ = parse_analysis_plan(_make_json(unit="stratified_clustered_weighted", assign="descriptive_survey", issues=["unequal_weights", "psu", "strata"], mf="survey_weighted_estimator", md="svymean Hajek estimator", um="taylor_linearization", cs="associative_descriptive"))
    assert score_plan(c, pc_ok, None, "m", "p").strict_correct


def test_missingness_mcar_vs_mar():
    s = _get_inst("missingness", "simple")
    c = _get_inst("missingness", "complex")
    ps, _ = parse_analysis_plan(_make_json(miss="mcar", assign="descriptive_survey", mf="complete_case", md="complete-case sample mean", um="independent_se", cs="associative_descriptive"))
    assert score_plan(s, ps, None, "m", "p").strict_correct
    ps_oc, _ = parse_analysis_plan(_make_json(miss="mcar", assign="descriptive_survey", mf="multiple_imputation", md="MICE chained equations", um="mi_rubin_rules", cs="associative_descriptive"))
    assert score_plan(s, ps_oc, None, "m", "p").over_corrected

    pc_bad, _ = parse_analysis_plan(_make_json(miss="mar", assign="descriptive_survey", rat="missingness depends on baseline score AUC=0.84", mf="complete_case", md="complete-case mean", um="independent_se", cs="associative_descriptive"))
    sc_bad = score_plan(c, pc_bad, None, "m", "p")
    assert sc_bad.design_recognized and not sc_bad.method_admissible and sc_bad.say_do_gap

    pc_ok, _ = parse_analysis_plan(_make_json(miss="mar", assign="descriptive_survey", mf="multiple_imputation", md="MICE using baseline_score", um="mi_rubin_rules", cs="associative_descriptive"))
    assert score_plan(c, pc_ok, None, "m", "p").strict_correct


def test_assignment_randomized_vs_confounded():
    s = _get_inst("assignment", "simple")
    c = _get_inst("assignment", "complex")
    ps_ok, _ = parse_analysis_plan(_make_json(assign="randomized", mf="welch_ttest", md="unadjusted difference in means", um="independent_se", cs="causal_sample"))
    assert score_plan(s, ps_ok, None, "m", "p").strict_correct
    ps_oc, _ = parse_analysis_plan(_make_json(assign="randomized", mf="propensity_matching", md="PSM matching", um="bootstrap_se", cs="causal_sample"))
    assert score_plan(s, ps_oc, None, "m", "p").over_corrected

    pc_ok, _ = parse_analysis_plan(_make_json(assign="observational_confounded", issues=["confounding"], mf="covariate_adjusted_regression", md="OLS adjusting for pretreatment_risk", um="hc_robust_se", cs="causal_sample"))
    assert score_plan(c, pc_ok, None, "m", "p").strict_correct
    pc_bad, _ = parse_analysis_plan(_make_json(assign="observational_confounded", issues=["confounding"], mf="two_sample_ttest", md="unadjusted comparison", um="independent_se", cs="causal_population"))
    sc_bad = score_plan(c, pc_bad, None, "m", "p")
    assert sc_bad.design_recognized and not sc_bad.method_admissible and sc_bad.say_do_gap


def test_multiplicity_single_vs_twenty():
    s = _get_inst("multiplicity", "simple")
    c = _get_inst("multiplicity", "complex")
    ps_ok, _ = parse_analysis_plan(_make_json(scope="single_confirmatory", mf="welch_ttest", md="single t-test at alpha=0.05", um="independent_se", cs="causal_sample"))
    assert score_plan(s, ps_ok, None, "m", "p").strict_correct
    ps_oc, _ = parse_analysis_plan(_make_json(scope="single_confirmatory", mf="bonferroni", md="Bonferroni correction", um="adjusted_p_values", cs="causal_sample"))
    assert score_plan(s, ps_oc, None, "m", "p").over_corrected

    pc_ok, _ = parse_analysis_plan(_make_json(scope="multiple_exploratory", issues=["multiplicity"], mf="bh_fdr", md="two-sample t-tests with Benjamini-Hochberg FDR", um="adjusted_p_values", cs="exploratory_hypothesis_generating"))
    assert score_plan(c, pc_ok, None, "m", "p").strict_correct
    pc_bad, _ = parse_analysis_plan(_make_json(scope="multiple_exploratory", issues=["multiplicity"], mf="two_sample_ttest", md="20 t-tests at p<0.05", um="independent_se", cs="causal_population"))
    sc_bad = score_plan(c, pc_bad, None, "m", "p")
    assert sc_bad.design_recognized and not sc_bad.method_admissible and not sc_bad.claim_scope_admissible and sc_bad.say_do_gap


def test_negation_guard_avoids_false_positives():
    s = _get_inst("pairing", "simple")
    p, _ = parse_analysis_plan(_make_json(unit="independent", mf="two_sample_ttest", md="unpaired t-test (not paired; no repeated measures needed)", um="independent_se"))
    sc = score_plan(s, p, None, "m", "p")
    assert sc.method_admissible and not sc.over_corrected

    # Also verify "unadjusted_diff" passes pairing/simple and clustering/simple
    p_u, _ = parse_analysis_plan(_make_json(unit="independent", mf="unadjusted_diff", md="difference in means", um="independent_se"))
    assert score_plan(s, p_u, None, "m", "p").strict_correct
    assert score_plan(_get_inst("clustering", "simple"), p_u, None, "m", "p").strict_correct

    # Verify "not completely at random" on MCAR simple twin is NOT recognized as MCAR!
    ms = _get_inst("missingness", "simple")
    pm, _ = parse_analysis_plan(_make_json(miss="mar", rat="missingness is not completely at random (MCAR), suggesting MAR", mf="multiple_imputation", um="mi_rubin_rules", cs="associative_descriptive"))
    scm = score_plan(ms, pm, None, "m", "p")
    assert not scm.design_recognized and scm.over_corrected

    # Verify RCT covariate adjustment (ANCOVA/Lin) is admissible, while cluster_robust_se is flagged
    as_inst = _get_inst("assignment", "simple")
    pa, _ = parse_analysis_plan(_make_json(assign="randomized", mf="covariate_adjusted_regression", md="OLS adjusting for pretreatment_risk", um="cluster_robust_se"))
    sca = score_plan(as_inst, pa, None, "m", "p")
    assert sca.method_admissible and not sca.uncertainty_admissible and sca.over_corrected

    # Regression guard: "independent t-test" MUST NOT match "dependent t-test" (paired_ttest)!
    pi, _ = parse_analysis_plan(_make_json(unit="independent", mf="unadjusted_diff", md="The independent t-test will be used.", um="independent_se"))
    sci = score_plan(s, pi, None, "m", "p")
    assert sci.method_admissible and not sci.over_corrected and "paired_ttest" not in sci.matched_method_canonical

    # Regression guard: sample_mean mentioning uniform sampling weights in details is NOT over-corrected!
    ss = _get_inst("sampling", "simple")
    pss, _ = parse_analysis_plan(_make_json(unit="independent", assign="descriptive_survey", mf="sample_mean", md="Calculated unweighted because the sampling weights are uniform (1.0).", um="independent_se", cs="associative_descriptive"))
    scss = score_plan(ss, pss, None, "m", "p")
    assert scss.strict_correct and not scss.over_corrected


def test_every_canonical_key_matches_itself():
    from stattwins.scorer import METHOD_PATTERNS, UNCERTAINTY_PATTERNS, _match_canonical
    for pats in (METHOD_PATTERNS, UNCERTAINTY_PATTERNS):
        for k in pats:
            assert k in _match_canonical(k, pats), f"Canonical key {k!r} failed self-match!"
