"""Verify DGP integrity, twin isolation, L1/L2a/L2b zero-leakage, and diagnostics separation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from stattwins.schema import BenchmarkInstance

ROOT = Path(__file__).resolve().parent.parent
CORE_PATH = ROOT / "data" / "benchmark" / "instances_core.jsonl"
VAR_PATH = ROOT / "data" / "benchmark" / "instances_invariance.jsonl"


def _load(path: Path) -> list[BenchmarkInstance]:
    return [BenchmarkInstance.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def test_exact_counts():
    core = _load(CORE_PATH)
    var = _load(VAR_PATH)
    assert len({x.scenario_id for x in core}) == 48
    assert len(core) == 288, f"Expected 288 core, got {len(core)}"
    assert len(var) == 108, f"Expected 108 variants, got {len(var)}"
    for factor in ["pairing", "clustering", "sampling", "missingness", "assignment", "multiplicity"]:
        assert len([x for x in core if x.factor == factor]) == 48
        assert len([x for x in var if x.factor == factor]) == 18


def test_shared_dgp_params_across_twins():
    core = _load(CORE_PATH)
    by_pair = {}
    for x in core:
        if x.level == "L1":
            by_pair.setdefault(x.pair_id, {})[x.twin] = x
    assert len(by_pair) == 48
    for pid, d in by_pair.items():
        assert d["simple"].dgp_params == d["complex"].dgp_params, f"Mismatch in {pid}"
        assert d["simple"].research_question == d["complex"].research_question


def test_no_explicit_design_leak_in_L2():
    core = _load(CORE_PATH)
    forbidden = [
        r"\bpaired\b", r"before and after", r"same\s+\d+\s+patients", r"measured twice",
        r"\bcrossover\b", r"cluster[\s\-]*randomized", r"oversampl", r"unequal\s+.*weight",
        r"\bmcar\b", r"\bmar\b", r"missing completely at random", r"missing at random",
        r"confound", r"\bobservational\b", r"self[\s\-]*selected", r"lottery",
        r"coin flip", r"20\s+exploratory", r"pre[\s\-]*specified\s+exactly\s+1",
        r"multiple\s+test", r"multiplicity",
    ]
    for x in core:
        if x.level in ("L2a", "L2b"):
            desc = x.study_description.lower()
            for pat in forbidden:
                assert not re.search(pat, desc), f"Leak '{pat}' in {x.instance_id}: {desc}"


def test_no_semantic_column_leak_in_L2b():
    core = _load(CORE_PATH)
    banned_col_tokens = ["subject", "cluster", "stratum", "psu", "weight", "baseline", "risk", "treatment", "outcome", "condition"]
    for x in core:
        if x.level == "L2b":
            for col in x.column_descriptions:
                low = col.lower()
                for tok in banned_col_tokens:
                    assert tok not in low, f"Semantic column leak '{tok}' in {x.instance_id}: {col}"


def test_diagnostics_clearly_separate_simple_vs_complex_all_48_pairs():
    core = _load(CORE_PATH)
    by_pair = {}
    for x in core:
        if x.level == "L1":
            by_pair.setdefault(x.pair_id, {})[x.twin] = x
    for pid, d in by_pair.items():
        f = d["simple"].factor
        ds, dc = d["simple"].data_diagnostics, d["complex"].data_diagnostics
        if f == "pairing":
            assert ds["rows_per_subject_id_max"] == 1
            assert dc["rows_per_subject_id_max"] == 2
            assert dc["within_subject_id_corr_outcome"] > 0.45
        elif f == "clustering":
            assert ds["residual_ICC_cluster_id"] == 0.0
            assert dc["residual_ICC_cluster_id"] > 0.08
            assert dc["clusters_with_mixed_treatment"] == 0
        elif f == "sampling":
            assert ds["sampling_weight_cv"] == 0.0
            assert dc["sampling_weight_cv"] > 0.45
            assert abs(dc["mean_diff_weighted_minus_unweighted"]) > 5.0
        elif f == "missingness":
            assert ds["AUC_predicting_missingness_from_baseline_score"] < 0.60
            assert dc["AUC_predicting_missingness_from_baseline_score"] > 0.72
        elif f == "assignment":
            assert ds["SMD_pretreatment_risk_treated_vs_control"] < 0.25
            assert dc["SMD_pretreatment_risk_treated_vs_control"] > 0.80
            assert dc["propensity_AUC_from_pretreatment_risk"] > 0.75
        elif f == "multiplicity":
            assert ds["n_outcome_columns"] == 1
            assert dc["n_outcome_columns"] == 20


def test_identical_data_values_across_L1_L2a_L2b():
    core = _load(CORE_PATH)
    idx = {(x.scenario_id, x.twin, x.level): x for x in core}
    for scen in {x.scenario_id for x in core}:
        for tw in ("simple", "complex"):
            l1, l2a, l2b = idx[(scen, tw, "L1")], idx[(scen, tw, "L2a")], idx[(scen, tw, "L2b")]
            assert l1.data_diagnostics == l2a.data_diagnostics
            assert l1.data_preview_csv == l2a.data_preview_csv
            # Numeric values match (skip header)
            r1 = l1.data_preview_csv.splitlines()[1:6]
            r2b = l2b.data_preview_csv.splitlines()[1:6]
            assert r1 == r2b, f"Preview mismatch in {scen} {tw}"


def test_croissant_and_audit_template():
    croissant = json.loads((ROOT / "data" / "benchmark" / "croissant.json").read_text())
    assert croissant["@type"] == "Dataset"
    assert croissant["name"] == "StatTwins"
    audit_lines = (ROOT / "data" / "audit" / "human_audit_template_30.csv").read_text().splitlines()
    assert len(audit_lines) == 31  # header + 30 blinded rows
