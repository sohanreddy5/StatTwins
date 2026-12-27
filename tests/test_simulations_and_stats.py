"""Verify Monte Carlo simulation validation results and statistical helpers."""

from __future__ import annotations

import json
from pathlib import Path

from stattwins.stats_eval import bootstrap_ci, cohen_kappa, holm_bonferroni, paired_permutation_test

ROOT = Path(__file__).resolve().parent.parent


def test_mc_simulations_confirm_every_flip_matters():
    mc = json.loads((ROOT / "results" / "simulations" / "mc_validation.json").read_text())
    assert mc["n_datasets"] == 2000
    f = mc["factors"]

    # Pairing: rho=0.8 gives huge power gain for paired over unpaired
    p_hi = f["pairing"]["sweep"][-1]
    assert p_hi["correct_power_at_3"] > p_hi["naive_power_at_3"] + 0.25

    # Clustering: ICC=0.25 explodes naive Type I well above 0.25 while cluster t stays ~0.05
    c_lo, c_hi = f["clustering"]["sweep"][0], f["clustering"]["sweep"][-1]
    assert 0.03 <= c_lo["naive_type1"] <= 0.07
    assert c_hi["naive_type1"] > 0.30
    assert 0.03 <= c_hi["correct_type1"] <= 0.07

    # Sampling: strong oversampling collapses unweighted coverage to ~0 while design-based stays ~0.95
    s_lo, s_hi = f["sampling"]["sweep"][0], f["sampling"]["sweep"][-1]
    assert 0.92 <= s_lo["naive_ci_coverage"] <= 0.97
    assert s_hi["naive_ci_coverage"] < 0.05
    assert 0.90 <= s_hi["correct_ci_coverage"] <= 0.98

    # Missingness: strong MAR collapses complete-case coverage while regression imputation recovers ~0.95
    m_lo, m_hi = f["missingness"]["sweep"][0], f["missingness"]["sweep"][-1]
    assert 0.92 <= m_lo["naive_ci_coverage"] <= 0.97
    assert m_hi["naive_ci_coverage"] < 0.05
    assert 0.92 <= m_hi["correct_ci_coverage"] <= 0.98

    # Assignment: strong confounding causes severe bias & sign reversal; adjustment stays ~0.95
    a_lo, a_hi = f["assignment"]["sweep"][0], f["assignment"]["sweep"][-1]
    assert 0.92 <= a_lo["naive_ci_coverage"] <= 0.97
    assert a_hi["naive_ci_coverage"] < 0.05
    assert a_hi["naive_sign_reversal_rate"] > 0.90
    assert 0.92 <= a_hi["correct_ci_coverage"] <= 0.98

    # Multiplicity: k=20 null FWER ~0.64 vs Holm ~0.05
    mu_lo, mu_hi = f["multiplicity"]["sweep"][0], f["multiplicity"]["sweep"][-1]
    assert 0.03 <= mu_lo["naive_fwer_null"] <= 0.07
    assert mu_hi["naive_fwer_null"] > 0.58
    assert 0.03 <= mu_hi["holm_fwer_null"] <= 0.07


def test_stats_helpers():
    m, lo, hi = bootstrap_ci([0.2, 0.4, 0.6, 0.8], n_boot=2000, seed=1)
    assert 0.49 <= m <= 0.51 and lo < m < hi
    pt = paired_permutation_test([1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0], n_perm=5000, seed=1)
    assert pt["mean_diff"] == 1.0 and pt["p_value"] < 0.02
    assert holm_bonferroni([0.01, 0.04, 0.20]) == [0.03, 0.08, 0.20]
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
