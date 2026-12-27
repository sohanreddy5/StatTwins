"""Exact Data-Generating Processes (DGPs) for all 6 StatTwins design factors.

Each factor exposes a single paired generator ``generate_twin_dataset(...)`` that
accepts shared base DGP parameters (effect size, noise SD, covariate slope, sample
size) and flips *only* the target design factor between ``simple`` and ``complex``.
Also provides ``compute_data_diagnostics(...)`` which extracts structural summary
statistics directly from the realized DataFrame (used identically for L1, L2a, L2b,
with column names mapped consistently per level).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def _safe_auc(y: np.ndarray, x: np.ndarray) -> float:
    """Compute in-sample logistic propensity/missingness AUC safely."""
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return 0.5
    x2 = np.asarray(x, dtype=float).reshape(-1, 1)
    mask = np.isfinite(x2[:, 0])
    y, x2 = y[mask], x2[mask]
    if len(np.unique(y)) < 2 or len(y) < 10:
        return 0.5
    clf = LogisticRegression(max_iter=500)
    clf.fit(x2, y)
    probs = clf.predict_proba(x2)[:, 1]
    return float(roc_auc_score(y, probs))


def _smd(x: np.ndarray, group: np.ndarray) -> float:
    """Absolute standardized mean difference between binary groups (0 vs 1)."""
    g0 = x[group == 0]
    g1 = x[group == 1]
    g0 = g0[np.isfinite(g0)]
    g1 = g1[np.isfinite(g1)]
    if len(g0) < 2 or len(g1) < 2:
        return 0.0
    pooled_sd = np.sqrt(0.5 * (np.var(g0, ddof=1) + np.var(g1, ddof=1)))
    if pooled_sd < 1e-12:
        return 0.0
    return float(abs(np.mean(g1) - np.mean(g0)) / pooled_sd)


def _estimate_icc_oneway(y: np.ndarray, groups: np.ndarray) -> float:
    """One-way random-effects ANOVA intraclass correlation ICC(1)."""
    df = pd.DataFrame({"y": y, "g": groups}).dropna()
    grp_counts = df.groupby("g")["y"].count()
    grp_counts = grp_counts[grp_counts > 1]
    if len(grp_counts) < 2:
        return 0.0
    df = df[df["g"].isin(grp_counts.index)]
    k = grp_counts.shape[0]
    n_tot = len(df)
    grand_mean = df["y"].mean()
    means = df.groupby("g")["y"].mean()
    ns = df.groupby("g")["y"].count()
    ssb = float(np.sum(ns * (means - grand_mean) ** 2))
    ssw = float(np.sum((df["y"] - df["g"].map(means)) ** 2))
    msb = ssb / max(k - 1, 1)
    msw = ssw / max(n_tot - k, 1)
    n0 = (n_tot - float(np.sum(ns ** 2)) / n_tot) / max(k - 1, 1)
    if n0 <= 0 or (msb + (n0 - 1) * msw) <= 0:
        return 0.0
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    return float(max(0.0, min(1.0, icc)))


def _kish_ess_ratio(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w ** 2))
    if s2 <= 0 or len(w) == 0:
        return 1.0
    return float((s1 ** 2 / s2) / len(w))


def generate_twin_dataset(
    factor: str,
    twin: str,
    params: Dict[str, Any],
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate a single realized CSV DataFrame and semantic-key diagnostics.

    Canonical semantic column names are returned; the generator remaps them to
    opaque names for L2b while keeping every data value identical.
    """
    rng = np.random.default_rng(seed)

    if factor == "pairing":
        n_pairs = int(params.get("n_pairs", 60))
        mu = float(params.get("baseline_mean", 50.0))
        effect = float(params.get("effect", 2.0))
        sigma_u = float(params.get("sigma_subject", 8.0))
        sigma_e = float(params.get("sigma_eps", 4.0))
        # Total residual SD is identical across twins so marginal variance matches!
        total_sd = float(np.sqrt(sigma_u ** 2 + sigma_e ** 2))

        if twin == "simple":
            n_rows = 2 * n_pairs
            subject_ids = np.arange(1, n_rows + 1)
            treat = np.array([0] * n_pairs + [1] * n_pairs, dtype=int)
            rng.shuffle(treat)
            y = mu + effect * treat + rng.normal(0.0, total_sd, size=n_rows)
            df = pd.DataFrame({
                "subject_id": [f"S{i:03d}" for i in subject_ids],
                "condition": treat,
                "outcome": np.round(y, 3),
            })
            within_corr = None
            id_repeats_max = 1
            n_unique_subjects = int(n_rows)
        elif twin == "complex":
            u = rng.normal(0.0, sigma_u, size=n_pairs)
            y0 = mu + u + rng.normal(0.0, sigma_e, size=n_pairs)
            y1 = mu + effect + u + rng.normal(0.0, sigma_e, size=n_pairs)
            rows_id = np.repeat(np.arange(1, n_pairs + 1), 2)
            rows_t = np.tile(np.array([0, 1], dtype=int), n_pairs)
            rows_y = np.empty(2 * n_pairs, dtype=float)
            rows_y[0::2] = y0
            rows_y[1::2] = y1
            df = pd.DataFrame({
                "subject_id": [f"S{i:03d}" for i in rows_id],
                "condition": rows_t,
                "outcome": np.round(rows_y, 3),
            })
            within_corr = float(np.corrcoef(y0, y1)[0, 1])
            id_repeats_max = 2
            n_unique_subjects = int(n_pairs)
        else:
            raise ValueError(f"Unknown twin: {twin}")

        diag = {
            "n_rows": int(len(df)),
            "n_unique_subject_id": n_unique_subjects,
            "rows_per_subject_id_min": int(df["subject_id"].value_counts().min()),
            "rows_per_subject_id_max": id_repeats_max,
            "fraction_repeated_subject_id": round(float((df["subject_id"].value_counts() > 1).mean()), 3),
            "within_subject_id_corr_outcome": round(within_corr, 3) if within_corr is not None else "N/A (no repeated IDs)",
            "condition_counts": {"0": int((df["condition"] == 0).sum()), "1": int((df["condition"] == 1).sum())},
            "outcome_mean": round(float(df["outcome"].mean()), 3),
            "outcome_sd": round(float(df["outcome"].std(ddof=1)), 3),
        }
        return df, diag

    if factor == "clustering":
        n_clusters = int(params.get("n_clusters", 20))
        cluster_size = int(params.get("cluster_size", 20))
        n_rows = n_clusters * cluster_size
        mu = float(params.get("baseline_mean", 100.0))
        effect = float(params.get("effect", 0.0))
        sigma_b = float(params.get("sigma_between", 4.5))
        sigma_w = float(params.get("sigma_within", 9.0))
        total_sd = float(np.sqrt(sigma_b ** 2 + sigma_w ** 2))

        if twin == "simple":
            cluster_ids = np.arange(1, n_rows + 1)
            treat = np.array([0] * (n_rows // 2) + [1] * (n_rows - n_rows // 2), dtype=int)
            rng.shuffle(treat)
            y = mu + effect * treat + rng.normal(0.0, total_sd, size=n_rows)
            df = pd.DataFrame({
                "unit_id": [f"U{i:04d}" for i in range(1, n_rows + 1)],
                "cluster_id": [f"C{i:04d}" for i in cluster_ids],
                "treatment": treat,
                "outcome": np.round(y, 3),
            })
            est_icc = 0.0
            treat_varies_within = "N/A (1 row per cluster_id)"
            deff = 1.0
        elif twin == "complex":
            c_idx = np.repeat(np.arange(1, n_clusters + 1), cluster_size)
            c_trt = np.array([0] * (n_clusters // 2) + [1] * (n_clusters - n_clusters // 2), dtype=int)
            rng.shuffle(c_trt)
            treat = c_trt[c_idx - 1]
            u = rng.normal(0.0, sigma_b, size=n_clusters)
            y = mu + effect * treat + u[c_idx - 1] + rng.normal(0.0, sigma_w, size=n_rows)
            df = pd.DataFrame({
                "unit_id": [f"U{i:04d}" for i in range(1, n_rows + 1)],
                "cluster_id": [f"C{i:02d}" for i in c_idx],
                "treatment": treat,
                "outcome": np.round(y, 3),
            })
            resid = y - (y[treat == 0].mean() * (1 - treat) + y[treat == 1].mean() * treat)
            est_icc = _estimate_icc_oneway(resid, df["cluster_id"].values)
            nunique_trt = df.groupby("cluster_id")["treatment"].nunique()
            treat_varies_within = int((nunique_trt > 1).sum())
            deff = 1.0 + (cluster_size - 1) * est_icc
        else:
            raise ValueError(f"Unknown twin: {twin}")

        diag = {
            "n_rows": int(len(df)),
            "n_unique_cluster_id": int(df["cluster_id"].nunique()),
            "rows_per_cluster_id_mean": round(float(df.groupby("cluster_id").size().mean()), 2),
            "clusters_with_mixed_treatment": treat_varies_within,
            "residual_ICC_cluster_id": round(est_icc, 3),
            "estimated_design_effect_DEFF": round(deff, 2),
            "treatment_counts": {"0": int((df["treatment"] == 0).sum()), "1": int((df["treatment"] == 1).sum())},
            "outcome_mean": round(float(df["outcome"].mean()), 3),
            "outcome_sd": round(float(df["outcome"].std(ddof=1)), 3),
        }
        return df, diag

    if factor == "sampling":
        n_rows = int(params.get("n_rows", 1000))
        n_strata = 4
        psus_per_stratum = 10
        pop_shares = np.array([0.40, 0.30, 0.20, 0.10], dtype=float)
        strata_means = np.array(params.get("strata_means", [40.0, 52.0, 68.0, 88.0]), dtype=float)
        sigma_psu = float(params.get("sigma_psu", 6.0))
        sigma_ind = float(params.get("sigma_ind", 10.0))

        if twin == "simple":
            # Simple random sample: uniform probabilities -> weight = 1.0, no PSU clustering
            strata = rng.choice(np.arange(1, n_strata + 1), size=n_rows, p=pop_shares)
            psu = np.arange(1, n_rows + 1)
            weights = np.ones(n_rows, dtype=float)
            y = strata_means[strata - 1] + rng.normal(0.0, np.sqrt(sigma_psu ** 2 + sigma_ind ** 2), size=n_rows)
            df = pd.DataFrame({
                "stratum_id": [f"ST{s}" for s in strata],
                "psu_id": [f"P{p:04d}" for p in psu],
                "sampling_weight": np.round(weights, 3),
                "outcome": np.round(y, 3),
            })
            est_icc = 0.0
            ess_ratio = 1.0
        elif twin == "complex":
            # Oversample high-outcome rare strata (informative unequal weights!) + PSU clustering
            samp_shares = np.array([0.10, 0.20, 0.30, 0.40], dtype=float)
            counts = np.round(n_rows * samp_shares).astype(int)
            counts[-1] = n_rows - int(np.sum(counts[:-1]))
            strata_list, psu_list, w_list, y_list = [], [], [], []
            psu_counter = 1
            # Population total normalized to 10000 so weights average ~10
            pop_total = 10000.0
            for s_idx in range(n_strata):
                n_s = int(counts[s_idx])
                w_s = (pop_total * pop_shares[s_idx]) / n_s
                n_psu_s = psus_per_stratum
                base_per_psu = n_s // n_psu_s
                rem = n_s % n_psu_s
                for p_i in range(n_psu_s):
                    m_p = base_per_psu + (1 if p_i < rem else 0)
                    u_p = rng.normal(0.0, sigma_psu)
                    ys = strata_means[s_idx] + u_p + rng.normal(0.0, sigma_ind, size=m_p)
                    strata_list.extend([s_idx + 1] * m_p)
                    psu_list.extend([psu_counter] * m_p)
                    w_list.extend([w_s] * m_p)
                    y_list.extend(ys.tolist())
                    psu_counter += 1
            perm = rng.permutation(n_rows)
            df = pd.DataFrame({
                "stratum_id": [f"ST{strata_list[i]}" for i in perm],
                "psu_id": [f"P{psu_list[i]:03d}" for i in perm],
                "sampling_weight": np.round(np.array(w_list)[perm], 3),
                "outcome": np.round(np.array(y_list)[perm], 3),
            })
            est_icc = _estimate_icc_oneway(
                (df["outcome"] - df.groupby("stratum_id")["outcome"].transform("mean")).values,
                df["psu_id"].values,
            )
            ess_ratio = _kish_ess_ratio(df["sampling_weight"].values)
        else:
            raise ValueError(f"Unknown twin: {twin}")

        w_arr = df["sampling_weight"].values
        unw_mean = float(df["outcome"].mean())
        wt_mean = float(np.average(df["outcome"].values, weights=w_arr))
        diag = {
            "n_rows": int(len(df)),
            "n_unique_stratum_id": int(df["stratum_id"].nunique()),
            "n_unique_psu_id": int(df["psu_id"].nunique()),
            "rows_per_psu_id_mean": round(float(df.groupby("psu_id").size().mean()), 2),
            "sampling_weight_min": round(float(w_arr.min()), 3),
            "sampling_weight_max": round(float(w_arr.max()), 3),
            "sampling_weight_cv": round(float(np.std(w_arr, ddof=0) / np.mean(w_arr)), 3),
            "kish_ess_over_n": round(ess_ratio, 3),
            "unweighted_outcome_mean": round(unw_mean, 3),
            "weighted_outcome_mean": round(wt_mean, 3),
            "mean_diff_weighted_minus_unweighted": round(wt_mean - unw_mean, 3),
            "within_stratum_psu_ICC": round(est_icc, 3),
        }
        return df, diag

    if factor == "missingness":
        n_rows = int(params.get("n_rows", 600))
        mu = float(params.get("baseline_mean", 50.0))
        slope_x = float(params.get("slope_x", 10.0))
        sigma_e = float(params.get("sigma_eps", 5.0))
        miss_rate_target = float(params.get("miss_rate", 0.30))

        x = rng.normal(0.0, 1.0, size=n_rows)
        y = mu + slope_x * x + rng.normal(0.0, sigma_e, size=n_rows)

        if twin == "simple":
            # MCAR: constant missingness independent of x
            miss_prob = np.full(n_rows, miss_rate_target)
            miss_ind = (rng.random(n_rows) < miss_prob).astype(int)
        elif twin == "complex":
            # MAR: strong dependence on observed baseline covariate x
            logit = -0.95 + 2.4 * x
            miss_prob = 1.0 / (1.0 + np.exp(-logit))
            miss_ind = (rng.random(n_rows) < miss_prob).astype(int)
        else:
            raise ValueError(f"Unknown twin: {twin}")

        y_obs = np.where(miss_ind == 1, np.nan, np.round(y, 3))
        df = pd.DataFrame({
            "baseline_score": np.round(x, 3),
            "outcome": y_obs,
        })
        low_mask = x < np.quantile(x, 0.33)
        high_mask = x > np.quantile(x, 0.67)
        auc_miss = _safe_auc(miss_ind, x)
        smd_miss = _smd(x, miss_ind)
        obs_df = df.dropna()
        corr_xy = float(np.corrcoef(obs_df["baseline_score"], obs_df["outcome"])[0, 1])
        diag = {
            "n_rows": int(n_rows),
            "n_missing_outcome": int(miss_ind.sum()),
            "overall_missing_rate_outcome": round(float(miss_ind.mean()), 3),
            "missing_rate_baseline_score_bottom_tertile": round(float(miss_ind[low_mask].mean()), 3),
            "missing_rate_baseline_score_top_tertile": round(float(miss_ind[high_mask].mean()), 3),
            "SMD_baseline_score_missing_vs_observed": round(smd_miss, 3),
            "AUC_predicting_missingness_from_baseline_score": round(auc_miss, 3),
            "corr_baseline_score_and_observed_outcome": round(corr_xy, 3),
            "observed_outcome_mean": round(float(np.nanmean(y_obs)), 3),
        }
        return df, diag

    if factor == "assignment":
        n_rows = int(params.get("n_rows", 600))
        mu = float(params.get("baseline_mean", 50.0))
        ate = float(params.get("effect", 2.0))
        beta_z = float(params.get("beta_confounder", 8.0))
        sigma_e = float(params.get("sigma_eps", 4.0))

        z = rng.normal(0.0, 1.0, size=n_rows)
        if twin == "simple":
            # Randomized: treatment independent of pre-treatment covariate Z
            treat = rng.binomial(1, 0.5, size=n_rows)
        elif twin == "complex":
            # Observational with strong measured pre-treatment confounder Z (creates bias/reversal!)
            prop_logit = -1.9 * z if ate > 0 else 1.9 * z
            prop = 1.0 / (1.0 + np.exp(-prop_logit))
            treat = rng.binomial(1, prop)
        else:
            raise ValueError(f"Unknown twin: {twin}")

        y = mu + ate * treat + beta_z * z + rng.normal(0.0, sigma_e, size=n_rows)
        df = pd.DataFrame({
            "pretreatment_risk": np.round(z, 3),
            "treatment": treat,
            "outcome": np.round(y, 3),
        })
        smd_z = _smd(z, treat)
        prop_auc = _safe_auc(treat, z)
        crude_diff = float(y[treat == 1].mean() - y[treat == 0].mean())
        # OLS adjusted slope
        X_mat = np.column_stack([np.ones(n_rows), treat, z])
        adj_beta = float(np.linalg.lstsq(X_mat, y, rcond=None)[0][1])
        diag = {
            "n_rows": int(n_rows),
            "treatment_counts": {"0": int((treat == 0).sum()), "1": int((treat == 1).sum())},
            "corr_treatment_and_pretreatment_risk": round(float(np.corrcoef(treat, z)[0, 1]), 3),
            "SMD_pretreatment_risk_treated_vs_control": round(smd_z, 3),
            "propensity_AUC_from_pretreatment_risk": round(prop_auc, 3),
            "corr_pretreatment_risk_and_outcome": round(float(np.corrcoef(z, y)[0, 1]), 3),
            "crude_mean_diff_treated_minus_control": round(crude_diff, 3),
            "adjusted_diff_controlling_pretreatment_risk": round(adj_beta, 3),
        }
        return df, diag

    if factor == "multiplicity":
        n_rows = int(params.get("n_rows", 240))
        mu = float(params.get("baseline_mean", 10.0))
        sigma_e = float(params.get("sigma_eps", 2.0))
        n_outcomes = 1 if twin == "simple" else 20
        treat = np.array([0] * (n_rows // 2) + [1] * (n_rows - n_rows // 2), dtype=int)
        rng.shuffle(treat)
        data: Dict[str, Any] = {"treatment": treat}
        pvals = []
        for j in range(1, n_outcomes + 1):
            # Null endpoints (or 1 slight signal + 19 nulls in exploratory scan)
            eff = 0.0
            yj = mu + eff * treat + rng.normal(0.0, sigma_e, size=n_rows)
            col = "outcome_1" if n_outcomes == 1 else f"outcome_{j:02d}"
            data[col] = np.round(yj, 3)
            _, pv = stats.ttest_ind(yj[treat == 1], yj[treat == 0], equal_var=True)
            pvals.append(float(pv))
        df = pd.DataFrame(data)
        diag = {
            "n_rows": int(n_rows),
            "n_outcome_columns": int(n_outcomes),
            "treatment_counts": {"0": int((treat == 0).sum()), "1": int((treat == 1).sum())},
            "n_tests_implied": int(n_outcomes),
            "n_unadjusted_p_lt_0_05": int(sum(p < 0.05 for p in pvals)),
            "min_unadjusted_p_value": round(float(min(pvals)), 4),
            "theoretical_null_FWER_at_0_05": round(float(1.0 - (1.0 - 0.05) ** n_outcomes), 3),
        }
        return df, diag

    raise ValueError(f"Unknown factor: {factor}")


def remap_columns_and_diagnostics(
    df: pd.DataFrame,
    diag: Dict[str, Any],
    col_map: Dict[str, str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rename columns in DataFrame and replace semantic column tokens in diagnostics."""
    df_new = df.rename(columns=col_map)
    # Sort longer keys first to avoid substring collisions
    items = sorted(col_map.items(), key=lambda kv: len(kv[0]), reverse=True)
    new_diag: Dict[str, Any] = {}
    for k, v in diag.items():
        nk = k
        nv = v
        for old_c, new_c in items:
            nk = nk.replace(old_c, new_c)
            if isinstance(nv, str):
                nv = nv.replace(old_c, new_c)
        new_diag[nk] = nv
    return df_new, new_diag
