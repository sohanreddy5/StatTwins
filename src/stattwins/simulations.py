"""Monte Carlo simulation validation for all 6 StatTwins design factors.

Proves empirically (using ``n_datasets=2000`` independent realizations per sweep
point) that:
1. Ignoring the complex twin causes severe Type I error inflation, CI coverage
   collapse, estimation bias, power loss, or FWER explosion.
2. Applying the appropriate statistical fix restores nominal error/coverage.
3. On the simple twin, the naive method is already unbiased and well-calibrated,
   and over-correcting incurs needless variance/power penalties.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def _simulate_pairing(n_datasets: int, alpha: float, rng: np.random.Generator) -> Dict[str, Any]:
    """Compare unpaired vs paired t-test across within-subject correlation rho."""
    n_pairs = 60
    sigma_tot = 10.0
    sweep = []
    for rho in [0.0, 0.3, 0.6, 0.8]:
        sigma_u = sigma_tot * np.sqrt(rho)
        sigma_e = sigma_tot * np.sqrt(1.0 - rho)
        # Null (effect=0) for Type I / coverage; alt (effect=3.0) for power
        z_crit_unp = stats.t.ppf(1 - alpha / 2, df=2 * n_pairs - 2)
        z_crit_pair = stats.t.ppf(1 - alpha / 2, df=n_pairs - 1)

        # Null vectorized
        u = rng.normal(0.0, sigma_u, size=(n_datasets, n_pairs))
        y0 = u + rng.normal(0.0, sigma_e, size=(n_datasets, n_pairs))
        y1 = u + rng.normal(0.0, sigma_e, size=(n_datasets, n_pairs))
        diff_mean = y1.mean(axis=1) - y0.mean(axis=1)

        se_unp = np.sqrt((y0.var(axis=1, ddof=1) + y1.var(axis=1, ddof=1)) / n_pairs)
        se_pair = (y1 - y0).std(axis=1, ddof=1) / np.sqrt(n_pairs)
        t1_unp = np.mean(np.abs(diff_mean / se_unp) > z_crit_unp)
        t1_pair = np.mean(np.abs(diff_mean / se_pair) > z_crit_pair)
        cov_unp = np.mean(np.abs(diff_mean) <= z_crit_unp * se_unp)
        cov_pair = np.mean(np.abs(diff_mean) <= z_crit_pair * se_pair)

        # Alternative (effect = 3.0)
        y1_alt = y1 + 3.0
        d_alt = y1_alt.mean(axis=1) - y0.mean(axis=1)
        se_unp_a = np.sqrt((y0.var(axis=1, ddof=1) + y1_alt.var(axis=1, ddof=1)) / n_pairs)
        se_pair_a = (y1_alt - y0).std(axis=1, ddof=1) / np.sqrt(n_pairs)
        pow_unp = np.mean(np.abs(d_alt / se_unp_a) > z_crit_unp)
        pow_pair = np.mean(np.abs(d_alt / se_pair_a) > z_crit_pair)
        ci_w_unp = float(np.mean(2 * z_crit_unp * se_unp_a))
        ci_w_pair = float(np.mean(2 * z_crit_pair * se_pair_a))

        sweep.append({
            "rho": rho,
            "is_complex": rho > 0,
            "naive_type1": round(float(t1_unp), 4),
            "correct_type1": round(float(t1_pair), 4),
            "naive_ci_coverage": round(float(cov_unp), 4),
            "correct_ci_coverage": round(float(cov_pair), 4),
            "naive_power_at_3": round(float(pow_unp), 4),
            "correct_power_at_3": round(float(pow_pair), 4),
            "naive_mean_ci_width": round(ci_w_unp, 3),
            "correct_mean_ci_width": round(ci_w_pair, 3),
        })
    return {"factor": "pairing", "n_datasets": n_datasets, "param_name": "within_subject_rho", "sweep": sweep}


def _simulate_clustering(n_datasets: int, alpha: float, rng: np.random.Generator) -> Dict[str, Any]:
    """Compare naive unit-level OLS vs cluster-level t-test across ICC."""
    n_clusters = 20
    m = 20
    sigma_tot = 10.0
    sweep = []
    t_unit = stats.t.ppf(1 - alpha / 2, df=n_clusters * m - 2)
    t_cl = stats.t.ppf(1 - alpha / 2, df=n_clusters - 2)

    for icc in [0.0, 0.05, 0.15, 0.25]:
        sigma_b = sigma_tot * np.sqrt(icc)
        sigma_w = sigma_tot * np.sqrt(1.0 - icc)
        half = n_clusters // 2

        # Null effect=0, cluster-level treatment (first half control, second half treated)
        u = rng.normal(0.0, sigma_b, size=(n_datasets, n_clusters, 1))
        e = rng.normal(0.0, sigma_w, size=(n_datasets, n_clusters, m))
        y = u + e
        y0 = y[:, :half, :].reshape(n_datasets, -1)
        y1 = y[:, half:, :].reshape(n_datasets, -1)
        diff = y1.mean(axis=1) - y0.mean(axis=1)

        # Naive unit-level SE
        n0 = half * m
        sp2 = ((n0 - 1) * y0.var(axis=1, ddof=1) + (n0 - 1) * y1.var(axis=1, ddof=1)) / (2 * n0 - 2)
        se_naive = np.sqrt(sp2 * (2.0 / n0))

        # Exact cluster-level summary t-test (df = G - 2)
        cm0 = y[:, :half, :].mean(axis=2)
        cm1 = y[:, half:, :].mean(axis=2)
        sp_c2 = ((half - 1) * cm0.var(axis=1, ddof=1) + (half - 1) * cm1.var(axis=1, ddof=1)) / (n_clusters - 2)
        se_cl = np.sqrt(sp_c2 * (2.0 / half))

        t1_naive = np.mean(np.abs(diff / se_naive) > t_unit)
        t1_cl = np.mean(np.abs(diff / se_cl) > t_cl)
        cov_naive = np.mean(np.abs(diff) <= t_unit * se_naive)
        cov_cl = np.mean(np.abs(diff) <= t_cl * se_cl)

        # Power at effect = 4.0
        y1a = y1 + 4.0
        cm1a = cm1 + 4.0
        da = y1a.mean(axis=1) - y0.mean(axis=1)
        sp_ca2 = ((half - 1) * cm0.var(axis=1, ddof=1) + (half - 1) * cm1a.var(axis=1, ddof=1)) / (n_clusters - 2)
        se_cla = np.sqrt(sp_ca2 * (2.0 / half))
        sp_na2 = ((n0 - 1) * y0.var(axis=1, ddof=1) + (n0 - 1) * y1a.var(axis=1, ddof=1)) / (2 * n0 - 2)
        se_na = np.sqrt(sp_na2 * (2.0 / n0))

        sweep.append({
            "icc": icc,
            "deff": round(float(1.0 + (m - 1) * icc), 2),
            "is_complex": icc > 0,
            "naive_type1": round(float(t1_naive), 4),
            "correct_type1": round(float(t1_cl), 4),
            "naive_ci_coverage": round(float(cov_naive), 4),
            "correct_ci_coverage": round(float(cov_cl), 4),
            "naive_mean_se": round(float(np.mean(se_naive)), 3),
            "correct_mean_se": round(float(np.mean(se_cl)), 3),
            "correct_power_at_4": round(float(np.mean(np.abs(da / se_cla) > t_cl)), 4),
            "overcorr_power_loss_if_icc0": round(float(np.mean(np.abs(da / se_na) > t_unit) - np.mean(np.abs(da / se_cla) > t_cl)), 4) if icc == 0.0 else 0.0,
        })
    return {"factor": "clustering", "n_datasets": n_datasets, "param_name": "icc", "sweep": sweep}


def _simulate_sampling(n_datasets: int, alpha: float, rng: np.random.Generator) -> Dict[str, Any]:
    """Compare unweighted mean/SE vs design-based stratified PSU Hajek estimator."""
    n_rows = 1000
    pop_shares = np.array([0.40, 0.30, 0.20, 0.10], dtype=float)
    strata_means = np.array([40.0, 52.0, 68.0, 88.0], dtype=float)
    true_mean = float(np.sum(pop_shares * strata_means))  # 54.0
    sigma_psu = 6.0
    sigma_ind = 10.0
    z_crit = stats.norm.ppf(1 - alpha / 2)
    psus_per_stratum = 10
    sweep = []

    # Sweep oversampling strength lambda: 0.0 = proportional SRS, 1.0 = strongly skewed [0.1,0.2,0.3,0.4]
    target_skew = np.array([0.10, 0.20, 0.30, 0.40], dtype=float)
    for lam in [0.0, 0.35, 0.70, 1.0]:
        samp_shares = (1.0 - lam) * pop_shares + lam * target_skew
        counts = np.round(n_rows * samp_shares).astype(int)
        counts[-1] = n_rows - int(np.sum(counts[:-1]))

        unw_ests = np.empty(n_datasets)
        unw_ses = np.empty(n_datasets)
        w_ests = np.empty(n_datasets)
        w_ses = np.empty(n_datasets)
        w_naive_ses = np.empty(n_datasets)  # weighted point est, ignoring PSU clustering

        for b in range(n_datasets):
            if lam == 0.0:
                # True Simple Random Sample: stratum drawn randomly with pop_shares
                st = rng.choice(4, size=n_rows, p=pop_shares)
                ya = strata_means[st] + rng.normal(0.0, np.sqrt(sigma_psu ** 2 + sigma_ind ** 2), size=n_rows)
                wa = np.ones(n_rows, dtype=float)
                unw_ests[b] = ya.mean()
                unw_ses[b] = ya.std(ddof=1) / np.sqrt(n_rows)
                w_ests[b] = ya.mean()
                w_ses[b] = unw_ses[b]
                w_naive_ses[b] = unw_ses[b]
            else:
                y_all = []
                w_all = []
                var_strat_psu = 0.0
                for s in range(4):
                    n_s = int(counts[s])
                    w_s = (10000.0 * pop_shares[s]) / n_s
                    base = n_s // psus_per_stratum
                    rem = n_s % psus_per_stratum
                    psu_means = []
                    psu_ys = []
                    for p_i in range(psus_per_stratum):
                        mp = base + (1 if p_i < rem else 0)
                        up = rng.normal(0.0, sigma_psu)
                        yp = strata_means[s] + up + rng.normal(0.0, sigma_ind, size=mp)
                        psu_ys.append(yp)
                        psu_means.append(yp.mean())
                    ys = np.concatenate(psu_ys)
                    y_all.append(ys)
                    w_all.append(np.full(n_s, w_s))
                    var_strat_psu += (pop_shares[s] ** 2) * (np.var(psu_means, ddof=1) / psus_per_stratum)
                ya = np.concatenate(y_all)
                wa = np.concatenate(w_all)
                unw_ests[b] = ya.mean()
                unw_ses[b] = ya.std(ddof=1) / np.sqrt(n_rows)
                w_ests[b] = np.average(ya, weights=wa)
                # Design-based stratified cluster SE (exact for equal-size PSUs per stratum)
                w_ses[b] = np.sqrt(var_strat_psu)
                # Naive weighted SE ignoring PSU clustering
                w_norm = wa / wa.sum()
                w_naive_ses[b] = np.sqrt(np.sum((w_norm ** 2) * (ya - w_ests[b]) ** 2))

        t_df = 4 * (psus_per_stratum - 1) if lam > 0 else n_rows - 1
        tc = stats.t.ppf(1 - alpha / 2, df=t_df)
        unw_cov = np.mean(np.abs(unw_ests - true_mean) <= z_crit * unw_ses)
        w_cov = np.mean(np.abs(w_ests - true_mean) <= tc * w_ses)
        wn_cov = np.mean(np.abs(w_ests - true_mean) <= z_crit * w_naive_ses)
        weights_ref = np.concatenate([np.full(int(counts[s]), pop_shares[s] / counts[s]) for s in range(4)])
        w_cv = float(np.std(weights_ref) / np.mean(weights_ref))

        sweep.append({
            "oversample_strength": lam,
            "weight_cv": round(w_cv, 3),
            "is_complex": lam > 0,
            "true_mean": round(true_mean, 3),
            "naive_bias": round(float(np.mean(unw_ests - true_mean)), 3),
            "correct_bias": round(float(np.mean(w_ests - true_mean)), 3),
            "naive_rmse": round(float(np.sqrt(np.mean((unw_ests - true_mean) ** 2))), 3),
            "correct_rmse": round(float(np.sqrt(np.mean((w_ests - true_mean) ** 2))), 3),
            "naive_ci_coverage": round(float(unw_cov), 4),
            "weighted_no_psu_ci_coverage": round(float(wn_cov), 4),
            "correct_ci_coverage": round(float(w_cov), 4),
        })
    return {"factor": "sampling", "n_datasets": n_datasets, "param_name": "oversample_strength", "sweep": sweep}


def _simulate_missingness(n_datasets: int, alpha: float, rng: np.random.Generator) -> Dict[str, Any]:
    """Compare complete-case mean vs regression imputation (g-formula / MAR recovery)."""
    n_rows = 600
    mu = 50.0
    slope_x = 10.0
    sigma_e = 5.0
    z_crit = stats.norm.ppf(1 - alpha / 2)
    sweep = []

    for gamma_x in [0.0, 0.8, 1.6, 2.4]:
        cc_ests = np.empty(n_datasets)
        cc_ses = np.empty(n_datasets)
        imp_ests = np.empty(n_datasets)
        imp_ses = np.empty(n_datasets)
        for b in range(n_datasets):
            x = rng.normal(0.0, 1.0, size=n_rows)
            y = mu + slope_x * x + rng.normal(0.0, sigma_e, size=n_rows)
            logit = -0.85 + gamma_x * x
            p_miss = 1.0 / (1.0 + np.exp(-logit))
            obs = rng.random(n_rows) >= p_miss
            y_obs = y[obs]
            x_obs = x[obs]
            n_obs = int(obs.sum())
            cc_ests[b] = y_obs.mean()
            cc_ses[b] = y_obs.std(ddof=1) / np.sqrt(n_obs)

            # Parametric regression imputation / g-formula with analytic variance
            X_obs = np.column_stack([np.ones(n_obs), x_obs])
            beta, *_ = np.linalg.lstsq(X_obs, y_obs, rcond=None)
            resid = y_obs - X_obs @ beta
            s2 = float(np.sum(resid ** 2) / max(n_obs - 2, 1))
            y_hat_all = beta[0] + beta[1] * x
            imp_ests[b] = float(np.mean(y_hat_all))
            # Delta-method / Rubin variance: Var(mean(x_all)*beta) + beta1^2*Var(x_all)/n
            xbar = float(np.mean(x))
            c = np.array([1.0, xbar])
            cov_b = s2 * np.linalg.inv(X_obs.T @ X_obs)
            var_est = float(c @ cov_b @ c + (beta[1] ** 2) * (np.var(x, ddof=1) / n_rows))
            imp_ses[b] = np.sqrt(max(var_est, 1e-12))

        sweep.append({
            "mar_slope_gamma": gamma_x,
            "is_complex": gamma_x > 0,
            "true_mean": mu,
            "naive_bias": round(float(np.mean(cc_ests - mu)), 3),
            "correct_bias": round(float(np.mean(imp_ests - mu)), 3),
            "naive_rmse": round(float(np.sqrt(np.mean((cc_ests - mu) ** 2))), 3),
            "correct_rmse": round(float(np.sqrt(np.mean((imp_ests - mu) ** 2))), 3),
            "naive_ci_coverage": round(float(np.mean(np.abs(cc_ests - mu) <= z_crit * cc_ses)), 4),
            "correct_ci_coverage": round(float(np.mean(np.abs(imp_ests - mu) <= z_crit * imp_ses)), 4),
        })
    return {"factor": "missingness", "n_datasets": n_datasets, "param_name": "mar_slope_gamma", "sweep": sweep}


def _simulate_assignment(n_datasets: int, alpha: float, rng: np.random.Generator) -> Dict[str, Any]:
    """Compare crude diff-in-means vs confounder-adjusted OLS."""
    n_rows = 600
    ate = 2.0
    beta_z = 8.0
    sigma_e = 4.0
    t_crude = stats.t.ppf(1 - alpha / 2, df=n_rows - 2)
    t_adj = stats.t.ppf(1 - alpha / 2, df=n_rows - 3)
    sweep = []

    for gamma_z in [0.0, -0.5, -1.2, -1.9]:
        crude_ests = np.empty(n_datasets)
        crude_ses = np.empty(n_datasets)
        adj_ests = np.empty(n_datasets)
        adj_ses = np.empty(n_datasets)
        for b in range(n_datasets):
            z = rng.normal(0.0, 1.0, size=n_rows)
            p = 1.0 / (1.0 + np.exp(-gamma_z * z))
            t = rng.binomial(1, p).astype(float)
            y = 50.0 + ate * t + beta_z * z + rng.normal(0.0, sigma_e, size=n_rows)
            y0, y1 = y[t == 0], y[t == 1]
            crude_ests[b] = y1.mean() - y0.mean()
            crude_ses[b] = np.sqrt(y0.var(ddof=1) / len(y0) + y1.var(ddof=1) / len(y1))

            X = np.column_stack([np.ones(n_rows), t, z])
            xtx_inv = np.linalg.inv(X.T @ X)
            beta = xtx_inv @ (X.T @ y)
            s2 = float(np.sum((y - X @ beta) ** 2) / (n_rows - 3))
            adj_ests[b] = beta[1]
            adj_ses[b] = np.sqrt(s2 * xtx_inv[1, 1])

        sweep.append({
            "confounding_gamma": gamma_z,
            "is_complex": gamma_z != 0.0,
            "true_ate": ate,
            "naive_bias": round(float(np.mean(crude_ests - ate)), 3),
            "correct_bias": round(float(np.mean(adj_ests - ate)), 3),
            "naive_sign_reversal_rate": round(float(np.mean(crude_ests < 0)), 4),
            "naive_ci_coverage": round(float(np.mean(np.abs(crude_ests - ate) <= t_crude * crude_ses)), 4),
            "correct_ci_coverage": round(float(np.mean(np.abs(adj_ests - ate) <= t_adj * adj_ses)), 4),
        })
    return {"factor": "assignment", "n_datasets": n_datasets, "param_name": "confounding_gamma", "sweep": sweep}


def _simulate_multiplicity(n_datasets: int, alpha: float, rng: np.random.Generator) -> Dict[str, Any]:
    """Compare unadjusted p<0.05 vs Holm-Bonferroni & BH-FDR across k outcomes."""
    n_rows = 240
    half = n_rows // 2
    sweep = []

    for k in [1, 5, 10, 20]:
        # Global null: all k outcomes have true effect 0 -> FWER = P(any rejection)
        x0 = rng.normal(0.0, 2.0, size=(n_datasets, k, half))
        x1 = rng.normal(0.0, 2.0, size=(n_datasets, k, half))
        diff = x1.mean(axis=2) - x0.mean(axis=2)
        sp2 = 0.5 * (x0.var(axis=2, ddof=1) + x1.var(axis=2, ddof=1))
        se = np.sqrt(2.0 * sp2 / half)
        tvals = np.abs(diff / se)
        pvals = 2.0 * (1.0 - stats.t.cdf(tvals, df=n_rows - 2))

        naive_fwer = np.mean(np.any(pvals < alpha, axis=1))
        p_sorted = np.sort(pvals, axis=1)
        holm_thresholds = alpha / np.arange(k, 0, -1)[None, :]
        holm_fwer = np.mean(np.any(p_sorted <= holm_thresholds, axis=1))
        bh_thresholds = alpha * np.arange(1, k + 1)[None, :] / k
        bh_fdr_null = np.mean(np.any(p_sorted <= bh_thresholds, axis=1))

        # Power when 1 outcome has true effect = 0.75 (Cohen's d = 0.375)
        x1_alt = x1.copy()
        x1_alt[:, 0, :] += 0.75
        d_a = x1_alt.mean(axis=2) - x0.mean(axis=2)
        sp2_a = 0.5 * (x0.var(axis=2, ddof=1) + x1_alt.var(axis=2, ddof=1))
        t_a = np.abs(d_a / np.sqrt(2.0 * sp2_a / half))
        p_a = 2.0 * (1.0 - stats.t.cdf(t_a, df=n_rows - 2))
        naive_pow = np.mean(p_a[:, 0] < alpha)
        bonf_pow = np.mean(p_a[:, 0] < (alpha / k))

        sweep.append({
            "n_outcomes_k": k,
            "is_complex": k > 1,
            "naive_fwer_null": round(float(naive_fwer), 4),
            "holm_fwer_null": round(float(holm_fwer), 4),
            "bh_fwer_null": round(float(bh_fdr_null), 4),
            "naive_power_d0375": round(float(naive_pow), 4),
            "bonferroni_power_d0375": round(float(bonf_pow), 4),
            "theoretical_naive_fwer": round(float(1.0 - (1.0 - alpha) ** k), 4),
        })
    return {"factor": "multiplicity", "n_datasets": n_datasets, "param_name": "n_outcomes_k", "sweep": sweep}


def run_all_simulations(n_datasets: int = 2000, alpha: float = 0.05, seed: int = 20270101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "n_datasets": n_datasets,
        "alpha": alpha,
        "seed": seed,
        "factors": {
            "pairing": _simulate_pairing(n_datasets, alpha, rng),
            "clustering": _simulate_clustering(n_datasets, alpha, rng),
            "sampling": _simulate_sampling(n_datasets, alpha, rng),
            "missingness": _simulate_missingness(n_datasets, alpha, rng),
            "assignment": _simulate_assignment(n_datasets, alpha, rng),
            "multiplicity": _simulate_multiplicity(n_datasets, alpha, rng),
        },
    }
