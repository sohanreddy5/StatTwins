"""Statistical inference helpers: cluster bootstrap CIs, paired permutation tests, Holm, kappa."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` percentile bootstrap CI."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean_val = float(arr.mean())
    if len(arr) == 1:
        return (mean_val, mean_val, mean_val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (mean_val, lo, hi)


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired sign-flip permutation test on ``d = a - b``."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    d = x[mask] - y[mask]
    n = len(d)
    if n == 0:
        return {"mean_diff": float("nan"), "p_value": 1.0, "n": 0}
    obs = float(d.mean())
    if np.allclose(d, 0.0):
        return {"mean_diff": 0.0, "p_value": 1.0, "n": int(n)}
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1.0) / (n_perm + 1.0))
    return {"mean_diff": obs, "p_value": p_val, "n": int(n)}


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def cohen_kappa(y1: Sequence[int], y2: Sequence[int]) -> float:
    """Compute binary Cohen's kappa safely."""
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    if len(a) == 0:
        return float("nan")
    po = float(np.mean(a == b))
    p1 = float(np.mean(a == 1))
    p2 = float(np.mean(b == 1))
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))
