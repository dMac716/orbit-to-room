# Excerpted from the study's research code. Holm functions only.
#   source: tools/models/stats_protocol.py (commit 4d60407c, sha256 817ca6cc0522d976d9e5788fc4917845be3ec9ecd2c579a9662d18d5ff3f97b3)
# All rights reserved; see ../LICENSE.
"""Holm step-down correction over a family of comparisons."""
import math

import numpy as np

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def two_sided_p(draws):
    """Two-sided bootstrap p of 'the difference is 0': 2 * min(P(d <= 0), P(d >= 0)) with the add-one correction, capped at 1. Smallest value 2 / (B + 1)."""
    d = np.asarray(draws, float)
    b = len(d)
    return float(min(1.0, 2.0 * min((np.sum(d <= 0) + 1.0) / (b + 1.0), (np.sum(d >= 0) + 1.0) / (b + 1.0))))


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _t_interval(d):
    """Rough 95% t interval of the mean per-seed delta (informational; None below 3 seeds). A mean of a handful of seeds is a weak estimate and this interval says so by being wide."""
    n = len(d)
    if n < 3: return None
    df = n - 1
    t = T975.get(df) or T975[max(k for k in T975 if k <= df)] if df <= 30 else 1.96
    m, se = float(np.mean(d)), float(np.std(d, ddof=1)) / math.sqrt(n)
    return [round(m - t * se, 4), round(m + t * se, 4)]


def holm(pvalues=None, intervals=None, alpha=0.05, level=0.95, n_boot=None):
    """Holm step-down over a family. `pvalues`: dict name -> p, or a list. Adjusted p = cumulative max of (m - k + 1) * p_(k), capped at 1; reject iff adjusted p <= alpha. A NaN p counts in m and is never rejected.
    `intervals`: dict name -> (lo, hi) at confidence `level`. A bare interval cannot be Holm-adjusted: with m == 1 it rejects iff it excludes 0 and level >= 1 - alpha; with m > 1 the decision is None
    (undetermined) unless the intervals were already built at level >= 1 - alpha/m (Bonferroni widening), when those that exclude 0 reject (sufficient, and Holm may reject more: the rest stay None).
    For bootstrap draws use holm_from_draws. `n_boot` (draws behind the p-values) only adds the warning that alpha/m is below what that many draws can resolve."""
    if (pvalues is None) == (intervals is None):
        raise ValueError("give exactly one of pvalues or intervals")
    warnings = []
    if pvalues is not None:
        items = list(pvalues.items()) if isinstance(pvalues, dict) else list(enumerate(pvalues))
        m = len(items)
        if m == 0: raise ValueError("empty family")
        for k, p in items:
            if _finite(p) and not 0.0 <= float(p) <= 1.0: raise ValueError(f"p-value {p!r} for {k!r} is outside [0, 1]")
        key = lambda kp: (float(kp[1]) if _finite(kp[1]) else 2.0)
        order = sorted(items, key=key)                                   # stable: ties keep the caller's order
        res, run = {}, 0.0
        for i, (k, p) in enumerate(order):
            if _finite(p):
                run = max(run, min(1.0, (m - i) * float(p)))
                adj = run
            else:
                adj = 1.0
            res[k] = {"p": float(p) if _finite(p) else None, "adjusted_p": round(adj, 6), "threshold": alpha / (m - i), "reject": bool(_finite(p) and adj <= alpha)}
        if n_boot and 2.0 / (n_boot + 1) > alpha / m: warnings.append(f"alpha/m = {alpha / m:.4f} is below what {n_boot} bootstrap draws can resolve (smallest two-sided p is {2.0 / (n_boot + 1):.4f}): use more draws")
        return {"method": "holm", "alpha": alpha, "m": m, "order": [k for k, _ in order], "results": res, "warnings": warnings}
    m = len(intervals)
    if m == 0: raise ValueError("empty family")
    res = {}
    for k, (lo, hi) in intervals.items():
        excl = bool(lo > 0 or hi < 0)
        if m == 1: dec = excl if level >= 1 - alpha else None
        elif level >= 1 - alpha / m: dec = True if excl else None
        else: dec = None
        res[k] = {"interval": [float(lo), float(hi)], "excludes_zero": excl, "reject": dec}
    if m > 1 and level < 1 - alpha / m: warnings.append(f"{m} intervals at level {level}: Holm cannot be applied to bare intervals (needs level >= {1 - alpha / m:.4f} or p-values); decisions are undetermined (None)")
    return {"method": "holm_from_intervals", "alpha": alpha, "m": m, "level": level, "results": res, "warnings": warnings}


def holm_from_draws(draws_by_name, alpha=0.05):
    """Holm over bootstrap delta draws (dict name -> draws; the SAME resamples for every member is the repo's convention). Adds each member's Bonferroni interval at 1 - alpha/m (conservative)."""
    ps = {k: two_sided_p(v) for k, v in draws_by_name.items()}
    nb = min(len(v) for v in draws_by_name.values())
    out = holm(pvalues=ps, alpha=alpha, n_boot=nb)
    m = out["m"]
    for k, v in draws_by_name.items():
        lo, hi = np.percentile(np.asarray(v, float), [50 * alpha / m, 100 - 50 * alpha / m])
        out["results"][k]["bonferroni_interval"] = [round(float(lo), 4), round(float(hi), 4)]
    return out
