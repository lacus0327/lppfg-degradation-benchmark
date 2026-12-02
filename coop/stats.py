# -*- coding: utf-8 -*-
"""
stats.py -- pure-numpy statistics (no scipy / pandas needed).

- wilcoxon_signed(x, y): two-sided Wilcoxon signed-rank test with tie-corrected
  normal approximation and continuity correction; zeros are dropped.
- cliffs_delta(x, y, paired): paired Cliff's delta for matched seeds.
- boot_ci_mean(diff): percentile bootstrap CI of the mean difference.
- holm(p): Holm-Bonferroni adjusted p-values.
"""
import numpy as np


def _rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0     # average rank (1-based)
        i = j + 1
    return ranks


def wilcoxon_signed(x, y):
    """Returns (W_plus, p_two_sided). p = nan when fewer than 6 non-zero differences."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n < 6:
        return float("nan"), float("nan")
    r = _rankdata(np.abs(d))
    w_plus = float(r[d > 0].sum())
    # tie correction
    _, counts = np.unique(np.abs(d), return_counts=True)
    tie_term = float(np.sum(counts ** 3 - counts))
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var <= 0:
        return w_plus, float("nan")
    z = (w_plus - mean - 0.5 * np.sign(w_plus - mean)) / math_sqrt(var)
    p = 2.0 * (1.0 - 0.5 * (1.0 + _erf(abs(z) / math_sqrt(2.0))))
    return w_plus, float(min(1.0, max(0.0, p)))


def math_sqrt(v):
    return float(np.sqrt(v))


def _erf(x):
    # Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-x * x)
    return y


def cliffs_delta(x, y, paired=True):
    """Paired: (#(x>y) - #(x<y)) / n. Unpaired: sign-dominance over all pairs."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if paired:
        s = np.sign(x - y)
        return float(np.mean(s)) if len(s) else float("nan")
    gt = float(np.sum(x[:, None] > y[None, :]))
    lt = float(np.sum(x[:, None] < y[None, :]))
    return (gt - lt) / (len(x) * len(y)) if len(x) and len(y) else float("nan")


def boot_ci_mean(diff, n_boot=5000, seed=0, alpha=0.05):
    d = np.asarray(diff, dtype=float)
    if len(d) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (in input order)."""
    p = np.asarray(pvals, dtype=float)
    m = int(np.sum(~np.isnan(p)))
    order = np.argsort(np.where(np.isnan(p), 2.0, p))
    adj = np.full_like(p, np.nan)
    running = 0.0
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        a = min(1.0, (m - rank) * p[i])
        running = max(running, a)
        adj[i] = running
    return adj


def compare(x, y, seed=0):
    """Paired comparison of x against y (matched seeds)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    d = x - y
    _, p = wilcoxon_signed(x, y)
    lo, hi = boot_ci_mean(d, seed=seed)
    return dict(mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
                diff=float(np.mean(d)), ci_lo=lo, ci_hi=hi, p=p, delta=cliffs_delta(x, y))
