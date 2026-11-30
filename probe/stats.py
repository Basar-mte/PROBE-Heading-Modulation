"""Statistical protocol for paired policy comparisons.

All policies are evaluated on the same episodes (identical wind, floor, path and
noise draws), so comparisons are paired per episode. For learned policies,
several training seeds are evaluated on the same episodes; uncertainty then has
two sources (training seed and episode) and is estimated with a two-level
bootstrap that resamples seeds and, independently, episodes.

Functions
  paired_summary(a, b)            difference b - a: mean, bootstrap CI, relative change,
                                  paired effect size d_z, sign-flip permutation p, Wilcoxon p, MDE
  hierarchical_diff(A, b)         seeds x episodes matrix A against a single policy b
  holm(pvals)                     Holm-Bonferroni adjusted p-values
  iqm(x)                          interquartile mean (Agarwal et al. 2021)
"""
import numpy as np
from scipy import stats as sps


def bootstrap_ci(x, n_boot=10000, alpha=0.05, rng=None, stat=np.mean):
    rng = np.random.default_rng(0) if rng is None else rng
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = stat(x[idx], axis=1)
    return float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def signflip_p(d, n_perm=20000, rng=None):
    """Two-sided sign-flip permutation test of mean(d) = 0 for paired differences."""
    rng = np.random.default_rng(1) if rng is None else rng
    d = np.asarray(d, float)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d[None, :]).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-15)) / (n_perm + 1))


def mde(d, alpha=0.05, power=0.8):
    """Minimal detectable mean difference for a paired two-sided test (normal approximation)."""
    d = np.asarray(d, float)
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return float(z * d.std(ddof=1) / np.sqrt(len(d)))


def paired_summary(a, b, n_boot=10000):
    """Compare policy b against reference a on the same episodes (difference b - a)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    d = b - a
    lo, hi = bootstrap_ci(d, n_boot)
    sd = d.std(ddof=1)
    try:
        w_p = float(sps.wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        w_p = 1.0
    return dict(n=int(n), ref_mean=float(a.mean()), mean=float(b.mean()), diff=float(d.mean()), ci=(lo, hi),
                rel=float(100 * d.mean() / a.mean()) if a.mean() != 0 else float("nan"),
                rel_ci=(float(100 * lo / a.mean()), float(100 * hi / a.mean())) if a.mean() != 0 else (float("nan"),) * 2,
                dz=float(d.mean() / sd) if sd > 0 else float("nan"), p_perm=signflip_p(d), p_wilcoxon=w_p, mde=mde(d))


def hierarchical_diff(A, b, n_boot=10000, rng=None):
    """A: (S, E) metric of S training seeds on E shared episodes; b: (E,) reference policy.
    Returns the seed-averaged mean difference and a two-level bootstrap CI (seeds and episodes
    resampled independently), the between-seed SD of the per-seed mean, and a permutation p-value
    on the seed-averaged per-episode differences."""
    rng = np.random.default_rng(2) if rng is None else rng
    A = np.asarray(A, float); b = np.asarray(b, float)
    E = min(A.shape[1], len(b)); A, b = A[:, :E], b[:E]
    D = A - b[None, :]                                 # (S, E)
    S = D.shape[0]
    bs = np.empty(n_boot)
    for i in range(n_boot):
        si = rng.integers(0, S, S)
        ei = rng.integers(0, E, E)
        bs[i] = D[np.ix_(si, ei)].mean()
    seed_means = D.mean(axis=1)
    return dict(S=int(S), E=int(E), diff=float(D.mean()), ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
                rel=float(100 * D.mean() / b.mean()), seed_means=seed_means.tolist(), seed_sd=float(seed_means.std(ddof=1)) if S > 1 else 0.0,
                p_perm=signflip_p(D.mean(axis=0)), mean=float(A.mean()), ref_mean=float(b.mean()))


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def iqm(x):
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean())


def nees_bounds(dof, n_runs, alpha=0.05):
    """Two-sided (1 - alpha) acceptance interval for the average NEES over n_runs
    independent runs of a dof-dimensional state (Bar-Shalom, Li and Kirubarajan)."""
    lo = sps.chi2.ppf(alpha / 2, dof * n_runs) / n_runs
    hi = sps.chi2.ppf(1 - alpha / 2, dof * n_runs) / n_runs
    return float(lo), float(hi)
