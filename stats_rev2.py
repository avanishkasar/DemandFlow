"""Statistical summaries for revision 2.

* paired differences across replications: mean, t-based 95% CI (t with n-1 df), Wilcoxon signed-rank test,
  and an equivalence test (two one-sided t-tests, TOST) against the smallest effect size of interest DELTA;
* Holm adjustment within each family of tests;
* Clark-West test for nested models (Model A is nested in Model B);
* variance components and cluster-robust intervals when replications share a search history.
"""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DELTA = 0.5   # smallest effect of practical interest: 0.5 MAPE percentage points (about 5% of a 10% MAPE)


def paired(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d)
    m, sd = d.mean(), d.std(ddof=1); se = sd / np.sqrt(n); tq = stats.t.ppf(0.975, n - 1)
    wil = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    p_lo = stats.t.sf((m + DELTA) / se, n - 1)          # H0: mean <= -DELTA
    p_hi = stats.t.cdf((m - DELTA) / se, n - 1)         # H0: mean >= +DELTA
    p_tost = max(p_lo, p_hi)
    p_t = 2 * stats.t.sf(abs(m / se), n - 1)
    lo, hi = m - tq * se, m + tq * se
    return {"n": n, "mean": m, "ci_lo": lo, "ci_hi": hi, "p_t": p_t, "p_wilcoxon": wil,
            "p_tost": p_tost, "equivalent": p_tost < 0.05, "practical": abs(m) >= DELTA,
            "verdict": verdict(lo, hi, p_tost)}


def verdict(lo, hi, p_tost, delta=DELTA):
    """Revision 3: one rule for every comparison B - A (negative = B more accurate), decided by the 95% CI and the
    TOST equivalence test, never by the point estimate alone:
      relevant improvement    whole 95% CI below -delta
      relevant deterioration  whole 95% CI above +delta
      equivalent              TOST rejects |difference| >= delta (alpha 0.05), whatever the sign
      improvement (size uncertain) / deterioration (size uncertain)   CI excludes 0 but crosses the margin
      inconclusive            CI includes 0 and equivalence is not shown."""
    if hi < -delta:
        return "relevant improvement"
    if lo > delta:
        return "relevant deterioration"
    if p_tost < 0.05:
        return "equivalent"
    if hi < 0:
        return "improvement (size uncertain)"
    if lo > 0:
        return "deterioration (size uncertain)"
    return "inconclusive"


def paired_weekly(d, block=4, n_boot=4000, seed=0):
    """Paired weekly loss differences of ONE test period (Olist): mean with a t-interval that uses the
    Harvey-Leybourne-Newbold-corrected variance (h = 1, i.e. the DM test's interval) and a moving-block bootstrap
    interval (blocks of `block` weeks)."""
    d = np.asarray(d, float); n = len(d); m = d.mean()
    se = np.sqrt(np.sum((d - m) ** 2) / n / n) / np.sqrt((n - 1) / n)     # HLN factor for h = 1
    tq = stats.t.ppf(0.975, n - 1)
    rng = np.random.default_rng(seed); nb = int(np.ceil(n / block)); bs = []
    for _ in range(n_boot):
        st = rng.integers(0, n - block + 1, nb)
        bs.append(d[np.concatenate([np.arange(a, a + block) for a in st])[:n]].mean())
    p_lo = stats.t.sf((m + DELTA) / se, n - 1); p_hi = stats.t.cdf((m - DELTA) / se, n - 1)
    return {"n": n, "mean": m, "ci_lo": m - tq * se, "ci_hi": m + tq * se,
            "boot_lo": float(np.quantile(bs, 0.025)), "boot_hi": float(np.quantile(bs, 0.975)),
            "p_tost": max(p_lo, p_hi), "verdict": verdict(m - tq * se, m + tq * se, max(p_lo, p_hi))}


def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def clark_west(pred, a, b):
    """Clark-West (2007) test that the larger model b is more accurate than the nested model a
    (squared error, errors scaled by each category's mean demand, averaged over categories per week)."""
    d = pred.copy(); sc = d.groupby("Category")["y"].transform("mean")
    ea, eb = (d.y - d[a]) / sc, (d.y - d[b]) / sc
    d["f"] = ea ** 2 - (eb ** 2 - ((d[a] - d[b]) / sc) ** 2)
    f = d.groupby("Date")["f"].mean().values
    t = f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))
    return t, stats.t.sf(t, len(f) - 1)


def variance_components(df, value, group):
    """One-way random-effects decomposition: variance between search histories vs within (demand noise)."""
    g = df.groupby(group)[value]
    k = g.ngroups; n = g.size().mean(); grand = df[value].mean()
    msb = (g.size() * (g.mean() - grand) ** 2).sum() / (k - 1)
    msw = ((df[value] - g.transform("mean")) ** 2).sum() / (len(df) - k)
    s2b = max((msb - msw) / n, 0.0)
    means = g.mean()
    se_cluster = means.std(ddof=1) / np.sqrt(k)
    se_naive = df[value].std(ddof=1) / np.sqrt(len(df))
    tq = stats.t.ppf(0.975, k - 1)
    return {"var_between_histories": s2b, "var_within": msw, "share_between": s2b / (s2b + msw) if s2b + msw > 0 else 0,
            "mean": grand, "ci_naive": (grand - 1.96 * se_naive, grand + 1.96 * se_naive),
            "ci_cluster": (grand - tq * se_cluster, grand + tq * se_cluster), "k": k, "n_per": n}
