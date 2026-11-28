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
    return {"n": n, "mean": m, "ci_lo": m - tq * se, "ci_hi": m + tq * se, "p_t": p_t, "p_wilcoxon": wil,
            "p_tost": p_tost, "equivalent": p_tost < 0.05, "practical": abs(m) >= DELTA}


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
