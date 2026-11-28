"""Keyword relevance analysis (Sections 3.2 and 4.7).

The Google Trends exports supplied for revision 2 are monthly (India: Feb 2023 - Feb 2026; Brazil: Dec 2016 - Sep 2018),
so this analysis is done at monthly frequency.
India: how closely each category-specific keyword follows the generic 'earbuds' index (levels, month-to-month changes,
deviations from the keyword's own month-of-year profile) and in which month each keyword peaks.
Brazil: correlation of month-to-month changes of each keyword with month-to-month changes of real Olist sales.
No repeated downloads were available, so Google Trends sampling noise is not estimated here (Section 4.6 uses a range).
"""
import json
import numpy as np, pandas as pd
import sim, trends_io

out = {}
ind = {k: v for k, v in trends_io.load_folder("data/trends_india").items() if "#" not in k}
eb_w = sim.load_trends("revision-1 file")
ind["earbuds (weekly, revision 1, monthly mean)"] = eb_w.groupby(eb_w.index.to_period("M")).mean().to_timestamp()
common = None
for s in ind.values():
    common = s.index if common is None else common.intersection(s.index)
ref = "earbuds"
M = pd.DataFrame({k: s.loc[common] for k, s in ind.items()})
dev = M - M.groupby(M.index.month).transform("mean")          # deviation from own month-of-year mean
rows = []
for k in M.columns:
    s = M[k]
    pk = {y: s[(s.index >= f"{y}-01-01") & (s.index < f"{y + 1}-01-01")].idxmax().strftime("%b") for y in (2023, 2024, 2025)}
    rows.append({"keyword": k, "months": len(s), "mean": s.mean(), "cv": s.std() / s.mean(),
                 "r_level_vs_earbuds": M[k].corr(M[ref]), "r_change_vs_earbuds": M[k].diff().corr(M[ref].diff()),
                 "r_deviation_vs_earbuds": dev[k].corr(dev[ref]),
                 "share_var_month_of_year": float(1 - dev[k].var() / s.var()),
                 "r_change_vs_usb_cable": M[k].diff().corr(M["usb cable"].diff()),
                 "peak_2023": pk[2023], "peak_2024": pk[2024], "peak_2025": pk[2025]})
rel = pd.DataFrame(rows)
rel.to_csv("outputs/rev2_keyword_relevance_india.csv", index=False)
out["india_months"] = [str(common[0].date()), str(common[-1].date()), len(common)]

# ---- Brazil: keywords vs real Olist sales (monthly)
import olist
br = {k: v for k, v in trends_io.load_folder("data/trends_brazil").items() if "#" not in k}
s = olist.weekly_sales()
s["m"] = s.Date.dt.to_period("M")
s = s[(s.Date >= "2017-02-01") & (s.Date < "2018-08-01")]
ms = s.groupby(["m", "Category"]).Units_Sold.sum().unstack()
rows = []
for k, g in br.items():
    g = pd.Series(g.values, index=g.index.to_period("M")).reindex(ms.index)
    for c in ms.columns:
        rows.append({"keyword": k, "category": c,
                     "r_change_lag0": float(ms[c].diff().corr(g.diff())),
                     "r_change_lag1": float(ms[c].diff().corr(g.diff().shift(1))),
                     "r_level": float(ms[c].corr(g))})
pd.DataFrame(rows).to_csv("outputs/rev2_keyword_relevance_brazil.csv", index=False)
out["brazil_months"] = [str(ms.index[0]), str(ms.index[-1]), len(ms)]
out["sampling_noise_rel_sd"] = {}
json.dump(out, open("outputs/rev2_keyword_noise.json", "w"), indent=1)
print(rel.round(2).to_string())
print(pd.DataFrame(rows).pivot(index="keyword", columns="category", values="r_change_lag0").round(2))
print(pd.DataFrame(rows).pivot(index="keyword", columns="category", values="r_change_lag1").round(2)); print(out)
