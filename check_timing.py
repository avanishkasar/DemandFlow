"""Temporal-validity check of every search input (revision 3, Reviewer 1 points 1-2).

1. Perturbation test: for every forecast week t of the test year, all search values from week t onwards are replaced
   by random numbers, the model inputs are rebuilt, and the search inputs of week t must be unchanged.
   Done for (a) the weekly Google Trends series and (b) the model-visible version of a monthly-only keyword
   (last complete month), where all MONTHLY values not complete before week t are perturbed instead.
2. Timing table: for each search input, the latest calendar date that its value depends on, relative to the start of
   the forecast week (largest over all rows).
3. Rescaling: Google Trends scales each export to a maximum of 100 over the whole window. Multiplying the search
   series by a constant must leave the forecasts of ridge regression (standardised on the training data) and XGBoost
   unchanged.
Writes outputs/check_timing.json and outputs/table_input_timing.csv.
"""
import json
import numpy as np, pandas as pd
import sim, sim2, trends_io, pipeline as P

rng = np.random.default_rng(0)
GT = ["GT_lag1", "GT_lag2", "GT_lag3", "GT_lag4", "GT_momentum", "GT_acceleration"]
res = {}

sales, g = sim2.simulate2(seed=1, beta=0.2)
df0 = P.build_features(sales, g)
weeks = np.sort(df0.Date.unique())[-52:]
bad = 0
for t in weeks:
    g2 = g.copy(); g2[g2.index >= t] = rng.uniform(0, 100, (g2.index >= t).sum())
    d2 = P.build_features(sales, g2)
    a = df0[df0.Date == t][GT].values; b = d2[d2.Date == t][GT].values
    bad += int(not np.allclose(a, b))
res["weekly_perturbation_weeks_tested"] = len(weeks); res["weekly_perturbation_failures"] = bad

m = trends_io.load_folder("data/trends_india")["wifi adapter"]
view = trends_io.monthly_to_weekly(m, g.index, "exante")
dfm = P.build_features(sales, view)
bad = 0
for t in weeks:
    m2 = m.copy()
    incomplete = (m2.index + pd.offsets.MonthEnd(0)) >= pd.Timestamp(t)      # month not finished before week t starts
    m2[incomplete] = rng.uniform(0, 100, incomplete.sum())
    d2 = P.build_features(sales, trends_io.monthly_to_weekly(m2, g.index, "exante"))
    bad += int(not np.allclose(dfm[dfm.Date == t][GT].values, d2[d2.Date == t][GT].values))
res["monthly_perturbation_weeks_tested"] = len(weeks); res["monthly_perturbation_failures"] = bad

# timing table: latest date used by each input, relative to the start of the forecast week (days)
rows = []
for lab, lag in [("GT_lag1", 1), ("GT_lag2", 2), ("GT_lag3", 3), ("GT_lag4", 4)]:
    rows.append({"input": lab, "weekly export: last day used (days before forecast week)": 1 + 7 * (lag - 1),
                 "monthly-only keyword: last day used": "last day of the latest month complete before week t-%d ends" % lag})
rows.append({"input": "GT_momentum (lag1 - lag3)", "weekly export: last day used (days before forecast week)": 1,
             "monthly-only keyword: last day used": "as GT_lag1"})
rows.append({"input": "GT_acceleration (lag1 - 2 lag2 + lag3)", "weekly export: last day used (days before forecast week)": 1,
             "monthly-only keyword: last day used": "as GT_lag1"})
# empirical check of the monthly column: days between end of month used and start of forecast week
mon = []
for t in weeks:
    w1 = pd.Timestamp(t) - pd.Timedelta(weeks=1)
    used = ((w1 + pd.Timedelta(days=7)).to_period("M") - 1).to_timestamp(how="end").normalize()
    mon.append((pd.Timestamp(t) - used).days)
res["monthly_lag1_days_between_month_end_and_forecast_week_min_max"] = [int(min(mon)), int(max(mon))]
pd.DataFrame(rows).to_csv("outputs/table_input_timing.csv", index=False)

# rescaling invariance
ps = {}
for c in (1.0, 0.73):
    gs = g * c
    df = P.build_features(sales, gs); dates = np.sort(df.Date.unique()); tr = df[df.Date < dates[-52]]; te = df[df.Date.isin(dates[-52:-48])]
    ps[c] = (P.fit_predict_ridge(tr, te, P.FEATS_B, 1.0), P.fit_predict_xgb(tr, te, P.FEATS_B, {**P.XGB_DEFAULT, "n_jobs": 1})[0])
res["rescaling_max_abs_diff_ridge"] = float(np.max(np.abs(ps[1.0][0] - ps[0.73][0])))
res["rescaling_max_abs_diff_xgb_hist"] = float(np.max(np.abs(ps[1.0][1] - ps[0.73][1])))
res["rescaling_mean_abs_pct_diff_xgb_hist"] = float(np.mean(np.abs(ps[1.0][1] - ps[0.73][1]) / ps[1.0][1]) * 100)
# with exact (non-histogram) split finding and no row/column subsampling, a positive rescaling of a feature
# leaves every tree unchanged; the small differences of the default settings come from floating-point binning
pe = {}
for c in (1.0, 0.73):
    df = P.build_features(sales, g * c); dates = np.sort(df.Date.unique()); tr = df[df.Date < dates[-52]]; te = df[df.Date.isin(dates[-52:-48])]
    pe[c] = P.fit_predict_xgb(tr, te, P.FEATS_B, {**P.XGB_DEFAULT, "n_jobs": 1, "tree_method": "exact", "subsample": 1.0, "colsample_bytree": 1.0})[0]
res["rescaling_max_abs_diff_xgb_exact"] = float(np.max(np.abs(pe[1.0] - pe[0.73])))
json.dump(res, open("outputs/check_timing.json", "w"), indent=1)
print(json.dumps(res, indent=1))
