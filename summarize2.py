"""Collects every number quoted in the revision-2 manuscript and response letter (outputs/numbers3.json)
and writes all tables to outputs/tables_rev3.xlsx."""
import json, os, platform
import numpy as np, pandas as pd
import sim, stats_rev2 as SR

o = "outputs/"; r1 = "outputs_r1/"
N = {}
ex = lambda f: os.path.exists(o + f)
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; f0 = lambda x: f"{x:.0f}"

# ---------------------------------------------------------------- data description (unchanged from R1)
base = sim.load_base_demand()
N["nprod"] = {k: v["n_products"] for k, v in base.items()}
gt = {}
for key, kw in (("e", "earbuds india"), ("e2", "earbuds india (download 2)")):
    g = sim.load_trends(kw)
    peaks = []
    for yr in (2023, 2024, 2025):
        s = g[(g.index >= f"{yr}-07-01") & (g.index < f"{yr + 1}-03-01")]
        peaks.append(s.idxmax().strftime("%d %b %Y"))
    gt[key] = {"start": g.index.min().strftime("%d %b %Y"), "end": g.index.max().strftime("%d %b %Y"), "n": len(g),
               "mean": f1(g.mean()), "sd": f1(g.std()), "peaks": "; ".join(peaks)}
N["gt"] = gt
N["cal"] = {"diwali": "12 November 2023, 1 November 2024 and 20 October 2025", "prime": "15 July 2023, 20 July 2024 and 12 July 2025"}
s42 = pd.read_csv(o + "simulated_weekly_demand_seed42.csv", parse_dates=["Date"])
N["sim"] = {"start": s42.Date.min().strftime("%d %B %Y"), "end": s42.Date.max().strftime("%d %B %Y"), "weeks": int(s42.Date.nunique()), "rows": len(s42)}
info = json.load(open(o + "run_info_seed42.json"))
feat = pd.read_csv(o + "model_input_features_seed42.csv", parse_dates=["Date"])
N["data"] = {"weeks": int(feat.Date.nunique()), "rows": len(feat), "first": feat.Date.min().strftime("%d %B %Y"),
             "last": feat.Date.max().strftime("%d %B %Y"), "test_first": pd.Timestamp(info["first_test"]).strftime("%d %B %Y"),
             "train_weeks": info["train0_weeks"], "train_rows": info["n_train0_rows"]}
sel = pd.read_csv(o + "sarima_selection.csv")
orig = sel[(sel.order == "(1, 1, 1)") & (sel.seasonal_order == "(1, 1, 1, 52)")].iloc[0]
_top = sel[sel.mean_AIC > 10].iloc[0]   # non-degenerate likelihoods only (seasonal AR/MA terms give AIC < 10)
N["sarima"] = {"ncand": len(sel), "selmape": f1(_top.val_MAPE), "origmape": f1(orig.val_MAPE),
               "order": str(_top.order).replace(" ", ""), "sorder": str(_top.seasonal_order).replace(" ", "").rsplit(",", 1)[0] + ")",
               "drift": isinstance(_top.trend, str) and _top.trend == "c"}
N["ridge"] = info["ridge_alpha"]
desc = lambda p: f"{p['n_estimators']} trees, max_depth {p['max_depth']}, learning_rate {p['learning_rate']}, min_child_weight {p['min_child_weight']}"
N["xgb"] = {"A": desc(info["xgb_params_a"]), "B": desc(info["xgb_params_b"])}
import sklearn, statsmodels, xgboost
N["env"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "statsmodels": statsmodels.__version__, "xgboost": xgboost.__version__}
N["leak"] = pd.read_csv(o + "table_leakage_audit.csv").to_dict("records")
N["orig_counts"] = pd.read_csv(o + "original_data_counts.csv", index_col=0)["value"].astype(float).to_dict()

# ---------------------------------------------------------------- main experiment (seed 42)
mt = pd.read_csv(o + "table_main_metrics_ci.csv").set_index("Model")
def M(m):
    r = mt.loc[m]
    return {"rmse": f0(r.RMSE), "rmse_ci": f"{r.RMSE_lo:.0f}–{r.RMSE_hi:.0f}", "mae": f0(r.MAE), "mae_ci": f"{r.MAE_lo:.0f}–{r.MAE_hi:.0f}",
            "mape": f1(r.MAPE), "mape_ci": f"{r.MAPE_lo:.1f}–{r.MAPE_hi:.1f}", "r2": f2(r.R2), "r2_ci": f"{r.R2_lo:.2f}–{r.R2_hi:.2f}",
            "r2_cat": {c: f2(r[f"R2_{c}"]) for c in ("HDMICables", "USBCables", "WirelessUSBAdapters")},
            "mape_cat": {c: f1(r[f"MAPE_{c}"]) for c in ("HDMICables", "USBCables", "WirelessUSBAdapters")}, "mape_raw": float(r.MAPE)}
N["main"] = {m: M(m) for m in mt.index}
dm = pd.read_csv(o + "table_dm_tests_seed42.csv")
N["dm"] = {f"{r.Model_1}|{r.Model_2}|{r.loss}": {"stat": f2(r.DM_HLN), "p": float(r.p_value), "p_holm": float(r.p_holm)} for r in dm.itertuples()}
if ex("table_clark_west_seed42.csv"):
    cw = pd.read_csv(o + "table_clark_west_seed42.csv")
    N["cw"] = {f"{r.nested}|{r.larger}": {"t": f2(r.CW_t), "p": float(r.p_one_sided)} for r in cw.itertuples()}
imp = pd.read_csv(o + "feature_importance_gain_seed42.csv", index_col=0)["gain"]; imp = imp / imp.sum()
N["imp"] = {"gt_share": f0(imp[[i for i in imp.index if i.startswith("GT")]].sum() * 100), "top": [(k, f0(v * 100)) for k, v in imp.head(5).items()]}

# ---------------------------------------------------------------- replications
def pair_table(df, group, pairs):
    rows = []
    for g, x in df.groupby(group, sort=False):
        row = {group: g, "n": len(x)}
        for c in x.columns:
            if c.endswith("_MAPE") or c.endswith("_WAPE"):
                row[c] = x[c].mean()
        for a, b, metric in pairs:
            ca, cb = f"{a}_{metric}", f"{b}_{metric}"
            if ca in x and cb in x:
                st = SR.paired(x[ca] - x[cb])
                for k, v in st.items():
                    row[f"{a}-{b}:{k}"] = v
                pa = f"p_{a}_vs_{b}"
                if pa in x:
                    row[f"{a}-{b}:dm_wins"] = int(((x[pa] < 0.05) & (x[f"DM_{a}_vs_{b}"] < 0)).sum())
                    row[f"{a}-{b}:dm_losses"] = int(((x[pa] < 0.05) & (x[f"DM_{a}_vs_{b}"] > 0)).sum())
        rows.append(row)
    t = pd.DataFrame(rows)
    # Holm: one family per table = every paired comparison in every row of the table
    keys = [f"{a}-{b}:p_t" for a, b, metric in pairs if f"{a}-{b}:p_t" in t]
    if keys:
        flat = np.concatenate([t[k].values for k in keys])
        adj = SR.holm(flat)
        for i, k in enumerate(keys):
            t[k.replace(":p_t", ":p_holm")] = adj[i * len(t):(i + 1) * len(t)]
        t.attrs["holm_family"] = len(flat)
    return t

PAIRS = [("XGB_B", "XGB_A", "MAPE"), ("Ridge_B", "Ridge_A", "MAPE"), ("XGB_B", "XGB_B_placeboGT", "MAPE"), ("Ridge_B", "Ridge_B_placeboGT", "MAPE"),
         ("XGB_B", "XGB_B_placeboSyn", "MAPE"), ("Ridge_B", "Ridge_B_placeboSyn", "MAPE")]
tabs = {}
if ex("rev2_beta.csv"):
    rb = pd.read_csv(o + "rev2_beta.csv"); rb["beta"] = rb["beta"].astype(float)
    rb.to_csv(o + "rev2_beta_merged.csv", index=False)
    t = pair_table(rb.sort_values(["beta", "seed"]), "beta", PAIRS); tabs["beta"] = t; N["beta"] = t.to_dict("records")
    # revision-1 calendar (sale weeks only), same replications
    std = pd.read_csv(o + "rev2_beta_ridge_stdcal.csv"); std["beta"] = std["beta"].astype(float)
    ts = pair_table(std.sort_values(["beta", "seed"]), "beta", PAIRS); tabs["beta_stdcal"] = ts; N["beta_std"] = ts.to_dict("records")
if ex("rev2_calcheck.csv"):
    d = pd.read_csv(o + "rev2_calcheck.csv")
    t = pair_table(d, "scenario", [("Ridge_B", "Ridge_A", "MAPE"), ("Ridge_B", "Ridge_B_placeboGT", "MAPE"), ("Ridge_B", "Ridge_B_placeboSyn", "MAPE")])
    tabs["calcheck"] = t; N["calcheck"] = t.to_dict("records")
for name in ("dgp", "noise", "keywords", "altkw", "sens"):
    if ex(f"rev2_{name}.csv"):
        d = pd.read_csv(o + f"rev2_{name}.csv")
        extra = [("XGB_B", "XGB_B_mismatched", "MAPE"), ("Ridge_B", "Ridge_B_mismatched", "MAPE")] if name == "keywords" else []
        metric_pairs = PAIRS + extra
        if name == "dgp":   # Poisson scenario evaluated with WAPE
            t = pair_table(d, "scenario", metric_pairs)
            tw = pair_table(d[d.scenario.str.contains("Poisson")], "scenario", [(a, b, "WAPE") for a, b, _ in PAIRS[:4]])
            if len(tw): t = t.merge(tw[[c for c in tw.columns if ":" in c] + ["scenario"]], on="scenario", how="left", suffixes=("", "_wape"))
        else:
            t = pair_table(d, "scenario", metric_pairs)
        tabs[name] = t; N[name] = t.to_dict("records")
if ex("rev2_envs.csv"):
    e = pd.read_csv(o + "rev2_envs.csv")
    vc = {}
    for sc, x in e.groupby("scenario"):
        for a, b in (("XGB_B", "XGB_A"), ("Ridge_B", "Ridge_A"), ("XGB_B", "XGB_B_placeboGT"), ("Ridge_B", "Ridge_B_placeboGT"),
                     ("XGB_B", "XGB_B_placeboSyn"), ("Ridge_B", "Ridge_B_placeboSyn")):
            x = x.assign(d=x[f"{a}_MAPE"] - x[f"{b}_MAPE"])
            v = SR.variance_components(x, "d", "history")
            vc[f"{sc}|{a}|{b}"] = {k: (list(v_) if isinstance(v_, tuple) else v_) for k, v_ in v.items()}
    N["envs"] = vc
    t = pair_table(e, "scenario", PAIRS); tabs["envs"] = t; N["envs_pairs"] = t.to_dict("records")
if ex("rev2_power.csv"):
    p = pd.read_csv(o + "rev2_power.csv")
    rows = []
    for sc, x in p.groupby("scenario"):
        lrn = "XGB" if sc.startswith("xgb") else "Ridge"
        win = ((x[f"p_{lrn}_B_vs_{lrn}_A"] < 0.05) & (x[f"DM_{lrn}_B_vs_{lrn}_A"] < 0))
        st = SR.paired(x[f"{lrn}_B_MAPE"] - x[f"{lrn}_A_MAPE"])
        rows.append({"scenario": sc, "learner": lrn, "beta": float(sc.split("beta=")[1].split()[0]), "T": int(sc.split("T=")[1]),
                     "n": len(x), "power": win.mean(), "power_se": np.sqrt(win.mean() * (1 - win.mean()) / len(x)),
                     "mean_gain": -st["mean"], "ci_lo": -st["ci_hi"], "ci_hi": -st["ci_lo"]})
    t = pd.DataFrame(rows).sort_values(["learner", "beta", "T"]); tabs["power"] = t; N["power"] = t.to_dict("records")
if ex("rev2_launch_exante.csv"):
    l = pd.read_csv(o + "rev2_launch_exante.csv")
    N["launch"] = {"n": len(l), "ridge_overlap": float(l.Ridge_A_overlap_true.mean()), "xgb_overlap": float(l.XGB_A_overlap_true.mean()),
                   "cal_overlap": float(l.Calendar_overlap_true.mean()), "ridge_fest": float(l.Ridge_A_overlap_fest.mean()),
                   "xgb_fest": float(l.XGB_A_overlap_fest.mean()), "ridge_wape": float(l.Ridge_A_WAPE_h1_20.mean()),
                   "xgb_wape": float(l.XGB_A_WAPE_h1_20.mean()), "true_start_mode": l.true_start.mode()[0],
                   "ridge_start_mode": l.Ridge_A_start.mode()[0], "xgb_start_mode": l.XGB_A_start.mode()[0]}
for f in ("rev2_keyword_relevance_india.csv", "rev2_keyword_relevance_brazil.csv"):
    if ex(f):
        tabs[f[:-4]] = pd.read_csv(o + f); N[f[5:-4]] = tabs[f[:-4]].to_dict("records")
if ex("rev2_keyword_noise.json"):
    N["gt_noise"] = json.load(open(o + "rev2_keyword_noise.json"))
if ex("olist_metrics.csv"):
    om = pd.read_csv(o + "olist_metrics.csv").set_index("Model")
    N["olist"] = {"metrics": {m: {k: float(om.loc[m, k]) for k in om.columns} for m in om.index},
                  "dm": pd.read_csv(o + "olist_dm.csv").to_dict("records"), "info": json.load(open(o + "olist_info.json"))}
    tabs["olist"] = om.reset_index()
    # revision 3: paired weekly differences in absolute percentage error (mean over the four categories per week)
    import pipeline as P
    op = pd.read_csv(o + "olist_test_predictions.csv")
    rows = []
    for a, b in [("Ridge_B", "Ridge_A"), ("XGB_B", "XGB_A"), ("Ridge_B", "Ridge_B_placeboGT"), ("XGB_B", "XGB_B_placeboGT"),
                 ("Ridge_B", "Ridge_B_mismatched"), ("XGB_B", "XGB_B_mismatched"), ("Ridge_B_blackfriday", "Ridge_A"),
                 ("XGB_B_blackfriday", "XGB_A")]:
        st = SR.paired_weekly(P.weekly_loss(op, a) - P.weekly_loss(op, b))
        rows.append({"model_1": a, "model_2": b, **st})
    tp = pd.DataFrame(rows); tabs["olist_paired"] = tp; N["olist"]["paired"] = tp.to_dict("records")

# measured Google Trends sampling variability: two downloads of the same weekly query (revision 3)
mn = {}
for k in sim.WEEKLY_KEYWORDS:
    a, b = sim.load_weekly(k, 1), sim.load_weekly(k, 2)
    rel = (b - a) / ((a + b) / 2)
    mn[k] = {"weeks": len(a), "mean": float(a.mean()), "cv": float(a.std() / a.mean()), "sd_rel_diff": float(rel.std()),
             "per_download_sd": float(rel.std() / np.sqrt(2)), "max_abs_diff": float((b - a).abs().max()),
             "share_weeks_identical": float((a == b).mean()), "corr": float(np.corrcoef(a, b)[0, 1]),
             "acf1": float(a.autocorr(1))}
N["measured_noise"] = mn
tabs["measured_noise"] = pd.DataFrame(mn).T.reset_index()
if ex("check_timing.json"):
    N["timing"] = json.load(open(o + "check_timing.json"))

# fitted model for synthetic search histories (Section 3.3)
try:
    import sim2, sim as _sim
    _m = sim2.fit_search_model(_sim.load_trends("earbuds india"))  # weekly "earbuds" export (download 1)
    N["search_model"] = {k: float(np.asarray(_m[k]).ravel()[0]) for k in ("r2", "phi", "sd")}
except Exception as _e:
    N["search_model"] = {"error": str(_e)}
json.dump(N, open(o + "numbers3.json", "w"), indent=1, default=str)
with pd.ExcelWriter(o + "tables_rev3.xlsx") as xw:
    for k, v in tabs.items():
        v.to_excel(xw, sheet_name=k[:31], index=False)
print("tables:", list(tabs))
