"""Revision-2/3 experiments.

Revision 3 (temporal validity): every experiment separates
  * the search series that GENERATES simulated demand (the "true" search interest), from
  * the search series the forecasting MODELS see, which holds only values complete before each forecast week:
      - weekly Google Trends exports (earbuds, usb cable, hdmi cable): the weekly values themselves, used with lags
        of one to four complete weeks;
      - keywords that Google Trends exported only monthly (wifi adapter, usb c cable, wifi dongle, smartwatch):
        demand follows a smooth weekly path interpolated between mid-month points, but the models see only the
        value of the last calendar month that is complete before the forecast week (trends_io.monthly_to_weekly,
        mode "exante"); no interpolated value ever enters a model.
  Each run also has a non-circular placebo (placeboSyn): an independent synthetic history drawn from a
  calendar + AR(1) model fitted to the training weeks of the model-visible series only (pipeline.run_once).

  python run_rev2.py beta_ridge   ridge models of the 100-run coupling grid, rerun with one-hot categories
  python run_rev2.py dgp          alternative search-demand relationships and demand structures (Sect. 4.6)
  python run_rev2.py envs         independent search environments: synthetic histories x demand seeds (Sect. 4.7)
  python run_rev2.py noise        Google Trends sampling noise (Sect. 4.7)
  python run_rev2.py keywords     category-specific vs mismatched keywords (needs data/trends_india/*.csv)
  python run_rev2.py altkw        each real India keyword as the search environment (needs data/trends_india)
  python run_rev2.py power        detectability vs coupling strength and test length (Sect. 4.8)

Hyperparameters for every scenario are tuned once on a separate pilot replication (seed 1000) that is not
used for evaluation, and then held fixed for that scenario's evaluation replications.
"""
import sys, json, os
import numpy as np, pandas as pd
from multiprocessing import Pool
import sim, sim2, pipeline as P

OUT = "outputs/"
PAIRS = [("XGB_B", "XGB_A"), ("Ridge_B", "Ridge_A"), ("XGB_B", "XGB_B_placeboGT"), ("Ridge_B", "Ridge_B_placeboGT"),
         ("XGB_B", "XGB_B_placeboSyn"), ("Ridge_B", "Ridge_B_placeboSyn")]
GT_EARBUDS = sim.load_trends("earbuds india")
FEATS_A_EVENT, FEATS_B_EVENT = list(P.FEATS_A), list(P.FEATS_B)
SEARCH_MODEL = sim2.fit_search_model(GT_EARBUDS)


def india_keywords():
    """Real India keywords: {keyword: (series that generates demand, series the models see)}.
    Weekly exports are used as they are for both. Monthly-only exports: demand follows the mid-month interpolation,
    models see the last complete month (no look-ahead)."""
    import trends_io
    out = {k: (sim.load_weekly(k, 1), sim.load_weekly(k, 1)) for k in sim.WEEKLY_KEYWORDS}
    for k, v in trends_io.load_folder("data/trends_india").items():
        if k in out or "#" in k:
            continue
        out[k] = (trends_io.monthly_to_weekly(v, GT_EARBUDS.index, "interp"),
                  trends_io.monthly_to_weekly(v, GT_EARBUDS.index, "exante"))
    return out


def earbuds_monthly_view():
    """Sensitivity (a): the models see only the last complete month of the monthly "earbuds" export."""
    import trends_io
    m = trends_io.load_folder("data/trends_india")["earbuds"]
    return trends_io.monthly_to_weekly(m, GT_EARBUDS.index, "exante")


def split(kw_map):
    """{name: (dgp, model)} or {category: (dgp, model)} -> two dicts."""
    return {k: v[0] for k, v in kw_map.items()}, {k: v[1] for k, v in kw_map.items()}


def tune_for(kw, use_xgb=True, pilot_seed=1000, model_search=None):
    sales, g = sim2.simulate2(seed=pilot_seed, **kw)
    if model_search is not None:
        g = {c: model_search[c].loc[g[c].index] for c in g} if isinstance(g, dict) else model_search.loc[g.index]
    df = P.build_features(sales, g)
    dates = np.sort(df.Date.unique()); tr = df[df.Date < dates[-kw.get("test_weeks", 52)]]
    out = {"ridge_alpha": {"A": P.tune_ridge(tr, P.FEATS_A), "B": P.tune_ridge(tr, P.FEATS_B)}}
    if use_xgb:
        out["xgb_params_a"] = {**P.tune_xgb(tr, P.FEATS_A)[0], "n_jobs": 1}
        out["xgb_params_b"] = {**P.tune_xgb(tr, P.FEATS_B)[0], "n_jobs": 1}
    return out


def evaluate(out, row, metric_kind="ape"):
    for m in [c for c in out.columns if c not in ("Date", "Category", "y") and not c.endswith(("_lo", "_hi"))]:
        r = P.metrics(out["y"], out[m])
        for k in ("MAPE", "WAPE", "RMSE"):
            row[f"{m}_{k}"] = r[k]
    pairs = PAIRS + [(f"{l}_B", f"{l}_B_{v}") for l in ("XGB", "Ridge") for v in row.get("_alt", [])]
    for a, b in pairs:
        if a in out and b in out:
            s, p = P.dm_test(P.weekly_loss(out, a, metric_kind), P.weekly_loss(out, b, metric_kind))
            row[f"DM_{a}_vs_{b}"] = s; row[f"p_{a}_vs_{b}"] = p
    row.pop("_alt", None)
    return row


def job(args):
    scen, seed, kw, params, opts = args
    P.XGB_DEFAULT["n_jobs"] = 1
    if params:
        # Revision 2: ridge penalties are tuned within every replication (separately for Models A and B), as in the
        # coupling grid; XGBoost uses ONE setting, tuned for Model B on the pilot replication, for both A and B, so
        # that the A-B difference reflects the search features and not different model capacity.
        params = {"xgb_params_a": params.get("xgb_params_b"), "xgb_params_b": params.get("xgb_params_b")}
    # revision-1 calendar (sale weeks only) if requested, Section 4.3; reset for every job because Pool workers are reused
    P.FEATS_A, P.FEATS_B = (P.FEATS_A_STD, P.FEATS_B_STD) if opts.get("stdcal") else (FEATS_A_EVENT, FEATS_B_EVENT)
    search = opts.get("search")
    if opts.get("synthetic_history") is not None:          # independent synthetic search history
        base = GT_EARBUDS.index
        n = opts.get("n_weeks", len(base))
        dates = pd.date_range(base[0], periods=n, freq="W-SUN")
        search = sim2.generate_search(SEARCH_MODEL, dates, opts["synthetic_history"])
    sales, g = sim2.simulate2(seed=seed, search=search, **kw)
    g_model = g
    if opts.get("model_search") is not None:                # what the models can see (complete periods only)
        ms = opts["model_search"]
        g_model = {c: ms[c].loc[g[c].index] for c in g} if isinstance(g, dict) else ms.loc[g.index]
    if opts.get("noise_sd"):                                # assumed sampling noise added to the model-visible copy
        g_model = sim2.add_sampling_noise(g_model, opts["noise_sd"], seed + 777)
    alt = opts.get("alt_search")
    out, imp, info, df = P.run_once(sales, g_model, with_stats=bool(opts.get("stats")), stat_models=("SARIMA_sel", "SARIMAX"), placebo=True, placebo_seed=seed + 4242, use_xgb=opts.get("use_xgb", True),
                                    test_weeks=kw.get("test_weeks", 52), alt_search=alt, **params)
    row = {"scenario": scen, "seed": seed, "history": opts.get("synthetic_history"), "_alt": list((alt or {}).keys())}
    row.update({k: v for k, v in kw.items() if not isinstance(v, (dict, pd.Series))})
    return evaluate(out, row, opts.get("loss", "ape"))


def run(jobs, name):
    # resumable: jobs whose (scenario, seed, history) row is already in the output file are not run again
    f = f"{OUT}rev2_{name}.csv"
    rows = pd.read_csv(f).to_dict("records") if os.path.exists(f) and os.environ.get("RESUME") else []
    done = {(r["scenario"], int(r["seed"]), None if pd.isna(r.get("history")) else int(r["history"])) for r in rows}
    key = lambda j: (j[0], int(j[1]), j[4].get("synthetic_history"))
    jobs = [j for j in jobs if key(j) not in done]
    if not jobs:
        return pd.DataFrame(rows)
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            rows.append(r)
            if i % 10 == 0:
                print(name, i, len(jobs), flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}rev2_{name}.csv", index=False)
    return pd.DataFrame(rows)


def tuned(name, kw, use_xgb=True, model_search=None):
    f = f"{OUT}rev2_tuning.json"
    t = json.load(open(f)) if os.path.exists(f) else {}
    if name not in t:
        t[name] = tune_for(kw, use_xgb, model_search=model_search)
        json.dump(t, open(f, "w"), indent=1)
    return t[name]


if __name__ == "__main__":
    which = sys.argv[1]
    jobs = []
    if which == "beta":
        # 100-run coupling grid with the revision-2 features; tuning within each replication as in revision 1.
        # SARIMA (selected) and SARIMAX are re-estimated in every replication.
        for beta in (0.0, 0.1, 0.2, 0.3, 0.4):
            for seed in range(1, 21):
                jobs.append((f"beta={beta}", seed, {"beta": beta}, {}, {"stats": True}))
        run(jobs, "beta")
    elif which == "beta_stdcal":
        # Table 7: ridge regression and XGBoost with the revision-1 calendar (no event-relative indicators); 10 replications per β in revision 3 (seeds 1–10)
        for beta in (0.0, 0.1, 0.2, 0.3, 0.4):
            for seed in range(1, 11):
                jobs.append((f"beta={beta}", seed, {"beta": beta}, {}, {"stdcal": True}))
        run(jobs, "beta_ridge_stdcal_check" if "--check" in sys.argv else "beta_ridge_stdcal")
    elif which == "dgp":
        scen = {
            "Reference (linear, multiplicative)": {"beta": 0.2},
            "Saturating link": {"beta": 0.2, "coupling": "saturating"},
            "Threshold link": {"beta": 0.2, "coupling": "threshold"},
            "Coincident (no lead)": {"beta": 0.2, "coupling": "coincident"},
            "Random lead 1-4 weeks": {"beta": 0.2, "lag_mode": "random"},
            "Drifting link (0 to 0.4)": {"beta": 0.2, "beta_path": "drift"},
            "Link disappears in test year": {"beta": 0.3, "beta_path": "break"},
            "Additive structure": {"beta": 0.2, "structure": "additive"},
            "Low-volume Poisson counts": {"beta": 0.2, "structure": "poisson"},
            "Heterogeneous categories": {"beta": 0.2, "hetero": True},
        }
        for name, kw in scen.items():
            prm = tuned("dgp:" + name, kw)
            loss = "sae" if kw.get("structure") == "poisson" else "ape"
            for seed in range(1, 21):
                jobs.append((name, seed, kw, prm, {"loss": loss}))
        run(jobs, "dgp")
    elif which == "envs":
        for beta in (0.0, 0.2):
            prm = tuned(f"envs:beta={beta}", {"beta": beta})
            for h in range(1, 11):
                for seed in range(1, 11):
                    jobs.append((f"beta={beta}", seed, {"beta": beta}, prm, {"synthetic_history": 5000 + h}))
        run(jobs, "envs")
    elif which == "noise":
        # ASSUMED sampling noise: proportional Gaussian error, drawn independently for every week, added only to the
        # copy of the search series that the models see (never to demand), before features are built.
        sd = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
        prm = tuned("envs:beta=0.2", {"beta": 0.2})
        for nsd in sorted({0.05, sd, 0.20}):
            for seed in range(1, 21):
                jobs.append((f"noise_sd={nsd:.3f}", seed, {"beta": 0.2}, prm, {"noise_sd": nsd}))
        run(jobs, "noise")
    elif which == "sens":
        # Sensitivity analyses requested in round 3 (20 replications each, beta = 0 and 0.2):
        #  (a) monthly view: demand follows the weekly earbuds series, models see only the last complete month;
        #  (b) measured noise: demand from download 1, models see download 2 of the same query.
        views = {"weekly (main)": None, "last complete month": earbuds_monthly_view(),
                 "second download": sim.load_trends("earbuds india (download 2)")}
        for beta in (0.0, 0.2):
            prm = tuned(f"envs:beta={beta}", {"beta": beta})
            for vname, ms in views.items():
                for seed in range(1, 21):
                    jobs.append((f"{vname}|beta={beta}", seed, {"beta": beta}, prm, {"model_search": ms}))
        run(jobs, "sens")
    elif which == "keywords":
        dgp, mod = split(india_keywords())
        cmap = {"USBCables": "usb cable", "HDMICables": "hdmi cable", "WirelessUSBAdapters": "wifi adapter"}
        matched = {c: dgp[k] for c, k in cmap.items()}
        matched_view = {c: mod[k] for c, k in cmap.items()}
        earb = {c: GT_EARBUDS for c in matched}
        for beta in (0.0, 0.2):
            kw = {"beta": beta}
            prm = tuned(f"keywords:beta={beta}", {**kw, "search": matched}, model_search=matched_view)
            for seed in range(1, 21):
                jobs.append((f"matched, beta={beta}", seed, kw, prm, {"search": matched, "model_search": matched_view,
                                                                     "alt_search": {"mismatched": earb}}))
        run(jobs, "keywords")
    elif which == "altkw":
        prm = tuned("envs:beta=0.2", {"beta": 0.2})
        for name, (gd, gm) in india_keywords().items():
            for seed in range(1, 11):
                jobs.append((f"keyword={name}", seed, {"beta": 0.2}, prm, {"search": gd, "model_search": gm}))
        run(jobs, "altkw")
    elif which == "calcheck":
        # Section 4.3: does an incomplete (sale-weeks-only) calendar make search look useful when beta = 0?
        # Every real India keyword (model-visible version), plus the unverified revision-1 file as a strongly
        # seasonal comparison series.
        kws = dict(india_keywords()); r1 = sim.load_trends("revision-1 file"); kws["revision-1 file"] = (r1, r1)
        for name, (gd, gm) in kws.items():
            for cal in ("event", "std"):
                for seed in range(1, 11):
                    jobs.append((f"{cal}|{name}", seed, {"beta": 0.0}, {}, {"search": gd, "model_search": gm,
                                                                         "stdcal": cal == "std", "use_xgb": False}))
        run(jobs, "calcheck")
    elif which == "power_xgb":
        prm = tuned("envs:beta=0.2", {"beta": 0.2})
        for T in (52, 156):
            for seed in range(1, 21):
                jobs.append((f"xgb beta=0.2 T={T}", seed, {"beta": 0.2, "test_weeks": T}, prm,
                             {"synthetic_history": 9000 + seed, "n_weeks": 99 + 6 + T + 2}))
        x = run(jobs, "power_xgb")
        pd.concat([pd.read_csv(f"{OUT}rev2_power_ridge.csv"), x]).to_csv(f"{OUT}rev2_power.csv", index=False)
    elif which == "power":
        for beta in (0.1, 0.2, 0.3):
            for T in (26, 52, 104, 156):
                kw = {"beta": beta, "test_weeks": T}
                for seed in range(1, 31):
                    jobs.append((f"ridge beta={beta} T={T}", seed, kw, {}, {"synthetic_history": 9000 + seed,
                                 "n_weeks": 99 + 6 + T + 2, "use_xgb": False}))
        prm = tuned("envs:beta=0.2", {"beta": 0.2})
        for T in (52, 156):  # XGBoost part only (ridge part above is unaffected)
            for seed in range(1, 21):
                jobs.append((f"xgb beta=0.2 T={T}", seed, {"beta": 0.2, "test_weeks": T}, prm,
                             {"synthetic_history": 9000 + seed, "n_weeks": 99 + 6 + T + 2}))
        run(jobs, "power")
