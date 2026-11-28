"""Revision-2 experiments.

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
PAIRS = [("XGB_B", "XGB_A"), ("Ridge_B", "Ridge_A"), ("XGB_B", "XGB_B_placeboGT"), ("Ridge_B", "Ridge_B_placeboGT")]
GT_EARBUDS = sim.load_trends("earbuds india")
FEATS_A_EVENT, FEATS_B_EVENT = list(P.FEATS_A), list(P.FEATS_B)
SEARCH_MODEL = sim2.fit_search_model(GT_EARBUDS)


def india_keywords():
    """Real India keywords downloaded from Google Trends (one CSV per keyword in data/trends_india/)."""
    import trends_io
    kws = trends_io.load_folder("data/trends_india")
    # monthly exports -> smooth weekly series on the simulation calendar (mid-month linear interpolation)
    return {k: (trends_io.monthly_to_weekly(v, GT_EARBUDS.index, "interp") if v.attrs.get("freq") == "M" else v)
            for k, v in kws.items()}


def tune_for(kw, use_xgb=True, pilot_seed=1000):
    sales, g = sim2.simulate2(seed=pilot_seed, **kw)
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
    if opts.get("noise_sd"):                                # the model sees a different Trends sample
        g_model = sim2.add_sampling_noise(g, opts["noise_sd"], seed + 777)
    alt = opts.get("alt_search")
    out, imp, info, df = P.run_once(sales, g_model, with_stats=bool(opts.get("stats")), stat_models=("SARIMA_sel", "SARIMAX"), placebo=True, use_xgb=opts.get("use_xgb", True),
                                    test_weeks=kw.get("test_weeks", 52), alt_search=alt, **params)
    row = {"scenario": scen, "seed": seed, "history": opts.get("synthetic_history"), "_alt": list((alt or {}).keys())}
    row.update({k: v for k, v in kw.items() if not isinstance(v, (dict, pd.Series))})
    return evaluate(out, row, opts.get("loss", "ape"))


def run(jobs, name):
    rows = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            rows.append(r)
            if i % 10 == 0:
                print(name, i, len(jobs), flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}rev2_{name}.csv", index=False)
    return pd.DataFrame(rows)


def tuned(name, kw, use_xgb=True):
    f = f"{OUT}rev2_tuning.json"
    t = json.load(open(f)) if os.path.exists(f) else {}
    if name not in t:
        t[name] = tune_for(kw, use_xgb)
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
        # Table 7: ridge regression and XGBoost with the revision-1 calendar (no event-relative indicators)
        for beta in (0.0, 0.1, 0.2, 0.3, 0.4):
            for seed in range(1, 21):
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
        sd = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
        prm = tuned("envs:beta=0.2", {"beta": 0.2})
        for nsd in sorted({0.05, sd, 0.20}):
            for seed in range(1, 21):
                jobs.append((f"noise_sd={nsd:.3f}", seed, {"beta": 0.2}, prm, {"noise_sd": nsd}))
        run(jobs, "noise")
    elif which == "keywords":
        kws = india_keywords()
        matched = {"USBCables": kws["usb cable"], "HDMICables": kws["hdmi cable"], "WirelessUSBAdapters": kws["wifi adapter"]}
        earb = {c: GT_EARBUDS for c in matched}
        for beta in (0.0, 0.2):
            kw = {"beta": beta}
            prm = tuned(f"keywords:beta={beta}", {**kw, "search": matched})
            for seed in range(1, 21):
                jobs.append((f"matched, beta={beta}", seed, kw, prm, {"search": matched, "alt_search": {"mismatched": earb}}))
        run(jobs, "keywords")
    elif which == "altkw":
        kws = india_keywords()
        prm = tuned("envs:beta=0.2", {"beta": 0.2})
        for name, g in kws.items():
            for seed in range(1, 11):
                jobs.append((f"keyword={name}", seed, {"beta": 0.2}, prm, {"search": g}))
        run(jobs, "altkw")
    elif which == "calcheck":
        # Section 4.3: does an incomplete (sale-weeks-only) calendar make search look useful when beta = 0?
        # Every real India keyword, plus the unverified revision-1 file as a strongly seasonal comparison series.
        kws = dict(india_keywords()); kws["revision-1 file"] = sim.load_trends("revision-1 file")
        for name, g in kws.items():
            for cal in ("event", "std"):
                for seed in range(1, 11):
                    jobs.append((f"{cal}|{name}", seed, {"beta": 0.0}, {}, {"search": g, "stdcal": cal == "std", "use_xgb": False}))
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
