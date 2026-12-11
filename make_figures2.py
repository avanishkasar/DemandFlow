"""Figures for revision 3 (revision-2 layout) (run after summarize2.py). Each figure is written to figures/ at 300 dpi."""
import sys, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import make_figures as MF, sim, sim2

MF.OUT = "figures/"
OUT = "figures/"
o = "outputs/"
C_S, C_N, C_R, C_ST = "#1b7837", "#7f7f7f", "#e08214", "#2166ac"
N = json.load(open(o + "numbers3.json")) if os.path.exists(o + "numbers3.json") else {}


def fig01_architecture():
    fig, ax = plt.subplots(figsize=(10, 6.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 10.3); ax.axis("off")
    layers = [
        (8.6, "1. INPUT LAYER", "#dbe9f6", ["Amazon India catalogue\n(category scale)", "Real Google Trends\nIndia: weekly exports (2 downloads)\n+ monthly keywords; Brazil: monthly",
                                             "Sale calendars (India, Brazil)\n+ Olist transactions (Brazil)"]),
        (6.25, "2. DATA LAYER", "#e3f1df", ["Simulator with known search effect β\n(linear, nonlinear, unstable,\nadditive, count; search environments)",
                                            "Weekly alignment; demand series\nkept apart from model inputs\n(complete weeks/months only)", "Olist weekly item counts\n(4 categories, real)"]),
        (3.9, "3. FEATURE LAYER", "#fdf0d5", ["Calendar + Fourier terms\n+ sale and event-relative\nindicators", "Past demand: lags 1–4,\nmeans of past weeks",
                                               "Search: lags 1–4,\nmomentum, acceleration"]),
        (1.55, "4. MODEL & EVALUATION LAYER", "#ece2f0", ["Benchmarks: naïve, seasonal naïve,\nSARIMA, SARIMAX", "Ridge / XGBoost\nwith (B) and without (A) search",
                                                          "Rolling origin; DM, Clark–West, Holm;\nTOST; circular + synthetic placebo,\nmismatched keyword; replications; power"]),
    ]
    for y, title, col, boxes in layers:
        ax.add_patch(FancyBboxPatch((0.2, y - 1.0), 9.6, 2.05, boxstyle="round,pad=0.02", fc=col, ec="#555", lw=1))
        ax.text(5, y + 0.8, title, ha="center", va="center", fontsize=11, fontweight="bold")
        for i, b in enumerate(boxes):
            x = 0.5 + i * 3.1
            ax.add_patch(FancyBboxPatch((x, y - 0.85), 2.85, 1.38, boxstyle="round,pad=0.02", fc="white", ec="#777", lw=0.8))
            ax.text(x + 1.425, y - 0.16, b, ha="center", va="center", fontsize=7.3)
        if y > 2:
            ax.annotate("", xy=(5, y - 1.05), xytext=(5, y - 0.98), arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.4))
    ax.text(5, 0.12, "Outputs: one-week-ahead forecasts and tests of whether search features add value (simulation: known truth; Olist: real data)",
            ha="center", fontsize=8.5, style="italic")
    fig.savefig(OUT + "fig01_architecture.png", dpi=300); plt.close(fig)


def fig02_gt():
    import trends_io
    m = trends_io.load_folder("data/trends_india")["earbuds"]
    w = sim.load_trends("earbuds india"); w2 = sim.load_trends("earbuds india (download 2)"); r1 = sim.load_trends("revision-1 file")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    _, fest, rday, prime = sim.sale_calendar(w.index)
    for d in w.index[(fest == 1) | (rday == 1) | (prime == 1)]:
        ax.axvspan(d, d + pd.Timedelta(days=7), color="#f4a582", alpha=0.35, lw=0)
    ax.plot(r1.index, r1.values, color="#999999", lw=1, ls="--", label="revision-1 ‘earbuds india’ file (origin unverified)")
    ax.plot(w2.index, w2.values, color=C_R, lw=1.0, alpha=0.9, label="weekly export, download 2 (sampling-noise check)")
    ax.plot(w.index, w.values, color="black", lw=1.3, label="weekly export, download 1 (drives demand; model input)")
    ax.set_ylim(0, 105); ax.set_ylabel("Search index (0–100)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=1)
    fig.savefig(OUT + "fig02_gt_earbuds.png", dpi=300); plt.close(fig)


def fig03_keywords():
    import trends_io
    kws = trends_io.load_folder("data/trends_india")
    names = [k for k in ("usb cable", "hdmi cable", "wifi adapter", "usb c cable", "wifi dongle", "smartwatch") if k in kws]
    e = kws["earbuds"]; r1 = sim.load_trends("revision-1 file")
    r1m = r1.groupby(r1.index.to_period("M")).mean().to_timestamp()
    fig, axs = plt.subplots(len(names), 1, figsize=(10, 1.25 * len(names) + 0.6), sharex=True)
    for ax, k in zip(np.atleast_1d(axs), names):
        s = kws[k]
        ax.plot(r1m.index, r1m.values, color="#bbbbbb", lw=0.9, ls=":")
        ax.plot(e.index, e.values, color="#888888", lw=1)
        ax.plot(s.index, s.values, color=C_ST, lw=1.3, marker="o", ms=2.2)
        ax.set_ylim(0, 105); ax.set_yticks([0, 50, 100]); ax.tick_params(labelsize=7)
        ax.text(0.005, 0.85, k, transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    np.atleast_1d(axs)[0].legend(["revision-1 file (unverified, monthly mean)", "earbuds (main series)", "keyword"], fontsize=7, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(1, 1.35))
    fig.supylabel("Search index (0–100)", fontsize=9)
    fig.savefig(OUT + "fig03_gt_keywords.png", dpi=300); plt.close(fig)


def fig05_corr():
    f = pd.read_csv(o + "model_input_features_seed42.csv", parse_dates=["Date"])
    f = f[f.Date < pd.read_csv(o + "test_predictions_seed42.csv", parse_dates=["Date"]).Date.min()]
    cols = ["target_ratio", "Festive_Sale", "Festive_Sale_pre1", "Festive_Sale_post1", "Festive_Sale_post2", "RepublicDay_Sale", "PrimeDay_Sale",
            "sin1", "cos1", "rel_lag1", "rel_MA2", "GT_lag1", "GT_lag2", "GT_lag3", "GT_lag4", "GT_momentum", "GT_acceleration"]
    c = f[cols].corr(); lab = ["Demand ratio (target)"] + cols[1:]
    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(lab, fontsize=7.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(c.values[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r (training weeks only)")
    fig.savefig(OUT + "fig05_correlation_heatmap.png", dpi=300); plt.close(fig)


def _grid(records, key="beta"):
    t = pd.DataFrame(records).sort_values(key); return t


def fig06_coupling():
    t = _grid(N["beta"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
    for m, c, ls, lab in (("SeasonalNaive_MAPE", "#999", ":", "Seasonal naïve"), ("SARIMAX_MAPE", C_ST, "--", "SARIMAX"),
                          ("Ridge_A_MAPE", C_R, "-.", "Ridge (no search)"), ("Ridge_B_MAPE", C_R, "-", "Ridge + search"),
                          ("XGB_A_MAPE", C_N, "-.", "XGBoost (no search)"), ("XGB_B_MAPE", C_S, "-", "XGBoost + search")):
        axs[0].plot(t.beta, t[m], color=c, ls=ls, marker="o", ms=3, label=lab)
    axs[0].set_xlabel("Search–demand coupling strength β"); axs[0].set_ylabel("Test-year MAPE (%), mean of 20 replications"); axs[0].legend(fontsize=7.5)
    for a, b, c, lab, dx in (("XGB_B", "XGB_A", C_S, "XGBoost: + search minus no search", -0.006), ("Ridge_B", "Ridge_A", C_R, "Ridge: + search minus no search", 0.006)):
        mu = t[f"{a}-{b}:mean"]; lo = t[f"{a}-{b}:ci_lo"]; hi = t[f"{a}-{b}:ci_hi"]
        axs[1].errorbar(t.beta + dx, mu, yerr=[mu - lo, hi - mu], color=c, marker="o", capsize=3, label=lab)
    axs[1].axhline(0, color="k", lw=0.8)
    axs[1].axhspan(-0.5, 0.5, color="#dddddd", alpha=0.5, lw=0, label="±δ (0.5 points): no practical difference")
    axs[1].set_xlabel("Search–demand coupling strength β"); axs[1].set_ylabel("Δ MAPE (percentage points), mean ± 95% CI"); axs[1].legend(fontsize=7.5)
    fig.savefig(OUT + "fig06_coupling_grid.png", dpi=300); plt.close(fig)


def fig07_calendar():
    r, s = _grid(N["beta"]), _grid(N["beta_std"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, lrn, c in ((axs[0], "Ridge", C_R), (axs[1], "XGB", C_S)):
        for t, ls, lab, mk in ((s, "--", "Revision-1 calendar (sale weeks only)", "s"), (r, "-", "With event-relative indicators", "o")):
            a, b = f"{lrn}_B", f"{lrn}_A"
            mu = t[f"{a}-{b}:mean"]; lo = t[f"{a}-{b}:ci_lo"]; hi = t[f"{a}-{b}:ci_hi"]
            ax.errorbar(t.beta, mu, yerr=[mu - lo, hi - mu], color=c, ls=ls, marker=mk, capsize=3, label=lab)
        ax.axhline(0, color="k", lw=0.8); ax.axhspan(-0.5, 0.5, color="#dddddd", alpha=0.5, lw=0)
        ax.set_title("Ridge regression" if lrn == "Ridge" else "XGBoost", fontsize=10); ax.set_xlabel("Search–demand coupling strength β")
    axs[0].set_ylabel("Δ MAPE from adding search (points)"); axs[0].legend(fontsize=7.5, loc="lower left")
    fig.savefig(OUT + "fig07_calendar_effect.png", dpi=300); plt.close(fig)


def fig08_09_10_main():
    MF.fig_metrics(); os.replace(OUT + "fig09_metrics_ci.png", OUT + "fig08_metrics_ci.png")
    MF.fig_sarima_and_models(); os.replace(OUT + "fig11_model_comparison.png", OUT + "fig09_model_comparison.png")
    if os.path.exists(OUT + "fig10_sarima.png"): os.remove(OUT + "fig10_sarima.png")
    MF.fig_importance(); os.replace(OUT + "fig12_feature_importance.png", OUT + "fig10_feature_importance.png")


def _forest(t, label_col, fname, title_note):
    t = pd.DataFrame(t)
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(t) + 1.4))
    for k, (a, b, c, lab) in enumerate((("XGB_B", "XGB_A", C_S, "XGBoost"), ("Ridge_B", "Ridge_A", C_R, "Ridge"))):
        mu = t[f"{a}-{b}:mean"]; lo = t[f"{a}-{b}:ci_lo"]; hi = t[f"{a}-{b}:ci_hi"]
        y = np.arange(len(t)) + (k - 0.5) * 0.28
        ax.errorbar(mu, y, xerr=[mu - lo, hi - mu], fmt="o", color=c, capsize=3, label=f"{lab}: + search minus no search")
    ax.axvline(0, color="k", lw=0.8); ax.axvspan(-0.5, 0.5, color="#dddddd", alpha=0.5, lw=0)
    ax.set_yticks(range(len(t))); ax.set_yticklabels(t[label_col], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel(f"Δ MAPE (percentage points), mean ± 95% CI {title_note}")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2, frameon=False)
    fig.savefig(OUT + fname, dpi=300, bbox_inches="tight"); plt.close(fig)


def fig11_dgp():
    t = pd.DataFrame(N["dgp"])
    for a, b in (("XGB_B", "XGB_A"), ("Ridge_B", "Ridge_A")):
        m = t.scenario.str.contains("Poisson")
        for k in ("mean", "ci_lo", "ci_hi"):   # count scenario plotted on WAPE
            if f"{a}-{b}:{k}_wape" in t:
                t.loc[m, f"{a}-{b}:{k}"] = t.loc[m, f"{a}-{b}:{k}_wape"]
    t["label"] = np.where(t.scenario.str.contains("Poisson"), t.scenario + " (WAPE)", t.scenario)
    _forest(t, "label", "fig11_mechanisms.png", "over 20 replications")


def fig12_envs():
    e = pd.read_csv(o + "rev2_envs.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, sc in zip(axs, ("beta=0.0", "beta=0.2")):
        x = e[e.scenario == sc]
        for k, (a, b, c, lab) in enumerate((("XGB_B", "XGB_A", C_S, "XGBoost"), ("Ridge_B", "Ridge_A", C_R, "Ridge"))):
            d = (x[f"{a}_MAPE"] - x[f"{b}_MAPE"]).groupby(x.history)
            hs = np.arange(d.ngroups) + (k - 0.5) * 0.25
            ax.scatter(np.repeat(hs, d.size().values), (x[f"{a}_MAPE"] - x[f"{b}_MAPE"]).values[np.argsort(x.history.values, kind="stable")],
                       s=6, color=c, alpha=0.35)
            ax.errorbar(hs, d.mean().values, yerr=1.96 * d.std().values / np.sqrt(d.size().values), fmt="o", color=c, capsize=2, label=lab)
        ax.axhline(0, color="k", lw=0.8); ax.axhspan(-0.5, 0.5, color="#dddddd", alpha=0.5, lw=0)
        ax.set_xticks(range(10)); ax.set_xticklabels([str(i + 1) for i in range(10)], fontsize=8)
        ax.set_xlabel("Synthetic search history"); ax.set_title(sc.replace("beta", "β"), fontsize=10)
    axs[0].set_ylabel("Δ MAPE from adding search (points)"); axs[0].legend(fontsize=7.5)
    fig.savefig(OUT + "fig12_search_environments.png", dpi=300); plt.close(fig)


def fig13_power():
    t = pd.DataFrame(N["power"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    r = t[t.learner == "Ridge"]
    for beta, c in zip((0.1, 0.2, 0.3), ("#a6dba0", "#5aae61", "#1b7837")):
        x = r[r.beta == beta].sort_values("T")
        axs[0].errorbar(x["T"], x.power, yerr=1.96 * x.power_se, marker="o", color=c, capsize=3, label=f"Ridge, β = {beta}")
    xg = t[t.learner == "XGB"].sort_values("T")
    axs[0].errorbar(xg["T"], xg.power, yerr=1.96 * xg.power_se, marker="s", color=C_N, ls="--", capsize=3, label="XGBoost, β = 0.2")
    axs[0].axhline(0.8, color="k", lw=0.6, ls=":"); axs[0].set_ylim(0, 1.02)
    axs[0].set_xlabel("Test period (weeks)"); axs[0].set_ylabel("Power of DM test (share significant, B better)"); axs[0].legend(fontsize=7.5)
    for beta, c in zip((0.1, 0.2, 0.3), ("#a6dba0", "#5aae61", "#1b7837")):
        x = r[r.beta == beta].sort_values("T")
        axs[1].errorbar(x["T"], x.mean_gain, yerr=[x.mean_gain - x.ci_lo, x.ci_hi - x.mean_gain], marker="o", color=c, capsize=3, label=f"β = {beta}")
    axs[1].axhline(0.5, color="k", lw=0.6, ls=":"); axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_xlabel("Test period (weeks)"); axs[1].set_ylabel("Mean MAPE reduction (points), ridge"); axs[1].legend(fontsize=7.5)
    fig.savefig(OUT + "fig13_power.png", dpi=300); plt.close(fig)


def fig14_15_olist():
    import trends_io, olist
    s = pd.read_csv(o + "olist_weekly_sales.csv", parse_dates=["Date"])
    br = trends_io.load_folder("data/trends_brazil")
    fig, axs = plt.subplots(len(olist.CATS), 1, figsize=(10, 7.2), sharex=True)
    test0 = pd.Timestamp(json.load(open(o + "olist_info.json"))["test_first"])
    for ax, (c, kw) in zip(axs, olist.CATS.items()):
        x = s[s.Category == c]
        ax.plot(x.Date, x.Units_Sold, color="k", lw=1.2, label="Items sold per week (Olist)")
        ax.axvline(test0, color="k", ls="--", lw=0.8)
        for d in pd.to_datetime(sum(olist.EVENTS.values(), [])):
            ax.axvspan(d, d + pd.Timedelta(days=7), color="#f4a582", alpha=0.4, lw=0)
        ax2 = ax.twinx(); g = trends_io.monthly_to_weekly(br[kw], x.Date, "exante") if br[kw].attrs.get("freq") == "M" else br[kw]
        g = g[(g.index >= x.Date.min()) & (g.index <= x.Date.max())]
        ax2.plot(g.index, g.values, color=C_ST, lw=1, alpha=0.8, drawstyle="steps-post"); ax2.set_ylim(0, 105); ax2.tick_params(labelsize=7)
        ax.set_title(f"{c.replace('_', ' ')}  —  search term: “{kw}”", fontsize=9, loc="left"); ax.tick_params(labelsize=7)
    fig.legend(handles=[plt.Line2D([], [], color="k"), plt.Line2D([], [], color=C_ST), Patch(color="#f4a582", alpha=0.5)],
               labels=["Items sold per week (left axis)", "Google Trends, Brazil, last complete month (right axis)", "Retail events"], fontsize=7.5,
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.92, hspace=0.45)
    fig.savefig(OUT + "fig14_olist_series.png", dpi=300); plt.close(fig)
    m = pd.read_csv(o + "olist_metrics.csv").set_index("Model")
    order = ["Naive", "MA4", "Ridge_A", "Ridge_B", "Ridge_B_placeboGT", "Ridge_B_mismatched", "XGB_A", "XGB_B", "XGB_B_placeboGT", "XGB_B_mismatched"]
    order = [x for x in order if x in m.index]
    lab = {"Naive": "Naïve", "MA4": "Mean of last 4 weeks", "Ridge_A": "Ridge, no search", "Ridge_B": "Ridge + matched search",
           "Ridge_B_placeboGT": "Ridge + placebo search", "Ridge_B_mismatched": "Ridge + mismatched keyword", "XGB_A": "XGBoost, no search",
           "XGB_B": "XGBoost + matched search", "XGB_B_placeboGT": "XGBoost + placebo search", "XGB_B_mismatched": "XGBoost + mismatched keyword"}
    col = {"Naive": "#bbb", "MA4": "#bbb", "Ridge_A": C_N, "Ridge_B": C_S, "Ridge_B_placeboGT": "#a6dba0", "Ridge_B_mismatched": "#d9f0d3",
           "XGB_A": C_N, "XGB_B": C_S, "XGB_B_placeboGT": "#a6dba0", "XGB_B_mismatched": "#d9f0d3"}
    fig, ax = plt.subplots(figsize=(9, 4))
    v = m.loc[order, "MAPE"]; lo = m.loc[order, "MAPE_lo"]; hi = m.loc[order, "MAPE_hi"]
    ax.bar(range(len(order)), v, yerr=[v - lo, hi - v], color=[col[x] for x in order], edgecolor="k", lw=0.5, capsize=3)
    for i, x in enumerate(v):
        ax.text(i, x * 0.05, f"{x:.1f}", ha="center", fontsize=7.5, color="k")
    ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[x] for x in order], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("MAPE (%), 26 test weeks, 95% CI")
    fig.savefig(OUT + "fig15_olist_results.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fns = {"arch": fig01_architecture, "keywords": fig03_keywords, "corr": fig05_corr, "coupling": fig06_coupling, "calendar": fig07_calendar,
           "main": fig08_09_10_main, "dgp": fig11_dgp, "envs": fig12_envs, "power": fig13_power, "olist": fig14_15_olist,
           "gt": fig02_gt,
           "series": lambda: (MF.fig_series(), os.replace(OUT + "fig03_simulated_series.png", OUT + "fig04_simulated_series.png"))}
    for w in (sys.argv[1:] or list(fns)):
        try:
            fns[w](); print("done", w)
        except Exception as ex:
            print("FAILED", w, repr(ex))
