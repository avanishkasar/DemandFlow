"""Ex-ante launch-window selection (Appendix A, revision 2).

The recommendation is made once, at a fixed origin (the first week of August of the test year), using only
data observed before that week. Models without search features (Model A) forecast the next 20 weeks
recursively (each forecast feeds the lags of the next week); search values after the origin are unknown,
so Model B cannot be used beyond its shortest lag. The module recommends the 5-week window with the
highest total forecast and is compared with the window of highest simulated demand and with a rule that
uses only the published sale calendar."""
import json
import numpy as np, pandas as pd
import sim2, pipeline as P

ORIGIN = pd.Timestamp("2025-08-03")
H, W = 20, 5


def recursive_forecast(df, model_fn, feats):
    hist = {c: df[(df.Category == c) & (df.Date < ORIGIN)].sort_values("Date").Units_Sold.tolist() for c in df.Category.unique()}
    fut = df[(df.Date >= ORIGIN)].sort_values(["Date", "Category"])
    dates = sorted(fut.Date.unique())[:H]
    preds = []
    for d in dates:
        rows = fut[fut.Date == d].copy()
        for i, r in rows.iterrows():
            h = hist[r.Category]
            l = h[-4:][::-1]
            ma4 = max(np.mean(l), 0.5); ma2 = np.mean(l[:2])
            for k in range(4):
                rows.loc[i, f"rel_lag{k + 1}"] = l[k] / ma4
            rows.loc[i, "rel_MA2"] = ma2 / ma4; rows.loc[i, "log_MA4"] = np.log(ma4); rows.loc[i, "MA4"] = ma4
        p = model_fn(rows)
        for (i, r), v in zip(rows.iterrows(), p):
            hist[r.Category].append(max(v, 0)); preds.append((d, r.Category, v))
    return pd.DataFrame(preds, columns=["Date", "Category", "pred"])


def best_window(s):
    r = s.rolling(W).sum(); end = r.idxmax(); i = list(s.index).index(end)
    return list(s.index[i - W + 1:i + 1])


def one(seed, prm):
    sales, g = sim2.simulate2(seed=seed, beta=0.2)
    df = P.build_features(sales, g)
    tr = df[df.Date < ORIGIN]
    res = {"seed": seed}
    truth = df[(df.Date >= ORIGIN)].groupby("Date").Units_Sold.sum().sort_index().iloc[:H]
    tw = best_window(truth)
    fest = sorted(df[(df.Festive_Sale == 1) & (df.Date >= ORIGIN)].Date.unique())
    for name, fn in (("Ridge_A", lambda rows: P.fit_predict_ridge(tr, rows, P.FEATS_A, prm["ridge_alpha"]["A"])),
                     ("XGB_A", lambda rows: P.fit_predict_xgb(tr, rows, P.FEATS_A, prm["xgb_params_a"])[0])):
        f = recursive_forecast(df, fn, P.FEATS_A).groupby("Date").pred.sum().sort_index()
        win = best_window(f)
        res[f"{name}_start"] = str(win[0].date()); res[f"{name}_overlap_true"] = len(set(win) & set(tw))
        res[f"{name}_overlap_fest"] = len(set(win) & set(fest))
        res[f"{name}_WAPE_h1_20"] = float(np.sum(np.abs(f.values - truth.values)) / truth.sum() * 100)
    # calendar rule: the four festive-sale weeks plus the week after
    cal = fest[:4] + [fest[3] + pd.Timedelta(weeks=1)] if len(fest) >= 4 else fest
    res["Calendar_overlap_true"] = len(set(cal) & set(tw))
    res["true_start"] = str(tw[0].date())
    return res


if __name__ == "__main__":
    prm = json.load(open("outputs/rev2_tuning.json"))["dgp:Reference (linear, multiplicative)"]
    rows = [one(s, prm) for s in range(1, 21)]
    r = pd.DataFrame(rows); r.to_csv("outputs/rev2_launch_exante.csv", index=False)
    print(r.describe().round(2).T)
    print(r[["true_start", "Ridge_A_start", "XGB_A_start"]].value_counts().head())
