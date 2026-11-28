"""
Real-data validation on the Olist Brazilian e-commerce dataset (revision 2, Section 4.9).

Target: weekly number of order items sold (orders not cancelled or unavailable) in four categories,
weeks starting on Sunday, 29 January 2017 to 12 August 2018 (earlier weeks are the platform's ramp-up;
the last weeks of the public extract are incomplete).
Search signal: Google Trends for Brazil (web search), one matched keyword per category.
Same leakage-free features and rolling origin as the simulation study; 26-week test period.
"""
import sys, json
import numpy as np, pandas as pd
import pipeline as P
import trends_io

DATA = "data/olist/"
CATS = {"computers_accessories": "cabo usb", "electronics": "fone de ouvido",
        "telephony": "celular", "watches_gifts": "relógio"}
MISMATCH = {"computers_accessories": "relógio", "electronics": "celular",       # negative control:
            "telephony": "cabo usb", "watches_gifts": "fone de ouvido"}           # another category's keyword
START, END = "2017-01-29", "2018-08-12"
TEST_WEEKS = 26
# Brazilian retail calendar (week starting Sunday); the gift dates flag the week BEFORE the holiday
EVENTS = {
    "Event_BlackFriday": ["2017-11-19", "2017-11-26"],
    "Event_Christmas": ["2017-12-10", "2017-12-17"],
    "Event_GiftDates": ["2017-05-07", "2017-06-04", "2018-05-06", "2018-06-03"],   # Mother's Day, Dia dos Namorados
}
EV = ["Event_BlackFriday", "Event_Christmas", "Event_GiftDates"]
CAL = ["Week_of_Year", "Month", "sin1", "cos1"] + EV + [f"{e}_{k}" for e in EV for k in ("pre1", "post1", "post2")] + ["Category_Encoded"]
FEATS_A = CAL + P.DEM
FEATS_B = FEATS_A + P.GT_LAGS + P.GT_DER


def weekly_sales():
    o = pd.read_csv(DATA + "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp"])
    i = pd.read_csv(DATA + "olist_order_items_dataset.csv")
    p = pd.read_csv(DATA + "olist_products_dataset.csv")
    t = pd.read_csv(DATA + "product_category_name_translation.csv")
    o = o[~o.order_status.isin(["canceled", "unavailable"])]
    d = i.merge(o[["order_id", "order_purchase_timestamp"]], on="order_id") \
         .merge(p[["product_id", "product_category_name"]], on="product_id") \
         .merge(t, on="product_category_name", how="left")
    ts = d.order_purchase_timestamp.dt.normalize()
    d["Date"] = ts - pd.to_timedelta((ts.dt.weekday + 1) % 7, unit="D")
    d = d[d.product_category_name_english.isin(CATS) & (d.Date >= START) & (d.Date <= END)]
    w = d.groupby(["product_category_name_english", "Date"]).size().rename("Units_Sold").reset_index()
    full = pd.MultiIndex.from_product([list(CATS), pd.date_range(START, END, freq="W-SUN")], names=["Category", "Date"])
    w = w.rename(columns={"product_category_name_english": "Category"}).set_index(["Category", "Date"]).reindex(full, fill_value=0).reset_index()
    for k, days in EVENTS.items():
        w[k] = w.Date.isin(pd.to_datetime(days)).astype(int)
    return w


def features(sales, search):
    df = P.build_features(sales.assign(Festive_Sale=0, RepublicDay_Sale=0, PrimeDay_Sale=0), search)
    return df


def run(search_by_cat, alt=None, params=None):
    sales = weekly_sales()
    df = features(sales, search_by_cat)
    dates = np.sort(df.Date.unique()); test_dates = dates[-TEST_WEEKS:]
    tr0 = df[df.Date < test_dates[0]]
    if params is None:
        params = {"ridge_A": P.tune_ridge(tr0, FEATS_A, fold_len=8), "ridge_B": P.tune_ridge(tr0, FEATS_B, fold_len=8),
                  "xgb_A": {**P.tune_xgb(tr0, FEATS_A, fold_len=8)[0], "n_jobs": 2},
                  "xgb_B": {**P.tune_xgb(tr0, FEATS_B, fold_len=8)[0], "n_jobs": 2}}
    variants = {"placeboGT": {c: pd.Series(np.roll(s.values, 52), index=s.index) for c, s in search_by_cat.items()}}
    variants.update(alt or {})
    test = df[df.Date.isin(test_dates)]
    out = test[["Date", "Category", "Units_Sold"]].rename(columns={"Units_Sold": "y"}).copy()
    out["Naive"] = test["lag1"].values
    out["MA4"] = test["MA4"].values
    cols = {k: [] for k in ("Ridge_A", "Ridge_B", "XGB_A", "XGB_B")}
    for b in range(0, TEST_WEEKS, P.REFIT_EVERY):
        blk = test_dates[b:b + P.REFIT_EVERY]
        tr = df[df.Date < blk[0]]; te = df[df.Date.isin(blk)]
        cols["Ridge_A"].append(pd.Series(P.fit_predict_ridge(tr, te, FEATS_A, params["ridge_A"]), index=te.index))
        cols["Ridge_B"].append(pd.Series(P.fit_predict_ridge(tr, te, FEATS_B, params["ridge_B"]), index=te.index))
        cols["XGB_A"].append(pd.Series(P.fit_predict_xgb(tr, te, FEATS_A, params["xgb_A"])[0], index=te.index))
        cols["XGB_B"].append(pd.Series(P.fit_predict_xgb(tr, te, FEATS_B, params["xgb_B"])[0], index=te.index))
    for k, v in cols.items():
        out[k] = pd.concat(v).loc[test.index].values
    for name, s in variants.items():
        dfv = features(sales, s); pp = []
        for b in range(0, TEST_WEEKS, P.REFIT_EVERY):
            blk = test_dates[b:b + P.REFIT_EVERY]
            tr = dfv[dfv.Date < blk[0]]; te = dfv[dfv.Date.isin(blk)]
            pp.append(pd.DataFrame({"Date": te.Date, "Category": te.Category,
                                    f"Ridge_B_{name}": P.fit_predict_ridge(tr, te, FEATS_B, params["ridge_B"]),
                                    f"XGB_B_{name}": P.fit_predict_xgb(tr, te, FEATS_B, params["xgb_B"])[0]}))
        out = out.merge(pd.concat(pp), on=["Date", "Category"])
    info = {"weeks_total": int(sales.Date.nunique()), "feature_weeks": int(df.Date.nunique()),
            "train0_weeks": int(tr0.Date.nunique()), "test_first": str(pd.Timestamp(test_dates[0]).date()),
            "test_last": str(pd.Timestamp(test_dates[-1]).date()), "params": params,
            "units_by_cat": sales.groupby("Category").Units_Sold.sum().to_dict()}
    return out, info, sales


if __name__ == "__main__":
    kw = trends_io.load_folder("data/trends_brazil")
    # The Brazil exports for 2017-2018 are monthly; each week receives the index of the last month that is complete
    # by the end of that week, so search lag 1 of a target week never uses the month in which that week falls.
    wk = pd.date_range(START, END, freq="W-SUN")
    kw = {k: (trends_io.monthly_to_weekly(v, wk, "exante") if v.attrs.get("freq") == "M" else v) for k, v in kw.items()}
    search = {c: kw[k] for c, k in CATS.items()}
    alt = {"mismatched": {c: kw[k] for c, k in MISMATCH.items()}}
    if "black friday" in kw:
        alt["blackfriday"] = {c: kw["black friday"] for c in CATS}
    out, info, sales = run(search, alt)
    sales.to_csv("outputs/olist_weekly_sales.csv", index=False)
    out.to_csv("outputs/olist_test_predictions.csv", index=False)
    json.dump(info, open("outputs/olist_info.json", "w"), indent=1, default=str)
    models = [c for c in out.columns if c not in ("Date", "Category", "y")]
    rows = []
    for m in models:
        r = P.metrics(out.y, out[m]); lo, hi = P.block_bootstrap_ci(out, m, n_boot=1000)
        row = {"Model": m, **r, **{k + "_lo": lo[k] for k in r}, **{k + "_hi": hi[k] for k in r}}
        for c in out.Category.unique():
            s = out[out.Category == c]; row["MAPE_" + c] = P.metrics(s.y, s[m])["MAPE"]
        rows.append(row)
    pd.DataFrame(rows).to_csv("outputs/olist_metrics.csv", index=False)
    dm = []
    for a, b in [("Ridge_B", "Ridge_A"), ("XGB_B", "XGB_A"), ("Ridge_B", "Ridge_B_placeboGT"), ("XGB_B", "XGB_B_placeboGT"),
                 ("Ridge_B", "Ridge_B_mismatched"), ("XGB_B", "XGB_B_mismatched"), ("Ridge_A", "MA4"), ("XGB_A", "MA4"),
                 ("Ridge_B", "MA4"), ("XGB_B", "MA4"), ("Ridge_A", "Naive")]:
        for kind in ("ape", "se"):
            s, p = P.dm_test(P.weekly_loss(out, a, kind), P.weekly_loss(out, b, kind))
            dm.append({"Model_1": a, "Model_2": b, "loss": kind, "DM_HLN": s, "p_value": p})
    pd.DataFrame(dm).to_csv("outputs/olist_dm.csv", index=False)
    print(pd.DataFrame(rows)[["Model", "MAPE", "MAPE_lo", "MAPE_hi", "WAPE"]].round(2).to_string())
    print(pd.DataFrame(dm).round(3).to_string()); print(info)
