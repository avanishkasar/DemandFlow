"""Revision 3: how much of ridge regression's gain from search features depends on the demand-level input log MA4?

Same simulations as the coupling grid (20 seeds x 5 values of beta, weekly 'earbuds' download 1), ridge only.
For each run, Models A and B are fitted with and without log_MA4 (penalty tuned within the run for each feature set,
rolling origin with refits every 4 weeks). Writes outputs/rev3_ridge_level_check.csv.
"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import sim2, pipeline as P
from run_rev2 import FEATS_A_EVENT, FEATS_B_EVENT

SETS = {"A": FEATS_A_EVENT, "B": FEATS_B_EVENT,
        "A_noLevel": [f for f in FEATS_A_EVENT if f != "log_MA4"], "B_noLevel": [f for f in FEATS_B_EVENT if f != "log_MA4"]}


def job(args):
    beta, seed = args
    sales, g = sim2.simulate2(seed=seed, beta=beta)
    df = P.build_features(sales, g)
    dates = np.sort(df["Date"].unique()); test_dates = dates[-P.TEST_WEEKS:]
    train0 = df[df["Date"] < test_dates[0]]
    row = {"beta": beta, "seed": seed}
    for name, feats in SETS.items():
        a = P.tune_ridge(train0, feats)
        preds = []
        for b in range(0, len(test_dates), P.REFIT_EVERY):
            tr = df[df["Date"] < test_dates[b]]; te = df[df["Date"].isin(test_dates[b:b + P.REFIT_EVERY])]
            preds.append(pd.Series(P.fit_predict_ridge(tr, te, feats, a), index=te.index))
        p = pd.concat(preds); y = df.loc[p.index, "Units_Sold"]
        row[f"Ridge_{name}_MAPE"] = P.metrics(y, p)["MAPE"]
    return row


if __name__ == "__main__":
    jobs = [(b, s) for b in (0.0, 0.1, 0.2, 0.3, 0.4) for s in range(1, 21)]
    with Pool(2) as pool:
        rows = pool.map(job, jobs)
    d = pd.DataFrame(rows)
    d.to_csv("outputs/rev3_ridge_level_check.csv", index=False)
    d["gain_with_level"] = d.Ridge_B_MAPE - d.Ridge_A_MAPE
    d["gain_without_level"] = d.Ridge_B_noLevel_MAPE - d.Ridge_A_noLevel_MAPE
    print(d.groupby("beta").mean(numeric_only=True).drop(columns="seed").round(2).to_string())
