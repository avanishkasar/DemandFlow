"""Main experiment (seed 42, beta=0.20, lag=2, sigma=0.10): all models, variants, CIs and DM tests."""
import json, time
import numpy as np, pandas as pd
import sim, pipeline as P

t0 = time.time()
sales, gt = sim.simulate(seed=42, beta=0.2)
sales.to_csv("outputs/simulated_weekly_demand_seed42.csv", index=False)
out, imp, info, df = P.run_once(sales, gt, extra_variants=True)
df.to_csv("outputs/model_input_features_seed42.csv", index=False)
out.to_csv("outputs/test_predictions_seed42.csv", index=False)
imp.to_csv("outputs/feature_importance_gain_seed42.csv", header=["gain"])
models = ["Naive", "SeasonalNaive", "SARIMA_orig", "SARIMA_sel", "SARIMAX", "Ridge_B", "XGB_A", "XGB_B",
          "XGB_B_lagsonly", "XGB_B_now", "XGB_B_placeboGT", "Ridge_A", "Ridge_B_placeboGT", "XGB_B_placeboSyn", "Ridge_B_placeboSyn", "XGB_B_noDemandLags", "XGB_A_raw", "XGB_B_raw", "XGB_B_orig", "XGB_A_stdcal", "XGB_B_stdcal", "Ridge_A_stdcal", "Ridge_B_stdcal"]
rows = []
for m in models:
    r = P.metrics(out["y"], out[m]); lo, hi = P.block_bootstrap_ci(out, m, n_boot=1000)
    row = {"Model": m}
    for k in ("RMSE", "MAE", "MAPE", "R2"):
        row[k] = r[k]; row[k + "_lo"] = lo[k]; row[k + "_hi"] = hi[k]
    for c in out["Category"].unique():
        s = out[out["Category"] == c]
        row["R2_" + c] = P.metrics(s["y"], s[m])["R2"]
        row["MAPE_" + c] = P.metrics(s["y"], s[m])["MAPE"]
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv("outputs/table_main_metrics_ci.csv", index=False)
dm = []
# Table 7 family: 12 pre-specified comparisons; Holm adjustment within each loss function
# revision 3: 14 comparisons (the two non-circular placebo comparisons added)
pairs = [("XGB_B", "XGB_A"), ("Ridge_B", "Ridge_A"), ("XGB_B", "XGB_B_placeboGT"), ("Ridge_B", "Ridge_B_placeboGT"),
         ("XGB_B", "XGB_B_placeboSyn"), ("Ridge_B", "Ridge_B_placeboSyn"),
         ("XGB_B", "Ridge_B"), ("XGB_B", "SARIMAX"), ("Ridge_B", "SARIMAX"), ("SARIMAX", "SARIMA_sel"),
         ("XGB_B", "SARIMA_sel"), ("Ridge_B", "SARIMA_sel"), ("XGB_B", "SeasonalNaive"), ("Ridge_B", "SeasonalNaive")]
for a, b in pairs:
    for kind in ("ape", "se"):
        s_, p = P.dm_test(P.weekly_loss(out, a, kind), P.weekly_loss(out, b, kind))
        dm.append({"Model_1": a, "Model_2": b, "loss": kind, "DM_HLN": s_, "p_value": p})
dm = pd.DataFrame(dm)
from statsmodels.stats.multitest import multipletests
dm["p_holm"] = np.nan
for kind in ("ape", "se"):
    m = dm.loss == kind
    dm.loc[m, "p_holm"] = multipletests(dm.loc[m, "p_value"], method="holm")[1]
dm.to_csv("outputs/table_dm_tests_seed42.csv", index=False)
import stats_rev2 as SR
cw = []
for a, b in [("XGB_A", "XGB_B"), ("Ridge_A", "Ridge_B"), ("XGB_A_stdcal", "XGB_B_stdcal"), ("Ridge_A_stdcal", "Ridge_B_stdcal")]:
    t_, p_ = SR.clark_west(out, a, b); cw.append({"nested": a, "larger": b, "CW_t": t_, "p_one_sided": p_})
pd.DataFrame(cw).to_csv("outputs/table_clark_west_seed42.csv", index=False); print(pd.DataFrame(cw))
info["runtime_s"] = time.time() - t0
json.dump(info, open("outputs/run_info_seed42.json", "w"), indent=2, default=str)
pd.set_option("display.width", 250)
print(res[["Model", "RMSE", "RMSE_lo", "RMSE_hi", "MAE", "MAPE", "MAPE_lo", "MAPE_hi", "R2", "R2_lo", "R2_hi"]].round(3).to_string())
print(res[["Model"] + [c for c in res.columns if c.startswith("R2_") and not c.endswith(("lo", "hi"))]].round(3).to_string())
print(dm.round(4).to_string()); print(json.dumps(info, indent=1, default=str)); print(imp.head(12))
