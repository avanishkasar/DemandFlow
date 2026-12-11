# DemandFlow – revision 3 reproduction package (RINENG-D-26-22476)

Reproduces every number, table and figure of the revised manuscript
"When do Google Trends features improve e-commerce demand forecasts? A leakage-free evaluation with negative controls, controlled simulation and a real-data check".

## Contents
| File | Purpose |
|---|---|
| `data/amazon.csv` | Amazon India product catalogue (sets category scale) |
| `data/google_trends_earbuds_india.csv`, `data/google_trends_smart_watches.csv` | Revision-1 weekly files. **Origin unverified** (they follow the synthetic fallback curve of the original fetch script); used only for comparison, never to drive an experiment |
| `data/trends_india/weekly/*_download1.csv`, `*_download2.csv` | Weekly Google Trends exports (India; earbuds, usb cable, hdmi cable), downloaded 9 and 10 December 2026. Download 1 drives demand and is the model input; download 2 measures sampling noise |
| `data/trends_india/*.csv`, `data/trends_brazil/*.csv` | Monthly Google Trends exports (India: other keywords; Brazil). Models see only the last complete month (`trends_io.monthly_to_weekly(..., 'exante')`) |
| `data/MANIFEST.md` | Query settings, resolution and download date of every Google Trends export |
| `data/olist/` | Olist Brazilian E-Commerce Public Dataset (Kaggle, CC BY-NC-SA 4.0) |
| `sim.py`, `sim2.py` | Demand simulator (reference setting; alternative mechanisms, structures, synthetic search histories, sampling noise) |
| `trends_io.py` | Reads Google Trends exports; maps monthly values to weeks without look-ahead |
| `pipeline.py` | Leakage-free features (incl. event-relative calendar), models, rolling origin, bootstrap CIs, DM test |
| `stats_rev2.py` | Paired t CIs, Wilcoxon, TOST equivalence (delta = 0.5), Holm, Clark–West, variance components |
| `check_timing.py` | Verifies that no model input uses search values from the forecast week or later; rescaling invariance |
| `ridge_level_check.py` | Ridge regression with and without the demand-level input (Section 4.2) |
| `select_sarima.py`, `run_main.py` | SARIMA selection; illustrative run (Tables 8–10) |
| `run_rev2.py` | Experiments: `beta`, `beta_stdcal`, `calcheck`, `dgp`, `envs`, `noise`, `sens` (last complete month, second download), `keywords`, `altkw`, `power` |
| `olist.py` | Real-data check on Olist (Table 14) |
| `keyword_relevance.py` | Keyword relevance (Table 2) and Olist keyword correlations |
| `launch_exante.py` | Launch window chosen in advance (Appendix A) |
| `leakage_audit.py` | Audit of the original pipeline (Table 5) |
| `summarize2.py` | Collects all quoted numbers into `outputs/numbers3.json` and tables into `outputs/tables_rev3.xlsx` |
| `make_figures2.py`, `make_graphical_abstract2.py` | All figures and the graphical abstract |
| `outputs/` | All revision-3 results (CSV/XLSX/JSON) |
| `outputs_r2/` | Revision-2 results, kept for comparison |

## Reproduce
```
pip install -r requirements.txt
python run_all.py            # full run
python run_all.py --quick    # illustrative run, Olist check, summary and figures
```
Seeds: simulator 42 (illustrative run), 1–20 (replications), 1000 (pilot tuning), 5001–5010 and 9001–9030 (synthetic search histories); XGBoost random_state = 42. Synthetic placebo: seed + 4242 per run; assumed sampling noise: seed + 777.
