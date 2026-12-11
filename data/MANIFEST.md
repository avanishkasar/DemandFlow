# Data manifest (revision 3)

All Google Trends files are unedited CSV exports from https://trends.google.com (Explore), saved as downloaded.
Common query settings: search type **Web search**, category **All categories**, property **Google Search**,
one keyword per export (each export is scaled to its own maximum of 100). Values marked "<1" are read as 0.5.

## India, weekly exports (drive the simulation and the forecasting models)

| File | Keyword | Region | Time range | Resolution | Download |
|---|---|---|---|---|---|
| trends_india/weekly/earbuds_download1.csv | earbuds | India | 2023-02-26 to 2026-02-22 | weekly (157 weeks, Sunday–Saturday) | 9 December 2026 (download 1) |
| trends_india/weekly/earbuds_download2.csv | earbuds | India | same | weekly | 10 December 2026 (download 2) |
| trends_india/weekly/usb_cable_download1.csv | usb cable | India | same | weekly | 9 December 2026 (download 1) |
| trends_india/weekly/usb_cable_download2.csv | usb cable | India | same | weekly | 10 December 2026 (download 2) |
| trends_india/weekly/hdmi_cable_download1.csv | hdmi cable | India | same | weekly | 9 December 2026 (download 1) |
| trends_india/weekly/hdmi_cable_download2.csv | hdmi cable | India | same | weekly | 10 December 2026 (download 2) |

Download 1 is used to generate simulated demand and as the model input; download 2 is used only to measure
Google Trends sampling variability (Section 4.6). A weekly value refers to the week that starts on its date and is
complete when that week ends; models use lags of one to four complete weeks.

## India, monthly exports (keyword comparison; keywords without a weekly export)

Downloaded on 27 November 2026; time range set to 2023-02-26 to 2026-11-27; Google Trends returned monthly values
(the files hold February 2023 to February 2026, 37 months, as exported).

| File | Keyword |
|---|---|
| trends_india/earbuds.csv | earbuds |
| trends_india/usb_cable.csv | usb cable |
| trends_india/hdmi_cable.csv | hdmi cable |
| trends_india/wifi_adapter.csv | wifi adapter |
| trends_india/usb_c_cable.csv | usb c cable |
| trends_india/wifi_dongle.csv | wifi dongle |
| trends_india/smartwatch.csv | smartwatch |

For keywords that exist only as monthly exports (wifi adapter, usb c cable, wifi dongle, smartwatch), simulated
demand follows a smooth weekly path (linear interpolation between mid-month points), but the forecasting models
see only the value of the last calendar month that is complete before the forecast week
(`trends_io.monthly_to_weekly(..., "exante")`). No interpolated value is ever a model input.

## Brazil, monthly exports (Olist check)

Downloaded on 27 November 2026; region Brazil; time range 2017-01-01 to 2026-11-27; Google Trends returned monthly
values; the analysis uses December 2016 to September 2018. Files in trends_brazil/: cabo usb, cabo hdmi,
fone de ouvido, celular, relógio, mouse, black friday. Models see the last complete month only.

## Other data

* amazon.csv: Amazon India product catalogue (Kaggle "Amazon Sales Dataset"), used only to set base demand.
* olist/: Olist Brazilian E-Commerce Public Dataset (Kaggle, CC BY-NC-SA 4.0).
* google_trends_earbuds_india.csv, google_trends_smart_watches.csv: weekly files used in revision 1. **Origin
  unverified** (they follow the seasonal curve of the synthetic fallback in the original download script); kept
  only for comparison and never used to generate demand or as a model input.

## Preprocessing scripts

* `trends_io.py`: reads every export format; `monthly_to_weekly(mode="exante")` gives the last complete month.
* `sim.py` (`load_weekly`, `load_trends`) and `run_rev2.py` (`india_keywords`): which series drives demand and which
  series the models see.
* `check_timing.py`: verifies that every search input uses only weeks or months completed before the forecast week.
