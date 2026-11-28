"""Reads Google Trends CSV exports (old 'Category:' format and the newer 'Time,<keyword>' format)."""
import io, re
from pathlib import Path
import numpy as np, pandas as pd


def read_trends_csv(path):
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    start = next(i for i, l in enumerate(raw) if re.match(r'^"?(Week|Time|Date|Day|Month)"?,', l.strip()))
    df = pd.read_csv(io.StringIO("\n".join(raw[start:])))
    date_col, val_col = df.columns[0], df.columns[1]
    kw = re.sub(r":\s*\(.*\)$", "", str(val_col)).strip().strip('"')
    s = df[val_col].astype(str).str.replace("<1", "0.5", regex=False)
    s = pd.to_numeric(s, errors="coerce")
    d = pd.to_datetime(df[date_col].astype(str).str.slice(0, 10), errors="coerce")
    out = pd.Series(s.values, index=d, name=kw).dropna()
    if is_monthly(out):
        out.attrs["freq"] = "M"          # monthly export: index = first day of the month
        return kw.lower(), out.astype(float)
    out.index = out.index - pd.to_timedelta((out.index.weekday + 1) % 7, unit="D")   # week starts on Sunday
    out.attrs["freq"] = "W"
    return kw.lower(), out.astype(float)


def is_monthly(s):
    return len(s) > 2 and (s.index.day == 1).all() and pd.Series(s.index).diff().dt.days.dropna().min() >= 28


def monthly_to_weekly(m, weeks, mode="exante"):
    """Maps a monthly Google Trends index onto weeks that start on Sunday.

    mode="exante": the value of week w is the index of the last calendar month that is complete when week w ends
                   (so lag 1 of the target week only uses months that are complete before that week starts); this
                   is what a forecaster could actually have known, and is used for the real-data (Olist) check.
    mode="interp": linear interpolation between mid-month points; used only to build smooth weekly search
                   environments for the simulation, where the search series is part of the data-generating process.
    """
    weeks = pd.DatetimeIndex(weeks)
    if mode == "exante":
        per = (weeks + pd.Timedelta(days=7)).to_period("M") - 1
        mp = pd.Series(m.values, index=m.index.to_period("M"))
        v = mp.reindex(per).values
        return pd.Series(v, index=weeks).ffill().bfill()
    mid = m.index + pd.Timedelta(days=14)
    x = np.concatenate([mid.values.astype("datetime64[D]").astype(float)])
    y = np.interp(weeks.values.astype("datetime64[D]").astype(float), x, m.values)
    return pd.Series(y, index=weeks)


def load_folder(folder):
    """Returns {keyword: Series}. Repeated downloads of one keyword are returned as '<keyword>#2', '#3'."""
    res = {}
    for f in sorted(Path(folder).glob("*.csv")):
        kw, s = read_trends_csv(f)
        k = kw
        i = 2
        while k in res:
            k = f"{kw}#{i}"; i += 1
        res[k] = s
    return res
