"""
Extended demand simulator for revision 2 (RINENG-D-26-22476).

Adds to sim.py (which is unchanged and still produces the revision-1 experiments):
  * alternative search-demand relationships: linear (as before), saturating, threshold,
    coincident (no lead; search and demand move together), time-varying coupling (drift),
    a structural break in which the link disappears in the test year, and a random lead;
  * alternative demand structures: multiplicative (as before), additive, and low-volume Poisson counts;
  * heterogeneous categories (own seasonal phase/amplitude, promotion size and search sensitivity);
  * category-specific search series;
  * independent search environments: synthetic search histories generated from a model fitted to the
    real Google Trends index, and Google Trends sampling noise.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import sim

# Sale-event dates. 2023-2025 are the dates used in revision 1; later years are needed only for the
# longer synthetic histories of the power analysis (Diwali from the Hindu calendar; Prime Day mid-July).
DIWALI = {2023: "2023-11-12", 2024: "2024-11-01", 2025: "2025-10-20", 2026: "2026-11-08",
          2027: "2027-10-29", 2028: "2028-10-17", 2029: "2029-11-05", 2030: "2030-10-26"}
PRIME = {2023: "2023-07-15", 2024: "2024-07-20", 2025: "2025-07-12"}
for y in range(2026, 2031):
    PRIME[y] = f"{y}-07-15"
RDAY = {y: f"{y}-01-26" for y in range(2024, 2031)}

CATS = ["USBCables", "HDMICables", "WirelessUSBAdapters"]
HETERO = {  # used only when hetero=True
    "USBCables": dict(phi=30, amp=0.10, festive=1.40, beta_mult=1.5),
    "HDMICables": dict(phi=40, amp=0.20, festive=1.60, beta_mult=1.0),
    "WirelessUSBAdapters": dict(phi=20, amp=0.05, festive=1.20, beta_mult=0.5),
}


def sale_calendar(dates, festive_mult=1.40, rday_mult=1.25, prime_mult=1.20):
    dates = pd.DatetimeIndex(dates)
    fest = np.zeros(len(dates), int); rday = np.zeros(len(dates), int); prime = np.zeros(len(dates), int)
    for d in DIWALI.values():
        w = sim._week_start(d)
        for k in range(4):
            fest[dates == w - pd.Timedelta(weeks=k)] = 1
    for d in RDAY.values():
        rday[dates == sim._week_start(d)] = 1
    for d in PRIME.values():
        prime[dates == sim._week_start(d)] = 1
    mult = np.ones(len(dates))
    mult[fest == 1] *= festive_mult; mult[rday == 1] *= rday_mult; mult[prime == 1] *= prime_mult
    return mult, fest, rday, prime


# ----------------------------------------------------------------------------- synthetic search histories
def _search_design(dates):
    dates = pd.DatetimeIndex(dates)
    woy = dates.isocalendar().week.values.astype(float)
    X = {"const": np.ones(len(dates))}
    for k in (1, 2, 3):
        X[f"s{k}"] = np.sin(2 * np.pi * k * woy / 52); X[f"c{k}"] = np.cos(2 * np.pi * k * woy / 52)
    for rel in range(-3, 2):   # weeks relative to the Diwali week
        col = np.zeros(len(dates))
        for d in DIWALI.values():
            col[dates == sim._week_start(d) + pd.Timedelta(weeks=rel)] = 1
        X[f"diwali{rel:+d}"] = col
    for rel in (-1, 0, 1):
        col = np.zeros(len(dates))
        for d in RDAY.values():
            col[dates == sim._week_start(d) + pd.Timedelta(weeks=rel)] = 1
        X[f"rday{rel:+d}"] = col
    return pd.DataFrame(X, index=dates)


def fit_search_model(gt):
    """Calendar regression of the real index plus an AR(1) model of its residual."""
    X = _search_design(gt.index)
    m = sm.OLS(gt.values, X).fit()
    r = gt.values - m.predict(X)
    phi = np.corrcoef(r[1:], r[:-1])[0, 1]
    sd = np.std(r[1:] - phi * r[:-1], ddof=1)
    return {"coef": m.params, "phi": phi, "sd": sd, "r2": m.rsquared}


def generate_search(model, dates, seed):
    """New search history: same calendar structure, independent year-specific variation."""
    rng = np.random.default_rng(seed)
    X = _search_design(dates)
    mean = X.values @ model["coef"].values
    e = np.zeros(len(dates)); e[0] = rng.normal(0, model["sd"] / np.sqrt(1 - model["phi"] ** 2))
    for i in range(1, len(dates)):
        e[i] = model["phi"] * e[i - 1] + rng.normal(0, model["sd"])
    s = np.clip(mean + e, 0, None)
    s = np.round(100 * s / s.max())          # Google Trends scales each download to a maximum of 100
    return pd.Series(s, index=pd.DatetimeIndex(dates), name="GT")


def add_sampling_noise(gt, rel_sd, seed):
    """Google Trends sampling noise: multiplicative perturbation, re-rounded and rescaled to max 100."""
    if rel_sd <= 0:
        return gt
    rng = np.random.default_rng(seed)
    s = np.clip(gt.values * (1 + rng.normal(0, rel_sd, len(gt))), 0, None)
    return pd.Series(np.round(100 * s / s.max()), index=gt.index, name="GT")


# ----------------------------------------------------------------------------- simulator
def simulate2(seed=42, beta=0.2, lag=2, sigma=0.10, growth=0.15, amp=0.10, phi=30,
              festive_mult=1.40, rday_mult=1.25, prime_mult=1.20, search=None,
              coupling="linear", beta_path="constant", lag_mode="fixed", structure="multiplicative",
              hetero=False, test_weeks=52, poisson_scale=20.0):
    """search: a pandas Series (one search series for all categories) or a dict {category: Series}.
    Returns (sales, search_used) where search_used has the same type as `search`."""
    if search is None:
        search = sim.load_trends("earbuds india")
    per_cat = isinstance(search, dict)
    srs = search if per_cat else {c: search for c in CATS}
    common = None
    for s in srs.values():
        common = s.index if common is None else common.intersection(s.index)
    srs = {c: s.loc[common] for c, s in srs.items()}
    max_lag = 4 if lag_mode == "random" else lag
    dates = common[max_lag:]
    n = len(dates); t = np.arange(1, n + 1)
    woy = dates.isocalendar().week.values.astype(int)
    rng = np.random.default_rng(seed)
    base = sim.load_base_demand()
    # time path of the coupling strength
    if beta_path == "constant":
        bt = np.full(n, beta)
    elif beta_path == "drift":            # rises linearly from 0 to 2*beta (mean beta)
        bt = 2 * beta * (t - 1) / (n - 1)
    elif beta_path == "break":            # link present in the training period, absent in the test year
        bt = np.where(t <= n - test_weeks, beta, 0.0)
    else:
        raise ValueError(beta_path)
    lags = np.full(n, lag) if lag_mode == "fixed" else rng.integers(1, 5, n)   # random lead of 1-4 weeks
    rows = []
    for c in CATS:
        h = HETERO[c] if hetero else dict(phi=phi, amp=amp, festive=festive_mult, beta_mult=1.0)
        s = srs[c]; z = ((s - s.mean()) / s.std()).values
        idx0 = np.arange(max_lag, max_lag + n)
        if coupling == "coincident":
            zl = z[idx0]
        else:
            zl = z[idx0 - lags]
        b = bt * h["beta_mult"]
        if coupling in ("linear", "coincident"):
            M_eff = b * zl
        elif coupling == "saturating":   # effect levels off for large search changes
            M_eff = b * 1.3 * np.tanh(zl)
        elif coupling == "threshold":    # only above-normal search interest raises demand
            M_eff = b * 2.0 * np.maximum(0, zl - 0.5)
        else:
            raise ValueError(coupling)
        G = 1 + growth * (t - 1) / 52.0
        S = 1 + h["amp"] * np.sin(2 * np.pi * (woy - h["phi"]) / 52.0)
        P, fest, rday, prime = sale_calendar(dates, h["festive"], rday_mult, prime_mult)
        B = base[c]["base"]
        if structure == "multiplicative":
            d = B * G * S * P * np.maximum(0.2, 1 + M_eff) * rng.normal(1.0, sigma, n)
        elif structure == "additive":
            d = B * (G + (S - 1) + (P - 1) + M_eff) + B * sigma * rng.normal(0, 1, n)
        elif structure == "poisson":     # low-volume count demand; noise is Poisson only
            lam = poisson_scale * (B / min(v["base"] for v in base.values())) * G * S * P * np.maximum(0.2, 1 + M_eff)
            d = rng.poisson(lam).astype(float)
        else:
            raise ValueError(structure)
        d = np.maximum(np.round(d), 0)
        rows.append(pd.DataFrame({"Date": dates, "Category": c, "Units_Sold": d,
                                  "Festive_Sale": fest, "RepublicDay_Sale": rday, "PrimeDay_Sale": prime}))
    sales = pd.concat(rows, ignore_index=True)
    return sales, (srs if per_cat else srs[CATS[0]])
