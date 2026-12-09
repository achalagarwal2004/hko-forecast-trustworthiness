"""PM3 Pillar 1 - How good is HKO, really? Baselines and the skill horizon (13 stations).

Scored forecasts: Task 1 multistation table, non-gale, observed speed present, leads 1-8,
target dates 2023-01-02 .. 2026-01-09 (all three years).
Score: Winkler interval score, alpha = 0.2 (width + 10 x km/h outside the band; lower = better).

Forecasts compared at every station x lead:
  HKO raw         HKO's Beaufort band as issued
  HKO corrected   station-corrected 80% band (H1 method). Derived in 3 steps:
                  (1) for one station, take two years of HKO forecasts and observed wind;
                  (2) fit two quantile-regression lines, obs ~ forecast force + season + lead,
                      for the 10th and 90th percentiles (the line below which 10% / 90% of days fall);
                  (3) for the third year, plug in HKO's forecast -> lower and upper edge of the
                      corrected band. Rotated so each year is predicted by a model that never saw it.
Baselines (no skill needed):
  Constant        always "force 4" (19.5-30.5 km/h), HKO's most common forecast
  Climatology     station's own 10th-90th percentile for that calendar date (+/-7 days), pre-2023 records
  Persistence     Beaufort band of the station's observed wind on the day before issue
Skill vs a baseline = 1 - IS_forecast / IS_baseline. Skill horizon = the longest lead L such that
skill is significantly > 0 (95% date-bootstrap CI above 0) at every lead 1..L.
"""
from pathlib import Path
import warnings, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
H = Path(__file__).resolve().parent; T1 = H.parent; TB = H / "tables"
RNG = np.random.default_rng(2026); ALPHA = .2; NB = 1000
ORDER = ["TC", "GI", "WGL", "CCH", "SC", "HKA", "LFS", "SE", "SF", "KP", "SHA", "TKL", "JKB"]
BEAU = {0: (0, 1), 1: (2, 6), 2: (7, 12), 3: (13, 19), 4: (20, 30), 5: (31, 40), 6: (41, 51), 7: (52, 62),
        8: (63, 75), 9: (76, 87), 10: (88, 103), 11: (104, 117), 12: (118, 999)}
def force_band(k):
    k = np.asarray(k, float); lo = np.full(k.shape, np.nan); hi = lo.copy()
    for f, (a, b) in BEAU.items():
        m = (k >= max(0, a - .5)) & (k < b + .5); lo[m] = max(0, a - .5); hi[m] = b + .5
    return lo, hi
def iscore(lo, hi, y, a=ALPHA):
    return (hi - lo) + (2 / a) * np.clip(lo - y, 0, None) + (2 / a) * np.clip(y - hi, 0, None)

x = pd.read_csv(T1 / "eda_pm2/tables/multistation_scored.csv.gz", parse_dates=["target_date", "issue_date"])
x = x[x.lead_time_days.between(1, 8)].dropna(subset=["obs_speed", "expected_speed_min_kmh"]).copy()
x = x.rename(columns={"lead_time_days": "lead", "expected_speed_min_kmh": "hko_lo", "expected_speed_max_kmh": "hko_hi"})
x["yr"] = x.target_date.dt.year.clip(upper=2025)          # 2026-01 targets join 2025

# raw observations
raw = pd.read_csv(T1 / "data/raw/actuals_multistation/hko_wind_13stations_daily.csv")
raw = raw[raw["var"] == "WSPD"].copy(); raw["v"] = pd.to_numeric(raw.value, errors="coerce")
raw["date"] = pd.to_datetime(dict(year=raw.year, month=raw.month, day=raw.day)); raw = raw.dropna(subset=["v"])

# climatology: pre-2023, +/-7 calendar days (circular day-of-year)
pre = raw[raw.date < "2023-01-01"].copy(); pre["doy"] = pre.date.dt.dayofyear.clip(upper=365)
clim = []
for st, g in pre.groupby("station"):
    d, v = g.doy.values, g.v.values
    for doy in range(1, 366):
        dist = np.minimum(np.abs(d - doy), 365 - np.abs(d - doy)); w = v[dist <= 7]
        clim.append((st, doy, np.percentile(w, 10), np.percentile(w, 90), np.median(w)))
clim = pd.DataFrame(clim, columns=["station", "doy", "clim_lo", "clim_hi", "clim_med"])
x["doy"] = x.target_date.dt.dayofyear.clip(upper=365)
x = x.merge(clim, on=["station", "doy"], how="left")
st_med = pre.groupby("station").v.median().rename("station_median_pre2023")

# persistence: obs on issue_date - 1
p = raw[["station", "date", "v"]].rename(columns={"date": "pdate", "v": "persist_obs"})
x["pdate"] = x.issue_date - pd.Timedelta(days=1)
x = x.merge(p, on=["station", "pdate"], how="left")
x["per_lo"], x["per_hi"] = force_band(x.persist_obs)
x["con_lo"], x["con_hi"] = 19.5, 30.5

# corrected HKO: per station, leave-one-year-out quantile regression
F = "obs_speed ~ forecast_force_repr + C(season) + lead"
parts = []
for st, g in x.groupby("station"):
    for ty in (2023, 2024, 2025):
        tr, te = g[g.yr != ty], g[g.yr == ty].copy()
        q = {a: smf.quantreg(F, tr).fit(q=a, max_iter=5000).predict(te) for a in (.1, .9)}
        te["cor_lo"] = np.minimum(q[.1], q[.9]).clip(lower=0); te["cor_hi"] = np.maximum(q[.1], q[.9])
        parts.append(te)
x = pd.concat(parts)
x = x.dropna(subset=["per_lo", "clim_lo"]).reset_index(drop=True)
y = x.obs_speed.values
SRC = {"hko": ("hko_lo", "hko_hi"), "cor": ("cor_lo", "cor_hi"), "con": ("con_lo", "con_hi"),
       "clim": ("clim_lo", "clim_hi"), "per": ("per_lo", "per_hi")}
for s, (lo, hi) in SRC.items():
    for a in (.1, .2, .5):
        x[f"is_{s}_{str(a)[2:]}"] = iscore(x[lo].values, x[hi].values, y, a)
    x[f"hit_{s}"] = ((y >= x[lo]) & (y < x[hi])).astype(float); x[f"w_{s}"] = x[hi] - x[lo]
x["is_hko"], x["is_cor"], x["is_con"], x["is_clim"], x["is_per"] = (x[f"is_{s}_2"] for s in SRC)
x.to_csv(TB / "p1_rows.csv.gz", index=False, compression="gzip")

# skill by station x lead with date bootstrap
def skill_ci(g, num, den):
    d = g.groupby("target_date")[[num, den]].sum(); n = len(d)
    W = RNG.multinomial(n, np.ones(n) / n, size=NB); t = W @ d.values; sk = 1 - t[:, 0] / t[:, 1]
    return 1 - d[num].sum() / d[den].sum(), np.percentile(sk, 2.5), np.percentile(sk, 97.5)
rows = []
for (st, k), g in x.groupby(["station", "lead"]):
    for fc in ("hko", "cor"):
        for b in ("con", "clim", "per"):
            v, lo, hi = skill_ci(g, f"is_{fc}", f"is_{b}")
            rows.append({"station": st, "lead": k, "forecast": fc, "baseline": b, "skill": v, "lo": lo, "hi": hi})
sk = pd.DataFrame(rows); sk.to_csv(TB / "p1_skill_by_station_lead.csv", index=False)
def horizon(g):
    g = g.sort_values("lead"); L = 0
    for _, r in g.iterrows():
        if r.lo > 0: L = r.lead
        else: break
    return L
hz = sk.groupby(["station", "forecast", "baseline"]).apply(horizon).rename("horizon_days").reset_index()
hz = hz.pivot_table(index="station", columns=["forecast", "baseline"], values="horizon_days").loc[ORDER]
hz.columns = [f"{a}_vs_{b}" for a, b in hz.columns]; hz.to_csv(TB / "p1_skill_horizon.csv")

# overall summary per station (leads 1-8 pooled)
summ = []
for st, g in x.groupby("station"):
    r = {"station": st, "exposure": g.exposure.iloc[0], "n": len(g), "median_pre2023": st_med[st]}
    for s in SRC:
        r[f"IS_{s}"] = g[f"is_{s}"].mean(); r[f"hit_{s}"] = 100 * g[f"hit_{s}"].mean(); r[f"width_{s}"] = g[f"w_{s}"].mean()
    for fc in ("hko", "cor"):
        for b in ("con", "clim", "per"):
            r[f"skill_{fc}_vs_{b}"], r[f"skill_{fc}_vs_{b}_lo"], r[f"skill_{fc}_vs_{b}_hi"] = skill_ci(g, f"is_{fc}", f"is_{b}")
    summ.append(r)
summ = pd.DataFrame(summ).set_index("station").loc[ORDER].reset_index(); summ.to_csv(TB / "p1_station_summary.csv", index=False)
best = {}
for b in ("con", "clim", "per"):
    best[b] = {"hko_beats": int((summ[f"skill_hko_vs_{b}_lo"] > 0).sum()), "hko_worse": int((summ[f"skill_hko_vs_{b}_hi"] < 0).sum()),
               "cor_beats": int((summ[f"skill_cor_vs_{b}_lo"] > 0).sum())}
json.dump({"n_rows": len(x), "n_dates": int(x.target_date.nunique()), "counts": best,
           "overall_IS": {s: float(x[f"is_{s}"].mean()) for s in SRC}}, open(H / "p1_key_numbers.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(len(x), x.target_date.nunique()); print(best)
print(summ[["station", "IS_hko", "IS_cor", "IS_con", "IS_clim", "IS_per", "skill_hko_vs_clim", "skill_hko_vs_per", "skill_cor_vs_clim", "skill_cor_vs_per"]].round(2).to_string())
print(hz.to_string())
