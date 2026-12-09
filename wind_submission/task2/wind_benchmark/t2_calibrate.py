"""Task 2 (wind) step 2: station-calibrated 80% bands for every source.

Why: HKO gives a Beaufort range, the models give one km/h number, and all three are
territory-wide. Comparing raw outputs mostly measures which one happens to sit near
each station's typical wind. To compare the INFORMATION each source carries, every
source gets the same treatment as Task 1's H1 correction: per-station quantile
regression (q = 0.10, 0.50, 0.90) of observed speed on the source's forecast value
+ season + lead.

Out-of-sample by year cross-fitting: fit on 2024 -> predict 2025, fit on 2025 ->
predict 2024. Every row is therefore predicted by a model that never saw its year.

Sources:   hko (forecast_force_repr), jma, gfs (daily mean km/h),
           hko_jma, hko_gfs (both predictors: does a model add information HKO lacks?),
           jma_lag, gfs_lag (model lead k+1: no fresher-information advantage).
Baseline:  climatology = station x calendar-month 10th/90th percentile, pre-2024 obs.
"""
from pathlib import Path
import sys, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
H = Path(__file__).resolve().parent
T1 = H.parent.parent / "task 1"
m = pd.read_csv(H / "tables/benchmark_matched_2024_25.csv.gz", parse_dates=["target_date"])
m = m.reset_index(drop=True)   # lag sources have no lead 7 (models stop at lead 7); fitted where present

SRC = {"hko": "hko_force", "jma": "jma_spd", "gfs": "gfs_spd", "hko_jma": "hko_force + jma_spd",
       "hko_gfs": "hko_force + gfs_spd", "jma_lag": "jma_spd_lag", "gfs_lag": "gfs_spd_lag"}
QS = (.1, .5, .9)
STNS = sys.argv[1:] or sorted(m.station.unique())
(H / "tables/_cal_parts").mkdir(exist_ok=True)
out = []
for st, g in m.groupby("station"):
    if st not in STNS: continue
    for test_year in (2024, 2025):
        tr, te = g[g.year != test_year], g[g.year == test_year].copy()
        for s, rhs in SRC.items():
            F = f"obs_speed ~ {rhs} + C(season) + lead"
            cols = [v.strip() for v in rhs.split("+")]
            trs, ok = tr.dropna(subset=cols), te[cols].notna().all(axis=1)
            p = {q: smf.quantreg(F, trs).fit(q=q, max_iter=5000).predict(te[ok]) for q in QS}
            lo = np.minimum(p[.1], p[.9]).clip(lower=0); hi = np.maximum(p[.1], p[.9])
            for nm, v in (("clo", lo), ("chi", hi), ("cmed", p[.5])):
                te[f"{s}_{nm}"] = np.nan; te.loc[ok, f"{s}_{nm}"] = v
        out.append(te)
    pd.concat(out[-2:]).to_csv(H / f"tables/_cal_parts/{st}.csv.gz", index=False, compression="gzip")
    print("done", st, flush=True)
parts = sorted((H / "tables/_cal_parts").glob("*.csv.gz"))
if len(parts) < 13:
    sys.exit(f"{len(parts)}/13 stations calibrated; rerun with remaining stations")
c = pd.concat([pd.read_csv(p, parse_dates=["target_date"]) for p in parts], ignore_index=True)

raw = pd.read_csv(T1 / "data/raw/actuals_multistation/hko_wind_13stations_daily.csv")
raw = raw[raw["var"] == "WSPD"].copy(); raw["value"] = pd.to_numeric(raw.value, errors="coerce")
raw["date"] = pd.to_datetime(dict(year=raw.year, month=raw.month, day=raw.day))
raw = raw[raw.date < "2024-01-01"].dropna(subset=["value"])
clim = raw.groupby(["station", "month"]).value.quantile([.1, .5, .9]).unstack()
clim.columns = ["clim_clo", "clim_cmed", "clim_chi"]
c = c.merge(clim.reset_index(), on=["station", "month"], how="left")
c.to_csv(H / "tables/benchmark_calibrated_rows.csv.gz", index=False, compression="gzip")
print("rows:", len(c), "| NaN bands by source:", c.filter(like="_clo").isna().sum().to_dict())
