"""Independent re-check of the Task 2 wind headline numbers.
Re-derives from the raw inputs (not the pipeline's intermediate columns) where possible,
and re-fits two stations with a different quantile-regression implementation (scikit-learn).
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
from sklearn.linear_model import QuantileRegressor
H = Path(__file__).resolve().parent; T1 = H.parent.parent / "task 1"; MF = H.parent / "data/model_forecasts"
K = json.load(open(H / "t2_key_numbers.json"))["overall"]
ok = []
def check(name, got, want, tol):
    p = abs(got - want) <= tol; ok.append(p); print(f"{'PASS' if p else 'FAIL'}  {name}: {got:.3f} vs {want:.3f}")

# 1) rebuild matched sample from raw files
x = pd.read_csv(T1 / "eda_pm2/tables/multistation_scored.csv.gz", parse_dates=["target_date"])
x = x[(x.lead_time_days >= 1) & (x.lead_time_days <= 7) & (x.forecast_force_max < 8)].dropna(subset=["obs_speed", "expected_speed_min_kmh"])
for m in ("jma", "gfs"):
    d = pd.read_csv(MF / f"{m}_daily_2023_2025.csv", parse_dates=["date"])[["date", "lead_days", "wind_mean_kmh"]].dropna()
    x = x.merge(d.rename(columns={"date": "target_date", "lead_days": "lead_time_days", "wind_mean_kmh": m}), how="inner")
x = x[x.target_date.dt.year.isin([2024, 2025])]
check("matched rows", len(x), K["n_rows"], 0)
y = x.obs_speed
check("raw HKO hit %", 100 * ((y >= x.expected_speed_min_kmh) & (y < x.expected_speed_max_kmh)).mean(), K["raw_hko_hit"], 1e-6)
# model -> Beaufort band directly from HKO table edges
edges = [0, 1.5, 6.5, 12.5, 19.5, 30.5, 40.5, 51.5, 62.5, 75.5, 87.5, 103.5, 117.5, 1e9]
for m in ("jma", "gfs"):
    i = np.searchsorted(edges, x[m], side="right") - 1
    lo, hi = np.array(edges)[i], np.array(edges)[i + 1]
    check(f"raw {m.upper()} hit %", 100 * ((y >= lo) & (y < hi)).mean(), K[f"raw_{m}_hit"], 1e-6)

# 2) re-fit calibrated bands for KP and WGL with scikit-learn, compare mean interval score
c = pd.read_csv(H / "tables/benchmark_calibrated_rows.csv.gz", parse_dates=["target_date"])
def design(g, col):
    X = pd.get_dummies(g.season, drop_first=True).astype(float); X[col] = g[col]; X["lead"] = g.lead; return X.values
for st in ("KP", "WGL"):
    g = c[c.station == st]
    for src, col in (("hko", "hko_force"), ("gfs", "gfs_spd")):
        IS = []
        for ty in (2024, 2025):
            tr, te = g[g.year != ty], g[g.year == ty]
            q = {a: QuantileRegressor(quantile=a, alpha=0, solver="highs").fit(design(tr, col), tr.obs_speed).predict(design(te, col)) for a in (.1, .9)}
            lo, hi = np.minimum(q[.1], q[.9]).clip(0), np.maximum(q[.1], q[.9]); yy = te.obs_speed.values
            IS.append((hi - lo) + 10 * np.clip(lo - yy, 0, None) + 10 * np.clip(yy - hi, 0, None))
        pipe = (g[f"{src}_chi"] - g[f"{src}_clo"] + 10 * (g[f"{src}_clo"] - g.obs_speed).clip(lower=0)
                + 10 * (g.obs_speed - g[f"{src}_chi"]).clip(lower=0)).mean()
        check(f"calibrated IS {st} {src} (sklearn vs statsmodels)", np.concatenate(IS).mean(), pipe, 0.15)

# 3) no leakage: every predicted row's year differs from its training year (by construction) -> check folds exist
check("both test years present", c.year.nunique(), 2, 0)
# 4) climatology uses only pre-2024 data: recompute KP January p10
raw = pd.read_csv(T1 / "data/raw/actuals_multistation/hko_wind_13stations_daily.csv")
r = raw[(raw["var"] == "WSPD") & (raw.station == "KP") & (raw.month == 1) & (raw.year < 2024)]
check("KP Jan clim p10", pd.to_numeric(r.value, errors="coerce").quantile(.1),
      c[(c.station == "KP") & (c.month == 1)].clim_clo.iloc[0], 1e-9)
print(f"\n{sum(ok)}/{len(ok)} PASS")
