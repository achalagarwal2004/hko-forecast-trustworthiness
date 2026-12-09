"""Task 2 (wind) step 1: build the matched benchmark table.

One row per station x target_date x lead (1-7) where ALL three sources exist:
  HKO  - 9-day forecast Beaufort band (Task 1 table multistation_scored.csv.gz;
         lead k = ~00:00 bulletin issued k days before; gale forecasts excluded)
  JMA  - Open-Meteo Previous Runs, jma_seamless, daily mean 10 m wind (HKO HQ point)
  GFS  - Open-Meteo Previous Runs, gfs_seamless, daily mean 10 m wind (HKO HQ point)
Observation = station daily mean wind (HKO CIS), the same as Task 1.

Model files come from the temperature group-mate (same Open-Meteo pull); only the
wind columns are used. GFS wind exists from 2024-01-20, so the matched window is
2024-2025. JMA alone has 2023-2025 (used for a robustness check).

Lead alignment: model lead k = each hourly value forecast 24k h earlier, i.e. from
runs on day (target - k) at the same clock hour. HKO lead k is issued ~00:00 on
day (target - k). So models can hold up to ~24 h fresher information at the same
k. Sensitivity column *_lag uses model lead k+1, which is never fresher than HKO.
"""
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
T1 = ROOT / "task 1"
MF = H.parent / "data/model_forecasts"

BEAU = {0: (0, 1), 1: (2, 6), 2: (7, 12), 3: (13, 19), 4: (20, 30), 5: (31, 40),
        6: (41, 51), 7: (52, 62), 8: (63, 75), 9: (76, 87), 10: (88, 103), 11: (104, 117), 12: (118, 999)}

def to_force(kmh):
    """km/h -> Beaufort force with HKO table and +/-0.5 continuous edges."""
    k = np.asarray(kmh, float)
    out = np.full(k.shape, np.nan)
    for f, (lo, hi) in BEAU.items():
        out[(k >= max(0, lo - .5)) & (k < hi + .5)] = f
    return out

def band(force):
    lo = np.array([max(0, BEAU[int(f)][0] - .5) if f == f else np.nan for f in force])
    hi = np.array([BEAU[int(f)][1] + .5 if f == f else np.nan for f in force])
    return lo, hi

# ---------- HKO + observations (Task 1 table)
x = pd.read_csv(T1 / "eda_pm2/tables/multistation_scored.csv.gz", parse_dates=["target_date", "issue_date"])
x = x[x.lead_time_days.between(1, 7)].dropna(subset=["obs_speed", "expected_speed_min_kmh"])
x = x[x.forecast_force_max < 8]
keep = ["station", "name", "exposure", "target_date", "issue_date", "lead_time_days", "season", "month",
        "forecast_force_repr", "forecast_force_min", "forecast_force_max", "expected_speed_min_kmh",
        "expected_speed_max_kmh", "direction_center_deg", "direction_half_width_deg", "obs_speed", "obs_dir"]
x = x[keep].rename(columns={"lead_time_days": "lead", "expected_speed_min_kmh": "hko_lo",
                            "expected_speed_max_kmh": "hko_hi", "forecast_force_repr": "hko_force",
                            "direction_center_deg": "hko_dir"})
x["hko_mid"] = (x.hko_lo + x.hko_hi) / 2

# ---------- models (one territory-wide point value per date x lead)
def load(m):
    d = pd.read_csv(MF / f"{m}_daily_2023_2025.csv", parse_dates=["date"])
    d = d[["date", "lead_days", "wind_mean_kmh", "wind_dir_dominant_deg"]].dropna(subset=["wind_mean_kmh"])
    return d.rename(columns={"date": "target_date", "lead_days": "lead",
                             "wind_mean_kmh": f"{m}_spd", "wind_dir_dominant_deg": f"{m}_dir"})
mods = {m: load(m) for m in ("jma", "gfs")}
for m, d in mods.items():
    x = x.merge(d, on=["target_date", "lead"], how="left")
    lag = d.copy(); lag["lead"] -= 1                       # model lead k+1 placed against HKO lead k
    x = x.merge(lag[["target_date", "lead", f"{m}_spd"]].rename(columns={f"{m}_spd": f"{m}_spd_lag"}),
                on=["target_date", "lead"], how="left")
    x[f"{m}_force"] = to_force(x[f"{m}_spd"])
    x[f"{m}_lo"], x[f"{m}_hi"] = band(x[f"{m}_force"])     # raw "as the public would read it" band

# ---------- typhoon-affected days (same definition as H4: Signal >=3 in force, +/-1 day)
sig = pd.read_csv(T1 / "data/raw/tc_signals/hko_signals_2023_2026jan.csv")
tc = sig[(sig.type != "MSN") & (sig.signal >= 3)]
tcd = set()
for _, r in tc.iterrows():
    for d in pd.date_range(pd.Timestamp(int(r.start_y), int(r.start_m), int(r.start_d)),
                           pd.Timestamp(int(r.end_y), int(r.end_m), int(r.end_d))):
        for k in (-1, 0, 1):
            tcd.add(d + pd.Timedelta(days=k))
x["typhoon"] = x.target_date.isin(tcd)
x["year"] = x.target_date.dt.year

x.to_csv(H / "tables/benchmark_all_rows.csv.gz", index=False, compression="gzip")
m3 = x.dropna(subset=["jma_spd", "gfs_spd"])
m3 = m3[m3.year.isin([2024, 2025])]
m3.to_csv(H / "tables/benchmark_matched_2024_25.csv.gz", index=False, compression="gzip")

print("all rows (HKO, leads 1-7, 2023-25):", len(x))
print("JMA coverage:", x.jma_spd.notna().mean().round(4), " GFS coverage:", x.gfs_spd.notna().mean().round(4))
print("matched 3-source rows 2024-25:", len(m3), "| target dates:", m3.target_date.nunique(),
      "| typhoon dates:", m3[m3.typhoon].target_date.nunique())
print(m3.groupby("year").target_date.nunique())
print(m3.groupby("lead").size())
