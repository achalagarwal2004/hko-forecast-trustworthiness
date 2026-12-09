"""
Download a weather model's archived forecasts for Hong Kong from Open-Meteo's Previous Runs
API: every hour of 2023-2025, every lead time the archive keeps (0-7 days), every variable the
model provides for Hong Kong. Then summarise per day so it lines up with HKO's 9-day forecast
(one row per target date x lead time).

Run:  python3 download_openmeteo.py jma      (about 3 minutes)
      python3 download_openmeteo.py gfs
Out:  data/raw/open_meteo_<model>/<model>_hourly_2023_2025.csv   one row per (hour, lead_days)
      data/raw/open_meteo_<model>/<model>_daily_2023_2025.csv    one row per (date, lead_days)

Things to know about this data
- lead_days = k means "the value forecast 24*k hours before that hour"; 0 = latest run.
  So a day's max/min at lead 1 mixes runs from across the previous day, while HKO's
  lead 1 is one bulletin issued ~07:45 the day before.
- Temperatures are height-adjusted to HKO HQ (32 m).
- A daily value is only given when all 24 hourly values exist; otherwise it is blank.
- JMA (Japan): global model GSM, 0.5 deg (~55 km) grid; Hong Kong falls in the cell centred at
  22.5N 114.0E. Outputs every 6 hours (02, 08, 14, 20 HKT), hours in between interpolated.
  No gusts, sunshine/radiation or CAPE.
- GFS (USA): nearest grid point 22.32N 114.26E (~9 km east of HKO HQ). Hourly output for the
  first 5 days, 3-hourly after. In the archive only temperature goes back to 2023; every other
  variable starts on 2024-01-20 (lead 1) / 2024-01-26 (lead 7). Gap in everything from
  2023-12-30 to 2024-01-19.
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LATITUDE, LONGITUDE, ELEVATION = 22.302, 114.174, 32  # HKO HQ
YEARS = (2023, 2024, 2025)
LEADS = range(0, 8)  # the archive keeps previous_day0 .. previous_day7
COMMON = [
    "temperature_2m", "apparent_temperature", "wet_bulb_temperature_2m",
    "relative_humidity_2m", "dew_point_2m", "vapour_pressure_deficit",
    "precipitation", "weather_code", "cloud_cover",
    "pressure_msl", "surface_pressure",
    "wind_speed_10m", "wind_direction_10m",
]
MODELS = {
    "jma": dict(api="jma_seamless", variables=COMMON),
    "gfs": dict(api="gfs_seamless",
                variables=COMMON + ["wind_gusts_10m", "shortwave_radiation", "sunshine_duration", "cape"]),
}
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def api_name(var: str, lead: int) -> str:
    return var if lead == 0 else f"{var}_previous_day{lead}"


def fetch(model: str, var: str, year: int) -> pd.DataFrame:
    """All leads of one variable for one year, as columns 0..7 indexed by HKT hour."""
    params = dict(latitude=LATITUDE, longitude=LONGITUDE, elevation=ELEVATION, models=model,
                  timezone="Asia/Hong_Kong", start_date=f"{year}-01-01", end_date=f"{year}-12-31",
                  hourly=",".join(api_name(var, k) for k in LEADS))
    for attempt in range(6):
        try:
            r = requests.get(URL, params=params, timeout=120)
            if r.status_code == 429:  # rate limited: wait it out
                raise RuntimeError("rate limited")
            r.raise_for_status()
            h = r.json()["hourly"]
            out = pd.DataFrame({k: h[api_name(var, k)] for k in LEADS},
                               index=pd.to_datetime(h["time"]))
            return out.astype(float)
        except Exception as e:  # noqa: BLE001
            wait = 20 * (attempt + 1)
            print(f"  {var} {year}: {e} -> retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {var} {year}")


def download_hourly(model: str, variables: list[str]) -> pd.DataFrame:
    """Long table: one row per (time, lead_days), one column per variable."""
    per_var = {}
    for var in variables:
        per_var[var] = pd.concat([fetch(model, var, y) for y in YEARS])
        print(f"downloaded {var}")
        time.sleep(3)  # stay well under Open-Meteo's free-tier rate limit
    frames = []
    for k in LEADS:
        f = pd.DataFrame({var: per_var[var][k] for var in variables})
        f.insert(0, "lead_days", k)
        frames.append(f)
    hourly = pd.concat(frames).rename_axis("time").reset_index()
    return hourly.sort_values(["lead_days", "time"]).reset_index(drop=True)


def _circmean_deg(deg: pd.Series) -> float:
    r = np.deg2rad(deg.dropna())
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360) if len(r) else np.nan


# daily column -> (hourly source variable, how to summarise)
DAILY = {
    "temp_max_C": ("temperature_2m", "max"), "temp_min_C": ("temperature_2m", "min"),
    "temp_mean_C": ("temperature_2m", "mean"),
    "apparent_temp_max_C": ("apparent_temperature", "max"),
    "apparent_temp_min_C": ("apparent_temperature", "min"),
    "wet_bulb_max_C": ("wet_bulb_temperature_2m", "max"),
    "rh_min_pct": ("relative_humidity_2m", "min"), "rh_max_pct": ("relative_humidity_2m", "max"),
    "rh_mean_pct": ("relative_humidity_2m", "mean"),
    "dew_point_mean_C": ("dew_point_2m", "mean"), "vpd_mean_kPa": ("vapour_pressure_deficit", "mean"),
    "precip_total_mm": ("precipitation", "sum"), "precip_max_hourly_mm": ("precipitation", "max"),
    "precip_hours": ("precipitation", lambda s: (s >= 0.1).sum()),
    "weather_code_max": ("weather_code", "max"),  # most severe code of the day
    "cloud_cover_mean_pct": ("cloud_cover", "mean"),
    "pressure_msl_mean_hPa": ("pressure_msl", "mean"),
    "surface_pressure_mean_hPa": ("surface_pressure", "mean"),
    "wind_mean_kmh": ("wind_speed_10m", "mean"), "wind_max_kmh": ("wind_speed_10m", "max"),
    "wind_dir_circmean_deg": ("wind_direction_10m", _circmean_deg),  # every hour counted equally
    "wind_gust_max_kmh": ("wind_gusts_10m", "max"),
    "sunshine_hours": ("sunshine_duration", lambda s: s.sum() / 3600),
    "shortwave_sum_MJ_m2": ("shortwave_radiation", lambda s: s.sum() * 3600 / 1e6),
    "cape_max_J_kg": ("cape", "max"),
}


def summarise_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per (HKT calendar date, lead_days). A value is blank unless all 24 hours exist."""
    h = hourly.copy()
    h["date"] = h.time.dt.normalize()
    g = h.groupby(["date", "lead_days"])
    d = pd.DataFrame(index=g.size().index)
    d["n_hours"] = g.temperature_2m.count()
    for col, (var, how) in DAILY.items():
        if var not in h:
            continue
        val = g[var].agg(how)
        d[col] = val.where(g[var].count() == 24)
    if "wind_speed_10m" in h:  # speed-weighted average direction
        rad = np.deg2rad(h.wind_direction_10m)
        h["u"], h["v"] = h.wind_speed_10m * np.sin(rad), h.wind_speed_10m * np.cos(rad)
        vec = h.groupby(["date", "lead_days"])[["u", "v"]].mean()
        d["wind_dir_dominant_deg"] = (np.rad2deg(np.arctan2(vec.u, vec.v)) % 360).where(
            g.wind_direction_10m.count() == 24)
    d.insert(1, "temp_range_C", d.temp_max_C - d.temp_min_C)
    d = d.reset_index()
    num = d.columns[2:]
    d[num] = d[num].round(3)
    return d


def main(name: str):
    cfg = MODELS[name]
    out_dir = DATA_DIR / f"open_meteo_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly = download_hourly(cfg["api"], cfg["variables"])
    hourly.to_csv(out_dir / f"{name}_hourly_2023_2025.csv", index=False)
    daily = summarise_daily(hourly)
    daily.to_csv(out_dir / f"{name}_daily_2023_2025.csv", index=False)
    print(f"hourly: {len(hourly):,} rows   daily: {len(daily):,} rows "
          f"({daily.date.nunique()} days x {daily.lead_days.nunique()} leads)   -> {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        sys.exit(f"usage: python3 download_openmeteo.py {{{'|'.join(MODELS)}}}")
    main(sys.argv[1])
