"""
Download HKO's daily "Weather and Radiation Level Report" (dataType=RYES) for every day
in the analysis window and keep the readings used to explain daytime-high errors:
sunshine hours and UV at King's Park (~1 km from HKO HQ), rainfall and humidity at HKO.

Run:  python3 download_daily_sunshine.py   ->  data/raw/RYES_daily_2023_2025.csv  (resumable)
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import pandas as pd
import requests

URL = "https://data.weather.gov.hk/weatherAPI/opendata/opendata.php"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "RYES_daily_2023_2025.csv"
FIELDS = {
    "kp_sunshine_h": "KingsParkReadingsSunShine",
    "kp_mean_uv": "KingsParkReadingsMeanUVIndex",
    "hko_rainfall_mm": "HKOReadingsRainfall",
    "hko_min_rh": "HKOReadingsMinRH",
    "hko_max_rh": "HKOReadingsMaxRH",
}


def fetch(day: pd.Timestamp) -> dict:
    params = {"dataType": "RYES", "date": day.strftime("%Y%m%d"), "lang": "en", "rformat": "json"}
    for attempt in range(4):
        try:
            r = requests.get(URL, params=params, timeout=30)
            r.raise_for_status()
            d = r.json()
            row = {"date": day.date()}
            row.update({k: pd.to_numeric(d.get(v), errors="coerce") for k, v in FIELDS.items()})
            return row
        except Exception:
            time.sleep(2 * (attempt + 1))
    return {"date": day.date()}


def main():
    days = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    done = pd.read_csv(OUT, parse_dates=["date"]) if OUT.exists() else pd.DataFrame(columns=["date"])
    todo = [d for d in days if d not in set(pd.to_datetime(done.date))]
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, todo))
    out = pd.concat([done, pd.DataFrame(rows)]).assign(date=lambda x: pd.to_datetime(x.date))
    out = out.drop_duplicates("date").sort_values("date")
    out.to_csv(OUT, index=False)
    print(f"saved {len(out)} days -> {OUT}  (missing sunshine: {out.kp_sunshine_h.isna().sum()})")


if __name__ == "__main__":
    main()
