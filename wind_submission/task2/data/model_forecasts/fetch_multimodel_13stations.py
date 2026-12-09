"""Version A download: archived wind forecasts from several models at the 13 Task 1 stations.

RUN THIS IN YOUR MAC'S OWN TERMINAL (it needs open-meteo.com; Claude's sandboxes are blocked):
    cd task2/data/model_forecasts
    python3 fetch_multimodel_13stations.py --probe     # ~1 min: which models have an archive?
    python3 fetch_multimodel_13stations.py             # full pull; resumable, safe to re-run
Standard library only (no pandas needed). Output:
    multimodel/<model>/<station>_<start>.csv   raw daily parts (resume cache)
    multimodel_13stations_daily.csv            model, station, date, lead_days, wind_mean_kmh, wind_max_kmh, n_hours

Source: Open-Meteo Previous Runs API. Variable wind_speed_10m_previous_dayN = the value for
that hour forecast N x 24 h earlier (N = 1..7); wind_speed_10m = latest run (lead 0).
Daily values use Hong Kong calendar days and need all 24 hours (same rule as the JMA/GFS files).

Models (coarse -> fine grid), chosen to test whether resolution fixes the station effect:
    jma_gsm (~55 km), gfs_global (~25 km), ecmwf_ifs025 (~25 km), icon_global (~13 km),
    cma_grapes_global (~15 km, China Meteorological Administration), ecmwf_ifs (~9 km),
    ecmwf_aifs025_single (ECMWF AI model, ~25 km)
Archive start dates differ by model and are NOT verified - run --probe first.
"""
import argparse, csv, json, os, sys, time, urllib.error, urllib.parse, urllib.request
from collections import defaultdict
from datetime import date, timedelta

# HKO station coordinates (decimal degrees) - [UNVERIFIED] transcribed from HKO station list;
# check against https://www.hko.gov.hk/en/cis/stn.htm. ~1 km errors do not matter at 9-55 km grids.
STATIONS = {
    "WGL": (22.1822, 114.3034), "TC": (22.3575, 114.2178), "GI": (22.2850, 114.1125),
    "CCH": (22.2011, 114.0267), "SC": (22.3458, 113.8911), "HKA": (22.3094, 113.9219),
    "LFS": (22.4689, 113.9836), "SE": (22.3094, 114.2131), "SF": (22.2931, 114.1683),
    "KP": (22.3119, 114.1728), "SHA": (22.4022, 114.2100), "JKB": (22.3158, 114.2558),
    "TKL": (22.5286, 114.1567),
}
MODELS = ["jma_gsm", "gfs_global", "ecmwf_ifs025", "icon_global", "cma_grapes_global",
          "ecmwf_ifs", "ecmwf_aifs025_single"]
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LEADS = range(0, 8)
VARS = ["wind_speed_10m"] + [f"wind_speed_10m_previous_day{n}" for n in range(1, 8)]

def get(params, tries=6):
    q = URL + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(q, timeout=180) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore")[:300]
            if e.code == 429 or e.code >= 500:                     # rate limit / server: back off
                wait = 60 * (i + 1); print(f"   HTTP {e.code}, waiting {wait}s ...", flush=True); time.sleep(wait); continue
            return {"error": True, "reason": f"HTTP {e.code}: {body}"}
        except Exception as e:
            time.sleep(10 * (i + 1)); last = str(e)
    return {"error": True, "reason": f"failed after retries: {last if 'last' in dir() else ''}"}

def daily(js):
    """hourly JSON -> {(date, lead): (mean, max, n)} using HK calendar days."""
    h = js.get("hourly", {}); t = h.get("time", [])
    acc = defaultdict(list)
    for n in LEADS:
        v = h.get(VARS[n]) or []
        for ts, val in zip(t, v):
            if val is not None:
                acc[(ts[:10], n)].append(float(val))
    return {k: (sum(v) / len(v), max(v), len(v)) for k, v in acc.items()}

def chunks(start, end, months=3):
    s = date.fromisoformat(start); e = date.fromisoformat(end)
    while s <= e:
        m = s.month - 1 + months; nxt = date(s.year + m // 12, m % 12 + 1, 1)
        yield s.isoformat(), min(nxt - timedelta(days=1), e).isoformat(); s = nxt

def params(model, lat, lon, s, e):
    return dict(latitude=lat, longitude=lon, hourly=",".join(VARS), models=model, start_date=s, end_date=e,
                timezone="Asia/Hong_Kong", wind_speed_unit="kmh")

def probe():
    lat, lon = STATIONS["WGL"]
    print("model                  | first week of each year: complete days at lead 1 / lead 7")
    for m in MODELS:
        res = []
        for y in (2023, 2024, 2025):
            js = get(params(m, lat, lon, f"{y}-03-01", f"{y}-03-07"))
            if js.get("error"):
                res.append(f"{y}: ERROR {js['reason'][:60]}"); continue
            d = daily(js)
            n1 = sum(1 for (dd, n), v in d.items() if n == 1 and v[2] == 24)
            n7 = sum(1 for (dd, n), v in d.items() if n == 7 and v[2] == 24)
            res.append(f"{y}: {n1}/7, {n7}/7")
            time.sleep(1)
        print(f"{m:22s} | " + " | ".join(res), flush=True)

def full(models, start, end):
    os.makedirs("multimodel", exist_ok=True)
    for m in models:
        for st, (lat, lon) in STATIONS.items():
            for s, e in chunks(start, end):
                fn = f"multimodel/{m}/{st}_{s}.csv"
                if os.path.exists(fn):
                    continue
                os.makedirs(f"multimodel/{m}", exist_ok=True)
                js = get(params(m, lat, lon, s, e))
                if js.get("error"):
                    print(f"{m} {st} {s}: {js['reason'][:120]}", flush=True); time.sleep(2); continue
                with open(fn, "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["model", "station", "date", "lead_days", "wind_mean_kmh", "wind_max_kmh", "n_hours",
                                                   "grid_lat", "grid_lon"])
                    for (d, n), (mean, mx, k) in sorted(daily(js).items()):
                        w.writerow([m, st, d, n, round(mean, 3), round(mx, 2), k, js.get("latitude"), js.get("longitude")])
                print(f"ok {m} {st} {s}", flush=True); time.sleep(1.5)
    with open("multimodel_13stations_daily.csv", "w", newline="") as out:
        w = csv.writer(out); header = False
        for root, _, files in os.walk("multimodel"):
            for fn in sorted(files):
                with open(os.path.join(root, fn)) as f:
                    r = csv.reader(f); h = next(r)
                    if not header: w.writerow(h); header = True
                    for row in r:
                        if row[6] == "24": w.writerow(row)
    print("wrote multimodel_13stations_daily.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--start", default="2023-01-01"); ap.add_argument("--end", default="2025-12-31")
    a = ap.parse_args()
    probe() if a.probe else full(a.models.split(","), a.start, a.end)
