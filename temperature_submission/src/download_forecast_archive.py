"""
Download HKO 9-day weather forecast snapshots from the data.gov.hk historical archive.

Source: RSS v2 feed (the JSON `fnd` API is NOT archived, only this RSS feed is).
    https://rss.weather.gov.hk/rss/SeveralDaysWeatherForecast_v2.xml
Archived range for v2: 2021-04-13 -> present. We pull 2022-01 .. 2025-12.

Archive API:
    list versions:  https://api.data.gov.hk/v1/historical-archive/list-file-versions?url=<enc>&start=YYYYMMDD&end=YYYYMMDD
    get one file:   https://api.data.gov.hk/v1/historical-archive/get-file?url=<enc>&time=YYYYMMDD-HHMM
                    (302-redirects to S3; requests follows it automatically)

Snapshots land in data/raw/forecast_archive/<YYYY>/<timestamp>.xml
The run is resumable: existing files are skipped.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

RESOURCE_URL = "https://rss.weather.gov.hk/rss/SeveralDaysWeatherForecast_v2.xml"
LIST_API = "https://api.data.gov.hk/v1/historical-archive/list-file-versions"
GET_API = "https://api.data.gov.hk/v1/historical-archive/get-file"

START_YEAR = 2022
END_YEAR = 2025

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "forecast_archive"
MAX_WORKERS = 12  # parallel downloads (files sit on an S3-backed CDN)
TIMEOUT = 30

session = requests.Session()
session.headers.update({"User-Agent": "COMP3522-student-project/1.0"})


def month_ranges(start_year: int, end_year: int):
    """Yield (start_yyyymmdd, end_yyyymmdd) for each calendar month in range."""
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            start = f"{year}{month:02d}01"
            if month == 12:
                end = f"{year}1231"
            else:
                # last day = day before the 1st of next month
                import datetime as dt

                nxt = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
                end = nxt.strftime("%Y%m%d")
            yield start, end


def list_versions(start: str, end: str) -> list[str]:
    params = {"url": RESOURCE_URL, "start": start, "end": end}
    r = session.get(LIST_API, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json().get("timestamps", [])


def fetch_snapshot(timestamp: str) -> bytes:
    # requests URL-encodes params, but the archive wants the resource url encoded
    # as a single value, which quote() via params handles correctly.
    params = {"url": RESOURCE_URL, "time": timestamp}
    r = session.get(GET_API, params=params, timeout=TIMEOUT, allow_redirects=True)
    r.raise_for_status()
    return r.content


def _download_one(stamp: str, year_dir: Path) -> str:
    """Returns 'saved', 'skipped', or 'failed: <reason>'."""
    dest = year_dir / f"{stamp}.xml"
    if dest.exists() and dest.stat().st_size > 0:
        return "skipped"
    try:
        dest.write_bytes(fetch_snapshot(stamp))
        return "saved"
    except Exception as exc:  # noqa: BLE001
        return f"failed: {exc}"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {"saved": 0, "skipped": 0, "failed": 0}
    t0 = time.time()

    for start, end in month_ranges(START_YEAR, END_YEAR):
        year = start[:4]
        try:
            stamps = list_versions(start, end)
        except Exception as exc:  # noqa: BLE001
            print(f"[{start}-{end}] LIST FAILED: {exc}", file=sys.stderr, flush=True)
            continue

        year_dir = OUT_DIR / year
        year_dir.mkdir(exist_ok=True)

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(_download_one, s, year_dir): s for s in stamps}
            for fut in as_completed(futures):
                result = fut.result()
                if result.startswith("failed"):
                    counts["failed"] += 1
                    print(f"  {futures[fut]} {result}", file=sys.stderr, flush=True)
                else:
                    counts[result] += 1

        done = counts["saved"] + counts["skipped"] + counts["failed"]
        print(
            f"[{start}-{end}] {len(stamps)} versions | "
            f"cumulative saved={counts['saved']} skipped={counts['skipped']} "
            f"failed={counts['failed']} | {done / max(time.time() - t0, 1):.1f}/s",
            flush=True,
        )

    print(
        f"\nDone. saved={counts['saved']} skipped={counts['skipped']} "
        f"failed={counts['failed']}\nFiles in: {OUT_DIR}",
        flush=True,
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
