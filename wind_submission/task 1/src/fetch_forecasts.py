"""Download archived HKO 9-day forecast RSS snapshots from data.gov.hk.

The data.gov.hk historical archive keeps ~4 snapshots/day of the 9-day
forecast RSS feed. Snapshot timestamps drift (e.g. 0801 vs 0802), so we must
enumerate the exact timestamps with list-file-versions before calling
get-file - guessing a timestamp returns 404.

Resumable: already-downloaded snapshots are skipped.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import requests

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as cfg


def month_windows(start: str, end: str):
    """Yield (start, end) YYYYMMDD strings, one per calendar month."""
    s = date(int(start[:4]), int(start[4:6]), int(start[6:]))
    e = date(int(end[:4]), int(end[4:6]), int(end[6:]))
    cur = s
    while cur <= e:
        nxt = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        stop = min(nxt - timedelta(days=1), e)
        yield cur.strftime("%Y%m%d"), stop.strftime("%Y%m%d")
        cur = nxt


def list_timestamps(session, start: str, end: str) -> list[str]:
    r = session.get(
        cfg.ARCHIVE_LIST_API,
        params={"url": cfg.FORECAST_RSS_URL, "start": start, "end": end},
        timeout=90,
    )
    r.raise_for_status()
    return r.json().get("timestamps", [])


def fetch_one(session, ts: str) -> tuple[str, str]:
    """Download one snapshot. Returns (timestamp, status)."""
    out = cfg.RAW_FORECASTS / f"fnd_{ts}.xml"
    if out.exists() and out.stat().st_size > 500:
        return ts, "skip"
    try:
        r = session.get(
            cfg.ARCHIVE_GET_API,
            params={"url": cfg.FORECAST_RSS_URL, "time": ts},
            timeout=90,
        )
    except Exception as exc:                      # network hiccup - retry later
        return ts, f"error:{type(exc).__name__}"
    if r.status_code != 200 or r.content.lstrip()[:1] != b"<":
        return ts, f"fail:{r.status_code}"
    out.write_bytes(r.content)
    return ts, "ok"


def main(start: str = cfg.STUDY_START, end: str = cfg.STUDY_END) -> None:
    session = requests.Session()

    stamps: list[str] = []
    for a, b in month_windows(start, end):
        got = list_timestamps(session, a, b)
        stamps.extend(got)
        print(f"[list] {a}-{b}: {len(got)} snapshots", flush=True)
    print(f"[list] TOTAL {len(stamps)} snapshots", flush=True)

    counts = {"ok": 0, "skip": 0, "fail": 0, "error": 0}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (ts, status) in enumerate(
            pool.map(lambda t: fetch_one(session, t), stamps), start=1
        ):
            counts[status.split(":")[0]] += 1
            if i % 100 == 0 or i == len(stamps):
                print(f"[get] {i}/{len(stamps)} {counts}", flush=True)

    print(f"[done] {counts}", flush=True)
    print(f"[done] files on disk: {len(list(cfg.RAW_FORECASTS.glob('fnd_*.xml')))}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else cfg.STUDY_START
    b = sys.argv[2] if len(sys.argv) > 2 else cfg.STUDY_END
    main(a, b)
