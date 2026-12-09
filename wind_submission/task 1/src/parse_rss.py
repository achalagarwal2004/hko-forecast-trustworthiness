"""Turn archived 9-day-forecast RSS snapshots into per-(issue, target) rows.

Each snapshot contains one <item> whose CDATA description holds nine blocks:

    Date/Month: 01/09 (Monday)<br/>
    Wind:       East force 2 to 3.<br/>
    Weather:    ...<br/>
    Temp range: 27 - 33 C<br/>
    R.H. range: 65 - 95 per Cent<br/>
    PSR: Medium Low

The forecast day carries no year, so it is inferred from the bulletin issue
date: a 9-day forecast target is always 0-9 days ahead, which disambiguates
the December/January rollover.
"""
from __future__ import annotations

import html
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

_TITLE_RE = re.compile(r"Bulletin updated at\s*(\d{2}):(\d{2})\s*HKT\s*(\d{2})/(\w{3})/(\d{4})")
_BLOCK_RE = re.compile(
    r"Date/Month:\s*(?P<dm>\d{2}/\d{2})\s*\((?P<dow>\w+)\)\s*<br\s*/?>"
    r"\s*Wind:\s*(?P<wind>.*?)<br\s*/?>"
    r"\s*Weather:\s*(?P<weather>.*?)<br\s*/?>"
    r"\s*Temp range:\s*(?P<tmin>-?\d+)\s*-\s*(?P<tmax>-?\d+)\s*C\s*<br\s*/?>"
    r"\s*R\.H\. range:\s*(?P<rhmin>\d+)\s*-\s*(?P<rhmax>\d+)\s*per Cent",
    re.S | re.I,
)
_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def _clean(text: str) -> str:
    """Collapse the RSS's ragged indentation into a single tidy line."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def parse_snapshot(path: Path) -> list[dict]:
    xml = path.read_text(encoding="utf-8", errors="replace")

    m = _TITLE_RE.search(xml)
    if not m:
        return []
    hh, mm, dd, mon, yyyy = m.groups()
    if mon not in _MONTHS:
        return []
    issue_dt = datetime(int(yyyy), _MONTHS[mon], int(dd), int(hh), int(mm))
    issue_date = issue_dt.date()

    rows = []
    for b in _BLOCK_RE.finditer(xml):
        day, month = (int(x) for x in b.group("dm").split("/"))

        target = None
        for yr in (issue_date.year, issue_date.year + 1, issue_date.year - 1):
            try:
                cand = datetime(yr, month, day).date()
            except ValueError:            # 29 Feb in a non-leap candidate year
                continue
            if 0 <= (cand - issue_date).days <= 10:
                target = cand
                break
        if target is None:
            continue

        rows.append({
            "snapshot": path.stem.replace("fnd_", ""),
            "issue_datetime": issue_dt,
            "issue_date": issue_date,
            "target_date": target,
            "lead_time_days": (target - issue_date).days,
            "forecast_wind_text": _clean(b.group("wind")),
            "forecast_weather_text": _clean(b.group("weather")),
            "forecast_temp_min_c": int(b.group("tmin")),
            "forecast_temp_max_c": int(b.group("tmax")),
            "forecast_rh_min_pct": int(b.group("rhmin")),
            "forecast_rh_max_pct": int(b.group("rhmax")),
        })
    return rows


def load_all_snapshots(pattern: str = "fnd_*.xml", restrict_to_study_window: bool = True) -> pd.DataFrame:
    """Load every archived snapshot matching ``pattern``.

    Runs for different study windows leave their raw files side by side in
    the same directory (filenames never collide since they're timestamped),
    so a later run's raw folder silently contains an earlier run's files too.
    Filtering here - by the date encoded in each filename, against
    ``cfg.STUDY_START``/``cfg.STUDY_END`` - is what actually scopes every
    caller (``build_dataset.py``, ``data_quality.py``, ...) to just the
    configured window. Pass ``restrict_to_study_window=False`` only when you
    deliberately want every snapshot on disk regardless of window.
    """
    files = sorted(cfg.RAW_FORECASTS.glob(pattern))
    if restrict_to_study_window:
        before = len(files)
        files = [p for p in files
                 if cfg.STUDY_START <= p.stem.replace("fnd_", "").split("-")[0] <= cfg.STUDY_END]
        if len(files) < before:
            print(f"[parse_rss] restricted to study window {cfg.STUDY_START}-{cfg.STUDY_END}: "
                  f"{before} -> {len(files)} snapshot files on disk "
                  f"(the rest belong to a different run's window)", file=sys.stderr)
    rows: list[dict] = []
    bad: list[str] = []
    for p in files:
        got = parse_snapshot(p)
        if not got:
            bad.append(p.name)
        rows.extend(got)
    if bad:
        print(f"[warn] {len(bad)} snapshots yielded no rows, e.g. {bad[:5]}", file=sys.stderr)
    df = pd.DataFrame(rows)
    print(f"[parse_rss] {len(files)} snapshots -> {len(df)} forecast rows", file=sys.stderr)
    return df


if __name__ == "__main__":
    df = load_all_snapshots()
    if not df.empty:
        print(df.head(12).to_string())
        print()
        print("lead-time distribution:")
        print(df["lead_time_days"].value_counts().sort_index().to_string())
