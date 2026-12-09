"""
Parse HKO 9-day forecast RSS snapshots (from data/raw/forecast_archive/)
into a tidy long DataFrame: one row per (snapshot x forecast day).

RSS format notes:
- Everything lives in one <description> CDATA block as plain text.
- Each forecast day is a block starting with "Date/Month:" containing
  "DD/MM (Weekday)", "Wind:", "Weather:", "Temp range: LO - HI C",
  "R.H. range: LO - HI per Cent", "PSR: <level>".
- The forecast day gives DD/MM only, no year -> infer from the issue
  date, rolling the year forward when the target month is behind the
  issue month (Dec issue -> Jan target).
- Issue time comes from <title> "Bulletin updated at HH:MM HKT DD/Mon/YYYY"
  (local HKT). Fall back to the filename timestamp if the title is odd.
- The morning bulletin (~08:00) includes *today* as the first day, so
  lead time can be 0; evening bulletins start at tomorrow (lead 1).
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pandas as pd

DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "raw" / "forecast_archive"

TITLE_RE = re.compile(
    r"Bulletin updated at\s+(\d{1,2}):(\d{2})\s+HKT\s+(\d{1,2})/([A-Za-z]{3})/(\d{4})"
)
CDATA_RE = re.compile(r"<description><!\[CDATA\[(.*?)\]\]>", re.S)
DAY_HEADER_RE = re.compile(r"(\d{2})/(\d{2})\s*\(([A-Za-z]+)\)")
TEMP_RE = re.compile(r"Temp range:\s*(\d+)\s*-\s*(\d+)\s*C", re.S)
RH_RE = re.compile(r"R\.H\. range:\s*(\d+)\s*-\s*(\d+)\s*per Cent", re.S)
WIND_RE = re.compile(r"Wind:\s*(.*?)<br/>", re.S)
WEATHER_RE = re.compile(r"Weather:\s*(.*?)<br/>", re.S)
PSR_RE = re.compile(r"PSR:\s*([A-Za-z ]+?)\s*<", re.S)

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        start=1,
    )
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _issue_datetime(xml: str, path: Path) -> dt.datetime:
    m = TITLE_RE.search(xml)
    if m:
        hh, mm, dd, mon, yyyy = m.groups()
        return dt.datetime(int(yyyy), _MONTHS[mon], int(dd), int(hh), int(mm))
    # fallback: filename like 20220101-0801.xml
    stamp = path.stem
    return dt.datetime.strptime(stamp, "%Y%m%d-%H%M")


def _target_date(day: int, month: int, issue: dt.date) -> dt.date:
    year = issue.year
    # target month far behind issue month -> next year (Dec -> Jan)
    if month < issue.month - 6:
        year += 1
    # target month far ahead of issue month -> previous year (rare; Jan issue re-listing Dec)
    elif month > issue.month + 6:
        year -= 1
    return dt.date(year, month, day)


def parse_snapshot(path: str | Path) -> list[dict]:
    path = Path(path)
    xml = path.read_text(encoding="utf-8", errors="replace")
    cdata_m = CDATA_RE.search(xml)
    if not cdata_m:
        return []
    body = cdata_m.group(1)

    issue_dt = _issue_datetime(xml, path)
    issue_date = issue_dt.date()

    rows: list[dict] = []
    blocks = body.split("Date/Month:")
    for block in blocks[1:]:
        head = DAY_HEADER_RE.search(block)
        temp = TEMP_RE.search(block)
        if not head or not temp:
            continue  # trailing sea/soil-temperature block, or malformed
        day, month = int(head.group(1)), int(head.group(2))
        try:
            target = _target_date(day, month, issue_date)
        except ValueError:
            continue

        fc_min, fc_max = int(temp.group(1)), int(temp.group(2))
        rh = RH_RE.search(block)
        wind = WIND_RE.search(block)
        weather = WEATHER_RE.search(block)
        psr = PSR_RE.search(block)

        rows.append(
            {
                "issue_datetime": issue_dt,
                "issue_date": issue_date,
                "bulletin_slot": path.stem.split("-")[1],  # 0201/0801/1401/2001
                "target_date": target,
                "lead_time_days": (target - issue_date).days,
                "forecast_min": fc_min,
                "forecast_max": fc_max,
                "forecast_range": fc_max - fc_min,
                "rh_min": int(rh.group(1)) if rh else None,
                "rh_max": int(rh.group(2)) if rh else None,
                "wind": _clean(wind.group(1)) if wind else None,
                "weather": _clean(weather.group(1)) if weather else None,
                "psr": _clean(psr.group(1)) if psr else None,
                "source_file": path.name,
            }
        )
    return rows


def build_forecast_table(
    archive_dir: str | Path = DEFAULT_ARCHIVE,
    slots: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Parse every snapshot under archive_dir into one long DataFrame.

    slots: optionally restrict to certain bulletin slots, e.g. ("0801",).
    """
    archive_dir = Path(archive_dir)
    files = sorted(archive_dir.rglob("*.xml"))
    if slots:
        files = [f for f in files if f.stem.split("-")[1] in slots]

    all_rows: list[dict] = []
    bad: list[str] = []
    for f in files:
        try:
            rows = parse_snapshot(f)
            if not rows:
                bad.append(f.name)
            all_rows.extend(rows)
        except Exception:  # noqa: BLE001
            bad.append(f.name)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df["issue_date"] = pd.to_datetime(df["issue_date"])
        df["target_date"] = pd.to_datetime(df["target_date"])
        df = df.sort_values(["target_date", "issue_datetime"]).reset_index(drop=True)
    print(f"parsed {len(files) - len(bad)}/{len(files)} files, {len(df)} rows")
    if bad:
        print(f"{len(bad)} files produced no rows (first few: {bad[:5]})")
    return df


if __name__ == "__main__":
    import sys

    d = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ARCHIVE
    table = build_forecast_table(d)
    print(table.head(15).to_string())
    print()
    print("lead_time_days distribution:")
    print(table["lead_time_days"].value_counts().sort_index())
