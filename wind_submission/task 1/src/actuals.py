"""Load HKO Climatological Information Service daily CSVs into tidy frames.

File layout (all CIS daily files share it):
    line 1  Chinese title (UTF-8 BOM)
    line 2  English title
    line 3  header: 年/Year,月/Month,日/Day,數值/Value,數據完整性/data Completeness
    ...     data rows
    tail    legend: *** unavailable / # incomplete / C complete

Completeness flags are kept, not silently dropped: '#' rows are real
measurements from a partially-observed day and are flagged so the analysis
can choose whether to trust them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

VAR_COLUMN = {"WSPD": "actual_wind_speed_kmh", "PDIR": "actual_wind_direction_deg"}


def load_cis_csv(path: Path, var: str) -> pd.DataFrame:
    """Parse one CIS daily CSV into columns [date, <value>, <flag>]."""
    raw = pd.read_csv(
        path,
        skiprows=2,
        names=["year", "month", "day", "value", "completeness"],
        header=0,
        dtype=str,
        encoding="utf-8-sig",
        engine="python",
        on_bad_lines="skip",
    )

    # Drop the legend block at the tail: keep rows whose year is 4 digits.
    raw = raw[raw["year"].astype(str).str.fullmatch(r"\d{4}")].copy()

    raw["date"] = pd.to_datetime(
        dict(
            year=raw["year"].astype(int),
            month=raw["month"].astype(int),
            day=raw["day"].astype(int),
        ),
        errors="coerce",
    )

    col = VAR_COLUMN[var]
    # '***' means unavailable; blanks are not-yet-published days.
    val = raw["value"].astype(str).str.strip().replace({"***": None, "": None, "nan": None})
    raw[col] = pd.to_numeric(val, errors="coerce")
    raw[f"{col}_flag"] = raw["completeness"].astype(str).str.strip().replace({"nan": ""})

    out = raw.loc[raw["date"].notna(), ["date", col, f"{col}_flag"]]
    return out.sort_values("date").reset_index(drop=True)


def load_station(stn: str) -> pd.DataFrame:
    """Merge WSPD + PDIR for one station on date."""
    frames = []
    for var in ("WSPD", "PDIR"):
        p = cfg.RAW_ACTUALS / f"daily_{stn}_{var}_ALL.csv"
        if not p.exists():
            raise FileNotFoundError(f"missing {p} - run fetch_actuals.py")
        frames.append(load_cis_csv(p, var))
    df = frames[0].merge(frames[1], on="date", how="outer")
    df.insert(1, "station", stn)
    return df.sort_values("date").reset_index(drop=True)


def load_all_stations() -> pd.DataFrame:
    return pd.concat([load_station(s) for s in cfg.STATIONS], ignore_index=True)


def profile(df: pd.DataFrame, label: str) -> None:
    """Print a data-quality profile - used for the progress meeting notes."""
    print(f"===== {label} =====")
    print(f"rows: {len(df)}   date range: {df['date'].min().date()} -> {df['date'].max().date()}")
    for col in ("actual_wind_speed_kmh", "actual_wind_direction_deg"):
        if col not in df:
            continue
        s = df[col]
        print(f"  {col}: non-null={s.notna().sum()} null={s.isna().sum()} "
              f"min={s.min()} max={s.max()} mean={round(s.mean(), 2) if s.notna().any() else 'n/a'}")
        flags = df[f"{col}_flag"].value_counts(dropna=False).to_dict()
        print(f"    completeness flags: {flags}")
    # calendar gaps
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    missing = full.difference(pd.DatetimeIndex(df["date"]))
    print(f"  calendar rows absent entirely: {len(missing)}")
    print()


if __name__ == "__main__":
    for stn in cfg.STATIONS:
        profile(load_station(stn), f"{stn} - {cfg.STATIONS[stn]}")
