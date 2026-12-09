"""Merge parsed forecasts with observed wind into the shared team schema.

Outputs:
  data/intermediate/forecast_wind_parsed.csv   snapshot-level: every archived bulletin x 10 days
  data/wind_forecast_actual.csv                HANDOFF TABLE: one row per
                             (target_date, lead_time_days, station)

The handoff table carries the columns agreed with the temperature and rainfall
sub-scopes - target_date, lead_time_days, forecast_wind_category,
actual_wind_speed_kmh, actual_wind_direction_deg - plus the wind-specific
fields the metrics need.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from actuals import load_station
from parse_rss import load_all_snapshots
from wind_parser import parse_wind_text

HANDOFF_COLUMNS = [
    "target_date", "lead_time_days", "station",
    "forecast_wind_category",                       # light / moderate / fresh / ...
    "actual_wind_speed_kmh", "actual_wind_direction_deg",
    # wind-scope detail
    "issue_date", "issue_datetime", "snapshot",
    "forecast_wind_text",
    "forecast_force_min", "forecast_force_max", "forecast_force_repr",
    "forecast_category_rank",
    "expected_speed_min_kmh", "expected_speed_max_kmh",
    "exposed_force_max",
    "direction_text", "direction_center_deg", "direction_half_width_deg",
    "has_direction", "has_change", "has_exposed_caveat",
    "is_gale_or_above", "is_variable", "used_qualitative_fallback",
    "actual_wind_speed_kmh_flag", "actual_wind_direction_deg_flag",
]

PARSED_FIELD_MAP = {
    "force_min": "forecast_force_min",
    "force_max": "forecast_force_max",
    "force_repr": "forecast_force_repr",
    "category": "forecast_wind_category",
    "category_rank": "forecast_category_rank",
    "expected_speed_min_kmh": "expected_speed_min_kmh",
    "expected_speed_max_kmh": "expected_speed_max_kmh",
    "exposed_force_max": "exposed_force_max",
    "direction_text": "direction_text",
    "direction_center_deg": "direction_center_deg",
    "direction_half_width_deg": "direction_half_width_deg",
    "has_direction": "has_direction",
    "has_change": "has_change",
    "has_exposed_caveat": "has_exposed_caveat",
    "is_gale_or_above": "is_gale_or_above",
    "is_variable": "is_variable",
    "used_qualitative_fallback": "used_qualitative_fallback",
    "parsed": "wind_parsed",
}


def build_forecasts() -> pd.DataFrame:
    # load_all_snapshots() itself restricts to cfg.STUDY_START..STUDY_END by
    # default - see its docstring for why that matters when the raw folder
    # holds files from more than one run's window.
    df = load_all_snapshots()
    if df.empty:
        raise SystemExit("no forecast snapshots - run fetch_forecasts.py first")

    # Parse each DISTINCT string once, then map back (1,273 distinct vs 38k rows).
    cache = {s: parse_wind_text(s) for s in df["forecast_wind_text"].unique()}
    parsed = pd.DataFrame(
        [{PARSED_FIELD_MAP[k]: v
          for k, v in cache[s].as_dict().items() if k in PARSED_FIELD_MAP}
         for s in df["forecast_wind_text"]],
        index=df.index,
    )
    return pd.concat([df, parsed], axis=1)


def canonical_daily(df: pd.DataFrame) -> pd.DataFrame:
    """One forecast per (issue_date, target_date): the day's first bulletin.

    The archive holds ~4 bulletins/day. For a lead-time study we want one
    issuance per day, otherwise a target date is represented unevenly across
    lead times. The earliest bulletin of each issue day is used.
    """
    # drop_duplicates keeps the whole first ROW. (groupby().first() was used
    # before; it takes the first NON-EMPTY value of each column separately, so
    # a blank field in the 02:00 bulletin could be filled from a later bulletin,
    # mixing two bulletins into one row.)
    return (df.sort_values(["issue_datetime", "snapshot"], kind="mergesort")
              .drop_duplicates(["issue_date", "target_date"], keep="first")
              .reset_index(drop=True))


def build_handoff() -> pd.DataFrame:
    fc = canonical_daily(build_forecasts())

    frames = []
    for stn in cfg.STATIONS:
        act = load_station(stn).rename(columns={"date": "target_date"})
        act["target_date"] = act["target_date"].dt.date
        m = fc.merge(act, on="target_date", how="left")
        m["station"] = stn
        frames.append(m)

    out = pd.concat(frames, ignore_index=True)
    for c in HANDOFF_COLUMNS:
        if c not in out.columns:
            out[c] = pd.NA
    return out[HANDOFF_COLUMNS].sort_values(
        ["target_date", "station", "lead_time_days"]).reset_index(drop=True)


def main() -> None:
    full = build_forecasts()
    p1 = cfg.PARSED_TABLE
    full.to_csv(p1, index=False)
    print(f"[write] {p1.name}: {len(full)} snapshot-level rows")

    hand = build_handoff()
    p2 = cfg.MAIN_TABLE
    hand.to_csv(p2, index=False)
    print(f"[write] {p2.name}: {len(hand)} rows = one per (target date, lead time, station); "
          f"{hand['target_date'].nunique()} target dates, lead times 0-9, "
          f"{hand['station'].nunique()} stations (days at the window edges lack some lead times)")

    print(f"\ntarget_date range : {hand['target_date'].min()} -> {hand['target_date'].max()}")
    has_act = hand["actual_wind_speed_kmh"].notna()
    print(f"rows with actuals : {has_act.sum()}/{len(hand)} "
          f"(actuals stop at {hand.loc[has_act, 'target_date'].max()})")
    print("\nhandoff schema preview:")
    print(hand.head(6).iloc[:, :10].to_string())


if __name__ == "__main__":
    main()
