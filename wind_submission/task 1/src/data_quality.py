"""Data-quality audit for the wind sub-scope. Output feeds the team meeting."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from actuals import load_station
from parse_rss import load_all_snapshots
from wind_parser import parse_wind_text

WIN_START = pd.Timestamp(cfg.STUDY_START)
WIN_END = pd.Timestamp(cfg.STUDY_END)


def _runs(dates) -> str:
    """Collapse a date series into human-readable consecutive runs."""
    d = sorted(pd.DatetimeIndex(dates).date)
    if not d:
        return ""
    out, start, prev = [], d[0], d[0]
    for x in d[1:]:
        if (x - prev).days == 1:
            prev = x
        else:
            out.append((start, prev)); start = prev = x
    out.append((start, prev))
    return ", ".join(f"{a}..{b}" if a != b else str(a) for a, b in out)


def hdr(t):
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def main() -> None:
    fc = load_all_snapshots()
    fc["issue_date"] = pd.to_datetime(fc["issue_date"])
    fc["target_date"] = pd.to_datetime(fc["target_date"])

    hdr("1. FORECAST ARCHIVE COVERAGE")
    snaps = fc.groupby("issue_date")["snapshot"].nunique()
    days = pd.date_range(WIN_START, WIN_END, freq="D")
    missing_days = days.difference(pd.DatetimeIndex(snaps.index))
    print(f"issue days covered      : {len(snaps)} of {len(days)} calendar days")
    print(f"days with NO snapshot   : {len(missing_days)}"
          + (f" -> {[d.date() for d in missing_days][:10]}" if len(missing_days) else ""))
    thin = snaps[snaps < 4]
    print(f"days with <4 snapshots  : {len(thin)}  (archive nominal cadence is 4/day)")
    if len(thin):
        print(f"  e.g. {[(str(d.date()), int(n)) for d, n in thin.head(8).items()]}")

    hdr("2. LEAD-TIME BALANCE")
    lt = fc["lead_time_days"].value_counts().sort_index()
    print(lt.to_string())
    print("\nNOTE: lead 0 and lead 9 are under-represented by design - bulletins")
    print("issued later in the day drop 'today' and add a 9th day. Weight or")
    print("restrict to leads 1-8 if a balanced panel is needed.")

    hdr("3. FORECAST WIND TEXT / PARSER")
    u = fc["forecast_wind_text"].value_counts()
    res = {s: parse_wind_text(s) for s in u.index}
    n = len(fc)
    def share(pred):
        k = sum(u[s] for s, r in res.items() if pred(r))
        return f"{k:6d}  ({100*k/n:5.2f}%)"
    print(f"rows                          : {n}   distinct strings: {len(u)}")
    print(f"parsed successfully           : {share(lambda r: r.parsed)}")
    print(f"FAILED to parse               : {share(lambda r: not r.parsed)}")
    print(f"no direction stated           : {share(lambda r: r.parsed and not r.has_direction)}"
          "  <- cannot be direction-verified")
    print(f"exposed (offshore/high ground): {share(lambda r: r.has_exposed_caveat)}"
          "  <- excluded from general band")
    print(f"multi-segment ('becoming')    : {share(lambda r: r.has_change)}"
          "  <- widened band, weaker test")
    print(f"gale+ (force>=8, cyclone)     : {share(lambda r: r.is_gale_or_above)}"
          "  <- out of scope, excluded")
    print(f"qualitative fallback used     : {share(lambda r: r.used_qualitative_fallback)}")

    hdr("4. OBSERVED (GROUND TRUTH) COMPLETENESS")
    lag_by_station: dict[str, int] = {}
    for stn in cfg.STATIONS:
        a = load_station(stn)
        w = a[(a["date"] >= WIN_START) & (a["date"] <= WIN_END)]
        exp = len(pd.date_range(WIN_START, WIN_END, freq="D"))
        spd, dr = w["actual_wind_speed_kmh"], w["actual_wind_direction_deg"]
        lag_by_station[stn] = exp - len(w)
        print(f"\n{stn} ({cfg.STATIONS[stn]}) - study window {WIN_START.date()}..{WIN_END.date()}")
        print(f"  last published observation : {w.loc[spd.notna(), 'date'].max().date()}")
        print(f"  days absent from file (not yet published) : {exp - len(w)}")
        for col, series in (("speed", spd), ("direction", dr)):
            runs = _runs(w.loc[series.isna(), "date"])
            flag = (w[f"actual_wind_{'speed_kmh' if col == 'speed' else 'direction_deg'}_flag"] == "#").sum()
            print(f"  {col:9s}: non-null {series.notna().sum():3d} | "
                  f"NULL WITHIN PUBLISHED RANGE {series.isna().sum():3d} | "
                  f"incomplete-day flag '#' {flag}")
            if runs:
                print(f"             outage run(s): {runs}")
        full = a["actual_wind_direction_deg"].dropna()
        print(f"  direction domain (all years): min {full.min():.0f} max {full.max():.0f} "
              f"| zeros: {(full == 0).sum()}  -> 360 encodes North, 0 unused")

    hdr("5. ITEMS TO RAISE AT THE PROGRESS MEETING")

    if any(v > 0 for v in lag_by_station.values()):
        lag_detail = "; ".join(f"{s}: {v} days" for s, v in lag_by_station.items() if v > 0)
        lag_item = (f"Observations lag the study window end ({lag_detail}). "
                    "Reliability can use the full window; validity cannot for the unpublished tail.")
    else:
        lag_item = (f"No observation lag in this window - actuals are fully published "
                    f"through {WIN_END.date()} for every station. (This differs from an "
                    "earlier pilot window ending inside the still-unpublished present.)")

    for i, t in enumerate([
        "Station HKO (Observatory HQ) publishes NO wind data - the wind scope "
        "CANNOT use the same station as temperature/rainfall. Using KP + WGL.",
        "King's Park is sheltered relative to the forecast's implied band - see "
        "section 4 above for this window's exact median/below-band figures. The "
        "low KP hit rate measures station exposure, not forecast skill. Waglan is "
        "the defensible verification station for forecast wind force.",
        lag_item,
        "The dataType=fnd JSON endpoint is NOT in the data.gov.hk archive. "
        "Historical forecasts come from the RSS feed instead.",
        "See section 3 above for the exact share of forecast rows with no "
        "direction stated - those are excluded from the direction test, not "
        "counted as misses.",
        "Archive snapshot timestamps drift (0801 vs 0802); get-file needs the "
        "exact timestamp from list-file-versions or it 404s.",
        "Check section 4 above for any station outage runs in THIS window - "
        "any cross-station comparison must use the common date subset, or an "
        "outage period will bias the two stations differently.",
        "A prior run's leftover raw snapshot files can sit in the same "
        "data/raw/forecast_rss/ directory as this run's files (filenames never "
        "collide). load_all_snapshots() filters by cfg.STUDY_START/STUDY_END by "
        "default - verify 'issue days covered' in section 1 above equals the "
        "window's calendar day count, or a rebuild after changing the window "
        "silently includes the previous window's non-overlapping tail too.",
    ], 1):
        print(f"  {i}. {t}")


if __name__ == "__main__":
    main()
