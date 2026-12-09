"""
weather_eval.py
===============
Pipeline + metrics for evaluating HKO 9-day temperature-range forecasts
against observed HKO station data (COMP3522 Task 1).

Three building blocks:

    load_actuals()   -> observed daily max / min / range (ground truth)
    load_forecasts() -> one canonical forecast per (issue_date, target_date)
    build_merged()   -> forecasts joined to the outcome, with error columns

plus small helpers used by the notebook:

    add_climatology()      day-of-year climatology baseline + skill
    reliability_by_lead()  spread / revision of forecasts by lead time
    validity_by_lead()     bias / MAE / RMSE by lead time
    classify_weather()     forecast weather text -> "rain" / "dry"
    season_of()            month -> HK season label

The primary target is the daily temperature RANGE (max - min); max and
min are carried through as supporting series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from forecast_parser import build_forecast_table

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent            # temperature_submission/src
ROOT_DIR = CODE_DIR.parent                             # temperature_submission/
DATA_DIR = ROOT_DIR / "data" / "raw"                   # HKO forecasts, observations, sunshine
ARCHIVE_DIR = DATA_DIR / "forecast_archive"
OUTPUT_DIR = ROOT_DIR / "output"                       # outputs of each analysis step
MERGED_CSV = ROOT_DIR / "data" / "processed" / "merged_forecast_actual.csv"  # written by the notebook

WINDOW_START = "2023-01-01"
WINDOW_END = "2025-12-31"
# HKO issues ~4 bulletins/day (~00:00, ~07:45, ~11:45, ~16:30 HKT). We take
# the morning one as the canonical daily forecast: it covers "today", giving
# clean lead times 0..8, and is issued at a consistent time of day.
# Definition: per issue_date, the LAST bulletin issued before 12:00 that still
# lists "today" (a lead-0 row). Usually the ~07:45 update; on days HKO skipped
# it we fall back to the next-earliest morning bulletin. Covers >99% of days.
MORNING_CUTOFF_HOUR = 12
MEASURES = ["max", "min", "range"]
# Climatology reference: the 30 years immediately before the window, so the
# baseline never sees the days it is scored on.
CLIM_REF = ("1993-01-01", "2022-12-31")

# Stations with daily max/min CSVs (data/raw/CLMMAXT_<code>_.csv). The 9-day
# forecast is citywide and HKO HQ is the reference station; the rest show
# how well that single forecast represents the rest of Hong Kong.
STATIONS = {
    "HKO": ("HKO HQ (Tsim Sha Tsui)", "urban"),
    "KP":  ("King's Park", "urban"),
    "SHA": ("Sha Tin", "new town"),
    "TKL": ("Ta Kwu Ling", "rural inland"),
    "LFS": ("Lau Fau Shan", "rural coastal"),
    "HKA": ("Airport (Chek Lap Kok)", "coastal"),
    "CCH": ("Cheung Chau", "island"),
    "WGL": ("Waglan Island", "offshore island"),
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def season_of(month: int) -> str:
    """HK-flavoured seasons: the cool/dry season vs the hot/wet season split
    into finer buckets that match Hong Kong's climate better than DJF/JJA."""
    return {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring",
        5: "Summer", 6: "Summer", 7: "Summer", 8: "Summer", 9: "Summer",
        10: "Autumn", 11: "Autumn",
    }[month]


_RAIN_WORDS = ("shower", "rain", "thunder", "squally", "drizzle")


def classify_weather(text: str | float) -> str:
    """Forecast 'Weather:' free text -> 'rain' or 'dry'."""
    if not isinstance(text, str):
        return "unknown"
    t = text.lower()
    return "rain" if any(w in t for w in _RAIN_WORDS) else "dry"


def _rmse(err: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(err.dropna()))))


# --------------------------------------------------------------------------
# 1. ground truth
# --------------------------------------------------------------------------
def _read_hko_climate_csv(path: Path, value_name: str) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=2)
    df.columns = ["year", "month", "day", value_name, "completeness"]
    for col in ("year", "month", "day"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    df["date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
    df = df.dropna(subset=["date"])
    return df[["date", value_name, "completeness"]]


def load_actuals(
    data_dir: Path | str = DATA_DIR,
    start: str = WINDOW_START,
    end: str = WINDOW_END,
    station: str = "HKO",
) -> pd.DataFrame:
    """Observed daily max / min / range at one station (default HKO HQ),
    restricted to the window."""
    data_dir = Path(data_dir)
    hi = _read_hko_climate_csv(data_dir / f"CLMMAXT_{station}_.csv", "actual_max")
    lo = _read_hko_climate_csv(data_dir / f"CLMMINT_{station}_.csv", "actual_min")

    actuals = (
        hi.rename(columns={"completeness": "completeness_max"})
        .merge(lo.rename(columns={"completeness": "completeness_min"}), on="date", how="outer")
        .sort_values("date")
        .reset_index(drop=True)
    )
    actuals["actual_range"] = actuals["actual_max"] - actuals["actual_min"]
    actuals["complete"] = actuals["completeness_max"].eq("C") & actuals["completeness_min"].eq("C")

    mask = (actuals["date"] >= start) & (actuals["date"] <= end)
    return actuals.loc[mask].reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. forecasts
# --------------------------------------------------------------------------
def load_forecasts(
    archive_dir: Path | str = ARCHIVE_DIR,
    start: str = WINDOW_START,
    end: str = WINDOW_END,
    all_bulletins: bool = False,
) -> pd.DataFrame:
    """Parse the RSS archive into one canonical forecast per (issue_date,
    target_date) using the morning bulletin.

    all_bulletins=True keeps every bulletin of the day (for the robustness
    check that the choice of bulletin does not drive the results).
    """
    raw = build_forecast_table(archive_dir, slots=None)
    raw["issue_hour"] = raw["issue_datetime"].dt.hour

    # target day must fall in the analysis window
    raw = raw[(raw["target_date"] >= start) & (raw["target_date"] <= end)].copy()
    # forecast day must be today-or-later (drop the rare stale re-listing)
    raw = raw[raw["lead_time_days"].between(0, 9)]

    if not all_bulletins:
        # bulletins issued in the morning that still list "today"
        lead0_issues = (
            raw.groupby("issue_datetime")["lead_time_days"].min().eq(0)
        )
        lead0_issues = set(lead0_issues[lead0_issues].index)
        morning = raw[
            raw["issue_datetime"].isin(lead0_issues)
            & (raw["issue_hour"] < MORNING_CUTOFF_HOUR)
        ]
        raw = (
            morning.sort_values(["target_date", "issue_datetime"])
            .drop_duplicates(subset=["issue_date", "target_date"], keep="last")
        )
    else:
        raw = raw.sort_values(["target_date", "issue_datetime"])

    raw["weather_class"] = raw["weather"].map(classify_weather)
    raw["month"] = raw["target_date"].dt.month
    raw["season"] = raw["month"].map(season_of)
    raw["year"] = raw["target_date"].dt.year
    return raw.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. merge forecast + outcome
# --------------------------------------------------------------------------
def build_merged(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Attach the realised outcome to every forecast and add error columns."""
    cols = ["date", "actual_max", "actual_min", "actual_range", "complete"]
    merged = forecasts.merge(
        actuals[cols], left_on="target_date", right_on="date", how="inner"
    ).drop(columns="date")

    merged = merged[merged["complete"]].copy()

    for m in MEASURES:
        merged[f"error_{m}"] = merged[f"forecast_{m}"] - merged[f"actual_{m}"]
        merged[f"abs_error_{m}"] = merged[f"error_{m}"].abs()
    return merged.reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. climatology baseline  ("could you do this well by always guessing the
#    seasonal normal?")
# --------------------------------------------------------------------------
def add_climatology(
    merged: pd.DataFrame,
    actuals: pd.DataFrame,
    ref: tuple[str, str] | None = CLIM_REF,
    prefix: str = "clim",
) -> pd.DataFrame:
    """Add a smoothed day-of-year climatology prediction for each measure.

    ref=(start, end): build the climatology from that reference period of the
    full HKO record (out-of-sample, the default).  ref=None: build it from
    `actuals` itself (in-sample — leaks the outcome, kept for comparison)."""
    src = load_actuals(start=ref[0], end=ref[1]) if ref else actuals
    clim_src = src[src["complete"]].copy()
    clim_src["doy"] = clim_src["date"].dt.dayofyear

    out = merged.copy()
    out["doy"] = out["target_date"].dt.dayofyear

    for m in MEASURES:
        daily = clim_src.groupby("doy")[f"actual_{m}"].mean()
        # wrap-around smoothing with a 15-day window
        smooth = (
            pd.concat([daily, daily, daily])
            .rolling(15, center=True, min_periods=1)
            .mean()
            .iloc[len(daily):2 * len(daily)]
        )
        smooth.index = daily.index
        out[f"{prefix}_{m}"] = out["doy"].map(smooth)
        out[f"{prefix}_error_{m}"] = out[f"{prefix}_{m}"] - out[f"actual_{m}"]
        out[f"{prefix}_abs_error_{m}"] = out[f"{prefix}_error_{m}"].abs()
    return out


def add_persistence(merged: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Persistence baseline: predict the target day with the last fully
    observed day at issue time (the day before issue_date).  `actuals` must
    start at least one day before the window."""
    obs = actuals[actuals["complete"]].set_index("date")
    prev = merged["issue_date"] - pd.Timedelta(days=1)
    out = merged.copy()
    for m in MEASURES:
        out[f"pers_{m}"] = prev.map(obs[f"actual_{m}"]).values
        out[f"pers_error_{m}"] = out[f"pers_{m}"] - out[f"actual_{m}"]
        out[f"pers_abs_error_{m}"] = out[f"pers_error_{m}"].abs()
    return out


# --------------------------------------------------------------------------
# 5. summary tables
# --------------------------------------------------------------------------
def reliability_by_lead(forecasts: pd.DataFrame) -> pd.DataFrame:
    """How consistent are the successive forecasts issued for the same day?

    For each target_date we have a series of predictions indexed by lead
    time. We summarise, per lead step, how far the prediction still moves.
    """
    f = forecasts.sort_values(["target_date", "lead_time_days"])
    rows = []
    for m in MEASURES:
        g = f.pivot_table(index="target_date", columns="lead_time_days",
                          values=f"forecast_{m}")
        # revision from lead L to lead L-1 (one day closer)
        for lead in range(1, int(g.columns.max()) + 1):
            if lead not in g.columns or (lead - 1) not in g.columns:
                continue
            rev = (g[lead - 1] - g[lead]).dropna()
            rows.append({
                "measure": m,
                "lead_step": f"{lead}->{lead - 1}",
                "lead_from": lead,
                "mean_abs_revision": rev.abs().mean(),
                "mean_signed_revision": rev.mean(),
                "p90_abs_revision": rev.abs().quantile(0.90),
            })
    return pd.DataFrame(rows)


def per_target_spread(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per target_date: total spread of its forecast history."""
    rows = []
    for tgt, g in forecasts.groupby("target_date"):
        if len(g) < 3:
            continue
        rec = {"target_date": tgt, "n_forecasts": len(g),
               "month": tgt.month, "season": season_of(tgt.month), "year": tgt.year}
        for m in MEASURES:
            v = g[f"forecast_{m}"]
            rec[f"std_{m}"] = v.std()
            rec[f"range_{m}"] = v.max() - v.min()
        rows.append(rec)
    return pd.DataFrame(rows)


def validity_by_lead(merged: pd.DataFrame) -> pd.DataFrame:
    """Bias / MAE / RMSE / hit-rate of the forecast vs the outcome, per lead."""
    rows = []
    for lead, g in merged.groupby("lead_time_days"):
        rec = {"lead_time_days": lead, "n": len(g)}
        for m in MEASURES:
            err = g[f"error_{m}"]
            rec[f"bias_{m}"] = err.mean()
            rec[f"mae_{m}"] = err.abs().mean()
            rec[f"rmse_{m}"] = _rmse(err)
            rec[f"within1_{m}"] = (err.abs() <= 1).mean()
            rec[f"within2_{m}"] = (err.abs() <= 2).mean()
            rec[f"corr_{m}"] = g[f"forecast_{m}"].corr(g[f"actual_{m}"])
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("lead_time_days").reset_index(drop=True)


def skill_by_lead(merged_with_clim: pd.DataFrame, baseline: str = "clim") -> pd.DataFrame:
    """Skill score vs a baseline per lead:  1 - MAE_hko / MAE_baseline.
    baseline is the column prefix: "clim" (seasonal normal), "clim_in"
    (in-sample climatology) or "pers" (persistence).
    >0 means HKO beats the baseline.  Rows where the baseline is missing are
    dropped so both MAEs are computed on the same days."""
    rows = []
    for lead, g in merged_with_clim.groupby("lead_time_days"):
        rec = {"lead_time_days": lead}
        for m in MEASURES:
            gg = g.dropna(subset=[f"{baseline}_abs_error_{m}"])
            mae_hko = gg[f"abs_error_{m}"].mean()
            mae_base = gg[f"{baseline}_abs_error_{m}"].mean()
            rec[f"mae_hko_{m}"] = mae_hko
            rec[f"mae_{baseline}_{m}"] = mae_base
            rec[f"skill_{m}"] = 1 - mae_hko / mae_base if mae_base else np.nan
        rec["n"] = len(gg)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("lead_time_days").reset_index(drop=True)


def calibration_by_lead(merged_with_clim: pd.DataFrame, measure: str = "range") -> pd.DataFrame:
    """Is the forecast's departure from the seasonal normal the right size?

    Regress the observed anomaly (actual - clim) on the forecast anomaly
    (forecast - clim) per lead.  slope = 1: departures are the right size;
    slope < 1: HKO over-states departures (should shrink toward normal);
    slope > 1: HKO under-states them (compressed toward normal).
    sd_ratio = sd(forecast anomaly) / sd(observed anomaly) is < 1 for any
    imperfect forecast and is not by itself evidence of compression."""
    rows = []
    for lead, g in merged_with_clim.groupby("lead_time_days"):
        fa = g[f"forecast_{measure}"] - g[f"clim_{measure}"]
        aa = g[f"actual_{measure}"] - g[f"clim_{measure}"]
        slope, intercept = np.polyfit(fa, aa, 1)
        rows.append({"lead_time_days": lead, "slope": slope, "intercept": intercept,
                     "sd_ratio": fa.std() / aa.std(), "anom_corr": fa.corr(aa)})
    return pd.DataFrame(rows)


def station_validity(forecasts: pd.DataFrame, stations=None) -> pd.DataFrame:
    """Score the one citywide forecast against each station's observations.

    mae_debiased removes each (station, lead) mean bias first, separating a
    constant station offset (fixable by a local correction) from day-to-day
    misses (not fixable)."""
    stations = stations or list(STATIONS)
    rows = []
    for st in stations:
        merged = build_merged(forecasts, load_actuals(station=st))
        for lead, g in merged.groupby("lead_time_days"):
            for m in MEASURES:
                err = g[f"error_{m}"]
                rows.append({
                    "station": st, "name": STATIONS[st][0], "type": STATIONS[st][1],
                    "lead_time_days": lead, "measure": m, "n": len(g),
                    "bias": err.mean(), "mae": err.abs().mean(),
                    "mae_debiased": (err - err.mean()).abs().mean(),
                    "corr": g[f"forecast_{m}"].corr(g[f"actual_{m}"]),
                    "mean_actual": g[f"actual_{m}"].mean(),
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# convenience: run the whole load/merge chain
# --------------------------------------------------------------------------
def run_pipeline(start: str = WINDOW_START, end: str = WINDOW_END):
    actuals = load_actuals(start=start, end=end)
    forecasts = load_forecasts(start=start, end=end)
    merged = build_merged(forecasts, actuals)
    merged = add_climatology(merged, actuals)
    return actuals, forecasts, merged


if __name__ == "__main__":
    a, f, m = run_pipeline()
    print(f"actuals   {a.shape}  ({a['date'].min().date()} .. {a['date'].max().date()})")
    print(f"forecasts {f.shape}  leads {sorted(f['lead_time_days'].unique())}")
    print(f"merged    {m.shape}")
    print("\nvalidity by lead (range):")
    v = validity_by_lead(m)
    print(v[["lead_time_days", "n", "bias_range", "mae_range", "rmse_range",
             "within1_range", "corr_range"]].round(3).to_string(index=False))
    print("\nskill vs climatology (range):")
    s = skill_by_lead(m)
    print(s[["lead_time_days", "mae_hko_range", "mae_clim_range", "skill_range"]]
          .round(3).to_string(index=False))
