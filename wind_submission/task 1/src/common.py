"""Shared definitions used by every analysis script, so that reliability,
validity and season results are all computed the SAME way.

Definitions (plain English)
---------------------------
* In-scope rows: forecasts with Beaufort force >= 8 (typhoon/gale winds) are
  out of scope and removed first.
* Reliability (forecast vs forecast): for each target day, the REFERENCE is the
  nearest-to-the-day forecast available: lead 0 if it exists, otherwise lead 1.
  Days with neither are skipped. Every longer-lead forecast for that day is
  compared with the reference on the Beaufort force scale, using the midpoint
  of the forecast range (e.g. "force 3 to 4" -> 3.5).
    - exact match   : same midpoint
    - within 1 force: midpoints differ by at most 1
    - weighted kappa: quadratic-weighted Cohen's kappa on the midpoints
      (half-force steps), i.e. agreement after removing agreement expected by
      chance, with bigger disagreements penalised more.
  The forecast wording is identical for KP and WGL, so this uses one copy (KP).
* Validity - speed (forecast vs observation): a HIT when the observed daily
  mean speed lies inside the forecast band [min, max) built from HKO's
  Beaufort table (see wind_parser.band_edges).
* Validity - direction: a HIT when the observed prevailing direction lies
  inside the forecast compass sector. Rows whose forecast states no direction,
  or with no observed direction, are left out (not counted as misses).
* Seasons (Hong Kong meteorological): Spring Mar-May, Summer Jun-Aug,
  Autumn Sep-Nov, Winter (NE monsoon) Dec-Feb.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from wind_parser import direction_in_sector

BOOL_COLS = ["has_direction", "has_change", "has_exposed_caveat",
             "is_gale_or_above", "is_variable", "used_qualitative_fallback"]
SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
SEASON_OF_MONTH = {3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer",
                   9: "Autumn", 10: "Autumn", 11: "Autumn",
                   12: "Winter", 1: "Winter", 2: "Winter"}
SEASON_LABEL = {"Spring": "Spring (Mar-May)", "Summer": "Summer (Jun-Aug)",
                "Autumn": "Autumn (Sep-Nov)", "Winter": "Winter / NE monsoon (Dec-Feb)"}


def load_main(drop_gale: bool = True) -> pd.DataFrame:
    df = pd.read_csv(cfg.MAIN_TABLE, parse_dates=["target_date", "issue_date"])
    for c in BOOL_COLS:
        df[c] = df[c].astype(str).str.lower().eq("true")
    if drop_gale:
        df = df[~df["is_gale_or_above"]].copy()
    df["season"] = df["target_date"].dt.month.map(SEASON_OF_MONTH)
    return df


# ------------------------------------------------------------- reliability
def reliability_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (target date, lead) compared against that date's reference."""
    fc = (df[df["station"] == cfg.PRIMARY_STATION]
          .dropna(subset=["forecast_force_repr"])
          .sort_values(["target_date", "lead_time_days"]))
    fc = fc.drop_duplicates(["target_date", "lead_time_days"])
    ref = (fc[fc["lead_time_days"] <= 1]
           .drop_duplicates("target_date", keep="first")   # lead 0 if present, else 1
           [["target_date", "lead_time_days", "forecast_force_repr"]]
           .rename(columns={"lead_time_days": "ref_lead", "forecast_force_repr": "ref_force"}))
    p = fc.merge(ref, on="target_date", how="inner")
    p = p[p["lead_time_days"] > p["ref_lead"]].copy()
    p["exact"] = p["forecast_force_repr"] == p["ref_force"]
    p["within1"] = (p["forecast_force_repr"] - p["ref_force"]).abs() <= 1.0
    return p[["target_date", "season", "lead_time_days", "ref_lead",
              "ref_force", "forecast_force_repr", "exact", "within1"]]


def weighted_kappa(ref_force: pd.Series, force: pd.Series) -> float:
    """Quadratic-weighted kappa on half-force steps (x2 -> integer levels)."""
    a = (ref_force * 2).round().astype(int)
    b = (force * 2).round().astype(int)
    return float(cohen_kappa_score(a, b, weights="quadratic"))


def kappa_label(k: float) -> str:
    """Landis & Koch (1977) verbal scale."""
    return ("almost perfect" if k > .8 else "substantial" if k > .6 else
            "moderate" if k > .4 else "fair" if k > .2 else "slight")


# ---------------------------------------------------------------- validity
def speed_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for the speed test, with hit / below / above flags."""
    v = df.dropna(subset=["actual_wind_speed_kmh", "expected_speed_min_kmh"]).copy()
    y, lo, hi = v["actual_wind_speed_kmh"], v["expected_speed_min_kmh"], v["expected_speed_max_kmh"]
    v["hit"] = (y >= lo) & (y < hi)
    v["below"] = y < lo
    v["above"] = y >= hi
    return v


def direction_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for the direction test, with a hit flag."""
    d = df[df["has_direction"] & df["actual_wind_direction_deg"].notna()].copy()
    d["hit"] = [direction_in_sector(a, c, h) for a, c, h in
                zip(d["actual_wind_direction_deg"], d["direction_center_deg"],
                    d["direction_half_width_deg"])]
    return d


def pct(x) -> float:
    return float(np.mean(x) * 100.0)
