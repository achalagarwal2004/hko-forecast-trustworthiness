"""Advanced verification, chosen for the SHAPE of a wind forecast.

HKO issues (a) a Beaufort force RANGE -> a km/h INTERVAL, (b) an ordinal force
level and (c) a compass SECTOR - not a single number - so this module uses:

  1. Interval coverage + sharpness + Winkler interval score   (the km/h band)
  2. Circular error statistics                                (the direction)
  3. Skill against climatology and persistence baselines      (does HKO add information?)
  4. Logistic "driver" model with odds ratios                 (what makes a forecast hit?)
  All uncertainty ranges use a cluster bootstrap / cluster-robust errors by
  TARGET DATE, because KP and WGL rows for the same day share one forecast and
  are not independent.
(Weighted kappa for reliability lives in analyse.py / common.py.)

Reads   data/wind_forecast_actual.csv, data/raw/actuals/*.csv (for baselines)
Writes  validity/interval_scores.csv, validity/skill_vs_baselines.csv,
        validity/direction_circular_stats.csv, validity/driver_odds_ratios.csv,
        data/intermediate/validity_scored.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from actuals import load_station
from common import load_main, speed_rows, direction_rows
from wind_parser import band_edges, speed_to_force, circular_delta

warnings.filterwarnings("ignore")

ALPHA = 0.20          # Winkler score assumes an 80% nominal band (HKO states none)
BOOT = 2000
SEED = 7
CLIM_BEFORE = pd.Timestamp("2023-01-01")   # climatology uses ONLY years before the study window


# ------------------------------------------------------------------ helpers
def interval_score(y, lo, hi, alpha=ALPHA):
    """Winkler interval score: band width + penalty for missing. Lower is better."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return ((hi - lo) + (2.0 / alpha) * np.clip(lo - y, 0, None)
            + (2.0 / alpha) * np.clip(y - hi, 0, None))


def boot_dates(df: pd.DataFrame, cols: list[str], stat, n=BOOT, seed=SEED):
    """Cluster bootstrap: resample whole target dates. `stat` gets per-date sums."""
    g = df.groupby("target_date")[cols].sum()
    arr = g.to_numpy(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(arr), len(arr))
        out[i] = stat(arr[idx].sum(axis=0))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _doy_noleap(dates: pd.Series) -> pd.Series:
    """Day of year on a 365-day calendar (29 Feb shares 28 Feb's slot)."""
    d = pd.to_datetime(dates)
    day = np.where((d.dt.month == 2) & (d.dt.day == 29), 28, d.dt.day)
    return pd.to_datetime(dict(year=2001, month=d.dt.month, day=day)).dt.dayofyear


def climatology_bands(stn: str, half_window: int = 7, lo_q=0.10, hi_q=0.90) -> pd.DataFrame:
    """10th-90th percentile of observed daily mean speed within +/-7 days of each
    calendar day, using only years BEFORE 2023 (so the baseline never sees the
    days it is being tested on)."""
    a = load_station(stn).dropna(subset=["actual_wind_speed_kmh"])
    a = a[a["date"] < CLIM_BEFORE].copy()
    a["doy"] = _doy_noleap(a["date"]).to_numpy()
    rows = []
    for doy in range(1, 366):
        dist = np.abs(((a["doy"] - doy + 182) % 365) - 182)
        w = a.loc[dist <= half_window, "actual_wind_speed_kmh"]
        rows.append({"doy": doy, "clim_lo": w.quantile(lo_q), "clim_hi": w.quantile(hi_q),
                     "clim_n": len(w)})
    return pd.DataFrame(rows)


def add_baselines(v: pd.DataFrame) -> pd.DataFrame:
    """Attach climatology and persistence bands to every scored row."""
    out = []
    for stn, g in v.groupby("station"):
        g = g.copy()
        g["doy"] = _doy_noleap(g["target_date"]).to_numpy()
        g = g.merge(climatology_bands(stn), on="doy", how="left")
        # persistence: the Beaufort band of the latest observation available when
        # the bulletin was issued (the day before the issue date)
        obs = load_station(stn)[["date", "actual_wind_speed_kmh"]].dropna()
        obs = obs.rename(columns={"date": "issue_ref", "actual_wind_speed_kmh": "persist_val"})
        g["issue_ref"] = pd.to_datetime(g["issue_date"]) - pd.Timedelta(days=1)
        g = g.merge(obs, on="issue_ref", how="left")
        f = g["persist_val"].map(speed_to_force)
        edges = f.map(lambda x: band_edges(int(x), int(x)) if pd.notna(x) else (np.nan, np.nan))
        g["persist_lo"] = [e[0] for e in edges]
        g["persist_hi"] = [e[1] for e in edges]
        out.append(g)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------- main
def main() -> None:
    df = load_main()
    v = speed_rows(df)
    v["width"] = v["expected_speed_max_kmh"] - v["expected_speed_min_kmh"]
    v["iscore"] = interval_score(v["actual_wind_speed_kmh"], v["expected_speed_min_kmh"],
                                 v["expected_speed_max_kmh"])
    v["obs_force"] = v["actual_wind_speed_kmh"].map(speed_to_force)
    v["hit_i"] = v["hit"].astype(int)
    v["one"] = 1

    # 1 ------------------------------------------------------------ intervals
    print("=" * 78)
    print("1. INTERVAL VERIFICATION  (coverage must be read WITH band width)")
    print("=" * 78)
    rows = []
    for stn, g in v.groupby("station"):
        lo, hi = boot_dates(g, ["hit_i", "one"], lambda s: s[0] / s[1] * 100)
        rows.append({"station": stn, "n": len(g), "coverage_pct": g["hit"].mean() * 100,
                     "coverage_ci_low": lo, "coverage_ci_high": hi,
                     "mean_band_width_kmh": g["width"].mean(),
                     "mean_interval_score": g["iscore"].mean()})
    t1 = pd.DataFrame(rows)
    print(t1.round(2).to_string(index=False))
    t1.to_csv(cfg.VALIDITY / "interval_scores.csv", index=False)

    # 2 ------------------------------------------------------ circular error
    print("\n" + "=" * 78)
    print("2. DIRECTION ERROR  (a bearing wraps: 350 and 10 degrees are 20 apart)")
    print("=" * 78)
    d = direction_rows(df)
    d["err"] = [circular_delta(a % 360.0, c) for a, c in
                zip(d["actual_wind_direction_deg"], d["direction_center_deg"])]
    rows = []
    for stn, g in d.groupby("station"):
        r = np.radians(g["err"])
        rows.append({"station": stn, "n": len(g),
                     "circular_bias_deg": np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())),
                     "mean_abs_error_deg": g["err"].abs().mean(),
                     "resultant_length_R": float(np.hypot(np.cos(r).mean(), np.sin(r).mean())),
                     "in_sector_pct": g["hit"].mean() * 100})
    t2 = pd.DataFrame(rows)
    print(t2.round(3).to_string(index=False))
    print("  bias > 0: observed direction is clockwise of the forecast centre")
    t2.to_csv(cfg.VALIDITY / "direction_circular_stats.csv", index=False)

    # 3 ------------------------------------------------------------ baselines
    print("\n" + "=" * 78)
    print("3. SKILL AGAINST BASELINES  (does HKO beat 'what usually happens'?)")
    print("   climatology = 10th-90th percentile, +/-7 days, years before 2023 only")
    print("   persistence = Beaufort band of yesterday's observation")
    print("=" * 78)
    bl = add_baselines(v).dropna(subset=["clim_lo", "persist_lo"])
    y = bl["actual_wind_speed_kmh"]
    bl["is_hko"] = interval_score(y, bl["expected_speed_min_kmh"], bl["expected_speed_max_kmh"])
    bl["is_clim"] = interval_score(y, bl["clim_lo"], bl["clim_hi"])
    bl["is_pers"] = interval_score(y, bl["persist_lo"], bl["persist_hi"])
    bl["cov_clim"] = ((y >= bl["clim_lo"]) & (y <= bl["clim_hi"])).astype(int)
    bl["cov_pers"] = ((y >= bl["persist_lo"]) & (y < bl["persist_hi"])).astype(int)
    rows = []
    for stn, g in bl.groupby("station"):
        s_lo, s_hi = boot_dates(g, ["is_hko", "is_clim"], lambda s: 1 - s[0] / s[1])
        base = {"station": stn, "n": len(g)}
        rows.append({**base, "source": "HKO forecast", "coverage_pct": g["hit"].mean() * 100,
                     "mean_band_width_kmh": (g["expected_speed_max_kmh"] - g["expected_speed_min_kmh"]).mean(),
                     "mean_interval_score": g["is_hko"].mean(),
                     "skill_vs_climatology": 1 - g["is_hko"].mean() / g["is_clim"].mean(),
                     "skill_ci_low": s_lo, "skill_ci_high": s_hi})
        rows.append({**base, "source": "Climatology", "coverage_pct": g["cov_clim"].mean() * 100,
                     "mean_band_width_kmh": (g["clim_hi"] - g["clim_lo"]).mean(),
                     "mean_interval_score": g["is_clim"].mean()})
        rows.append({**base, "source": "Persistence", "coverage_pct": g["cov_pers"].mean() * 100,
                     "mean_band_width_kmh": (g["persist_hi"] - g["persist_lo"]).mean(),
                     "mean_interval_score": g["is_pers"].mean()})
    t3 = pd.DataFrame(rows)
    print(t3.round(3).to_string(index=False))
    print("  skill > 0: HKO beats climatology; the 95% range shows whether that is clear of 0")
    t3.to_csv(cfg.VALIDITY / "skill_vs_baselines.csv", index=False)

    # 4 --------------------------------------------------------- driver model
    print("\n" + "=" * 78)
    print("4. LOGISTIC DRIVER MODEL  (what makes the observed speed land in the band?)")
    print("   standard errors clustered by target date")
    print("=" * 78)
    import statsmodels.formula.api as smf
    m = v.copy()
    m["exposed"] = (m["station"] == "WGL").astype(int)
    m["changed"] = m["has_change"].astype(int)
    m["season"] = pd.Categorical(m["season"], ["Autumn", "Spring", "Summer", "Winter"])
    groups = pd.factorize(m["target_date"])[0]
    fit = smf.logit("hit_i ~ lead_time_days + exposed + changed + forecast_force_repr + C(season)",
                    data=m).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    ci = np.exp(fit.conf_int())
    rows = [{"term": t, "odds_ratio": float(np.exp(fit.params[t])),
             "ci_low": float(ci.loc[t, 0]), "ci_high": float(ci.loc[t, 1]),
             "p_value": float(fit.pvalues[t])}
            for t in fit.params.index if t != "Intercept"]
    t4 = pd.DataFrame(rows)
    print(t4.round(4).to_string(index=False))
    print(f"  n = {int(fit.nobs)}, pseudo R-squared = {fit.prsquared:.3f}; season baseline = Autumn")
    print("  odds ratio < 1: that factor makes a hit LESS likely")
    print("  caution: 'exposed' is simply WGL vs KP (one station each), and forecast_force_repr")
    print("  partly reflects KP's sheltering (KP rarely reaches the stronger bands).")
    t4.to_csv(cfg.VALIDITY / "driver_odds_ratios.csv", index=False)

    keep = [c for c in v.columns if c not in ("hit_i", "one")]
    v[keep].to_csv(cfg.SCORED_TABLE, index=False)
    for f in ("validity/interval_scores.csv", "validity/direction_circular_stats.csv",
              "validity/skill_vs_baselines.csv", "validity/driver_odds_ratios.csv",
              "data/intermediate/validity_scored.csv"):
        print(f"[write] {f}")


if __name__ == "__main__":
    main()
