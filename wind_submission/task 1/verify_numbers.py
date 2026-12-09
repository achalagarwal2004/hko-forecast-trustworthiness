"""Independent re-check of every number quoted in the proposal paragraph.

This script deliberately does NOT import anything from src/ (no shared code,
no scikit-learn). It re-derives each number from data/wind_forecast_actual.csv
with its own simple code, then compares it with the result files the pipeline
wrote. Every line ends in PASS or FAIL.

    python3 verify_numbers.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ok = True


def check(label, mine, published, tol=1e-6):
    global ok
    good = abs(mine - published) <= tol
    ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  {label}: recomputed {mine:.4f} | result file {published:.4f}")


# ---------------------------------------------------------------- load
df = pd.read_csv(HERE / "data" / "wind_forecast_actual.csv", parse_dates=["target_date", "issue_date"])
print("0. MAIN TABLE SANITY")
print(f"  rows {len(df)}, target dates {df.target_date.min().date()}..{df.target_date.max().date()}, "
      f"issue dates {df.issue_date.min().date()}..{df.issue_date.max().date()}")
dup = df.duplicated(["target_date", "lead_time_days", "station"]).sum()
print(f"  {'PASS' if dup == 0 else 'FAIL'}  one row per (target date, lead, station): {dup} duplicates")
inwin = df.issue_date.between("2023-01-01", "2025-12-31").all()
print(f"  {'PASS' if inwin else 'FAIL'}  every forecast issued 2023-01-01..2025-12-31")
ok &= dup == 0 and inwin

# HKO Beaufort table in whole km/h (hko.gov.hk education page), typed in again here
HKO = {0: (0, 1), 1: (2, 6), 2: (7, 12), 3: (13, 19), 4: (20, 30), 5: (31, 40), 6: (41, 51),
       7: (52, 62), 8: (63, 75), 9: (76, 87), 10: (88, 103), 11: (104, 117), 12: (118, 999)}
lo_mine = df.forecast_force_min.map(lambda f: max(0, HKO[int(f)][0] - 0.5) if pd.notna(f) else np.nan)
hi_mine = df.forecast_force_max.map(lambda f: HKO[int(f)][1] + 0.5 if pd.notna(f) else np.nan)
bands_ok = np.allclose(lo_mine, df.expected_speed_min_kmh, equal_nan=True) and \
    np.allclose(hi_mine, df.expected_speed_max_kmh, equal_nan=True)
print(f"  {'PASS' if bands_ok else 'FAIL'}  forecast km/h bands match HKO table "
      f"(e.g. force 4 -> 19.5 to <30.5 km/h)")
ok &= bands_ok

gale = df.is_gale_or_above.astype(str).str.lower().eq("true")
print(f"  gale+ rows removed (out of scope): {gale.sum()}")
d = df[~gale].copy()

# ---------------------------------------------------------------- 1. kappa
print("\n1. RELIABILITY - weighted kappa by lead (file: reliability/reliability_by_lead.csv)")


def qw_kappa(a, b):
    """Quadratic-weighted Cohen's kappa, written out by hand."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    levels = np.union1d(a, b)
    idx = {v: i for i, v in enumerate(levels)}
    k = len(levels)
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    w = np.array([[(levels[i] - levels[j]) ** 2 for j in range(k)] for i in range(k)], float)
    return 1 - (w * obs).sum() / (w * exp).sum()


kp = d[d.station == "KP"].dropna(subset=["forecast_force_repr"])
fc = {(t, l): f for t, l, f in zip(kp.target_date, kp.lead_time_days, kp.forecast_force_repr)}
pairs = []
for t in sorted(kp.target_date.unique()):
    ref_lead = 0 if (t, 0) in fc else (1 if (t, 1) in fc else None)
    if ref_lead is None:
        continue
    for lead in range(ref_lead + 1, 10):
        if (t, lead) in fc:
            pairs.append((lead, fc[(t, ref_lead)], fc[(t, lead)]))
pairs = pd.DataFrame(pairs, columns=["lead", "ref", "f"])
rel = pd.read_csv(HERE / "reliability" / "reliability_by_lead.csv").set_index("lead_time_days")
for lead in (1, 9):
    g = pairs[pairs.lead == lead]
    check(f"kappa lead {lead}", qw_kappa(g.ref * 2, g.f * 2), rel.loc[lead, "weighted_kappa"])
    check(f"exact-match % lead {lead}", (g.ref == g.f).mean() * 100, rel.loc[lead, "exact_match_pct"])

# ---------------------------------------------------------------- 2. speed hit rate
print("\n2. VALIDITY - speed hit rate (file: validity/validity_by_lead.csv)")
v = d.dropna(subset=["actual_wind_speed_kmh", "expected_speed_min_kmh"]).copy()
v["hit"] = [(lo <= y < hi) for y, lo, hi in
            zip(v.actual_wind_speed_kmh, v.expected_speed_min_kmh, v.expected_speed_max_kmh)]
val = pd.read_csv(HERE / "validity" / "validity_by_lead.csv").set_index(["station", "lead_time_days"])
for stn in ("WGL", "KP"):
    for lead in (0, 9):
        g = v[(v.station == stn) & (v.lead_time_days == lead)]
        check(f"{stn} hit % lead {lead}", g.hit.mean() * 100, val.loc[(stn, lead), "hit_pct"])
below = v[v.station == "KP"]
print(f"  info: KP observed speed BELOW the forecast band on "
      f"{(below.actual_wind_speed_kmh < below.expected_speed_min_kmh).mean() * 100:.1f}% of rows; "
      f"KP median observed {below.actual_wind_speed_kmh.median():.1f} km/h")

# ---------------------------------------------------------------- 3. direction
print("\n3. VALIDITY - direction hit rate, all leads (file: validity/direction_by_station.csv)")
has_dir = d.has_direction.astype(str).str.lower().eq("true")
dd = d[has_dir & d.actual_wind_direction_deg.notna()].copy()
err = ((dd.actual_wind_direction_deg % 360) - dd.direction_center_deg + 180) % 360 - 180
dd["hit"] = err.abs() <= dd.direction_half_width_deg + 1e-9
dirf = pd.read_csv(HERE / "validity" / "direction_by_station.csv").set_index("station")
for stn in ("KP", "WGL"):
    check(f"{stn} direction hit %", dd[dd.station == stn].hit.mean() * 100, dirf.loc[stn, "hit_pct"])
print(f"  info: both stations pooled: {dd.hit.mean() * 100:.1f}%")

# ---------------------------------------------------------------- 4. seasons
print("\n4. SEASON - Waglan speed hit rate, lead 0-9 pooled (file: seasonal/seasonal_validity.csv)")
season = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
v["season"] = v.target_date.dt.month.map(season)
sv = pd.read_csv(HERE / "seasonal" / "seasonal_validity.csv").set_index(["season", "station"])
for s in ("Spring", "Summer", "Autumn", "Winter"):
    g = v[(v.station == "WGL") & (v.season == s)]
    check(f"WGL {s} hit %", g.hit.mean() * 100, sv.loc[(s, "WGL"), "speed_hit_pct"])

# ---------------------------------------------------------------- sensitivity
print("\n5. SENSITIVITY (information only, not in the proposal)")
cat = lambda f: {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 4}[int(math.floor(f + 0.5))]
for lead in (1, 9):
    g = pairs[pairs.lead == lead]
    print(f"  kappa on HKO word categories (light/moderate/fresh...) lead {lead}: "
          f"{qw_kappa(g.ref.map(cat), g.f.map(cat)):.3f}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
