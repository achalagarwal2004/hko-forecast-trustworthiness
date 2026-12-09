"""Align Task 2 with Task 1: do JMA and GFS suffer from the same three factors as HKO?

Same outcome as Task 1(b): miss = km/h the observed daily mean falls outside the band (0 if inside).
Same three accepted Task 1 factors, defined identically for every source:
  H1 Lead time        7 vs 1 day ahead
  H2 Sheltered site   sheltered vs exposed stations
  H3 Strong forecast  days HKO forecast force 5+ vs force <= 4 (same days for all sources)
Two versions of each source's band:
  as published  HKO's Beaufort band; model km/h converted to its Beaufort band
  corrected     the same station correction for all three (80% band, year cross-fitting), from t2_calibrate.py
Group test as in Task 1: each day counted once (daily averages), 95% bootstrap CI over days (2,000 reps).
Window: matched rows, 2024-25, leads 1-7, 13 stations (64,247 forecasts).
"""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; TB = H / "tables"; RNG = np.random.default_rng(2026)
c = pd.read_csv(TB / "benchmark_calibrated_rows.csv.gz", parse_dates=["target_date"])
y = c.obs_speed
def miss(lo, hi): return np.where(y < lo, lo - y, np.where(y >= hi, y - hi, 0.0))
for s in ("hko", "jma", "gfs"):
    c[f"raw_{s}"] = miss(c[f"{s}_lo"], c[f"{s}_hi"]); c[f"cor_{s}"] = miss(c[f"{s}_clo"], c[f"{s}_chi"])
c["strong"] = (c.hko_force >= 4.5).astype(int)
SPLITS = {"H1 Lead time (7 vs 1 day)": (c.lead == 7, c.lead == 1),
          "H2 Sheltered vs exposed": (c.exposure == "Sheltered", c.exposure == "Exposed"),
          "H3 Strong forecast (HKO force 5+)": (c.strong == 1, c.strong == 0)}
rows = []
for f, (pm, om) in SPLITS.items():
    for ver in ("raw", "cor"):
        for s in ("hko", "jma", "gfs"):
            col = f"{ver}_{s}"
            a = c[pm].groupby("target_date")[col].mean(); b = c[om].groupby("target_date")[col].mean()
            bs = [RNG.choice(a.values, len(a)).mean() - RNG.choice(b.values, len(b)).mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({"factor": f, "version": "as published" if ver == "raw" else "corrected", "source": s.upper(),
                         "other": b.mean(), "problem": a.mean(), "gap_kmh": a.mean() - b.mean(), "ci_lo": lo, "ci_hi": hi,
                         "significant": lo > 0 or hi < 0})
t = pd.DataFrame(rows); t.to_csv(TB / "t2_8_factor_alignment.csv", index=False)
ov = {f"{v}_{s}": c[f"{v}_{s}"].mean() for v in ("raw", "cor") for s in ("hko", "jma", "gfs")}
pd.Series(ov).to_csv(TB / "t2_8_overall_miss.csv", header=["mean_miss_kmh"])
pd.set_option("display.width", 200); print(t.round(2).to_string()); print({k: round(v, 2) for k, v in ov.items()})
