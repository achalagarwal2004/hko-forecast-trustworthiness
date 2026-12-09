"""Final report (wind): numbers quoted in the text that no other script saves.

  Section 4.6   share of observations that fall between HKO's whole-number Beaufort ranges
                (main two-station table, King's Park and Waglan Island)
  Section 6.3.1 reliability on typhoon-affected vs ordinary days: weighted kappa against the
                same-day forecast (all lead times together) and force changes per day
                between 9 and 1 day ahead
  Section 8.4.3 interval score after the same station correction on ordinary, strong-monsoon
                and typhoon-affected days (HKO, JMA, GFS)
"Ordinary" excludes typhoon-affected and strong-monsoon days, as in h4_typhoon_test.py.
Run from task 1/final_report after the other steps. Writes tables/t_extra_numbers.json.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; T1 = H.parent; T2 = T1.parent / "task2"
sys.path.insert(0, str(T1 / "src"))
from common import load_main, reliability_pairs, weighted_kappa   # noqa: E402
from wind_parser import BEAUFORT_KMH                               # noqa: E402

# typhoon-affected days: Signal No. 3 or higher in force, plus the day before and after (as in h4_typhoon_test.py)
sig = pd.read_csv(T1 / "data/raw/tc_signals/hko_signals_2023_2026jan.csv")
def dayset(df, pad=0):
    out = set()
    for _, r in df.iterrows():
        for d in pd.date_range(pd.Timestamp(int(r.start_y), int(r.start_m), int(r.start_d)),
                               pd.Timestamp(int(r.end_y), int(r.end_m), int(r.end_d))):
            out |= {d + pd.Timedelta(days=k) for k in range(-pad, pad + 1)}
    return out
TC3 = dayset(sig[(sig.type != "MSN") & (sig.signal >= 3)], pad=1)
MSN = dayset(sig[sig.type == "MSN"]) - TC3
K = {}

# ---- Section 4.6: observations between whole-number ranges (e.g. 12.4 km/h lies between force 2 and force 3)
obs = load_main().actual_wind_speed_kmh.dropna()
inside = np.zeros(len(obs), bool)
for lo, hi in BEAUFORT_KMH.values():
    inside |= (obs >= lo) & (obs <= hi)
K["obs_between_integer_ranges_pct"] = round(100 * (1 - inside.mean()), 1)

# ---- Section 6.3.1: reliability on typhoon-affected vs ordinary days
p = reliability_pairs(load_main())
p["day"] = np.where(p.target_date.isin(TC3), "typhoon", np.where(p.target_date.isin(MSN), "strong_monsoon", "ordinary"))
for g, d in p.groupby("day"):
    K[f"kappa_all_leads_{g}"] = round(weighted_kappa(d.ref_force, d.forecast_force_repr), 2)
fc = load_main(); fc = fc[fc.station == fc.station.iloc[0]].dropna(subset=["forecast_force_repr"])
fc = fc[fc.lead_time_days >= 1].drop_duplicates(["target_date", "lead_time_days"]).sort_values(["target_date", "lead_time_days"], ascending=[True, False])
changes = fc.groupby("target_date").forecast_force_repr.apply(lambda s: int((s.diff().fillna(0) != 0).sum()))
day = np.where(changes.index.isin(TC3), "typhoon", np.where(changes.index.isin(MSN), "strong_monsoon", "ordinary"))
for g in ("typhoon", "ordinary"):
    K[f"force_changes_per_day_{g}"] = round(changes[day == g].mean(), 1)

# ---- Section 8.4.3: interval score after the same correction, by type of day (all 13 stations, 2024-25)
c = pd.read_csv(T2 / "wind_benchmark/tables/benchmark_calibrated_rows.csv.gz", parse_dates=["target_date"])
isc = lambda lo, hi, y: (hi - lo) + 10 * (lo - y).clip(lower=0) + 10 * (y - hi).clip(lower=0)
c["regime"] = np.where(c.target_date.isin(TC3), "typhoon", np.where(c.target_date.isin(MSN), "strong_monsoon", "ordinary"))
for s in ("hko", "jma", "gfs"):
    c[f"is_{s}"] = isc(c[f"{s}_clo"], c[f"{s}_chi"], c.obs_speed)
K["corrected_score_by_day_type"] = c.groupby("regime")[["is_hko", "is_jma", "is_gfs"]].mean().round(1).to_dict(orient="index")

(H / "tables").mkdir(exist_ok=True)
json.dump(K, open(H / "tables/t_extra_numbers.json", "w"), indent=1)
print(json.dumps(K, indent=1))
