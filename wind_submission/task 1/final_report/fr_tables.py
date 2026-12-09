"""Final report (wind): extra tables in the group format.
Run from task 1/final_report:  python3 fr_tables.py
  t_revisions.csv   change in HKO's forecast force between consecutive issues (lead L -> L-1), one forecast per issue day
  t_validity_by_lead.csv  13 stations, leads 1-8: hit rate, interval score (HKO, corrected, climatology, persistence), Spearman
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
f = pd.read_csv("../data/wind_forecast_actual.csv", parse_dates=["target_date"])
f = f[(f.station == "WGL") & (~f.is_gale_or_above.astype(bool))]          # territory-wide forecast: one station's copy is enough
p = f.pivot_table(index="target_date", columns="lead_time_days", values="forecast_force_repr")
rows = []
for L in range(8, 0, -1):
    d = (p[L - 1] - p[L]).dropna()
    rows.append({"step": f"{L}->{L-1}", "n_days": len(d), "mean_abs_change_force": d.abs().mean(),
                 "pct_changed": (d != 0).mean() * 100, "pct_up": (d > 0).mean() * 100, "pct_down": (d < 0).mean() * 100,
                 "pct_change_le_half": ((d.abs() > 0) & (d.abs() <= 0.5)).sum() / max((d != 0).sum(), 1) * 100})
r = pd.DataFrame(rows); r.round(3).to_csv("tables/t_revisions.csv", index=False); print(r.round(2).to_string(index=False))
sd = p[list(range(0, 9))].std(axis=1, ddof=0); print("median SD across leads 0-8 (force):", round(sd.median(), 3), "mean:", round(sd.mean(), 3))

x = pd.read_csv("../pm3/tables/p1_rows.csv.gz", usecols=["station", "exposure", "lead", "target_date", "hit_hko", "hit_cor", "is_hko", "is_cor", "is_clim", "is_per", "forecast_force_repr", "obs_speed", "w_hko", "w_cor"])
out = []
for L, g in x.groupby("lead"):
    rho = np.median([spearmanr(h.forecast_force_repr, h.obs_speed).correlation for _, h in g.groupby("station")])
    out.append({"lead": L, "n": len(g), "hit_hko": g.hit_hko.mean() * 100, "hit_cor": g.hit_cor.mean() * 100,
                "width_hko": g.w_hko.mean(), "width_cor": g.w_cor.mean(),
                "is_hko": g.is_hko.mean(), "is_cor": g.is_cor.mean(), "is_clim": g.is_clim.mean(), "is_per": g.is_per.mean(),
                "median_station_spearman": rho})
v = pd.DataFrame(out); v.round(2).to_csv("tables/t_validity_by_lead.csv", index=False); print(v.round(2).to_string(index=False))
print("overall:", x[["hit_hko", "hit_cor"]].mean().mul(100).round(1).to_dict(), x[["is_hko", "is_cor", "is_clim", "is_per", "w_hko", "w_cor"]].mean().round(2).to_dict(), len(x))
print(x.groupby("exposure")[["hit_hko", "hit_cor"]].mean().mul(100).round(1))
