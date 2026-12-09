"""Task 2 wind: the temperature write-up's five approaches, applied to wind, so the
group's three parts line up. Raw model output "as published" (no correction).

HKO point forecast = midpoint of its Beaufort km/h band. Models = daily mean 10 m wind
at the Hong Kong grid point. Observation = each station's daily mean wind (13 stations).
"Guess the normal" = station x calendar-month median of pre-2024 observations.
Window: matched rows, target dates 2024-25, leads 1-7 (64,247 forecast-station-day rows).
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
H = Path(__file__).resolve().parent; TB = H / "tables"; T1 = H.parent.parent / "task 1"
RNG = np.random.default_rng(2026)
c = pd.read_csv(TB / "benchmark_calibrated_rows.csv.gz", parse_dates=["target_date"])
GRP = ["Exposed", "Semi-open", "Sheltered"]
F = {"HKO": "hko_mid", "JMA": "jma_spd", "GFS": "gfs_spd"}
for s, col in F.items():
    c[f"err_{s}"] = c[col] - c.obs_speed
c["err_NORMAL"] = c.clim_cmed - c.obs_speed

# ---- 1+2: average error, bias, within one Beaufort step (~5 km/h), skill vs normal
rows = []
for (g, k), d in pd.concat([c.assign(group="All 13 stations"), c.assign(group=c.exposure)]).groupby(["group", "lead"]):
    for s in F:
        e = d[f"err_{s}"]
        rows.append({"group": g, "lead": k, "source": s, "n": len(d), "MAE": e.abs().mean(), "bias": e.mean(),
                     "within_5kmh_pct": 100 * (e.abs() <= 5).mean(),
                     "skill_vs_normal": 1 - e.abs().mean() / d.err_NORMAL.abs().mean()})
acc = pd.DataFrame(rows); acc.to_csv(TB / "a1_accuracy_by_lead_group.csv", index=False)
st = []
for stn, d in c.groupby("station"):
    for s in F:
        e = d[f"err_{s}"]
        st.append({"station": stn, "name": d.name.iloc[0], "exposure": d.exposure.iloc[0], "source": s,
                   "MAE": e.abs().mean(), "bias": e.mean(), "skill_vs_normal": 1 - e.abs().mean() / d.err_NORMAL.abs().mean()})
pd.DataFrame(st).to_csv(TB / "a1b_accuracy_by_station.csv", index=False)

# ---- 3: head-to-head (which point forecast is closer), per station, leads 1-7 pooled
h2h = []
pairs = [("HKO", "JMA"), ("HKO", "GFS"), ("JMA", "GFS")]
for stn, d in c.groupby("station"):
    for a, b in pairs:
        da, db = d[f"err_{a}"].abs(), d[f"err_{b}"].abs()
        diff = (db - da)                                     # + = a closer
        dd = pd.DataFrame({"t": d.target_date, "w": (diff > 0).astype(float), "l": (diff < 0).astype(float)})
        g = dd.groupby("t")[["w", "l"]].agg(["sum", "count"])
        W = g[("w", "sum")].values; L = g[("l", "sum")].values; N = g[("w", "count")].values
        bw = RNG.multinomial(len(g), np.ones(len(g)) / len(g), size=2000)
        pc = 100 * (bw @ W) / (bw @ N)
        dl = d[d.lead == 1]
        h2h.append({"station": stn, "exposure": d.exposure.iloc[0], "first": a, "second": b,
                    "first_closer_pct": 100 * W.sum() / N.sum(), "second_closer_pct": 100 * L.sum() / N.sum(),
                    "tie_pct": 100 * (1 - (W.sum() + L.sum()) / N.sum()),
                    "first_closer_ci_lo": np.percentile(pc, 2.5), "first_closer_ci_hi": np.percentile(pc, 97.5),
                    "median_gap_kmh": float(np.median(diff)),
                    "wilcoxon_p_lead1": float(wilcoxon(dl[f"err_{b}"].abs() - dl[f"err_{a}"].abs()).pvalue)})
h2h = pd.DataFrame(h2h); h2h.to_csv(TB / "a3_head_to_head_by_station.csv", index=False)
hg = []
for (g, k), d in c.groupby(["exposure", "lead"]):
    for a, b in pairs[:2]:
        diff = d[f"err_{b}"].abs() - d[f"err_{a}"].abs()
        hg.append({"group": g, "lead": k, "first": a, "second": b, "first_closer_pct": 100 * (diff > 0).mean()})
pd.DataFrame(hg).to_csv(TB / "a3b_head_to_head_by_group_lead.csv", index=False)

# ---- 4: error by type of day (all stations, leads 1-7)
sig = pd.read_csv(T1 / "data/raw/tc_signals/hko_signals_2023_2026jan.csv")
msn = set()
for _, r in sig[sig.type == "MSN"].iterrows():
    msn |= set(pd.date_range(f"{int(r.start_y)}-{int(r.start_m)}-{int(r.start_d)}", f"{int(r.end_y)}-{int(r.end_m)}-{int(r.end_d)}"))
c["regime"] = np.where(c.typhoon, "Typhoon-affected", np.where(c.target_date.isin(msn), "Strong monsoon", "Ordinary"))
wg = c[c.station == "WGL"].drop_duplicates("target_date").set_index("target_date").obs_speed
terc = pd.qcut(wg, 3, labels=["Calm (bottom third)", "Moderate (middle third)", "Windy (top third)"])
c["strength"] = c.target_date.map(terc).astype(str)
cond = []
for fac, col in (("Season", "season"), ("Weather regime", "regime"), ("Wind strength at Waglan", "strength"), ("Station exposure", "exposure")):
    for g, d in c.groupby(col):
        r = {"factor": fac, "group": g, "n_rows": len(d), "n_days": d.target_date.nunique()}
        for s in F:
            r[f"{s} MAE"] = d[f"err_{s}"].abs().mean(); r[f"{s} bias"] = d[f"err_{s}"].mean()
        r["JMA extra error vs HKO"] = r["JMA MAE"] - r["HKO MAE"]; r["GFS extra error vs HKO"] = r["GFS MAE"] - r["HKO MAE"]
        cond.append(r)
pd.DataFrame(cond).to_csv(TB / "a4_error_by_condition.csv", index=False)

# ---- 5: consistency (one territory-wide forecast per target date)
d1 = c.drop_duplicates(["target_date", "lead"])
rel = []
for s, col in F.items():
    w = d1.pivot(index="target_date", columns="lead", values=col).dropna()
    rev = w.diff(axis=1).iloc[:, 1:].abs()                    # change between consecutive leads
    rel.append({"source": s, "n_days": len(w), "median_spread_kmh": float((w.max(axis=1) - w.min(axis=1)).median()),
                "mean_revision_kmh": float(rev.stack().mean()), "big_revision_pct": float(100 * (rev.stack() >= 5).mean()),
                "revision_over_sd": float(rev.stack().mean() / w[1].std())})
pd.DataFrame(rel).to_csv(TB / "a5_consistency.csv", index=False)

pd.set_option("display.width", 200)
print(acc[acc.lead.isin([1, 7])].round(2).to_string())
print(pd.DataFrame(st).pivot(index="station", columns="source", values="MAE").round(2))
print(h2h.round(1).to_string()); print(pd.DataFrame(cond).round(2).to_string()); print(pd.DataFrame(rel).round(3))
