"""PM4 wind slides in the group layout, using the wind measures from PM2/PM3 (interval score, weighted kappa).
Interval score (alpha = 0.2) = band width + 10 x km/h the observed wind falls outside the band. Lower = better.
Run from the task2/pm4_v6 folder:  python3 pm4_v6_wind.py"""
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)
INK, GREY = "#1f2937", "#6b7280"
COL = {"hko": "#2563B8", "jma": "#D45A13", "gfs": "#0E9AA0"}
LAB = {"hko": "HKO", "jma": "JMA (Japan)", "gfs": "GFS (USA)"}
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Summer", 6: "Summer",
          7: "Summer", 8: "Summer", 9: "Summer", 10: "Autumn", 11: "Autumn"}   # same split as temperature slides
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": "#c9ccd2",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
K = {}
def iscore(lo, hi, y): return (hi - lo) + 10 * np.clip(lo - y, 0, None) + 10 * np.clip(y - hi, 0, None)
def frame(ax):
    for s in ["right", "top"]: ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eceef1"); ax.set_axisbelow(True)
def head(fig, t, s):
    fig.text(0.02, 0.955, t, fontsize=19, weight="bold", color=INK); fig.text(0.02, 0.905, s, fontsize=13, color=GREY)

# ---------------- Task 1: HKO vs two simple guesses, by lead
p = pd.read_csv("../../task 1/pm3/tables/p1_rows.csv.gz", usecols=["lead", "is_hko", "is_cor", "is_clim", "is_per"])
by = p.groupby("lead").mean().reset_index(); by.round(2).to_csv("tables/t1_interval_score_by_lead.csv", index=False)
K["t1"] = by.round(1).to_dict("list")
fig, ax = plt.subplots(figsize=(10.5, 6.6))
L = [("is_hko", "HKO as published", "#93b3e6", "-", 3.0, "o", "normal", 0),
     ("is_per", "Same as yesterday", "#8d939c", ":", 2.8, None, "normal", 0),
     ("is_clim", "Usual for the date", "#8d939c", "--", 2.4, None, "normal", 2.6),
     ("is_cor", "HKO, corrected", COL["hko"], "-", 3.6, "o", "bold", -2.6)]
for c, lab, col, ls, lw, mk, w, dy in L:
    ax.plot(by.lead, by[c], ls, color=col, lw=lw, marker=mk, ms=7)
    ax.text(8.25, by[c].iloc[-1] + dy, f"{lab}  {by[c].iloc[-1]:.0f}", va="center", fontsize=13.5,
            color=GREY if c in ("is_per", "is_clim") else col, weight=w)
ax.set_xticks(range(1, 9)); ax.set_xlim(0.6, 11.4); ax.set_ylim(0, 75)
ax.set_xlabel("Days ahead the forecast was made"); ax.set_ylabel("Interval score (km/h)"); frame(ax)
head(fig, "HKO's wind forecast vs two simple guesses", f"13 stations, 2023–2025, {len(p):,} forecasts. Lower = better.")
plt.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.12)
fig.savefig("figures/PM4_T1_wind_interval_score.png", dpi=200); plt.close(fig)

# ---------------- Task 2: HKO vs JMA vs GFS through the year (after the same station correction)
c = pd.read_csv("../wind_benchmark/tables/benchmark_calibrated_rows.csv.gz", parse_dates=["target_date"],
                usecols=["target_date", "lead", "exposure", "obs_speed", "hko_lo", "hko_hi", "jma_lo", "jma_hi",
                         "gfs_lo", "gfs_hi", "hko_clo", "hko_chi", "jma_clo", "jma_chi", "gfs_clo", "gfs_chi"])
for f in COL:
    c[f"s_{f}"] = iscore(c[f"{f}_clo"], c[f"{f}_chi"], c.obs_speed).round(6)
    c[f"raw_{f}"] = iscore(c[f"{f}_lo"], c[f"{f}_hi"], c.obs_speed)
c["month"] = c.target_date.dt.month; c["year"] = c.target_date.dt.year; c["season"] = c.month.map(SEASON)
def summ(by):
    rows = []
    for g, d in c.groupby(by):
        r = {"dimension": by, "group": g, "days": d.target_date.nunique()}
        for f in COL: r[f"score_{f}"] = d[f"s_{f}"].mean()
        for m in ("jma", "gfs"): r[f"pct_hko_better_than_{m}"] = (d.s_hko < d[f"s_{m}"]).mean() * 100
        rows.append(r)
    return pd.DataFrame(rows)
tabs = {b: summ(b) for b in ("month", "season", "year", "lead")}
pd.concat(tabs.values()).round(2).to_csv("tables/t2_wind_patterns_by_time.csv", index=False)
K["t2_overall"] = {f: round(c[f"s_{f}"].mean(), 2) for f in COL}
K["t2_as_published"] = {f: round(c[f"raw_{f}"].mean(), 1) for f in COL}
K["t2_pct_hko_better"] = {m: round((c.s_hko < c[f"s_{m}"]).mean() * 100, 1) for m in ("jma", "gfs")}
for b in ("season", "year", "lead"): K[f"t2_{b}"] = tabs[b].drop(columns="dimension").round(2).to_dict("records")
mon = tabs["month"].sort_values("group")
fig, ax = plt.subplots(figsize=(10.5, 6.6))
ends = {f: mon[f"score_{f}"].iloc[-1] for f in COL}; order = sorted(ends, key=ends.get); ypos = {}
for i, f in enumerate(order): ypos[f] = ends[f] if i == 0 else max(ends[f], ypos[order[i - 1]] + 0.55)
for f in ("jma", "gfs", "hko"):
    ax.plot(mon.group, mon[f"score_{f}"], "-o", color=COL[f], lw=3.6 if f == "hko" else 2.4,
            ms=7 if f == "hko" else 6, zorder=5 if f == "hko" else 3)
    ax.text(12.3, ypos[f], LAB[f], va="center", fontsize=14, color=COL[f], weight="bold")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_xlim(0.6, 14.4); ax.set_ylim(10, 24); ax.set_ylabel("Interval score (km/h)"); frame(ax)
head(fig, "HKO vs global models through the year", "Days 1–7 ahead, 2024–2025, all three after the same station correction. Lower = better.")
plt.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.1)
fig.savefig("figures/PM4_T2_wind_interval_score_by_month.png", dpi=200); plt.close(fig)
json.dump(K, open("key_numbers.json", "w"), indent=1, default=str)
for b, t in tabs.items(): print(f"== {b}"); print(t.drop(columns="dimension").round(2).to_string(index=False))
print(K["t2_overall"], K["t2_as_published"], K["t2_pct_hko_better"]); print(by.round(1).to_string(index=False))
