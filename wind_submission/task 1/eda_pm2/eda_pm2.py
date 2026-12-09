"""Progress Meeting 2 - exploratory data analysis for the WIND sub-scope.

Run from anywhere:  python3 "task 1/eda_pm2/eda_pm2.py"
Inputs : task 1/data/wind_forecast_actual.csv            (forecasts, built by run_all.py)
         task 1/data/raw/actuals_multistation/hko_wind_13stations_daily.csv
                                                        (HKO CIS daily wind, 13 stations)
Outputs: task 1/eda_pm2/tables/*.csv   task 1/eda_pm2/figures/*.png
         task 1/eda_pm2/key_numbers.json   (every number quoted on the slides)

What it adds to Task 1 (which used only King's Park + Waglan):
  1. SPACE   - the same forecasts scored against 13 stations (offshore -> sheltered).
  2. TIME    - lead time, month, year, season x lead.
  3. SUBGROUPS / INTERACTIONS - forecast strength, 'becoming' forecasts,
               offshore caveat at exposed stations, direction regime.
  4. A fair-to-every-station skill measure: rank correlation (does the station
     get windier when HKO says windier?), separating DISCRIMINATION from LEVEL.
  5. Forecast instability (reliability) vs later accuracy (validity).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parent.parent            # .../task 1
sys.path.insert(0, str(BASE / "src"))
from common import load_main, SEASON_OF_MONTH, SEASON_ORDER   # noqa: E402
from wind_parser import direction_in_sector, speed_to_force   # noqa: E402

OUT = BASE / "eda_pm2"; FIG = OUT / "figures"; TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
MULTI = BASE / "data/raw/actuals_multistation/hko_wind_13stations_daily.csv"

# ---------------------------------------------------------------- stations
# setting = physical exposure (what the wind "sees"); land_use = urban / rural.
STN = pd.DataFrame([
    # code, name, exposure, land_use
    ("WGL", "Waglan Island",   "Exposed",   "Offshore island"),
    ("TC",  "Tate's Cairn",    "Exposed",   "Hilltop (~590 m)"),
    ("GI",  "Green Island",    "Exposed",   "Offshore island"),
    ("CCH", "Cheung Chau",     "Exposed",   "Outlying island"),
    ("SC",  "Sha Chau",        "Exposed",   "Estuary island"),
    ("HKA", "Airport",         "Semi-open", "Reclaimed coast"),
    ("LFS", "Lau Fau Shan",    "Semi-open", "Rural coast"),
    ("SF",  "Star Ferry",      "Semi-open", "Urban harbourfront"),
    ("SE",  "Kai Tak",         "Semi-open", "Urban harbourfront"),
    ("KP",  "King's Park",     "Sheltered", "Urban (near HKO HQ)"),
    ("SHA", "Sha Tin",         "Sheltered", "Urban new town, valley"),
    ("JKB", "Tseung Kwan O",   "Sheltered", "Urban new town, valley"),
    ("TKL", "Ta Kwu Ling",     "Sheltered", "Rural inland"),
], columns=["station", "name", "exposure", "setting"])
EXPO_ORDER = ["Exposed", "Semi-open", "Sheltered"]
URBAN = {"SF", "SE", "KP", "SHA", "JKB"}          # built-up districts
RURAL = {"TKL", "LFS"}                               # countryside
STN["urban_rural"] = np.where(STN.station.isin(URBAN), "Urban",
                      np.where(STN.station.isin(RURAL), "Rural", "Island / hill / airport"))

# palette (validated reference palette, slots 1-3 all-pairs safe)
C_EXPO = {"Exposed": "#2a78d6", "Semi-open": "#1baf7a", "Sheltered": "#eb6834"}
C_BELOW, C_HIT, C_ABOVE = "#6da7ec", "#b5b3ad", "#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": .6, "axes.axisbelow": True, "figure.dpi": 150,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
KEY: dict = {}


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white"); plt.close(fig)


# ------------------------------------------------------------ 1. load data
def load_obs() -> pd.DataFrame:
    d = pd.read_csv(MULTI)
    d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=d.day))
    d["value"] = pd.to_numeric(d["value"], errors="coerce")        # '***' -> NaN
    w = d.pivot_table(index=["station", "date"], columns="var", values="value", aggfunc="first")
    f = d.pivot_table(index=["station", "date"], columns="var", values="flag", aggfunc="first")
    w = w.rename(columns={"WSPD": "obs_speed", "PDIR": "obs_dir"})
    w["speed_flag"] = f["WSPD"]
    return w.reset_index()


def load_forecasts() -> pd.DataFrame:
    df = load_main(drop_gale=True)                    # removes 36 force>=8 rows
    fc = (df[df.station == "WGL"]                     # forecast text identical for all stations
          .drop_duplicates(["target_date", "lead_time_days"]))
    keep = ["target_date", "issue_date", "lead_time_days", "forecast_wind_text",
            "forecast_force_min", "forecast_force_max", "forecast_force_repr",
            "expected_speed_min_kmh", "expected_speed_max_kmh", "exposed_force_max",
            "direction_text", "direction_center_deg", "direction_half_width_deg",
            "has_direction", "has_change", "has_exposed_caveat", "season"]
    return fc[keep].copy(), df


obs = load_obs()
fc, main = load_forecasts()
win = obs[(obs.date >= "2023-01-01") & (obs.date <= "2026-01-09")]

# sanity check: the new download must equal the Task-1 KP/WGL observations
chk = main[["target_date", "station", "actual_wind_speed_kmh"]].drop_duplicates(["target_date", "station"])
chk = chk.merge(win, left_on=["target_date", "station"], right_on=["date", "station"])
mism = (chk.actual_wind_speed_kmh.fillna(-1) != chk.obs_speed.fillna(-1)).sum()
KEY["check_kp_wgl_rows_compared"] = int(len(chk)); KEY["check_kp_wgl_mismatches"] = int(mism)
print(f"sanity: {len(chk)} KP/WGL station-days compared with Task-1 table, mismatches = {mism}")
assert mism == 0, "multistation download disagrees with Task-1 observations"

# every forecast x every station
x = fc.merge(win, left_on="target_date", right_on="date", how="inner").merge(STN, on="station")
x = x.dropna(subset=["obs_speed"]).copy()
lo, hi, y = x.expected_speed_min_kmh, x.expected_speed_max_kmh, x.obs_speed
x["hit"] = ((y >= lo) & (y < hi)).astype(int)
x["below"] = (y < lo).astype(int); x["above"] = (y >= hi).astype(int)
x["band_mid"] = (lo + hi) / 2
x["error_vs_mid"] = y - x.band_mid                     # + = windier than forecast centre
x["month"] = x.target_date.dt.month; x["year"] = x.target_date.dt.year
x.to_csv(OUT / "tables/multistation_scored.csv.gz", index=False, compression="gzip")
print("scored rows:", len(x))

# ------------------------------------------------ 2. distributions / level
st = (x[x.lead_time_days == 1].groupby("station")
      .agg(mean_obs=("obs_speed", "mean"), median_obs=("obs_speed", "median"),
           p10=("obs_speed", lambda s: s.quantile(.1)), p90=("obs_speed", lambda s: s.quantile(.9)))
      .reset_index())
# completeness 2023-2025
comp = (win[(win.date <= "2025-12-31")].groupby("station").obs_speed
        .apply(lambda s: s.notna().mean() * 100).rename("completeness_pct").reset_index())
LEADS = list(range(1, 9))                                # balanced panel (lead 0/9 are partial)
pool = x[x.lead_time_days.isin(LEADS)]
agg = (pool.groupby("station").agg(n=("hit", "size"), hit_pct=("hit", "mean"),
                                   below_pct=("below", "mean"), above_pct=("above", "mean"),
                                   mean_error_vs_mid=("error_vs_mid", "mean"))
       .reset_index())
for c in ["hit_pct", "below_pct", "above_pct"]:
    agg[c] *= 100
# discrimination: Spearman rank correlation between forecast force and observed speed
def spear(g):
    return g["forecast_force_repr"].corr(g["obs_speed"], method="spearman")
rho = pool.groupby("station")[["forecast_force_repr", "obs_speed"]].apply(spear).rename("spearman_rho_leads1to8").reset_index()
rho1 = x[x.lead_time_days == 1].groupby("station")[["forecast_force_repr", "obs_speed"]].apply(spear).rename("spearman_rho_lead1").reset_index()
# direction hit
dd = pool[pool.has_direction & pool.obs_dir.notna()].copy()
dd["dir_hit"] = [direction_in_sector(a, c, h) for a, c, h in
                 zip(dd.obs_dir, dd.direction_center_deg, dd.direction_half_width_deg)]
dirh = (dd.groupby("station").dir_hit.mean() * 100).rename("direction_hit_pct").reset_index()
S = (STN.merge(st, on="station").merge(comp, on="station").merge(agg, on="station")
     .merge(rho, on="station").merge(rho1, on="station").merge(dirh, on="station")
     .sort_values("mean_obs", ascending=False))
S.to_csv(TAB / "t1_station_summary.csv", index=False)
print(S[["station", "exposure", "mean_obs", "hit_pct", "below_pct", "above_pct",
         "spearman_rho_leads1to8", "direction_hit_pct"]].round(2).to_string(index=False))

# what HKO usually says
ff = fc[fc.lead_time_days.isin(LEADS)]
fdist = (ff.assign(band=ff.forecast_force_min.astype(int).astype(str) + "-" +
                   ff.forecast_force_max.astype(int).astype(str))
         .band.value_counts(normalize=True).mul(100).rename("pct").reset_index())
fdist.to_csv(TAB / "t2_forecast_force_distribution.csv", index=False)
KEY["forecast_bands_top3"] = fdist.head(3).round(1).to_dict("records")
KEY["share_forecasts_touching_force4"] = round(float(((ff.forecast_force_min <= 4) & (ff.forecast_force_max >= 4)).mean() * 100), 1)

# FIG 1 - where each station's winds sit relative to what HKO forecasts
fig, ax = plt.subplots(figsize=(10, 4.6))
order = S.station.tolist()
data = [x[(x.station == s) & (x.lead_time_days == 1)].obs_speed.values for s in order]
ax.axhspan(19.5, 30.5, color="#b5b3ad", alpha=.28, lw=0)
ax.axhspan(12.5, 19.5, color="#b5b3ad", alpha=.14, lw=0)
ax.text(len(order) + .45, 25, "force 4\n(20–30 km/h)", va="center", fontsize=8.5, color=INK2)
ax.text(len(order) + .45, 16, "force 3\n(13–19 km/h)", va="center", fontsize=8.5, color=INK2)
bp = ax.boxplot(data, patch_artist=True, widths=.55, showfliers=False,
                medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2),
                capprops=dict(color=INK2))
for patch, s in zip(bp["boxes"], order):
    patch.set_facecolor(C_EXPO[S.set_index("station").loc[s, "exposure"]]); patch.set_edgecolor("white")
ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels([f"{S.set_index('station').loc[s,'name']}" for s in order], rotation=35, ha="right")
ax.set_xlim(.4, len(order) + 1.6)
ax.set_ylabel("Observed daily mean wind (km/h)")
ax.set_title("HKO's forecast band (grey) matches exposed stations, not where most people live",
             loc="left", fontsize=11.5, color=INK)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_EXPO[e], label=e) for e in EXPO_ORDER], frameon=False,
          loc="upper right", ncol=3, fontsize=9)
save(fig, "fig1_station_wind_vs_forecast_band.png")

# FIG 2 - hit / below / above by station
fig, ax = plt.subplots(figsize=(10, 4.3))
Si = S.set_index("station").loc[order]
xs = np.arange(len(order))
ax.bar(xs, Si.below_pct, color=C_BELOW, width=.7, label="Observed BELOW band (calmer)", edgecolor="white", lw=1)
ax.bar(xs, Si.hit_pct, bottom=Si.below_pct, color=C_HIT, width=.7, label="Inside band (hit)", edgecolor="white", lw=1)
ax.bar(xs, Si.above_pct, bottom=Si.below_pct + Si.hit_pct, color=C_ABOVE, width=.7,
       label="ABOVE band (windier)", edgecolor="white", lw=1)
for i, s in enumerate(order):
    ax.text(i, Si.loc[s, "below_pct"] + Si.loc[s, "hit_pct"] / 2, f"{Si.loc[s,'hit_pct']:.0f}%",
            ha="center", va="center", fontsize=8.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([Si.loc[s, "name"] for s in order], rotation=35, ha="right")
for lab, s in zip(ax.get_xticklabels(), order):
    lab.set_color(C_EXPO[Si.loc[s, "exposure"]])
ax.set_ylabel("% of forecasts (lead 1–8 days)"); ax.set_ylim(0, 100)
ax.set_title("Same forecast, 13 stations: the hit rate ranges from "
             f"{Si.hit_pct.min():.0f}% to {Si.hit_pct.max():.0f}%", loc="left", fontsize=11.5, color=INK)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.34), fontsize=9)
save(fig, "fig2_hit_below_above_by_station.png")

# FIG 3 - level vs ranking: hit rate vs Spearman rho
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
for e in EXPO_ORDER:
    g = S[S.exposure == e]
    axs[0].scatter(g.mean_obs, g.hit_pct, s=70, color=C_EXPO[e], edgecolor="white", lw=1.5, label=e, zorder=3)
    axs[1].scatter(g.mean_obs, g.spearman_rho_leads1to8, s=70, color=C_EXPO[e], edgecolor="white", lw=1.5, zorder=3)
OFF = {"KP": (-18, 3), "SE": (5, -9), "SF": (5, 3), "SHA": (5, 5), "TKL": (-22, 2), "JKB": (5, -8)}
for _, r in S.iterrows():
    axs[0].annotate(r.station, (r.mean_obs, r.hit_pct), xytext=OFF.get(r.station, (4, 3)), textcoords="offset points", fontsize=8, color=INK2)
    axs[1].annotate(r.station, (r.mean_obs, r.spearman_rho_leads1to8), xytext={"SHA": (5, -8)}.get(r.station, (4, 3)), textcoords="offset points", fontsize=8, color=INK2)
axs[0].set_xlabel("Station mean wind (km/h)"); axs[0].set_ylabel("Speed hit rate, % (lead 1–8)")
axs[0].set_title("LEVEL: does the km/h band fit?", loc="left", fontsize=10.5, color=INK)
axs[1].set_xlabel("Station mean wind (km/h)"); axs[1].set_ylabel("Rank correlation, forecast force vs observed")
axs[1].set_title("RANKING: windier forecast → windier day?", loc="left", fontsize=10.5, color=INK)
axs[1].set_ylim(0, max(.8, S.spearman_rho_leads1to8.max() + .05))
axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("Location decides the hit rate, but HKO's forecast still tracks day-to-day changes almost everywhere",
             x=.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout()
save(fig, "fig3_level_vs_ranking.png")

KEY["hit_range_by_station"] = {r.station: round(r.hit_pct, 1) for r in S.itertuples()}
KEY["rho_by_station"] = {r.station: round(r.spearman_rho_leads1to8, 3) for r in S.itertuples()}
KEY["mean_obs_by_station"] = {r.station: round(r.mean_obs, 1) for r in S.itertuples()}
KEY["corr_meanwind_hit"] = round(float(S.mean_obs.corr(S.hit_pct)), 3)
KEY["corr_meanwind_rho"] = round(float(S.mean_obs.corr(S.spearman_rho_leads1to8)), 3)
# urban vs rural at similar exposure
KEY["sheltered_urban_vs_rural_mean"] = {s: round(float(S.set_index('station').loc[s, 'mean_obs']), 1) for s in ["SHA", "JKB", "KP", "TKL"]}

# ------------------------------------------------ 3. time: lead, month, year
bylead = (x.groupby(["exposure", "station", "lead_time_days"]).agg(hit_pct=("hit", "mean"), n=("hit", "size"))
          .reset_index())
bylead["hit_pct"] *= 100
bylead.to_csv(TAB / "t3_hit_by_station_lead.csv", index=False)
rho_lead = (x.groupby(["station", "lead_time_days"])[["forecast_force_repr", "obs_speed"]].apply(spear).rename("rho").reset_index()
            .merge(STN[["station", "exposure"]], on="station"))
rho_lead.to_csv(TAB / "t3b_rho_by_station_lead.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.1), sharex=True)
for s in order:
    e = Si.loc[s, "exposure"]
    g = bylead[bylead.station == s]; r = rho_lead[rho_lead.station == s]
    axs[0].plot(g.lead_time_days, g.hit_pct, color=C_EXPO[e], lw=1.6, alpha=.85)
    axs[1].plot(r.lead_time_days, r.rho, color=C_EXPO[e], lw=1.6, alpha=.85)
for ax_, df_, col in [(axs[0], bylead, "hit_pct"), (axs[1], rho_lead, "rho")]:
    for s in ["WGL", "KP", "SHA"]:
        last = df_[(df_.station == s) & (df_.lead_time_days == 9)][col].iloc[0]
        ax_.annotate(Si.loc[s, "name"], (9, last), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")
axs[0].set_ylabel("Speed hit rate (%)"); axs[1].set_ylabel("Rank correlation (ρ)")
for a in axs:
    a.set_xlabel("Lead time (days before target day)"); a.set_xlim(0, 10.8); a.set_xticks(range(10))
axs[0].set_title("Hit rate falls with lead time mainly at exposed stations", loc="left", fontsize=10, color=INK)
axs[1].set_title("Ranking skill falls with lead time at every station", loc="left", fontsize=10, color=INK)
axs[0].legend(handles=[Patch(color=C_EXPO[e], label=e) for e in EXPO_ORDER], frameon=False, fontsize=8.5)
fig.tight_layout(); save(fig, "fig4_lead_time_by_station.png")
KEY["rho_lead1_vs_lead9"] = {s: [round(float(rho_lead[(rho_lead.station == s) & (rho_lead.lead_time_days == L)].rho.iloc[0]), 3) for L in (1, 9)] for s in order}

# month x station heatmap (lead 1-3 = the forecasts people act on)
near = x[x.lead_time_days.isin([1, 2, 3])]
hm = near.pivot_table(index="station", columns="month", values="hit", aggfunc="mean").loc[order] * 100
hm.to_csv(TAB / "t4_hit_by_station_month.csv")
fig, ax = plt.subplots(figsize=(10, 4.8))
im = ax.imshow(hm.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(12)); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set_yticks(range(len(order))); ax.set_yticklabels([Si.loc[s, "name"] for s in order])
for lab, s in zip(ax.get_yticklabels(), order):
    lab.set_color(C_EXPO[Si.loc[s, "exposure"]])
for i in range(hm.shape[0]):
    for j in range(12):
        v = hm.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 55 else INK)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.01); cb.set_label("Speed hit rate % (lead 1–3)")
ax.set_title("Season effect flips with location: Waglan & Green Island peak in the NE monsoon (Nov–Feb);\nthe airport and west-side stations peak in spring and are worst in winter",
             loc="left", fontsize=11, color=INK)
save(fig, "fig5_month_station_heatmap.png")

# year-over-year, by exposure group
yy = (x[x.lead_time_days.isin(LEADS) & x.year.isin([2023, 2024, 2025])]
      .groupby(["exposure", "year"]).hit.mean().mul(100).unstack().round(1))
yy.to_csv(TAB / "t5_hit_by_exposure_year.csv")
KEY["hit_by_exposure_year"] = yy.to_dict("index")
yyw = (x[x.lead_time_days.isin(LEADS) & x.year.isin([2023, 2024, 2025]) & (x.station == "WGL")]
       .groupby("year").hit.mean().mul(100).round(1))
KEY["wgl_hit_by_year"] = yyw.to_dict()

# season x lead at WGL
sl = (x[x.station == "WGL"].pivot_table(index="season", columns="lead_time_days", values="hit", aggfunc="mean")
      .loc[SEASON_ORDER] * 100)
sl.to_csv(TAB / "t6_wgl_season_by_lead.csv")

# ------------------------------------------- 4. subgroups & interactions
# (a) calibration: forecast strength vs what was observed at three reference stations
cal = (pool[pool.station.isin(["WGL", "HKA", "KP"])]
       .groupby(["station", "forecast_force_repr"])
       .agg(n=("obs_speed", "size"), mean_obs=("obs_speed", "mean"), band_mid=("band_mid", "mean"),
            hit_pct=("hit", "mean"), above_pct=("above", "mean"), below_pct=("below", "mean"))
       .reset_index())
cal = cal[cal.n >= 30]
for c in ["hit_pct", "above_pct", "below_pct"]:
    cal[c] *= 100
cal.to_csv(TAB / "t7_calibration_by_forecast_force.csv", index=False)
fig, ax = plt.subplots(figsize=(6.6, 4.3))
fr = sorted(cal.forecast_force_repr.unique())
mids = cal.groupby("forecast_force_repr").band_mid.first()
ax.plot(mids.index, mids.values, color=INK2, lw=1.2, ls="--", label="Centre of forecast band")
for s, col in [("WGL", C_EXPO["Exposed"]), ("HKA", C_EXPO["Semi-open"]), ("KP", C_EXPO["Sheltered"])]:
    g = cal[cal.station == s]
    ax.plot(g.forecast_force_repr, g.mean_obs, marker="o", ms=6, lw=2, color=col, label=f"{Si.loc[s,'name']} (observed mean)")
ax.set_xlabel("Forecast force (midpoint of HKO's range)"); ax.set_ylabel("km/h")
ax.set_title("Stronger forecast → windier day at every station; Waglan sits\njust under the band centre, sheltered sites respond at a fraction of the scale",
             loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, fontsize=8.5); save(fig, "fig6_calibration_by_forecast_force.png")

# (b) 'becoming...' (changing) forecasts, (c) offshore caveat at exposed stations
sub = (pool.groupby(["exposure", "has_change"]).hit.mean().mul(100).unstack().round(1))
sub.to_csv(TAB / "t8_hit_by_change_flag.csv")
KEY["hit_by_change_flag"] = sub.to_dict("index")
cav = pool[pool.has_exposed_caveat & pool.station.isin(["WGL", "GI", "TC", "CCH", "SC"])].copy()
from wind_parser import band_edges
cav["hi_wide"] = [band_edges(int(a), int(max(b, c)))[1] for a, b, c in
                  zip(cav.forecast_force_min, cav.forecast_force_max, cav.exposed_force_max.fillna(0))]
cav["hit_wide"] = ((cav.obs_speed >= cav.expected_speed_min_kmh) & (cav.obs_speed < cav.hi_wide)).astype(int)
cavt = cav.groupby("station").agg(n=("hit", "size"), hit_general=("hit", "mean"), hit_with_offshore=("hit_wide", "mean"),
                                  above_general=("above", "mean")).mul([1, 100, 100, 100]).round(1)
cavt.to_csv(TAB / "t9_offshore_caveat_exposed_stations.csv")
KEY["offshore_caveat"] = cavt.to_dict("index")

# (d) direction regime: forecast direction family
def fam(c):
    if pd.isna(c): return np.nan
    c = c % 360
    if c >= 315 or c <= 67.5: return "N–NE (monsoon)"
    if c <= 112.5: return "E"
    if c <= 157.5: return "SE"
    return "S–SW–W (summer)"
dd["dir_family"] = dd.direction_center_deg.map(fam)
dirf = (dd[dd.station.isin(["WGL", "KP", "HKA", "SHA"])]
        .pivot_table(index="dir_family", columns="station", values="dir_hit", aggfunc="mean") * 100).round(1)
dirf["n_WGL"] = dd[dd.station == "WGL"].groupby("dir_family").size()
dirf.to_csv(TAB / "t10_direction_hit_by_forecast_direction.csv")
KEY["direction_hit_by_family"] = dirf.to_dict("index")
spd_f = (pool[pool.station.isin(["WGL", "KP"])].assign(dir_family=pool.direction_center_deg.map(fam))
         .pivot_table(index="dir_family", columns="station", values="hit", aggfunc="mean") * 100).round(1)
spd_f.to_csv(TAB / "t10b_speed_hit_by_forecast_direction.csv")
KEY["speed_hit_by_dir_family"] = spd_f.to_dict("index")

# ------------------------------------ 5. reliability x validity interaction
fcw = fc[fc.lead_time_days.between(1, 9)].sort_values(["target_date", "lead_time_days"])
inst = (fcw.groupby("target_date").forecast_force_repr
        .agg(n_leads="size", spread=lambda s: s.max() - s.min(),
             n_changes=lambda s: int((s.diff().fillna(0) != 0).sum()))
        .reset_index())
inst = inst[inst.n_leads >= 8]
inst["stability"] = pd.cut(inst.n_changes, [-1, 0, 2, 99], labels=["Never revised", "1–2 revisions", "3+ revisions"])
v1 = x[(x.lead_time_days == 1)][["target_date", "station", "exposure", "hit", "obs_speed", "season"]]
iv = v1.merge(inst, on="target_date")
ivt = iv.pivot_table(index="stability", columns="exposure", values="hit", aggfunc="mean", observed=True).mul(100).round(1)
ivt["n_days"] = inst.stability.value_counts()
ivt.to_csv(TAB / "t11_instability_vs_lead1_hit.csv")
KEY["instability_vs_hit"] = ivt.to_dict("index")
KEY["instability_by_season"] = (inst.merge(fc[["target_date", "season"]].drop_duplicates("target_date"), on="target_date")
                                .groupby("season").n_changes.mean().round(2).to_dict())
KEY["share_days_never_revised"] = round(float((inst.n_changes == 0).mean() * 100), 1)

fig, ax = plt.subplots(figsize=(6.6, 4.1))
w = .26
for k, e in enumerate(EXPO_ORDER):
    ax.bar(np.arange(3) + (k - 1) * w, ivt[e].values, width=w - .02, color=C_EXPO[e], label=e)
    for i, v in enumerate(ivt[e].values):
        ax.text(i + (k - 1) * w, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{i}\n({int(n)} days)" for i, n in zip(ivt.index, ivt.n_days)])
ax.set_ylabel("Speed hit rate at lead 1 (%)")
ax.set_title("Hypothesis NOT supported: days HKO kept revising\nare not harder to get right one day ahead", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, fontsize=8.5); save(fig, "fig7_instability_vs_accuracy.png")

# ------------------------------------------------ 6. anomalies (big misses)
wg = x[(x.station == "WGL") & (x.lead_time_days == 1)].copy()
wg["miss_kmh"] = np.where(wg.above == 1, wg.obs_speed - wg.expected_speed_max_kmh,
                  np.where(wg.below == 1, wg.obs_speed - wg.expected_speed_min_kmh, 0))
big = wg.reindex(wg.miss_kmh.abs().sort_values(ascending=False).index).head(12)
big[["target_date", "forecast_wind_text", "expected_speed_min_kmh", "expected_speed_max_kmh",
     "obs_speed", "miss_kmh"]].to_csv(TAB / "t12_biggest_misses_wgl_lead1.csv", index=False)
g_all = load_main(drop_gale=False)
KEY["gale_target_dates"] = sorted(g_all[g_all.is_gale_or_above].target_date.dt.strftime("%Y-%m-%d").unique().tolist())

# ------------------------------------------ 7. preliminary driver model
m = pool.copy()
m["exposure"] = pd.Categorical(m.exposure, EXPO_ORDER)
m["season"] = pd.Categorical(m.season, ["Autumn", "Spring", "Summer", "Winter"])
m["date_id"] = m.target_date.factorize()[0]
fit = smf.logit("hit ~ C(exposure, Treatment('Sheltered')) + lead_time_days + C(season) + forecast_force_repr"
                " + has_change + has_exposed_caveat", data=m.assign(has_change=m.has_change.astype(int),
                has_exposed_caveat=m.has_exposed_caveat.astype(int))).fit(
                disp=False, cov_type="cluster", cov_kwds={"groups": m.date_id})
orr = pd.DataFrame({"odds_ratio": np.exp(fit.params), "ci_low": np.exp(fit.conf_int()[0]),
                    "ci_high": np.exp(fit.conf_int()[1]), "p": fit.pvalues}).round(3)
orr.to_csv(TAB / "t13_multistation_logit_odds_ratios.csv")
print(orr)
KEY["logit_odds_ratios"] = orr.odds_ratio.round(2).to_dict()

# station-level rows for slides
KEY["n_scored_rows"] = int(len(x)); KEY["n_target_dates"] = int(x.target_date.nunique())
KEY["n_stations"] = int(x.station.nunique())
(OUT / "key_numbers.json").write_text(json.dumps(KEY, indent=2, default=str))
print(json.dumps(KEY, indent=1, default=str)[:6000])
