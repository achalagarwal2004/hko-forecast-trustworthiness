"""
Task 2 (temperature): benchmark HKO's 9-day forecast against two global weather models,
JMA (Japan) and GFS (USA), from Open-Meteo's Previous Runs archive, 2023-2025, 1-7 days ahead.
The models are used exactly as published (no correction), and all three forecasts are scored
on the same days.

Five approaches, each answering a different question:
  1. Accuracy        average error / RMSE / bias / % within 1 C, by lead   how far off is each?
  2. Skill           1 - error / error of a no-skill baseline              does each beat "guess the
                                                                           normal" (Task 1 baseline)?
  3. Head-to-head    daily win rate + paired Wilcoxon test                 on a typical day who is
                     (HKO vs JMA, HKO vs GFS, JMA vs GFS)                  closer, and is it luck?
  4. Type of day     error split by season, sudden change, rain, sunshine  do Task 1's problem days
                     (observed weather)                                    hurt the models too?
  5. Consistency     change between consecutive forecasts for one day      Task 1(a) reliability

Run:  python3 task2_temperature.py   ->  output/task2/*.csv + figures/T2_*.png

Lead 0 is left out: a model's "lead 0" is its latest run for each hour (often issued after
HKO's 07:45 bulletin), so it is not a like-for-like same-day forecast.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weather_eval as we  # noqa: E402  (HKO pipeline, shared with Task 1)

OUT = we.OUTPUT_DIR / "task2"
MODELS = {"JMA": "jma", "GFS": "gfs"}
LEADS = list(range(1, 8))
MEASURES = ("max", "min", "range")
# column prefix of each forecast: HKO's columns come from Task 1 (forecast_max, error_max, ...)
PREFIX = {"HKO": "", "JMA": "jma_", "GFS": "gfs_"}
SOURCES = list(PREFIX)


def err(src, m, absolute=True):
    return f"{PREFIX[src]}{'abs_' if absolute else ''}error_{m}"


def fc(src, m):
    return f"forecast_{m}" if src == "HKO" else f"{PREFIX[src]}{m}"


# ----------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    """One row per (target_date, lead) where HKO, JMA and GFS all have a forecast."""
    d = pd.read_csv(we.MERGED_CSV, parse_dates=["target_date"])
    d = d[d.lead_time_days.isin(LEADS)]
    for name, key in MODELS.items():
        p = PREFIX[name]
        m = (pd.read_csv(we.DATA_DIR / f"open_meteo_{key}" / f"{key}_daily_2023_2025.csv",
                         parse_dates=["date"])
             .rename(columns={"date": "target_date", "lead_days": "lead_time_days",
                              "temp_max_C": f"{p}max", "temp_min_C": f"{p}min",
                              "temp_range_C": f"{p}range"}))
        m = m[["target_date", "lead_time_days", f"{p}max", f"{p}min", f"{p}range"]].dropna()
        d = d.merge(m, on=["target_date", "lead_time_days"])  # inner: keep common days only
        for ms in MEASURES:
            d[f"{p}error_{ms}"] = d[f"{p}{ms}"] - d[f"actual_{ms}"]
            d[f"{p}abs_error_{ms}"] = d[f"{p}error_{ms}"].abs()

    # observed weather on the target day (HKO daily report): sunshine at King's Park, rain at HKO
    wx = pd.read_csv(we.DATA_DIR / "RYES_daily_2023_2025.csv", parse_dates=["date"])
    wx["hko_rainfall_mm"] = wx.hko_rainfall_mm.fillna(0)  # blank = "trace" (< 0.05 mm)
    d = d.merge(wx.rename(columns={"date": "target_date"}), on="target_date", how="left")

    # sudden change = top 25% of day-to-day jumps in the observed range (Task 1 definition)
    hko_all = pd.read_csv(we.MERGED_CSV, parse_dates=["target_date"])
    act = hko_all.drop_duplicates("target_date").set_index("target_date").actual_range.sort_index()
    jump = act.diff().abs()
    d["sudden_change"] = d.target_date.map(jump) >= jump.quantile(0.75)
    return d.sort_values(["target_date", "lead_time_days"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- 1 + 2
def accuracy_by_lead(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in d.groupby("lead_time_days"):
        for m in MEASURES:
            clim, pers = g[f"clim_abs_error_{m}"].mean(), g[f"pers_abs_error_{m}"].mean()
            for src in SOURCES:
                ae, e = g[err(src, m)], g[err(src, m, absolute=False)]
                rows.append(dict(lead=k, measure=m, source=src, n=len(g), MAE=ae.mean(),
                                 RMSE=np.sqrt((e ** 2).mean()), bias=e.mean(),
                                 within_1C_pct=(ae <= 1 + 1e-9).mean() * 100,
                                 skill_vs_normal=1 - ae.mean() / clim,
                                 skill_vs_yesterday=1 - ae.mean() / pers))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3
PAIRS = [("HKO", "JMA"), ("HKO", "GFS"), ("JMA", "GFS")]


def head_to_head(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in d.groupby("lead_time_days"):
        for m in MEASURES:
            for a, b in PAIRS:
                ea, eb = g[err(a, m)], g[err(b, m)]
                diff = eb - ea  # > 0: a closer
                rows.append(dict(lead=k, measure=m, first=a, second=b, n=len(g),
                                 first_closer_pct=(diff > 1e-9).mean() * 100,
                                 second_closer_pct=(diff < -1e-9).mean() * 100,
                                 tie_pct=(diff.abs() <= 1e-9).mean() * 100,
                                 median_gap_C=diff.median(),
                                 wilcoxon_p=stats.wilcoxon(ea, eb).pvalue))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4
def day_types(d: pd.DataFrame) -> dict:
    sun_cut = d.drop_duplicates("target_date").kp_sunshine_h.quantile([1 / 3, 2 / 3]).values
    return {
        "Season": d.season,
        "Day-to-day change": pd.Series(np.where(d.sudden_change, "Sudden change", "Normal day"), index=d.index),
        "Rain": pd.Series(np.where(d.hko_rainfall_mm >= 1, "Rain (>= 1 mm)", "Dry"), index=d.index),
        "Sunshine": pd.cut(d.kp_sunshine_h, [-1, sun_cut[0], sun_cut[1], 24],
                           labels=["Dull", "Mixed", "Sunny"]).astype(str),
    }


def by_condition(d: pd.DataFrame) -> pd.DataFrame:
    """Range error (pooled over leads 1-7) and model bias, split by observed weather."""
    rows = []
    for factor, labels in day_types(d).items():
        for lab, g in d.groupby(labels.values):
            if lab == "nan":
                continue
            row = dict(factor=factor, group=lab, n_pairs=len(g), n_days=g.target_date.nunique())
            for src in SOURCES:
                row[f"{src} range MAE"] = g[err(src, "range")].mean()
            for src in MODELS:
                row[f"{src} extra error vs HKO"] = row[f"{src} range MAE"] - row["HKO range MAE"]
                row[f"{src} max bias"] = g[err(src, "max", absolute=False)].mean()
                row[f"{src} min bias"] = g[err(src, "min", absolute=False)].mean()
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 5
def reliability(d: pd.DataFrame) -> pd.DataFrame:
    """Per target day with all 7 leads: spread of the 7 range forecasts and the average size of
    the change between consecutive leads (lead k+1 -> k)."""
    full = d.groupby("target_date").lead_time_days.transform("nunique") == len(LEADS)
    g = d[full].sort_values(["target_date", "lead_time_days"])
    rows = []
    for src in SOURCES:
        per_day = g.groupby("target_date")[fc(src, "range")]
        rev = per_day.diff().abs()
        rows.append(dict(source=src, n_days=per_day.ngroups,
                         median_spread_C=per_day.std().median(),
                         mean_revision_C=rev.mean(),
                         big_revision_pct=(rev >= 2).mean() * 100))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- charts
# Same look as the PM2 slides (PM2 chart script). Palette validated
# colour-blind safe; every series is also labelled directly, so colour is never the only cue.
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

FIG = OUT / "figures"
INK, INK2, GRID = "#26323E", "#5B6670", "#E3E7EB"
BLUE, TEAL, ORANGE = "#2563B8", "#0E9AA0", "#D45A13"
GREY, LIGHTGREY = "#8A939C", "#B8C0C8"
COLOR = {"HKO": BLUE, "JMA": ORANGE, "GFS": TEAL}
NAME = {"HKO": "HKO", "JMA": "JMA (Japan)", "GFS": "GFS (USA)"}
plt.rcParams.update({
    "font.family": "Arial", "font.size": 13, "text.color": INK,
    "axes.edgecolor": LIGHTGREY, "axes.labelcolor": INK2, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "savefig.dpi": 300,
})
SLIDE = (7.0, 4.0)  # same frame as the PM2 half-slide charts


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


def _lead_axis(ax):
    ax.set_xticks(LEADS)
    ax.set_xlabel("Days ahead the forecast was made", fontsize=13)
    ax.tick_params(labelsize=12)


def _end_labels(ax, ends, x=7.25):
    """Right-end labels, pushed apart so none overlap (min gap in data units)."""
    items = sorted(ends.items(), key=lambda kv: kv[1])
    ys, gap = [], 0.07 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for _, y in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    for (label, y), yl in zip(items, ys):
        ax.text(x, yl, label, va="center", fontsize=12, color=INK, clip_on=False,
                fontweight="bold" if label.startswith("HKO") else "normal")


def chart_error_by_lead(acc):
    r = acc[acc.measure == "range"].pivot(index="lead", columns="source", values="MAE")
    fig = plt.figure(figsize=SLIDE)
    ax = fig.add_axes([0.11, 0.17, 0.62, 0.70])
    for src in ("JMA", "GFS", "HKO"):
        ax.plot(r.index, r[src], color=COLOR[src], marker="o", mec="white", mew=1.5,
                lw=3.4 if src == "HKO" else 2.4, ms=9 if src == "HKO" else 7,
                zorder=5 if src == "HKO" else 3)
    ax.set_ylim(0.9, 2.05)
    _end_labels(ax, {f"{NAME[s]}  {r[s].iloc[-1]:.2f}": r[s].iloc[-1] for s in SOURCES})
    ax.set_ylabel("Average error (°C)\nlower = better", fontsize=12.5)
    _lead_axis(ax)
    ax.set_title("Daily temperature range: HKO vs JMA vs GFS", loc="left", fontsize=14.5,
                 fontweight="bold", color=INK)
    _save(fig, "T2_1_range_error_by_lead")


def chart_head_to_head(h2h):
    r = h2h[(h2h.measure == "range") & (h2h["first"] == "HKO")]
    fig = plt.figure(figsize=SLIDE)
    ax = fig.add_axes([0.12, 0.17, 0.60, 0.70])
    ax.axhline(50, color=GREY, ls="--", lw=1.5)
    ax.text(1, 49.2, "50% = no difference", va="top", fontsize=11.5, color=INK2)
    ends = {}
    for model in MODELS:
        g = r[r.second == model].sort_values("lead")
        col, sig = COLOR[model], g.wilcoxon_p.values < 0.05
        ax.plot(g.lead, g.first_closer_pct, color=col, lw=2.4, zorder=3)
        ax.scatter(g.lead[sig], g.first_closer_pct[sig], s=80, color=col, ec="white", lw=1.5, zorder=5)
        ax.scatter(g.lead[~sig], g.first_closer_pct[~sig], s=80, fc="white", ec=col, lw=2, zorder=5)
        ends[f"vs {NAME[model]}  {g.first_closer_pct.iloc[-1]:.0f}%"] = g.first_closer_pct.iloc[-1]
    ax.set_ylim(38, 76)
    _end_labels(ax, ends)
    if r.wilcoxon_p.max() < 0.001:
        ax.text(7, 41, "Every point: HKO significantly better (p < 0.001)", ha="right", fontsize=11, color=INK2)
    else:
        handles = [Line2D([], [], ls="", marker="o", ms=9, color=INK2, label="HKO significantly better (p < 0.05)"),
                   Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=INK2, mew=2, label="Gap could be luck")]
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.04), frameon=False, fontsize=11)
    ax.set_ylabel("% of days HKO's range\nforecast was closer", fontsize=12.5)
    _lead_axis(ax)
    ax.set_title("Day by day: how often HKO beats each model", loc="left", fontsize=14.5,
                 fontweight="bold", color=INK)
    _save(fig, "T2_2_head_to_head")


def chart_skill(acc):
    k1 = acc[acc.lead == 1].pivot(index="measure", columns="source", values="skill_vs_normal")
    k1 = k1.loc[["max", "min", "range"]] * 100
    fig = plt.figure(figsize=SLIDE)
    ax = fig.add_axes([0.13, 0.12, 0.84, 0.70])
    x, w = np.arange(3), 0.26
    lo = min(-10, k1.values.min() - 12)
    for i, s in enumerate(SOURCES):
        vals = k1[s].values
        ax.bar(x + (i - 1) * w, vals, w * 0.92, color=COLOR[s], label=NAME[s], zorder=3)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + (2 if v >= 0 else -2), f"{v:+.0f}%", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=11.5, color=INK)
    ax.axhline(0, color=INK2, lw=1.2, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Daily high", "Daily low", "Daily range"], fontsize=12.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(lo, 72)
    ax.set_ylabel("% less error than\n“guess the normal”", fontsize=12.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.11), ncol=3, frameon=False, fontsize=11.5,
              handlelength=1.2, columnspacing=1.2)
    fig.suptitle("Next-day forecast skill compared with “guess the normal”", x=0.02, y=0.985,
                 ha="left", fontsize=14.5, fontweight="bold", color=INK)
    _save(fig, "T2_3_skill_vs_normal")


def chart_conditions(cond):
    order = [("Season", "Spring"), ("Season", "Summer"), ("Season", "Autumn"), ("Season", "Winter"),
             ("Day-to-day change", "Normal day"), ("Day-to-day change", "Sudden change"),
             ("Rain", "Dry"), ("Rain", "Rain (>= 1 mm)"),
             ("Sunshine", "Sunny"), ("Sunshine", "Mixed"), ("Sunshine", "Dull")]
    c = cond.set_index(["factor", "group"]).loc[order].reset_index()
    nice = {"Rain (>= 1 mm)": "Rain (≥ 1 mm)", "Dull": "Dull / cloudy"}
    ys, y, prev = [], 0, None
    for f in c.factor:
        if prev is not None and f != prev:
            y += 0.6
        ys.append(y); y += 1; prev = f
    ys = np.array(ys)
    fig = plt.figure(figsize=(7.0, 5.4))
    ax = fig.add_axes([0.27, 0.13, 0.70, 0.74])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.axvline(0, color=INK2, lw=1.2)
    for yi, a, b in zip(ys, c["JMA extra error vs HKO"], c["GFS extra error vs HKO"]):
        ax.plot([a, b], [yi, yi], color=LIGHTGREY, lw=2, zorder=2)
    for model in MODELS:
        ax.scatter(c[f"{model} extra error vs HKO"], ys, s=80, color=COLOR[model], ec="white",
                   lw=1.5, zorder=4, label=NAME[model])
    ax.set_yticks(ys)
    ax.set_yticklabels([nice.get(g, g) for g in c.group], fontsize=12)
    ax.invert_yaxis()
    for f in c.factor.unique():
        top = ys[c.factor.values == f].min()
        ax.text(-0.02, top - 0.8, f.upper(), transform=blended_transform_factory(ax.transAxes, ax.transData),
                ha="right", fontsize=10, color=INK2, fontweight="bold")
    xmax = max(1.1, c[["JMA extra error vs HKO", "GFS extra error vs HKO"]].values.max() + 0.1)
    ax.set_xlim(-0.15, xmax)
    ax.set_xlabel("Model's extra error compared with HKO (°C, days 1–7 ahead)\n0 = as accurate as HKO",
                  fontsize=12)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=11.5,
              handletextpad=0.3, columnspacing=1.0)
    fig.suptitle("How much worse each model's range forecast is, by type of day", x=0.02, y=0.975,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    _save(fig, "T2_4_gap_by_weather")


def chart_why_cold(cond):
    hi = cond[cond.factor == "Sunshine"].set_index("group").loc[["Dull", "Mixed", "Sunny"]]
    lo = cond[cond.factor == "Season"].set_index("group").loc[["Winter", "Spring", "Summer", "Autumn"]]
    fig, axes = plt.subplots(1, 2, figsize=SLIDE, sharey=True, gridspec_kw=dict(wspace=0.12))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.76, bottom=0.13)
    w = 0.36
    for ax, s, col, title in ((axes[0], hi, "max bias", "Daily high, by sunshine"),
                              (axes[1], lo, "min bias", "Daily low, by season")):
        x = np.arange(len(s))
        for i, model in enumerate(MODELS):
            vals = s[f"{model} {col}"].values
            ax.bar(x + (i - 0.5) * w, vals, w * 0.92, color=COLOR[model], zorder=3,
                   label=NAME[model])
            for xi, v in zip(x + (i - 0.5) * w, vals):
                ax.text(xi, v + (0.06 if v >= 0 else -0.06), f"{v:+.1f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=9, color=INK)
        ax.axhline(0, color=INK2, lw=1.2, zorder=4)
        ax.set_xticks(x); ax.set_xticklabels(s.index, fontsize=12)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, fontweight="bold")
    vals = pd.concat([hi.filter(like="max bias"), lo.filter(like="min bias")], axis=1).values
    axes[0].set_ylim(min(-2.3, np.nanmin(vals) - 0.4), max(0.9, np.nanmax(vals) + 0.4))
    axes[0].set_ylabel("Model's average error (°C)\nbelow 0 = too cold", fontsize=12)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.12), ncol=2, frameon=False, fontsize=11,
                   handlelength=1.2)
    fig.suptitle("Where the raw models run cold (average miss, days 1–7 ahead)", x=0.02,
                 y=0.975, ha="left", fontsize=13.5, fontweight="bold", color=INK)
    _save(fig, "T2_5_why_models_run_cold")


def chart_consistency(rel):
    r = rel.set_index("source").loc[SOURCES]
    fig = plt.figure(figsize=SLIDE)
    ax = fig.add_axes([0.13, 0.20, 0.84, 0.62])
    x = np.arange(len(r))
    ax.bar(x, r.mean_revision_C, 0.55, color=[COLOR[s] for s in r.index], zorder=3)
    for xi, v in enumerate(r.mean_revision_C):
        ax.text(xi, v + 0.02, f"{v:.2f} °C", ha="center", va="bottom", fontsize=12.5,
                fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{NAME[s]}\n{b:.1f}% of changes ≥ 2 °C" for s, b in zip(r.index, r.big_revision_pct)],
                       fontsize=11.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(0.9, r.mean_revision_C.max() + 0.15))
    ax.set_ylabel("Average change between\nconsecutive forecasts (°C)", fontsize=12)
    fig.suptitle("How much the range forecast for one day changes day to day", x=0.02, y=0.97,
                 ha="left", fontsize=14.5, fontweight="bold", color=INK)
    _save(fig, "T2_6_consistency")


def make_charts(acc, h2h, cond, rel):
    chart_error_by_lead(acc)
    chart_head_to_head(h2h)
    chart_skill(acc)
    chart_conditions(cond)
    chart_why_cold(cond)
    chart_consistency(rel)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    acc, h2h, cond, rel = accuracy_by_lead(d), head_to_head(d), by_condition(d), reliability(d)
    for name, df in (("accuracy_by_lead", acc), ("head_to_head", h2h),
                     ("error_by_condition", cond), ("reliability", rel)):
        df.round(4).to_csv(OUT / f"task2_temp_{name}.csv", index=False)
    make_charts(acc, h2h, cond, rel)
    pd.set_option("display.width", 230, "display.max_columns", 30)
    print(f"\npairs {len(d):,} | days {d.target_date.nunique()} | leads {LEADS}")
    for m in MEASURES:
        print(f"\nMAE {m}:\n", acc[acc.measure == m].pivot(index="lead", columns="source", values="MAE").round(2).T)
    print("\nbias (lead 1/3/7):\n", acc[acc.lead.isin([1, 3, 7])].pivot_table(index=["measure", "lead"], columns="source", values="bias").round(2))
    print("\nskill vs normal (lead 1/7):\n", acc[acc.lead.isin([1, 7])].pivot_table(index=["measure", "lead"], columns="source", values="skill_vs_normal").round(3))
    print("\nwithin 1C % (lead 1/7):\n", acc[acc.lead.isin([1, 7])].pivot_table(index=["measure", "lead"], columns="source", values="within_1C_pct").round(1))
    h = h2h.assign(pair=h2h["first"] + " vs " + h2h.second)
    print("\nhead-to-head: % first closer:\n", h.pivot_table(index=["measure", "pair"], columns="lead", values="first_closer_pct").round(1))
    print("\nhead-to-head: p:\n", h.pivot_table(index=["measure", "pair"], columns="lead", values="wilcoxon_p").round(4))
    print("\nconditions:\n", cond.round(2).to_string(index=False))
    print("\nconsistency:\n", rel.round(3).to_string(index=False))
    return d


if __name__ == "__main__":
    main()
