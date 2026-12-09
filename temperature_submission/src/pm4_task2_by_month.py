"""
PM4 Task 2 (temperature): how does HKO's lead over JMA and GFS change through the year?
Answers the PM3 feedback ("pattern finding of comparison results in different dimensions,
such as time"). Uses the same common days and errors as task2_temperature.py (days 1-7 ahead,
2023-2025, models as published).

Run:  python3 pm4_task2_by_month.py
  ->  output/pm4/figures/PM4_C_task2_by_month.png
      output/pm4/pm4_task2_by_time.csv   (by year, season, month, lead)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import task2_temperature as t2

PM4 = t2.we.OUTPUT_DIR / "pm4"
BLUE, ORANGE, TEAL = "#2563B8", "#D45A13", "#0E9AA0"
INK, INK2, GRID, BAND = "#26323E", "#5B6670", "#E3E7EB", "#F3F4F6"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 14, "text.color": INK,
    "axes.edgecolor": "#B8C0C8", "axes.labelcolor": INK2, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def summary(d, by):
    g = d.groupby(by)
    e = {s: t2.err(s, "range") for s in t2.SOURCES}
    out = pd.DataFrame({f"{s}_error": g[c].mean() for s, c in e.items()})
    for m in ("JMA", "GFS"):
        out[f"HKO_closer_than_{m}_pct"] = g.apply(lambda x: (x[e["HKO"]] < x[e[m]]).mean() * 100)
    out["days"] = g.target_date.nunique()
    out.index = [f"{by}={i}" for i in out.index]
    return out


def main():
    d = t2.load()
    d["month"] = d.target_date.dt.month
    tables = pd.concat([summary(d, b) for b in ("year", "season", "month", "lead_time_days")])
    tables.round(3).to_csv(PM4 / "pm4_task2_by_time.csv")

    mon = tables[tables.index.str.startswith("month=")].copy()
    mon.index = range(1, 13)
    fig = plt.figure(figsize=(7.0, 4.3))
    fig.text(0.02, 0.965, "HKO vs global models through the year", fontsize=15, fontweight="bold",
             color=INK, va="top")
    fig.text(0.02, 0.895, "Average error in daily range, days 1–7 ahead, 2023–2025. Lower = better.",
             fontsize=12, color=INK2, va="top")
    ax = fig.add_axes([0.1, 0.12, 0.70, 0.70])
    ax.grid(axis="x", visible=False)
    ax.axvspan(2.5, 4.5, color=BAND, zorder=0)                 # spring (Mar-Apr, Task 1 definition)
    ax.text(3.5, 2.55, "Spring", ha="center", va="top", fontsize=12, color=INK2, fontweight="bold")
    for src, col, lw in (("JMA", ORANGE, 2.4), ("GFS", TEAL, 2.4), ("HKO", BLUE, 3.4)):
        ax.plot(mon.index, mon[f"{src}_error"], color=col, lw=lw, marker="o", ms=6 if src != "HKO" else 7,
                mec="white", mew=1.2, zorder=5 if src == "HKO" else 3)
    ends = {"JMA (Japan)": mon.JMA_error[12], "GFS (USA)": mon.GFS_error[12], "HKO": mon.HKO_error[12]}
    # end labels pushed apart so GFS and HKO (almost equal in December) don't overlap
    placed = []
    for lab, y in sorted(ends.items(), key=lambda kv: kv[1]):
        y = max(y, placed[-1] + 0.12) if placed else y
        placed.append(y)
        ax.text(12.35, y, lab, va="center", fontsize=12.5, color=INK, clip_on=False,
                fontweight="bold" if lab == "HKO" else "normal")
    ax.annotate("Spring: JMA\nalmost ties HKO", xy=(3.2, 1.45), xytext=(5.2, 0.62), fontsize=11.5,
                color=INK, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.annotate("December: GFS\nties HKO", xy=(12, 1.08), xytext=(9.3, 0.62), fontsize=11.5,
                color=INK, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTHS, fontsize=11.5)
    ax.set_xlim(0.6, 12.3)
    ax.set_ylim(0.5, 2.6)
    ax.set_ylabel("Average error (°C)", fontsize=13)
    fig.savefig(PM4 / "figures" / "PM4_C_task2_by_month.png", dpi=300, facecolor="white")
    print("saved", PM4 / "figures" / "PM4_C_task2_by_month.png")
    print(tables.round(2).to_string())


if __name__ == "__main__":
    main()
