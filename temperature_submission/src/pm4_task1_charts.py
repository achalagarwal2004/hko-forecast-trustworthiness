"""
PM4 temperature, Task 1 only (the group deck puts JMA/GFS on the Task 2 slides).
  PM4_A_trustworthy.png  slide 2: HKO's range error by days ahead vs two simple guesses
  PM4_B_why_it_misses.png slide 3: extra error on problem days (one value per day, PM3 tests)
Same look as the other PM4 charts (pm4_temperature.py). Spring = March-April, as in PM3.

Run:  python3 pm4_task1_charts.py  ->  output/pm4/figures/PM4_A*.png, PM4_B*.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
FIG = OUT / "pm4" / "figures"
BLUE, GREY, LIGHT = "#2563B8", "#8A939C", "#C9CED4"
INK, INK2, GRID = "#26323E", "#5B6670", "#E3E7EB"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 14, "text.color": INK,
    "axes.edgecolor": "#B8C0C8", "axes.labelcolor": INK2, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


def chart_trustworthy(m):
    g = m.groupby("lead_time_days")
    hko, normal, yest = g.abs_error_range.mean(), g.clim_abs_error_range.mean(), g.pers_abs_error_range.mean()
    x = hko.index.values
    fig = plt.figure(figsize=(7.0, 4.3))
    fig.text(0.02, 0.965, "HKO's temperature-range forecast vs two simple guesses", fontsize=15,
             fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.895, "HKO HQ, 2023–2025, 9,756 forecasts. Lower = better.", fontsize=12,
             color=INK2, va="top")
    ax = fig.add_axes([0.11, 0.14, 0.555, 0.68])
    ax.grid(axis="x", visible=False)
    ax.plot(x, yest, color=GREY, lw=2.2, ls=(0, (1.5, 2.5)))
    ax.plot(x, normal, color=GREY, lw=2.2, ls=(0, (6, 4)))
    ax.plot(x, hko, color=BLUE, lw=3.4, marker="o", ms=8, mec="white", mew=1.5, zorder=5)
    labels = [(yest.iloc[-1], f"Same as yesterday {yest.iloc[-1]:.2f}", INK2, "normal"),
              (normal.iloc[-1] - 0.035, f"Normal for the date {normal.iloc[-1]:.2f}", INK2, "normal"),
              (hko.iloc[-1] + 0.035, f"HKO  {hko.iloc[-1]:.2f}", BLUE, "bold")]
    for y, txt, col, w in labels:
        ax.text(8.35, y, txt, va="center", fontsize=12, color=col, fontweight=w, clip_on=False)
    ax.text(0.2, hko.iloc[0] - 0.02, f"{hko.iloc[0]:.2f}", ha="left", va="top", fontsize=13,
            fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xlim(-0.3, 8.2)
    ax.set_ylim(0.8, 1.85)
    ax.set_xlabel("Days ahead the forecast was made", fontsize=13)
    ax.set_ylabel("Average error in daily range (°C)", fontsize=13)
    save(fig, "PM4_A_trustworthy")
    return hko, normal, yest


def chart_why(gaps):
    rows = [("sudden", "Sudden change from the day before", True),
            ("spring", "Spring (March–April)", True),
            ("lead", "Forecast made 7 days ahead (vs 1)", True),
            ("sun_surprise", "Sunshine very different from forecast", True),
            ("rain_fc", "Rain forecast", False)]
    vals = [(lab, gaps.loc[f, "mean_hi"] - gaps.loc[f, "mean_lo"], ok) for f, lab, ok in rows]
    vals = sorted(vals[:-1], key=lambda r: -r[1]) + [vals[-1]]   # confirmed first, rejected last
    fig = plt.figure(figsize=(7.0, 4.3))
    fig.text(0.02, 0.965, "When does HKO's temperature forecast miss more?", fontsize=15,
             fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.895, "Extra error vs other days, each day counted once, 2023–2025", fontsize=12,
             color=INK2, va="top")
    ax = fig.add_axes([0.43, 0.13, 0.42, 0.70])
    ax.grid(axis="y", visible=False)
    for i, (lab, v, ok) in enumerate(vals):
        ax.barh(i, v, 0.62, color=BLUE if ok else LIGHT, zorder=3)
        ax.text(v + 0.012, i, f"+{v:.2f} °C" + ("" if ok else "  rejected"), va="center",
                fontsize=13, fontweight="bold" if ok else "normal", color=INK if ok else INK2)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels([r[0] for r in vals], fontsize=12.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(vals) - 0.5, -0.5)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Extra error (°C)", fontsize=13)
    for lab in ax.get_yticklabels():
        lab.set_color(INK)
    save(fig, "PM4_B_why_it_misses")
    return vals


def main(which="AB"):
    """A = PM4_A (needs the merged table), B = PM4_B (needs output/pm3 from task1b_factors)."""
    if "A" in which:
        m = pd.read_csv(ROOT / "data" / "processed" / "merged_forecast_actual.csv", parse_dates=["target_date"])
        hko, normal, yest = chart_trustworthy(m)
        print(pd.DataFrame({"HKO": hko, "normal": normal, "yesterday": yest}).round(3).T.to_string())
    if "B" in which:
        gaps = pd.read_csv(OUT / "pm3" / "task1b_group_tests.csv").set_index("factor")
        for lab, v, ok in chart_why(gaps):
            print(f"  {lab:40s} +{v:.3f}  {'accepted' if ok else 'rejected'}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "AB")
