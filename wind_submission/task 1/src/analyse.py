"""Core results: reliability by lead time, speed validity, direction validity.

Reads   data/wind_forecast_actual.csv
Writes  reliability/reliability_by_lead.csv      (exact %, within-1 %, weighted kappa per lead)
        reliability/reliability_by_lead.png
        validity/validity_by_lead.csv            (speed hit % per station x lead)
        validity/validity_overall.csv            (per station: hit / below / above, medians)
        validity/validity_by_lead.png
        validity/direction_by_station.csv        (direction hit % per station, all leads)
        validity/direction_by_lead.csv           (direction hit % per station x lead)
Definitions: see common.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from common import (load_main, reliability_pairs, weighted_kappa, kappa_label,
                    speed_rows, direction_rows, pct)

C1, C2 = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"


def _style(ax, title, subtitle, ylab):
    ax.set_title(title, fontsize=13, fontweight="600", color=INK, loc="left", pad=24)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, ha="left", va="bottom")
    ax.set_xlabel("Forecast lead time (days ahead of target date)", fontsize=9.5, color=INK2)
    ax.set_ylabel(ylab, fontsize=9.5, color=INK2)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def _line(ax, x, y, colour, label):
    ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=8,
            markeredgecolor="#fcfcfb", markeredgewidth=2, label=label, zorder=3)
    for xi, yi, where in ((x.iloc[0], y.iloc[0], (-6, 9)), (x.iloc[-1], y.iloc[-1], (9, -3))):
        ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=where,
                    fontsize=9, color=INK, fontweight="600", ha="center" if where[0] < 0 else "left")


def main() -> None:
    df = load_main()
    print(f"rows in main table after removing gale+ forecasts: {len(df)}")

    # ------------------------------------------------------------ reliability
    pairs = reliability_pairs(df)
    rel = (pairs.groupby("lead_time_days")
                .apply(lambda g: pd.Series({
                    "n_target_dates": len(g),
                    "exact_match_pct": pct(g["exact"]),
                    "within_1_force_pct": pct(g["within1"]),
                    "weighted_kappa": weighted_kappa(g["ref_force"], g["forecast_force_repr"])}),
                    include_groups=False)
                .reset_index())
    rel["n_target_dates"] = rel["n_target_dates"].astype(int)
    rel["kappa_meaning"] = rel["weighted_kappa"].map(kappa_label)
    rel.to_csv(cfg.RELIABILITY / "reliability_by_lead.csv", index=False)
    print("\n===== RELIABILITY (vs the lead-0 or lead-1 forecast for the same day) =====")
    print(f"target dates with a reference forecast: {pairs['target_date'].nunique()}")
    print(rel.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=170)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    _line(ax, rel["lead_time_days"], rel["within_1_force_pct"], C2, "Within +/-1 Beaufort force")
    _line(ax, rel["lead_time_days"], rel["exact_match_pct"], C1, "Same Beaufort force range")
    _style(ax, "HKO 9-day wind forecast: reliability across lead times",
           f"Agreement with the nearest-to-the-day forecast (lead 0, else lead 1)  |  "
           f"{pairs['target_date'].nunique()} target dates, bulletins issued 2023-2025",
           "Agreement (%)")
    ax.set_xticks(rel["lead_time_days"])
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="lower left")
    fig.tight_layout(); fig.savefig(cfg.RELIABILITY / "reliability_by_lead.png", facecolor=fig.get_facecolor()); plt.close(fig)

    # --------------------------------------------------------- speed validity
    v = speed_rows(df)
    by_lead = (v.groupby(["station", "lead_time_days"])
                 .agg(n=("hit", "size"), hit_pct=("hit", pct),
                      below_pct=("below", pct), above_pct=("above", pct))
                 .reset_index())
    by_lead.to_csv(cfg.VALIDITY / "validity_by_lead.csv", index=False)
    overall = (v.groupby("station")
                 .agg(n=("hit", "size"), target_dates=("target_date", "nunique"),
                      hit_pct=("hit", pct), below_pct=("below", pct), above_pct=("above", pct),
                      median_observed_kmh=("actual_wind_speed_kmh", "median"),
                      median_band_min_kmh=("expected_speed_min_kmh", "median"),
                      median_band_max_kmh=("expected_speed_max_kmh", "median"))
                 .reset_index())
    overall.to_csv(cfg.VALIDITY / "validity_overall.csv", index=False)
    print("\n===== SPEED VALIDITY: observed daily mean inside forecast band =====")
    print(by_lead.round(1).to_string(index=False))
    print("\nall leads pooled:")
    print(overall.round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=170)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    for stn, colour in (("WGL", C2), ("KP", C1)):
        s = by_lead[by_lead["station"] == stn]
        _line(ax, s["lead_time_days"], s["hit_pct"], colour, f"{stn} - {cfg.STATIONS[stn]}")
    _style(ax, "HKO 9-day wind forecast: speed hit rate against observations",
           f"Share of days whose observed daily mean speed fell inside the forecast Beaufort band  |  "
           f"{v['target_date'].nunique()} target dates",
           "Hit rate (%)")
    ax.set_xticks(sorted(by_lead["lead_time_days"].unique()))
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")
    fig.tight_layout(); fig.savefig(cfg.VALIDITY / "validity_by_lead.png", facecolor=fig.get_facecolor()); plt.close(fig)

    # ----------------------------------------------------- direction validity
    d = direction_rows(df)
    dir_stn = d.groupby("station").agg(n=("hit", "size"), hit_pct=("hit", pct)).reset_index()
    dir_lead = (d.groupby(["station", "lead_time_days"])
                  .agg(n=("hit", "size"), hit_pct=("hit", pct)).reset_index())
    dir_stn.to_csv(cfg.VALIDITY / "direction_by_station.csv", index=False)
    dir_lead.to_csv(cfg.VALIDITY / "direction_by_lead.csv", index=False)
    print("\n===== DIRECTION VALIDITY: observed direction inside forecast sector =====")
    print(dir_stn.round(1).to_string(index=False))
    print(dir_lead.pivot(index="lead_time_days", columns="station", values="hit_pct").round(1).to_string())

    for f in ("reliability/reliability_by_lead.csv", "reliability/reliability_by_lead.png",
              "validity/validity_by_lead.csv", "validity/validity_overall.csv",
              "validity/validity_by_lead.png", "validity/direction_by_station.csv",
              "validity/direction_by_lead.csv"):
        print(f"[write] {f}")


if __name__ == "__main__":
    main()
