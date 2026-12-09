"""Results split by Hong Kong season (Spring Mar-May, Summer Jun-Aug,
Autumn Sep-Nov, Winter/NE monsoon Dec-Feb), season taken from the TARGET date.

Reliability: leads pooled (every lead longer than the reference), vs the
lead-0/lead-1 reference - same definition as analyse.py.
Validity: all ten lead times 0-9 pooled, per station - same definition as analyse.py.

Writes  seasonal/seasonal_reliability.csv, seasonal/seasonal_validity.csv,
        seasonal/seasonal_trends.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from common import (load_main, reliability_pairs, weighted_kappa, speed_rows,
                    direction_rows, pct, SEASON_ORDER, SEASON_LABEL)

warnings.filterwarnings("ignore")


def main() -> None:
    df = load_main()
    print("target dates per season:",
          df.groupby("season")["target_date"].nunique().reindex(SEASON_ORDER).to_dict())

    pairs = reliability_pairs(df)
    rel = pd.DataFrame([{
        "season": s, "months": SEASON_LABEL[s],
        "exact_match_pct": pct(g["exact"]),
        "within_1_force_pct": pct(g["within1"]),
        "weighted_kappa": weighted_kappa(g["ref_force"], g["forecast_force_repr"]),
        "n_pairs": len(g)} for s in SEASON_ORDER for g in [pairs[pairs["season"] == s]]])
    print("\n===== RELIABILITY BY SEASON (leads pooled) =====")
    print(rel.round(3).to_string(index=False))

    v, d = speed_rows(df), direction_rows(df)
    rows = []
    for s in SEASON_ORDER:
        for stn in cfg.STATIONS:
            g = v[(v["season"] == s) & (v["station"] == stn)]
            h = d[(d["season"] == s) & (d["station"] == stn)]
            rows.append({"season": s, "months": SEASON_LABEL[s], "station": stn,
                         "speed_hit_pct": pct(g["hit"]), "n_speed": len(g),
                         "speed_below_pct": pct(g["below"]), "speed_above_pct": pct(g["above"]),
                         "direction_hit_pct": pct(h["hit"]), "n_direction": len(h),
                         "median_observed_kmh": g["actual_wind_speed_kmh"].median()})
    val = pd.DataFrame(rows)
    print("\n===== VALIDITY BY SEASON (all lead times 0-9 pooled) =====")
    print(val.round(1).to_string(index=False))

    rel.to_csv(cfg.SEASONAL / "seasonal_reliability.csv", index=False)
    val.to_csv(cfg.SEASONAL / "seasonal_validity.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=170)
    fig.patch.set_facecolor("#fcfcfb")
    x = np.arange(len(SEASON_ORDER))
    ax = axes[0]; ax.set_facecolor("#fcfcfb")
    ax.bar(x, rel["weighted_kappa"], color="#2a78d6", width=0.55, zorder=3)
    for i, k in enumerate(rel["weighted_kappa"]):
        ax.annotate(f"{k:.2f}", (i, k), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=10, fontweight="600")
    ax.set_ylabel("Weighted κ (leads pooled)"); ax.set_ylim(0, 1)
    ax.set_title("Reliability by season", fontsize=13, fontweight="600", loc="left", pad=14)
    ax = axes[1]; ax.set_facecolor("#fcfcfb")
    for i, (stn, colour) in enumerate([("KP", "#2a78d6"), ("WGL", "#eb6834")]):
        s = val[val["station"] == stn].set_index("season").reindex(SEASON_ORDER)
        xs = x + (i - 0.5) * 0.35
        ax.bar(xs, s["speed_hit_pct"], width=0.35, color=colour,
               label=f"{stn} - {cfg.STATIONS[stn]}", zorder=3)
        for xi, yi in zip(xs, s["speed_hit_pct"]):
            ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=8.5)
    ax.set_ylabel("Speed hit rate, lead 0-9 pooled (%)"); ax.set_ylim(0, 100)
    ax.set_title("Validity by season", fontsize=13, fontweight="600", loc="left", pad=14)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([f"{s}\n({SEASON_LABEL[s].split('(')[1]}" for s in SEASON_ORDER], fontsize=9.5)
        ax.grid(axis="y", color="#dcdcd8", linewidth=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.suptitle("HKO 9-day wind forecast by season (bulletins issued 2023-2025)",
                 fontsize=11, color="#52514e", x=0.02, ha="left", y=1.02)
    fig.tight_layout(); fig.savefig(cfg.SEASONAL / "seasonal_trends.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    for f in ("seasonal/seasonal_reliability.csv", "seasonal/seasonal_validity.csv", "seasonal/seasonal_trends.png"):
        print(f"[write] {f}")


if __name__ == "__main__":
    main()
