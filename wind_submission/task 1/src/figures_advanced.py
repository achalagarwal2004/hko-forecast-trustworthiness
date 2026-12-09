"""Charts for the advanced toolkit. Every number drawn is READ from the CSV
written by analyse.py / metrics_advanced.py, so a chart can never disagree with
its table. Run after those two scripts.

Writes  reliability/reliability_kappa.png, validity/skill_vs_baselines.png,
        validity/driver_odds_ratios.png, validity/direction_circular_error.png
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
from common import load_main, direction_rows, reliability_pairs
from wind_parser import circular_delta

warnings.filterwarnings("ignore")
INK, TEAL, AMBER, CLAY = "#17262B", "#0F6B72", "#C8871B", "#B4553A"
PAPER, SAND, MUTED = "#F7F4EF", "#E6DFD4", "#6F7C80"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": SAND, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def frame(ax, title, sub, xlab, ylab):
    ax.set_title(title, fontsize=13.5, fontweight="bold", color=INK, loc="left", pad=22)
    ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
    ax.set_xlabel(xlab, fontsize=9.5); ax.set_ylabel(ylab, fontsize=9.5)
    ax.grid(axis="y", color=SAND, lw=0.9); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9)


def fig_kappa():
    r = pd.read_csv(cfg.RELIABILITY / "reliability_by_lead.csv")
    n_dates = reliability_pairs(load_main())["target_date"].nunique()
    leads, raw, kap = r["lead_time_days"], r["exact_match_pct"] / 100, r["weighted_kappa"]
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=170)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    ax.plot(leads, raw, color=AMBER, lw=2, marker="o", ms=8, mec=PAPER, mew=2,
            label="Raw agreement (same force range)", zorder=3)
    ax.plot(leads, kap, color=TEAL, lw=2, marker="s", ms=8, mec=PAPER, mew=2,
            label="Weighted κ (chance-corrected; near-misses get partial credit)", zorder=3)
    for series in (raw, kap):
        ax.annotate(f"{series.iloc[0]:.2f}", (leads.iloc[0], series.iloc[0]), xytext=(-6, 10),
                    textcoords="offset points", fontsize=9.5, fontweight="bold", color=INK, ha="center")
        ax.annotate(f"{series.iloc[-1]:.2f}", (leads.iloc[-1], series.iloc[-1]), xytext=(9, -3),
                    textcoords="offset points", fontsize=9.5, fontweight="bold", color=INK)
    ax.set_ylim(0, 1.0); ax.set_xticks(leads)
    frame(ax, "Reliability: exact agreement and weighted kappa",
          f"Forecast issued N days out vs the lead-0 (else lead-1) forecast for the same day  |  "
          f"{n_dates} target dates",
          "Forecast lead time (days ahead of target date)", "Agreement (0–1)")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.tight_layout(); fig.savefig(cfg.RELIABILITY / "reliability_kappa.png", facecolor=PAPER); plt.close(fig)


def fig_skill():
    r = pd.read_csv(cfg.VALIDITY / "skill_vs_baselines.csv")
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=170)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    style = {"HKO forecast": (TEAL, "o", 190), "Climatology": (AMBER, "s", 150),
             "Persistence": (CLAY, "^", 150)}
    for src, (c, mk, sz) in style.items():
        d = r[r["source"] == src]
        ax.scatter(d["mean_band_width_kmh"], d["coverage_pct"], s=sz, c=c, marker=mk,
                   edgecolor=PAPER, linewidth=1.8, label=src, zorder=3)
        for _, row in d.iterrows():
            ax.annotate(row["station"], (row["mean_band_width_kmh"], row["coverage_pct"]),
                        xytext=(9, -4), textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, max(28, r["mean_band_width_kmh"].max() + 3)); ax.set_ylim(0, 100)
    frame(ax, "Is the forecast beating “what usually happens”?",
          "Top-left is best: narrow band that still catches the observation",
          "Mean band width (km/h)  —  narrower is better",
          "Coverage: observations inside the band (%)")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.tight_layout(); fig.savefig(cfg.VALIDITY / "skill_vs_baselines.png", facecolor=PAPER); plt.close(fig)


def fig_odds():
    t = pd.read_csv(cfg.VALIDITY / "driver_odds_ratios.csv").sort_values("odds_ratio").reset_index(drop=True)
    lbl = {"exposed": "Exposed station (Waglan vs King's Park)",
           "changed": "Forecast changes during the day",
           "lead_time_days": "Each extra day of lead time",
           "forecast_force_repr": "Each extra Beaufort force forecast",
           "C(season)[T.Summer]": "Summer (vs autumn)",
           "C(season)[T.Spring]": "Spring (vs autumn)",
           "C(season)[T.Winter]": "Winter (vs autumn)"}
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=170)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    for i, row in t.iterrows():
        c = TEAL if row["odds_ratio"] > 1 else CLAY
        ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=c, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([row["odds_ratio"]], [i], s=110, color=c, edgecolor=PAPER, linewidth=1.8, zorder=3)
        ax.annotate(f"{row['odds_ratio']:.2f}×", (row["odds_ratio"], i), xytext=(0, 11),
                    textcoords="offset points", fontsize=9, fontweight="bold", color=INK, ha="center")
    ax.axvline(1, color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.set_yticks(range(len(t))); ax.set_yticklabels([lbl.get(x, x) for x in t["term"]], fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(0.2, 40)
    ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.25×", "0.5×", "1×", "2×", "5×", "10×", "20×"])
    ax.set_ylim(-0.7, len(t) - 0.1)
    ax.grid(axis="x", color=SAND, lw=0.9); ax.grid(axis="y", visible=False); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_xlabel("Odds ratio (log scale), 95% CI clustered by date — right of the line makes a hit more likely", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.text(0.015, 0.955, "What decides whether the observed speed lands in the band",
             fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.015, 0.905, "Logistic model, both stations, all lead times (see validity/driver_odds_ratios.csv)",
             fontsize=9, color=MUTED, va="top")
    fig.savefig(cfg.VALIDITY / "driver_odds_ratios.png", facecolor=PAPER); plt.close(fig)


def fig_circular():
    d = direction_rows(load_main())
    d["err"] = [circular_delta(a % 360.0, c) for a, c in
                zip(d["actual_wind_direction_deg"], d["direction_center_deg"])]
    stats = pd.read_csv(cfg.VALIDITY / "direction_circular_stats.csv").set_index("station")
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=170)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    bins = np.arange(-180, 190, 15)
    for stn, c, lab in [("KP", AMBER, "King's Park (urban)"), ("WGL", TEAL, "Waglan Island (exposed)")]:
        g = d[d["station"] == stn]
        bias = stats.loc[stn, "circular_bias_deg"]
        ax.hist(g["err"], bins=bins, density=True, histtype="step", lw=2.2, color=c,
                label=f"{lab}: bias {bias:+.1f}°", zorder=3)
        ax.axvline(bias, color=c, lw=1.4, ls=":", zorder=2)
    ax.axvline(0, color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.set_xlim(-180, 180); ax.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
    frame(ax, "Direction error: observed minus forecast centre",
          "Dotted lines = average (circular) bias  |  negative = anticlockwise of the forecast",
          "Angular error (degrees)", "Density")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(); fig.savefig(cfg.VALIDITY / "direction_circular_error.png", facecolor=PAPER); plt.close(fig)


if __name__ == "__main__":
    fig_kappa(); print("[write] reliability/reliability_kappa.png")
    fig_skill(); print("[write] validity/skill_vs_baselines.png")
    fig_odds(); print("[write] validity/driver_odds_ratios.png")
    fig_circular(); print("[write] validity/direction_circular_error.png")
