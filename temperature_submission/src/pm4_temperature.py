"""
PM4 (temperature): close the two open questions left after PM3, and draw the summary chart.

Q1  Task 2 fairness: HKO beat JMA and GFS, but the models were scored raw (no local correction),
    while HKO's forecasters effectively correct for Hong Kong. Does HKO still win once each model
    gets a simple statistical correction?
Q2  Task 1 fix: HKO over-states departures from normal at long leads (anomaly slope 0.85 -> 0.41).
    Does pulling long-lead forecasts back toward the seasonal normal reduce the error?

Method (same for every source, so the comparison is fair):
  per lead, fit  actual_range ~ forecast_range + normal_range  on 2023-24, score on 2025 only.
  normal = 1993-2022 day-of-year climatology (out of sample, Task 1 baseline).
  "Blend" = the same fit using HKO + JMA + GFS together.
  Uncertainty: 95% bootstrap interval of the MAE gap, resampling whole days (1,000 draws).

Run:  python3 pm4_temperature.py  ->  output/pm4/*.csv + figures/PM4_*.png
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import weather_eval as we  # noqa: E402
import task2_temperature as t2  # noqa: E402  (loads HKO + JMA + GFS on common days)

OUT = we.OUTPUT_DIR / "pm4"
FIG = OUT / "figures"
RNG = np.random.default_rng(3522)
TRAIN_YEARS, TEST_YEAR = (2023, 2024), 2025


# ----------------------------------------------------------------------------- helpers
def _fit_predict(train, test, xcols, y="actual_range"):
    X = np.column_stack([np.ones(len(train))] + [train[c] for c in xcols])
    beta, *_ = np.linalg.lstsq(X, train[y].values, rcond=None)
    Xt = np.column_stack([np.ones(len(test))] + [test[c] for c in xcols])
    return Xt @ beta, beta


def _boot_gap(test, a, b, n=1000):
    """95% interval of mean(|a err|) - mean(|b err|), resampling whole target days."""
    per_day = test.assign(ga=(test[a] - test.actual_range).abs(),
                          gb=(test[b] - test.actual_range).abs()).groupby("target_date")[["ga", "gb"]].sum()
    cnt = test.groupby("target_date").size().values
    sa, sb = per_day.ga.values, per_day.gb.values
    idx = RNG.integers(0, len(cnt), (n, len(cnt)))
    gaps = sa[idx].sum(1) / cnt[idx].sum(1) - sb[idx].sum(1) / cnt[idx].sum(1)
    return np.percentile(gaps, [2.5, 97.5])


# ----------------------------------------------------------------------------- Q1 + Q2
def corrected_models():
    d = t2.load()  # leads 1-7, common days, HKO columns + jma_/gfs_ columns + clim_range
    d["year"] = d.target_date.dt.year
    rows, preds = [], []
    for k, g in d.groupby("lead_time_days"):
        tr, te = g[g.year.isin(TRAIN_YEARS)], g[g.year == TEST_YEAR].copy()
        te["raw_HKO"], te["raw_JMA"], te["raw_GFS"] = te.forecast_range, te.jma_range, te.gfs_range
        te["normal"] = te.clim_range
        for src, col in (("HKO", "forecast_range"), ("JMA", "jma_range"), ("GFS", "gfs_range")):
            te[f"cor_{src}"], beta = _fit_predict(tr, te, [col, "clim_range"])
            if src == "HKO":
                te["cor_HKO_rounded"] = te.cor_HKO.round()  # same whole-degree format HKO publishes
                hko_beta = beta
        te["blend"], _ = _fit_predict(tr, te, ["forecast_range", "jma_range", "gfs_range", "clim_range"])
        row = dict(lead=k, n_test=len(te), hko_weight=hko_beta[1], normal_weight=hko_beta[2])
        for c in ("raw_HKO", "raw_JMA", "raw_GFS", "cor_HKO", "cor_HKO_rounded", "cor_JMA",
                  "cor_GFS", "blend", "normal"):
            row[f"MAE_{c}"] = (te[c] - te.actual_range).abs().mean()
        preds.append(te)
        rows.append(row)
    by_lead = pd.DataFrame(rows)

    te = pd.concat(preds)
    pooled = []
    raw_hko_mae = (te.raw_HKO - te.actual_range).abs().mean()
    for c in ("raw_HKO", "cor_HKO", "cor_HKO_rounded", "raw_JMA", "cor_JMA", "raw_GFS", "cor_GFS",
              "blend", "normal"):
        mae = (te[c] - te.actual_range).abs().mean()
        lo, hi = _boot_gap(te, c, "raw_HKO") if c != "raw_HKO" else (np.nan, np.nan)
        win = ((te[c] - te.actual_range).abs() < (te.raw_HKO - te.actual_range).abs()).mean() * 100
        pooled.append(dict(forecast=c, MAE_2025=mae, gap_vs_raw_HKO=mae - raw_hko_mae,
                           gap_lo=lo, gap_hi=hi, pct_days_closer_than_raw_HKO=win))
    return by_lead, pd.DataFrame(pooled)


def hko_shrink_all_leads():
    """Q2 on HKO alone, all leads 0-8 (no model data needed)."""
    d = pd.read_csv(we.MERGED_CSV, parse_dates=["target_date"])
    d = d.dropna(subset=["forecast_range", "actual_range", "clim_range"])
    rows = []
    for k, g in d.groupby("lead_time_days"):
        tr, te = g[g.year.isin(TRAIN_YEARS)], g[g.year == TEST_YEAR].copy()
        te["fix"], beta = _fit_predict(tr, te, ["forecast_range", "clim_range"])
        te["fix_r"] = te.fix.round()
        raw = (te.forecast_range - te.actual_range).abs().mean()
        lo, hi = _boot_gap(te, "fix", "forecast_range")
        rows.append(dict(lead=k, n_test=len(te), hko_weight=beta[1], normal_weight=beta[2],
                         MAE_raw=raw, MAE_fixed=(te.fix - te.actual_range).abs().mean(),
                         MAE_fixed_rounded=(te.fix_r - te.actual_range).abs().mean(),
                         MAE_normal=(te.clim_range - te.actual_range).abs().mean(),
                         gap_lo=lo, gap_hi=hi))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- charts
plt = t2.plt
INK, INK2, BLUE, TEAL, ORANGE, GREY = t2.INK, t2.INK2, t2.BLUE, t2.TEAL, t2.ORANGE, t2.GREY


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


def chart_answer():
    """One chart that answers Task 1 (vs baselines) and Task 2 (vs models): range MAE by lead."""
    d = pd.read_csv(we.MERGED_CSV)
    hko = d.groupby("lead_time_days")[["abs_error_range", "clim_abs_error_range", "pers_abs_error_range"]].mean()
    acc = pd.read_csv(t2.OUT / "task2_temp_accuracy_by_lead.csv")
    m = acc[acc.measure == "range"].pivot(index="lead", columns="source", values="MAE")

    fig = plt.figure(figsize=(7.0, 4.3))
    ax = fig.add_axes([0.11, 0.15, 0.60, 0.70])
    series = [  # label, x, y, colour, style, width
        ("Yesterday's range", hko.index, hko.pers_abs_error_range, GREY, ":", 2.2),
        ("JMA (Japan)", m.index, m.JMA, ORANGE, "-", 2.2),
        ("GFS (USA)", m.index, m.GFS, TEAL, "-", 2.2),
        ("Normal for the date", hko.index, hko.clim_abs_error_range, GREY, "--", 2.2),
        ("HKO", hko.index, hko.abs_error_range, BLUE, "-", 3.4),
    ]
    ends = {}
    for lab, x, y, col, ls, lw in series:
        ax.plot(x, y, color=col, ls=ls, lw=lw, marker="o" if ls == "-" else None,
                ms=8 if lab == "HKO" else 6, mec="white", mew=1.3, zorder=5 if lab == "HKO" else 3)
        ends[f"{lab}  {y.iloc[-1]:.2f}"] = (x[-1], y.iloc[-1])
    ax.set_xticks(range(0, 9))
    ax.set_xlim(-0.3, 8.3)
    ax.set_ylim(0.8, 2.0)
    items = sorted(ends.items(), key=lambda kv: kv[1][1])
    ys, gap = [], 0.075 * 1.2
    for _, (_, y) in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    for (lab, _), yl in zip(items, ys):
        ax.text(8.5, yl, lab, va="center", fontsize=11.5, clip_on=False,
                fontweight="bold" if lab.startswith("HKO") else "normal", color=INK)
    ax.set_xlabel("Days ahead the forecast was made", fontsize=12.5)
    ax.set_ylabel("Average error in daily range (°C)\nlower = better", fontsize=12)
    ax.tick_params(labelsize=11.5)
    fig.suptitle("HKO's range forecast vs simple guesses and global models", x=0.02, y=0.975,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.02, 0.905, "HKO HQ, 2023–2025. Models scored on days 1–7 as published (no correction).",
             fontsize=10.5, color=INK2)
    _save(fig, "PM4_1_answer_error_by_lead")


def chart_fair_test(pooled):
    p = pooled.set_index("forecast")
    groups = [("HKO", "raw_HKO", "cor_HKO", BLUE), ("JMA (Japan)", "raw_JMA", "cor_JMA", ORANGE),
              ("GFS (USA)", "raw_GFS", "cor_GFS", TEAL)]
    fig = plt.figure(figsize=(7.0, 4.3))
    ax = fig.add_axes([0.12, 0.17, 0.85, 0.63])
    x, w = np.arange(len(groups) + 1), 0.36
    hko_raw = p.loc["raw_HKO", "MAE_2025"]
    for i, (lab, raw, cor, col) in enumerate(groups):
        for j, (key, alpha) in enumerate(((raw, 0.40), (cor, 1.0))):
            v = p.loc[key, "MAE_2025"]
            ax.bar(i + (j - 0.5) * w, v, w * 0.92, color=col, alpha=alpha, zorder=3)
            ax.text(i + (j - 0.5) * w, max(v, hko_raw) + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
    v = p.loc["blend", "MAE_2025"]
    ax.bar(3, v, w * 0.92, color=INK2, zorder=3)
    ax.text(3, max(v, hko_raw) + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
    hko_raw = p.loc["raw_HKO", "MAE_2025"]
    ax.axhline(hko_raw, color=BLUE, ls="--", lw=1.3, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["HKO", "JMA (Japan)", "GFS (USA)", "All three\ncombined"], fontsize=12)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(p.MAE_2025.max() + 0.25, 2.0))
    ax.set_ylabel("Average range error, 2025 (°C)", fontsize=12)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=INK2, alpha=0.40, label="As published"),
                       Patch(color=INK2, alpha=1.0, label="Corrected (fitted on 2023–24)")],
              loc="upper right", frameon=False, fontsize=11)
    fig.suptitle("Fair test: does HKO still win once the models are corrected?", x=0.02, y=0.975,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.02, 0.9, "Tested on 2025 only, days 1–7 ahead. Dashed line = HKO as published.",
             fontsize=10.5, color=INK2)
    _save(fig, "PM4_2_fair_test_corrected_models")


def chart_story_table():
    """What we expected -> what the data showed. Rendered as a slide-ready table image."""
    rows = [
        ("Forecasts for one day jump around", "Stable: typical change 0.3 °C per day; biggest fix on the last day", "Mostly reliable"),
        ("Accuracy falls steadily with lead", "Yes, 0.92 → 1.31 °C; beats the normal only up to 6–7 days", "Confirmed"),
        ("Far-ahead forecasts play it safe", "Opposite: they over-state unusual days", "Revised"),
        ("Unusual days are badly forecast", "Mostly regression to the mean, not a flaw", "Revised"),
        ("Rain makes the forecast miss", "Rain days look worse, but only because sunshine changes", "Rejected"),
        ("Sudden change and spring matter", "Strongest factors in every test and every year", "Confirmed"),
        ("Global models beat HKO", "HKO closer on ~65% of days; still ahead after correcting them", "Rejected"),
    ]
    status_col = {"Confirmed": BLUE, "Mostly reliable": BLUE, "Revised": ORANGE, "Rejected": GREY}
    fig = plt.figure(figsize=(12.0, 4.8))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    xs = (0.02, 0.31, 0.84)
    y0, dy = 0.83, 0.115
    for x, h in zip(xs, ("What we expected", "What the data showed", "Verdict")):
        ax.text(x, 0.93, h, fontsize=13, fontweight="bold", color=INK2, va="center")
    ax.plot([0.02, 0.98], [0.885, 0.885], color=t2.LIGHTGREY, lw=1.2)
    for i, (a, b, s) in enumerate(rows):
        y = y0 - i * dy
        ax.text(xs[0], y - 0.02, a, fontsize=12.5, color=INK, va="center")
        ax.text(xs[1], y - 0.02, b, fontsize=12.5, color=INK, va="center")
        ax.text(xs[2], y - 0.02, s, fontsize=12.5, color=status_col[s], fontweight="bold", va="center")
        ax.plot([0.02, 0.98], [y - 0.075, y - 0.075], color=t2.GRID, lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)  # lines would otherwise rescale the axes and clip the header
    _save(fig, "PM4_3_expected_vs_found")


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    by_lead, pooled = corrected_models()
    shrink = hko_shrink_all_leads()
    by_lead.round(4).to_csv(OUT / "pm4_corrected_models_by_lead.csv", index=False)
    pooled.round(4).to_csv(OUT / "pm4_corrected_models_2025.csv", index=False)
    shrink.round(4).to_csv(OUT / "pm4_hko_shrink_by_lead.csv", index=False)
    chart_answer()
    chart_fair_test(pooled)
    chart_story_table()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\nQ1 pooled 2025 (leads 1-7):\n", pooled.round(3).to_string(index=False))
    print("\nQ1 by lead:\n", by_lead.round(3).to_string(index=False))
    print("\nQ2 HKO shrink:\n", shrink.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
