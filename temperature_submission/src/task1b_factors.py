"""
PM3, Task 1(b): which factors explain the size of HKO's temperature-range forecast error?
Each factor is stated as a hypothesis, tested with four different approaches, and accepted or
rejected against fixed criteria (PM3 Parts 1 and 2).

Hypotheses (target = |range error| of a forecast, °C):
  H1 Lead time       errors grow the further ahead the forecast is made
  H2 Sudden change   days whose range jumps >= 1.9 °C from the day before (top 25%) have larger errors
  H3 Spring          spring (Mar-Apr) is harder, even allowing for the other factors
  H4 Sunshine        a big sunshine surprise (actual sunshine >= 3 h away from what HKO's sky
                     wording usually brings) makes the forecast miss
  H5 Rain / PSR      a rain forecast, or a higher PSR (HKO's rain-probability tag), means larger errors

Approaches:
  A Group tests      one value per day (Wilcoxon / Mann-Whitney), so no day counts 9 times
  B Regression       linear regression on |error|, standard errors grouped by day
  C Big-miss model   logistic regression on |error| >= 2 °C, standard errors grouped by day
  D Random Forest    trained on 2023-24, tested on 2025; permutation importance on 2025

Run:  python3 task1b_factors.py   ->  output/pm3/*.csv (+ charts)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

import weather_eval as we

OUT = we.OUTPUT_DIR / "pm3"
FACTORS = ["lead", "sudden", "spring", "sun_surprise", "rain_fc", "psr_level"]
HYP = {  # factor -> (hypothesis, label for charts, contrast multiplier, contrast label)
    "lead": ("H1", "Lead time", 7, "8 vs 1 day ahead"),
    "sudden": ("H2", "Sudden-change day", 1, "yes vs no"),
    "spring": ("H3", "Spring", 1, "spring vs other seasons"),
    "sun_surprise": ("H4", "Sunshine surprise", 1, "≥ 3 h off vs as forecast"),
    "rain_fc": ("H5", "Rain forecast", 1, "rain vs dry forecast"),
    "psr_level": ("H5", "PSR level", 4, "High vs Low"),
}
FORMULA = "abs_err ~ " + " + ".join(FACTORS)
PSR = {"Low": 0, "Medium Low": 1, "Medium": 2, "Medium High": 3, "High": 4}


# ----------------------------------------------------------------------------- data
def load() -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(we.MERGED_CSV, parse_dates=["target_date"])
    d["abs_err"] = d.abs_error_range
    d["lead"] = d.lead_time_days
    d["big_miss"] = (d.abs_err >= 2).astype(int)

    # H2: day-to-day jump in the observed range (Task 1 / PM2 definition)
    act = d.drop_duplicates("target_date").set_index("target_date").actual_range.sort_index()
    jump = act.diff().abs()
    d["volatility"] = d.target_date.map(jump)
    d["sudden"] = (d.volatility >= jump.quantile(0.75)).astype(int)
    d.loc[d.volatility.isna(), "sudden"] = np.nan

    d["spring"] = (d.season == "Spring").astype(int)

    # H4: sunshine surprise (PM2 chart F definition): actual King's Park sunshine minus the
    # average sunshine that HKO's sky wording (first sentence of the forecast) usually brings
    sun = pd.read_csv(we.DATA_DIR / "RYES_daily_2023_2025.csv", parse_dates=["date"])
    d = d.merge(sun[["date", "kp_sunshine_h"]], left_on="target_date", right_on="date", how="left")
    first = d.weather.fillna("").str.split(".").str[0].str.lower()
    sky = pd.Series("Other", index=d.index)
    for pat, lab in [("cloudy|overcast", "Cloudy"), ("sunny intervals", "Sunny intervals"),
                     ("sunny periods", "Sunny periods"), ("fine", "Fine")]:
        sky[first.str.contains(pat)] = lab
    implied = d.groupby(sky).kp_sunshine_h.mean()
    d["sun_gap_h"] = d.kp_sunshine_h - sky.map(implied)
    d["sun_surprise"] = (d.sun_gap_h.abs() >= 3).astype(int)
    d.loc[d.sun_gap_h.isna(), "sun_surprise"] = np.nan

    # H5
    d["rain_fc"] = (d.weather_class == "rain").astype(int)
    d["psr_level"] = d.psr.map(PSR)

    n0 = len(d)
    d = d.dropna(subset=FACTORS + ["abs_err"]).copy()
    d["day"] = d.target_date.factorize()[0]
    prep = dict(rows_before=n0, rows_used=len(d), rows_dropped=n0 - len(d),
                days=d.target_date.nunique(), sudden_cut_C=float(jump.quantile(0.75)),
                implied_sunshine_h=implied.round(2).to_dict(),
                errors_ge_4C=int((d.abs_err >= 4).sum()), max_error_C=float(d.abs_err.max()),
                skew_abs_err=float(stats.skew(d.abs_err)), big_miss_rate=float(d.big_miss.mean()))
    return d, prep


# ----------------------------------------------------------------------------- A: group tests
def group_tests(d: pd.DataFrame) -> pd.DataFrame:
    """One value per day for every test (one-sided: the hypothesised group has larger errors)."""
    rows = []
    # H1: same day, forecast 7 days ahead vs 1 day ahead (paired)
    w = d[d.lead.isin([1, 7])].pivot_table(index="target_date", columns="lead", values="abs_err").dropna()
    p = stats.wilcoxon(w[7], w[1], alternative="greater").pvalue
    rows.append(dict(factor="lead", test="paired Wilcoxon, same days", group_hi="7 days ahead",
                     group_lo="1 day ahead", mean_hi=w[7].mean(), mean_lo=w[1].mean(),
                     n_hi=len(w), n_lo=len(w), p=p))
    # day-level factors: average error over all lead times for each day
    day = d.groupby("target_date").agg(abs_err=("abs_err", "mean"), sudden=("sudden", "first"),
                                       spring=("spring", "first"))
    for f, hi, lo in [("sudden", "Sudden-change days", "Other days"), ("spring", "Spring days", "Other days")]:
        a, b = day[day[f] == 1].abs_err, day[day[f] == 0].abs_err
        rows.append(dict(factor=f, test="Mann-Whitney, one value per day", group_hi=hi, group_lo=lo,
                         mean_hi=a.mean(), mean_lo=b.mean(), n_hi=len(a), n_lo=len(b),
                         p=stats.mannwhitneyu(a, b, alternative="greater").pvalue))
    # forecast-level factors: use the next-day (lead 1) forecast, so each day appears once
    l1 = d[d.lead == 1]
    for f, sel_hi, sel_lo, hi, lo in [
        ("sun_surprise", l1.sun_surprise == 1, l1.sun_surprise == 0, "Sunshine ≥ 3 h off", "Sunshine as forecast"),
        ("rain_fc", l1.rain_fc == 1, l1.rain_fc == 0, "Rain forecast", "Dry forecast"),
        ("psr_level", l1.psr_level >= 3, l1.psr_level <= 1, "PSR Medium High/High", "PSR Low/Medium Low"),
    ]:
        a, b = l1[sel_hi].abs_err, l1[sel_lo].abs_err
        rows.append(dict(factor=f, test="Mann-Whitney, next-day forecasts", group_hi=hi, group_lo=lo,
                         mean_hi=a.mean(), mean_lo=b.mean(), n_hi=len(a), n_lo=len(b),
                         p=stats.mannwhitneyu(a, b, alternative="greater").pvalue))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- B, C: regressions
def fit_ols(d, cluster=True):
    kw = dict(cov_type="cluster", cov_kwds={"groups": d.day}) if cluster else {}
    return smf.ols(FORMULA, d).fit(**kw)


def fit_logit(d):
    return smf.logit(FORMULA.replace("abs_err", "big_miss"), d).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": d.day})


def regression_table(ols, logit, naive) -> pd.DataFrame:
    rows = []
    for f in FACTORS:
        _, _, k, _ = HYP[f]
        lo, hi = ols.conf_int().loc[f]
        llo, lhi = logit.conf_int().loc[f]
        rows.append(dict(factor=f, ols_coef=ols.params[f], ols_effect_C=k * ols.params[f],
                         ols_effect_lo=k * lo, ols_effect_hi=k * hi, ols_p=ols.pvalues[f],
                         naive_p=naive.pvalues[f], se_inflation=ols.bse[f] / naive.bse[f],
                         logit_odds_ratio=np.exp(k * logit.params[f]),
                         logit_or_lo=np.exp(k * llo), logit_or_hi=np.exp(k * lhi), logit_p=logit.pvalues[f]))
    return pd.DataFrame(rows)


def step_r2(d) -> pd.DataFrame:
    """Add the factors one hypothesis at a time and watch how much each adds (R²)."""
    rows, used = [], []
    for f in FACTORS:
        used.append(f)
        r = smf.ols("abs_err ~ " + " + ".join(used), d).fit()
        rows.append(dict(added=f, r2=r.rsquared))
    return pd.DataFrame(rows)


def per_year(d) -> pd.DataFrame:
    rows = []
    for y, g in d.groupby("year"):
        r = fit_ols(g)
        for f in FACTORS:
            rows.append(dict(year=y, factor=f, coef=r.params[f], p=r.pvalues[f]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- D: random forest
def random_forest(d):
    train, test = d[d.year <= 2024], d[d.year == 2025]
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=20, oob_score=True,
                               random_state=0, n_jobs=-1).fit(train[FACTORS], train.abs_err)
    perf = dict(r2_train=r2_score(train.abs_err, rf.predict(train[FACTORS])), r2_oob=rf.oob_score_,
                r2_test_2025=r2_score(test.abs_err, rf.predict(test[FACTORS])),
                mae_baseline_2025=float((test.abs_err - train.abs_err.mean()).abs().mean()),
                mae_rf_2025=float((test.abs_err - rf.predict(test[FACTORS])).abs().mean()))
    pi = permutation_importance(rf, test[FACTORS], test.abs_err, scoring="neg_mean_absolute_error",
                                n_repeats=30, random_state=0, n_jobs=-1)
    imp = pd.DataFrame(dict(factor=FACTORS, rf_importance_C=pi.importances_mean,
                            rf_importance_sd=pi.importances_std))
    return perf, imp


# ----------------------------------------------------------------------------- diagnostics
def diagnostics(d, ols_naive) -> dict:
    X = d[FACTORS].assign(const=1.0)
    vif = {f: variance_inflation_factor(X.values, i) for i, f in enumerate(FACTORS)}
    corr = d[FACTORS].corr().abs().where(~np.eye(len(FACTORS), dtype=bool)).max().max()
    bp = het_breuschpagan(ols_naive.resid, ols_naive.model.exog)
    cap = d.abs_err.quantile(0.99)
    wins = smf.ols(FORMULA, d.assign(abs_err=d.abs_err.clip(upper=cap))).fit(
        cov_type="cluster", cov_kwds={"groups": d.day})
    return dict(vif=vif, max_abs_corr=float(corr), breusch_pagan_p=float(bp[1]),
                winsor_cap_C=float(cap), winsor_coefs=wins.params[FACTORS].to_dict(),
                winsor_p=wins.pvalues[FACTORS].to_dict())


# ----------------------------------------------------------------------------- acceptance
def acceptance(tests, reg, imp, yearly) -> pd.DataFrame:
    rows = []
    for f in FACTORS:
        h, label, _, contrast = HYP[f]
        t = tests.set_index("factor").loc[f]
        r = reg.set_index("factor").loc[f]
        i = imp.set_index("factor").loc[f]
        y = yearly[yearly.factor == f]
        c1 = t.p < 0.05 and t.mean_hi > t.mean_lo
        c2 = r.ols_p < 0.05 and r.ols_coef > 0
        c3 = r.logit_p < 0.05 and r.logit_odds_ratio > 1
        c4 = i.rf_importance_C - 2 * i.rf_importance_sd > 0
        c5 = bool((y.coef > 0).all())
        n = sum([c1, c2, c3, c4, c5])
        verdict = "Accepted" if n >= 4 else ("Not confirmed" if n >= 2 else "Rejected")
        rows.append(dict(hypothesis=h, factor=label, contrast=contrast,
                         group_test=c1, regression=c2, big_miss_model=c3, random_forest_2025=c4,
                         same_direction_every_year=c5, criteria_met=n, verdict=verdict))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- charts
# Same look as the PM2 / Task 2 slide charts. Accepted factors in blue, rejected in grey,
# and every verdict is also written out, so colour is never the only cue.
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

FIG = OUT / "figures"
INK, INK2, GRID = "#26323E", "#5B6670", "#E3E7EB"
BLUE, GREY, LIGHTGREY = "#2563B8", "#8A939C", "#B8C0C8"
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 13, "text.color": INK,
    "axes.edgecolor": LIGHTGREY, "axes.labelcolor": INK2, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "savefig.dpi": 300,
})
ROW_LABEL = {"lead": "H1  Lead time", "sudden": "H2  Sudden-change day", "spring": "H3  Spring",
             "sun_surprise": "H4  Sunshine surprise", "rain_fc": "H5  Rain forecast",
             "psr_level": "H5  PSR level"}


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


def _verdicts(acc):
    return dict(zip(FACTORS, acc.verdict))


def chart_problem_days(tests, acc):
    """Slide 1: average error on 'problem' forecasts vs the rest (one value per day)."""
    v = _verdicts(acc)
    t = tests.set_index("factor").loc[FACTORS]
    short = {"lead": "7 vs 1 day ahead", "sudden": "sudden-change vs other days",
             "spring": "spring vs other days", "sun_surprise": "sunshine ≥ 3 h off vs as forecast",
             "rain_fc": "rain vs dry forecast", "psr_level": "PSR high vs low"}
    fig = plt.figure(figsize=(7.0, 4.8))
    ax = fig.add_axes([0.40, 0.13, 0.40, 0.66])
    ax.grid(axis="y", visible=False)
    ys = np.arange(len(FACTORS))
    for y, f in zip(ys, FACTORS):
        lo, hi = t.loc[f, "mean_lo"], t.loc[f, "mean_hi"]
        col = BLUE if v[f] == "Accepted" else GREY
        ax.plot([lo, hi], [y, y], color=LIGHTGREY, lw=2.5, zorder=2)
        ax.scatter(lo, y, s=70, fc="white", ec=INK2, lw=1.8, zorder=4)
        ax.scatter(hi, y, s=90, color=col, ec="white", lw=1.5, zorder=5)
        ax.text(1.62, y, f"+{hi - lo:.2f} °C   {'✓' if v[f] == 'Accepted' else '✗'}",
                va="center", fontsize=12, color=INK, fontweight="bold" if v[f] == "Accepted" else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{ROW_LABEL[f]}\n{short[f]}" for f in FACTORS], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0.85, 1.55)
    ax.set_xlabel("Average range error (°C), one value per day", fontsize=11.5)
    ax.text(1.62, -0.7, "Gap", fontsize=11, color=INK2, fontweight="bold", va="center")
    ax.scatter([], [], s=70, fc="white", ec=INK2, lw=1.8, label="Other days / forecasts")
    ax.scatter([], [], s=90, color=BLUE, label="Problem days (factor present)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.95, 1.06), ncol=2, frameon=False, fontsize=10.5,
              handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("Which factors make HKO's temperature-range forecast miss?", x=0.02, y=0.985,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    _save(fig, "PM3_1_problem_days")


def chart_problem_days_3(tests):
    """Slide 1 (final): H1-H3 only, large text so it reads on a slide."""
    rows = ["lead", "sudden", "spring"]
    t = tests.set_index("factor").loc[rows]
    # second line of each label: problem group in blue (matches the filled dot),
    # comparison group in grey (matches the hollow dot)
    labels = {"lead": ("H1  Lead time", "7 days", " vs 1 day ahead"),
              "sudden": ("H2  Sudden change", "Sudden change", " vs other days"),
              "spring": ("H3  Spring", "Spring", " vs other days")}
    fig = plt.figure(figsize=(7.0, 4.0))
    ax = fig.add_axes([0.38, 0.19, 0.40, 0.60])
    ax.grid(axis="y", visible=False)
    for y, f in enumerate(rows):
        lo, hi = t.loc[f, "mean_lo"], t.loc[f, "mean_hi"]
        ax.plot([lo, hi], [y, y], color=LIGHTGREY, lw=4, zorder=2)
        ax.scatter(lo, y, s=150, fc="white", ec=INK2, lw=2.5, zorder=4)
        ax.scatter(hi, y, s=180, color=BLUE, ec="white", lw=1.5, zorder=5)
        ax.text(lo, y + 0.3, f"{lo:.2f}", ha="center", va="center", fontsize=12, color=INK2)
        ax.text(hi, y + 0.3, f"{hi:.2f}", ha="center", va="center", fontsize=12, color=BLUE,
                fontweight="bold")
        ax.text(1.60, y, f"+{hi - lo:.2f} °C", va="center", fontsize=15, color=INK, fontweight="bold")
        name, blue_part, grey_part = labels[f]
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(-0.04, y - 0.05, name, transform=tr, ha="right", va="bottom", fontsize=13,
                color=INK, fontweight="bold")
        g = ax.text(-0.04, y + 0.02, grey_part, transform=tr, ha="right", va="top", fontsize=12.5,
                    color=INK2)
        ax.annotate(blue_part, xy=(0, 0), xycoords=g, ha="right", va="bottom", fontsize=12.5,
                    color=BLUE, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(0.9, 1.55)
    ax.set_xticks([1.0, 1.2, 1.4])
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("Average range error (°C)", fontsize=13)
    ax.text(1.60, -0.55, "Extra error", fontsize=12, color=INK2, fontweight="bold", va="center")
    ax.scatter([], [], s=120, fc="white", ec=INK2, lw=2.5, label="Other days")
    ax.scatter([], [], s=140, color=BLUE, label="Problem days")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.6, 1.02), ncol=2, frameon=False, fontsize=12.5,
              handletextpad=0.3, columnspacing=1.5)
    if t.p.max() < 0.001:
        fig.text(0.02, 0.025, "All 3 gaps: p < 0.001 (each day counted once)", fontsize=10.5,
                 color=INK2)
    fig.suptitle("Average error: problem days vs other days", x=0.02, y=0.975, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    _save(fig, "PM3_1_problem_days_H1-H3")


def chart_model_agreement_3(reg, imp):
    """Slide 2 (final): H1-H3 only. Each panel scaled to its strongest factor = 100%, so the
    three models' rankings can be compared directly; real values printed on each bar."""
    rows = ["lead", "sudden", "spring"]
    names = {"lead": "H1  Lead time", "sudden": "H2  Sudden change", "spring": "H3  Spring"}
    r, i = reg.set_index("factor").loc[rows], imp.set_index("factor").loc[rows]
    panels = [("Regression", "extra error", r.ols_effect_C, lambda v: f"+{v:.2f} °C"),
              ("Big-miss model", "chance of 2 °C+ miss", r.logit_odds_ratio - 1, lambda v: f"×{v + 1:.1f}"),
              ("Random Forest", "loss if hidden", i.rf_importance_C, lambda v: f"{v * 1000:.0f}")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.8), sharey=True, gridspec_kw=dict(wspace=0.30))
    fig.subplots_adjust(left=0.24, right=0.98, top=0.74, bottom=0.04)
    for ax, (ttl, sub, vals, fmt) in zip(axes, panels):
        rel = vals / vals.max() * 100
        ax.grid(False)
        for y, f in enumerate(rows):
            col = BLUE
            ax.barh(y, rel[f], 0.6, color=col, zorder=3)
            ax.text(rel[f] + 3, y, fmt(vals[f]), va="center", fontsize=11.5, color=INK, fontweight="bold")
        ax.set_xlim(0, 165)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(f"{ttl}\n", fontsize=12.5, color=INK, fontweight="bold", loc="left")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, linespacing=1.1)
    axes[0].set_yticks(range(3))
    axes[0].set_yticklabels([names[f] for f in rows], fontsize=12, color=INK)
    axes[0].invert_yaxis()
    fig.suptitle("Longer bar = matters more", x=0.02, y=0.975,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    _save(fig, "PM3_2_model_agreement_H1-H3")


ORANGE_ = "#D45A13"


def chart_model_agreement(reg, imp, acc):
    """Slide 2: the same factors scored by three different models, side by side."""
    v = _verdicts(acc)
    r, i = reg.set_index("factor").loc[FACTORS], imp.set_index("factor").loc[FACTORS]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.2), sharey=True,
                             gridspec_kw=dict(wspace=0.18, width_ratios=[1, 1, 1]))
    fig.subplots_adjust(left=0.27, right=0.98, top=0.78, bottom=0.15)
    ys = np.arange(len(FACTORS))
    panels = [
        (axes[0], r.ols_effect_C, r.ols_effect_lo, r.ols_effect_hi, 0, "Regression:\nextra error (°C)"),
        (axes[1], r.logit_odds_ratio, r.logit_or_lo, r.logit_or_hi, 1, "Big-miss model:\nodds of a ≥2 °C miss"),
        (axes[2], i.rf_importance_C, i.rf_importance_C - 2 * i.rf_importance_sd,
         i.rf_importance_C + 2 * i.rf_importance_sd, 0, "Random Forest:\nimportance, 2025"),
    ]
    for ax, mid, lo, hi, ref, title in panels:
        ax.grid(axis="y", visible=False)
        ax.axvline(ref, color=INK2, lw=1.1, zorder=1)
        for y, f in zip(ys, FACTORS):
            col = BLUE if v[f] == "Accepted" else GREY
            ax.plot([lo[f], hi[f]], [y, y], color=col, lw=2.2, alpha=0.55, zorder=2)
            ax.scatter(mid[f], y, s=60, color=col, ec="white", lw=1.2, zorder=3)
        ax.set_title(title, fontsize=10.5, color=INK, fontweight="bold", loc="left")
        ax.tick_params(axis="x", labelsize=10)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([ROW_LABEL[f] for f in FACTORS], fontsize=11)
    axes[0].invert_yaxis()
    fig.text(0.02, 0.05, "Dot = estimate, line = 95% range. Blue = accepted, grey = rejected or not confirmed. "
             "Line at 0 (or 1) = no effect.", fontsize=9.5, color=INK2)
    fig.suptitle("Do the models agree? Same factors, three models", x=0.02, y=0.975, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    _save(fig, "PM3_2_model_agreement")


def chart_acceptance(acc):
    """Slide 2: the accept / reject table as an image."""
    cols = ["group_test", "regression", "big_miss_model", "random_forest_2025", "same_direction_every_year"]
    heads = ["Hypothesis", "Group\ntest", "Regres-\nsion", "Big-miss\nmodel", "Random\nForest",
             "Same\nevery year", "Verdict"]
    rows = [[f"{a.hypothesis}  {a.factor}"] + ["✓" if getattr(a, c) else "✗" for c in cols] + [a.verdict]
            for a in acc.itertuples()]
    fig = plt.figure(figsize=(7.0, 3.3))
    ax = fig.add_axes([0.01, 0.03, 0.98, 0.80]); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=heads, cellLoc="center", bbox=[0, 0, 1, 1],
                  colWidths=[0.25, 0.1, 0.12, 0.1, 0.1, 0.12, 0.17])
    tb.auto_set_font_size(False); tb.set_fontsize(10.5)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor("#F0EFEC"); cell.set_text_props(fontweight="bold", color=INK, fontsize=9.5)
        else:
            accepted = acc.verdict.iloc[r - 1] == "Accepted"
            if c == 0:
                cell.set_text_props(ha="left", color=INK); cell.PAD = 0.04
            if c == len(heads) - 1:
                cell.set_text_props(fontweight="bold", color=BLUE if accepted else INK2)
            if 0 < c < len(heads) - 1:
                cell.set_text_props(color=BLUE if cell.get_text().get_text() == "✓" else GREY, fontsize=13)
    fig.suptitle("Accept or reject: each factor checked against 5 criteria", x=0.02, y=0.975,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    _save(fig, "PM3_3_acceptance_table")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, prep = load()
    tests = group_tests(d)
    ols, naive, logit = fit_ols(d), fit_ols(d, cluster=False), fit_logit(d)
    reg = regression_table(ols, logit, naive)
    steps, yearly = step_r2(d), per_year(d)
    perf, imp = random_forest(d)
    diag = diagnostics(d, naive)
    acc = acceptance(tests, reg, imp, yearly)

    for name, df in [("group_tests", tests), ("regression_effects", reg), ("r2_build_up", steps),
                     ("per_year", yearly), ("rf_importance", imp), ("acceptance", acc)]:
        df.round(5).to_csv(OUT / f"task1b_{name}.csv", index=False)
    chart_problem_days(tests, acc)
    chart_problem_days_3(tests)
    chart_model_agreement(reg, imp, acc)
    chart_model_agreement_3(reg, imp)
    chart_acceptance(acc)
    pd.DataFrame([{**prep, **perf, "ols_r2": ols.rsquared, "logit_pseudo_r2": logit.prsquared,
                   **{f"vif_{k}": v for k, v in diag["vif"].items()},
                   "max_abs_corr": diag["max_abs_corr"], "breusch_pagan_p": diag["breusch_pagan_p"],
                   "winsor_cap_C": diag["winsor_cap_C"]}]).T.to_csv(OUT / "task1b_summary.csv", header=["value"])

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("prep:", prep)
    print("\nA. group tests:\n", tests.round(4).to_string(index=False))
    print("\nB/C. regression + big-miss model (effects for the contrast in HYP):\n", reg.round(4).to_string(index=False))
    print(f"\nOLS R² {ols.rsquared:.3f} | logit pseudo-R² {logit.prsquared:.3f}")
    print("\nR² build-up:\n", steps.round(4).to_string(index=False))
    print("\nper year:\n", yearly.pivot(index="factor", columns="year", values="coef").round(3))
    print("per-year p:\n", yearly.pivot(index="factor", columns="year", values="p").round(4))
    print("\nD. random forest:", {k: round(v, 3) for k, v in perf.items()})
    print(imp.round(4).to_string(index=False))
    print("\ndiagnostics:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in diag.items()
                             if k not in ("winsor_coefs", "winsor_p")})
    print("winsorised coefs:", {k: round(v, 3) for k, v in diag["winsor_coefs"].items()},
          "p:", {k: round(v, 4) for k, v in diag["winsor_p"].items()})
    print("\nACCEPTANCE:\n", acc.to_string(index=False))
    return d, tests, reg, steps, yearly, perf, imp, diag, acc


if __name__ == "__main__":
    main()
