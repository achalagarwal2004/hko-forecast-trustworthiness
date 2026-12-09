"""
Final report, Task 1(b) temperature: model tuning and experiments.
Builds on PM3 (task1b_factors.py), which used ONE fixed Random Forest. Here we

  E1  TUNE and COMPARE models that explain the size of the forecast error (|range error|, °C),
      using the PM3 factors (lead, sudden change, spring, sunshine surprise, rain, PSR):
        mean-only baseline · linear regression · Random Forest · gradient boosting
      Hyperparameters chosen by 6-fold cross-validation on 2023-24 with folds made of whole
      months (all forecasts for a day stay in the same fold, and neighbouring days mostly
      too, so the score is not inflated by near-duplicate rows). Final score on 2025 only.

  E2  "CAN WE WARN IN ADVANCE?"  Same models, but only with information available when the
      forecast is issued (lead, season, rain/PSR wording, forecast range, how much HKO revised
      the forecast since yesterday, and how much HKO, JMA and GFS disagree). Leads 1-7 on days
      with JMA and GFS forecasts. Scored on 2025 as (a) error regression and (b) big-miss
      (>= 2 °C) classification (ROC AUC), plus a simple "risk flag" check.

Run:  python3 final_model_experiments.py   ->  output/final/*.csv, figures/*.png
Does not change any earlier output.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task1b_factors as tf  # noqa: E402
import weather_eval as we  # noqa: E402

import task2_temperature as t2  # noqa: E402

OUT = we.OUTPUT_DIR / "final"
FIG = OUT / "figures"
SEED = 0

HINDSIGHT = tf.FACTORS  # PM3 factors (sudden change and sunshine surprise are only known afterwards)
FORECAST_TIME = ["lead", "spring", "month_sin", "month_cos", "rain_fc", "psr_level",
                 "forecast_range", "revision", "spread"]

REG_GRIDS = {
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
                      {"max_depth": [3, 5, 8, None], "min_samples_leaf": [5, 20, 50, 100],
                       "max_features": [0.5, 1.0]}),
    "Gradient boosting": (HistGradientBoostingRegressor(random_state=SEED, loss="absolute_error"),
                          {"learning_rate": [0.03, 0.1], "max_depth": [2, 3, None],
                           "max_iter": [100, 300], "min_samples_leaf": [20, 50]}),
}
CLF_GRIDS = {
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1,
                                             class_weight="balanced"),
                      {"max_depth": [3, 5, 8], "min_samples_leaf": [20, 50, 100]}),
    "Gradient boosting": (HistGradientBoostingClassifier(random_state=SEED),
                          {"learning_rate": [0.03, 0.1], "max_depth": [2, 3],
                           "max_iter": [100, 300], "min_samples_leaf": [20, 50]}),
}


# ----------------------------------------------------------------------------- data
def month_folds(train):
    """Group = calendar month of the target day, so a day's 9 forecasts share a fold."""
    return train.target_date.dt.to_period("M").astype(str).values


# 6-fold cross-validation with whole calendar months as groups. These are the folds that
# scikit-learn's GroupKFold (6 splits) made for the report. They are written out here because many
# months hold the same number of forecasts, and GroupKFold breaks such ties with numpy's default
# sort, whose order can differ between computers; fixing the folds gives the same results anywhere.
MONTH_FOLDS = {
    "hindsight": [
        ['2023-06', '2023-12', '2024-03', '2024-04'],
        ['2023-02', '2023-05', '2024-01', '2024-06'],
        ['2023-01', '2023-10', '2024-07', '2024-09'],
        ['2023-07', '2023-09', '2023-11', '2024-10'],
        ['2023-03', '2024-02', '2024-05', '2024-12'],
        ['2023-04', '2023-08', '2024-08', '2024-11'],
    ],
    "forecast-time": [
        ['2023-06', '2023-08', '2023-10', '2024-02'],
        ['2023-01', '2023-11', '2024-07', '2024-09'],
        ['2023-04', '2023-09', '2024-01', '2024-05'],
        ['2024-03', '2024-06', '2024-10', '2024-12'],
        ['2023-03', '2023-05', '2024-04', '2024-08'],
        ['2023-02', '2023-07', '2023-12', '2024-11'],
    ],
}


def month_cv(train, which):
    """(train, test) index pairs for the 6 month folds of `which` ('hindsight' or 'forecast-time')."""
    fold_of = {mon: k for k, months in enumerate(MONTH_FOLDS[which]) for mon in months}
    fold = np.array([fold_of[mon] for mon in month_folds(train)])
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(len(MONTH_FOLDS[which]))]


def load_forecast_time(d):
    """Add information known at issue time, for leads 1-7 on days JMA and GFS also cover."""
    m = t2.load()[["target_date", "lead_time_days", "jma_range", "gfs_range"]]
    x = d.merge(m, left_on=["target_date", "lead"], right_on=["target_date", "lead_time_days"])
    x["month_sin"] = np.sin(2 * np.pi * x.month / 12)
    x["month_cos"] = np.cos(2 * np.pi * x.month / 12)
    # revision: how much this morning's forecast for the day differs from yesterday morning's
    w = d.pivot_table(index="target_date", columns="lead", values="forecast_range")
    prev = {(t, L): w.at[t, L + 1] for t in w.index for L in range(0, 8) if not np.isnan(w.at[t, L + 1])}
    x["revision"] = [abs(r - prev[(t, L)]) if (t, L) in prev else np.nan
                     for t, L, r in zip(x.target_date, x.lead, x.forecast_range)]
    # disagreement between HKO, JMA and GFS. RAW: the models run cold, so the raw gap mostly
    # measures that known bias. CORRECTED: first remove each model's average offset from HKO for
    # that month and lead, learned on 2023-24 only (no 2025 information), then take the spread.
    x["spread_raw"] = x[["forecast_range", "jma_range", "gfs_range"]].std(axis=1)
    tr = x[x.year <= 2024]
    for mdl in ("jma", "gfs"):
        off = (tr[f"{mdl}_range"] - tr.forecast_range).groupby([tr.month, tr.lead]).mean()
        x[f"{mdl}_adj"] = x[f"{mdl}_range"] - [off[(a, b)] for a, b in zip(x.month, x.lead)]
    x["spread"] = x[["forecast_range", "jma_adj", "gfs_adj"]].std(axis=1)
    return x.dropna(subset=FORECAST_TIME + ["abs_err"]).copy()


# ----------------------------------------------------------------------------- E1 / E2 regression
def compare_regressors(d, feats, label):
    train, test = d[d.year <= 2024], d[d.year == 2025]
    Xtr, ytr, Xte, yte = train[feats], train.abs_err, test[feats], test.abs_err
    cv = month_cv(train, "forecast-time" if feats == FORECAST_TIME else "hindsight")
    rows, tuning, fitted = [], [], {}

    def score(name, model, cv_mae, params):
        p = model.predict(Xte)
        rows.append(dict(features=label, model=name, cv_mae_2023_24=cv_mae,
                         test_mae_2025=mean_absolute_error(yte, p), test_r2_2025=r2_score(yte, p),
                         best_params=params))
        fitted[name] = model

    base = np.full(len(yte), ytr.median())          # median minimises MAE
    rows.append(dict(features=label, model="Baseline (median error)", cv_mae_2023_24=np.nan,
                     test_mae_2025=mean_absolute_error(yte, base), test_r2_2025=r2_score(yte, base),
                     best_params=""))
    lin = make_pipeline(StandardScaler(), LinearRegression())
    cv_lin = -np.mean([mean_absolute_error(ytr.iloc[v], clone(lin).fit(Xtr.iloc[t], ytr.iloc[t]).predict(Xtr.iloc[v]))
                       for t, v in cv])
    score("Linear regression", lin.fit(Xtr, ytr), -cv_lin, "")
    if label == "hindsight (PM3 factors)":         # the untuned PM3 forest, for comparison
        pm3 = RandomForestRegressor(n_estimators=500, min_samples_leaf=20, random_state=SEED, n_jobs=-1)
        cv_pm3 = np.mean([mean_absolute_error(ytr.iloc[v], clone(pm3).fit(Xtr.iloc[t], ytr.iloc[t]).predict(Xtr.iloc[v]))
                          for t, v in cv])
        score("Random Forest (PM3 settings)", pm3.fit(Xtr, ytr), cv_pm3, "n_estimators=500, min_samples_leaf=20")
    for name, (est, grid) in REG_GRIDS.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).fit(Xtr, ytr)
        res = pd.DataFrame(gs.cv_results_)
        tuning.append(res.assign(features=label, model=name)[
            ["features", "model", "params", "mean_test_score", "std_test_score", "rank_test_score"]])
        score(f"{name} (tuned)", gs.best_estimator_, -gs.best_score_, str(gs.best_params_))
    return pd.DataFrame(rows), pd.concat(tuning), fitted, (Xte, yte)


# ----------------------------------------------------------------------------- E2 classification
def compare_classifiers(d, feats):
    train, test = d[d.year <= 2024], d[d.year == 2025]
    Xtr, ytr, Xte, yte = train[feats], train.big_miss, test[feats], test.big_miss
    cv = month_cv(train, "forecast-time")
    rows, probs = [], {}
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    probs["Logistic regression"] = lr.predict_proba(Xte)[:, 1]
    rows.append(dict(model="Logistic regression", best_params="", cv_auc=np.nan))
    for name, (est, grid) in CLF_GRIDS.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
        probs[f"{name} (tuned)"] = gs.predict_proba(Xte)[:, 1]
        rows.append(dict(model=f"{name} (tuned)", best_params=str(gs.best_params_), cv_auc=gs.best_score_))
    out = pd.DataFrame(rows)
    out["test_auc_2025"] = [roc_auc_score(yte, probs[m]) for m in out.model]
    # risk flag: flag the 20% of 2025 forecasts with the highest predicted risk
    best = out.loc[out.test_auc_2025.idxmax(), "model"]
    risk = pd.Series(probs[best], index=Xte.index)
    flag = risk >= risk.quantile(0.8)
    flag_tab = pd.DataFrame({
        "group": ["Flagged (top 20% risk)", "Not flagged", "All 2025 forecasts"],
        "forecasts": [flag.sum(), (~flag).sum(), len(flag)],
        "big_miss_rate_pct": [yte[flag].mean() * 100, yte[~flag].mean() * 100, yte.mean() * 100],
        "mean_abs_error_C": [test.abs_err[flag].mean(), test.abs_err[~flag].mean(), test.abs_err.mean()],
    })
    flag_tab["model"] = best
    # single-clue check: does model disagreement alone sort the forecasts?
    labs = ["Q1 (agree)", "Q2", "Q3", "Q4 (disagree)"]
    tabs = []
    for col, name in (("spread_raw", "raw models"), ("spread", "bias-corrected models")):
        q = pd.qcut(test[col], 4, labels=labs)
        t = test.groupby(q, observed=True).agg(forecasts=("abs_err", "size"), mean_abs_error_C=("abs_err", "mean"),
                                               big_miss_rate_pct=("big_miss", lambda s: s.mean() * 100)).reset_index()
        tabs.append(t.rename(columns={t.columns[0]: "disagreement_quartile"}).assign(version=name))
    dis_tab = pd.concat(tabs)
    half = pd.qcut(test.spread, 2, labels=["models agree (lower half)", "models disagree (upper half)"])
    by_lead = test.groupby(["lead", half], observed=True).abs_err.mean().unstack()
    by_lead.to_csv(OUT / "E2_disagreement_by_lead.csv", float_format="%.3f")
    rho = stats.spearmanr(test.spread, test.abs_err)
    pd.DataFrame([dict(clue="bias-corrected spread", spearman_rho=rho.statistic, p=rho.pvalue),
                  dict(clue="raw spread", spearman_rho=stats.spearmanr(test.spread_raw, test.abs_err).statistic,
                       p=stats.spearmanr(test.spread_raw, test.abs_err).pvalue)]).to_csv(
        OUT / "E2_disagreement_correlation.csv", index=False)
    return out, flag_tab, dis_tab


# ----------------------------------------------------------------------------- charts
BLUE, GREY, LIGHT, INK, INK2 = "#2563B8", "#8A939C", "#C9CED4", "#26323E", "#5B6670"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def chart_models(res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (lab, g) in zip(axes, res.groupby("features", sort=False)):
        g = g.reset_index(drop=True)
        cols = [LIGHT if "Baseline" in m else (BLUE if "tuned" in m else GREY) for m in g.model]
        ax.barh(range(len(g)), g.test_r2_2025 * 100, color=cols)
        for i, v in enumerate(g.test_r2_2025 * 100):
            ax.text(max(v, 0) + 0.3, i, f"{v:.1f}%", va="center", fontsize=10)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(g.model)
        ax.invert_yaxis()
        ax.set_xlabel("Share of error explained on 2025 (R², %)")
        ax.set_title(lab, loc="left", fontsize=11, fontweight="bold")
        ax.axvline(0, color=INK2, lw=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "F1_model_comparison.png", dpi=300, facecolor="white")
    plt.close(fig)


def chart_importance(imp, name):
    imp = imp.sort_values("importance_C")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(imp.label, imp.importance_C, xerr=imp.sd, color=BLUE, ecolor=INK2)
    ax.set_xlabel("Increase in 2025 error when the clue is shuffled (°C)")
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=300, facecolor="white")
    plt.close(fig)


def chart_disagreement(dis):
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(4)
    for off, (ver, col) in zip((-0.2, 0.2), (("raw models", LIGHT), ("bias-corrected models", BLUE))):
        g = dis[dis.version == ver]
        ax.bar(xs + off, g.mean_abs_error_C, 0.4, color=col, label=f"Disagreement using {ver}")
        for i, v in enumerate(g.mean_abs_error_C):
            ax.text(i + off, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(dis.disagreement_quartile.iloc[:4].astype(str))
    ax.set_ylim(0, 1.5)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlabel("How much HKO, JMA and GFS disagree (quarters of 2025 forecasts)")
    ax.set_ylabel("HKO average error (°C)")
    fig.tight_layout()
    fig.savefig(FIG / "F3_error_by_model_disagreement.png", dpi=300, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
LABELS = {"lead": "Days ahead", "spring": "Spring", "month_sin": "Month (sin)", "month_cos": "Month (cos)",
          "rain_fc": "Rain in forecast", "psr_level": "PSR level", "forecast_range": "Forecast range",
          "revision": "Revision since yesterday", "spread": "HKO/JMA/GFS disagreement", "sudden": "Sudden change", "sun_surprise": "Sunshine surprise"}


def importance(model, X, y, feats):
    pi = permutation_importance(model, X, y, scoring="neg_mean_absolute_error", n_repeats=20,
                                random_state=SEED, n_jobs=-1)
    return pd.DataFrame(dict(factor=feats, label=[LABELS.get(f, f) for f in feats],
                             importance_C=pi.importances_mean, sd=pi.importances_std))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d, _ = tf.load()

    r1, t1, fit1, (X1, y1) = compare_regressors(d, HINDSIGHT, "hindsight (PM3 factors)")
    x = load_forecast_time(d)
    r2, t2_, fit2, (X2, y2) = compare_regressors(x, FORECAST_TIME, "forecast-time only")
    res = pd.concat([r1, r2])
    res.to_csv(OUT / "E1_E2_model_comparison.csv", index=False, float_format="%.4f")
    pd.concat([t1, t2_]).to_csv(OUT / "E1_E2_tuning_grid.csv", index=False, float_format="%.4f")

    best1 = r1[r1.model.str.contains("tuned")].sort_values("test_mae_2025").model.iloc[0]
    best2 = r2[r2.model.str.contains("tuned")].sort_values("test_mae_2025").model.iloc[0]
    imp1 = importance(fit1[best1], X1, y1, HINDSIGHT).assign(model=best1)
    imp2 = importance(fit2[best2], X2, y2, FORECAST_TIME).assign(model=best2)
    pd.concat([imp1.assign(features="hindsight"), imp2.assign(features="forecast-time")]).to_csv(
        OUT / "E1_E2_importance.csv", index=False, float_format="%.4f")

    clf, flag, dis = compare_classifiers(x, FORECAST_TIME)
    clf.to_csv(OUT / "E2_big_miss_classifiers.csv", index=False, float_format="%.4f")
    flag.to_csv(OUT / "E2_risk_flag.csv", index=False, float_format="%.3f")
    dis.to_csv(OUT / "E2_error_by_disagreement.csv", index=False, float_format="%.3f")

    chart_models(res)
    chart_importance(imp1, "F2a_importance_hindsight.png")
    chart_importance(imp2, "F2b_importance_forecast_time.png")
    chart_disagreement(dis)

    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    print("rows: hindsight", len(d), "| forecast-time", len(x))
    print(res.round(4).to_string(index=False))
    print(imp1.round(4).to_string(index=False)); print(imp2.round(4).to_string(index=False))
    print(clf.round(4).to_string(index=False)); print(flag.round(3).to_string(index=False))
    print(dis.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
