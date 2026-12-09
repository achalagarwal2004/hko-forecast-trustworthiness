"""Same as pm3/g6_checks.py, but spring = March-April (the season split used in the group report)."""
"""PM3 wind, group format (same 5 checks as temperature and rainfall).

Outcome: miss distance = km/h the observed daily mean wind falls outside HKO's band (0 if inside).
Big miss = miss of 10 km/h or more (about one Beaufort force).
Hypotheses (problem condition vs other):
  H1 Lead time      forecasts made 7 days ahead vs 1 day ahead
  H2 Sheltered site sheltered stations (KP, SHA, TKL, JKB) vs exposed (TC, GI, WGL, CCH, SC)
  H3 Strong forecast HKO forecasts force 5 or above (e.g. "force 4 to 5") vs force 4 or below
Also tested: typhoon day, strong monsoon day, spring, northeast wind, 3+ revisions.
5 checks (accepted if >= 4 pass):
  1 Group test: problem vs other days, each day counted once (daily averages), 95% bootstrap CI > 0
  2 Regression: OLS of miss on all factors, SEs clustered by date, coefficient > 0, p < 0.05
  3 Big-miss model: logistic regression of big miss on all factors (clustered), odds ratio > 1, p < 0.05
  4 Random forest: trained 2023-24, tested 2025; error rises when the factor is hidden (95% CI > 0)
  5 Same direction in 2023, 2024 and 2025 (regression fitted per year)
"""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf, statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
warnings.filterwarnings("ignore")
H = Path(__file__).resolve().parent; TB = H.parent / "pm3" / "tables"; OUT = H / "tables"; RNG = np.random.default_rng(2026)
x = pd.read_csv(TB / "p3_features.csv.gz", parse_dates=["target_date"])
r = pd.read_csv(TB / "p1_rows.csv.gz", parse_dates=["target_date"])[["station", "target_date", "lead", "hko_lo", "hko_hi"]]
x = x.merge(r, on=["station", "target_date", "lead"])
x["miss"] = np.where(x.obs_speed < x.hko_lo, x.hko_lo - x.obs_speed, np.where(x.obs_speed >= x.hko_hi, x.obs_speed - x.hko_hi, 0.0))
x["big"] = (x.miss >= 10).astype(int)
EXP, SHE = ["TC", "GI", "WGL", "CCH", "SC"], ["KP", "SHA", "TKL", "JKB"]
x["sheltered"] = x.station.isin(SHE).astype(int); x["semiopen"] = (~x.station.isin(EXP + SHE)).astype(int)
x["strong_fc"] = (x.force >= 4.5).astype(int); x["spring"] = x.target_date.dt.month.isin([3, 4]).astype(int)   # group season split: spring = Mar-Apr
x["rev3"] = (x.revisions >= 3).astype(int); x["yr"] = x.year.astype(int)
RHS = "lead + sheltered + semiopen + strong_fc + spring + direction_NE + rev3"   # 6 factors (typhoon/monsoon tested separately: no extra effect)
FAC = {"H1 Lead time": ("lead", "lead"), "H2 Sheltered site": ("sheltered", "sheltered"), "H3 Strong forecast": ("strong_fc", "strong_fc"),
       "Spring": ("spring", "spring"),
       "Northeast wind": ("direction_NE", "direction_NE"), "3+ revisions": ("rev3", "rev3")}
cl = lambda d: {"groups": d.target_date.factorize()[0]}
ols = smf.ols(f"miss ~ {RHS}", x).fit(cov_type="cluster", cov_kwds=cl(x))
lgt = smf.glm(f"big ~ {RHS}", x, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds=cl(x))
peryear = {y: smf.ols(f"miss ~ {RHS}", x[x.yr == y]).fit().params for y in (2023, 2024, 2025)}

def group_test(name, col):
    if col == "lead":
        a, b = x[x.lead == 7], x[x.lead == 1]
    elif col == "sheltered":
        a, b = x[x.sheltered == 1], x[x.station.isin(EXP)]
    else:
        a, b = x[x[col] == 1], x[x[col] == 0]
    da, db = a.groupby("target_date").miss.mean(), b.groupby("target_date").miss.mean()   # each day counted once
    ma, mb = da.mean(), db.mean()
    bs = [RNG.choice(da.values, len(da)).mean() - RNG.choice(db.values, len(db)).mean() for _ in range(2000)]
    return mb, ma, ma - mb, np.percentile(bs, [2.5, 97.5])

# gradient boosting: hide one factor (permute it in 2025), measure rise in error; CI by resampling 2025 days
tr, te = x[x.yr < 2025], x[x.yr == 2025]
FEATS = ["lead", "sheltered", "semiopen", "strong_fc", "spring", "direction_NE", "rev3"]
gb = RandomForestRegressor(n_estimators=150, min_samples_leaf=50, n_jobs=-1, random_state=0).fit(tr[FEATS], tr.miss)   # random forest (same as temperature/rainfall)
base = np.abs(te.miss.values - gb.predict(te[FEATS]))
r2_tr = 1 - np.mean((tr.miss - gb.predict(tr[FEATS])) ** 2) / tr.miss.var(); r2_te = 1 - np.mean((te.miss - gb.predict(te[FEATS])) ** 2) / te.miss.var()
dates = te.target_date.values
def hidden(col):
    t = te[FEATS].copy(); t[col] = RNG.permutation(t[col].values)
    e = np.abs(te.miss.values - gb.predict(t))
    d = pd.DataFrame({"t": dates, "b": base, "e": e}).groupby("t").sum(); n = len(d)
    W = RNG.multinomial(n, np.ones(n) / n, size=1000); imp = 100 * ((W @ d.e.values) / (W @ d.b.values) - 1)
    return 100 * (d.e.sum() / d.b.sum() - 1), np.percentile(imp, 2.5)

rows = []
for name, (col, term) in FAC.items():
    other, prob, gap, ci = group_test(name, col)
    c, p = ols.params[term], ols.pvalues[term]; o, po = np.exp(lgt.params[term]), lgt.pvalues[term]
    imp, implo = hidden(col)
    same = all(peryear[y][term] > 0 for y in peryear)
    scale = 6 if col == "lead" else 1                    # lead: report 7 vs 1 day ahead
    checks = [ci[0] > 0, (c > 0) and (p < .05), (o > 1) and (po < .05), implo > 0, same]
    rows.append({"factor": name, "other_days": other, "problem_days": prob, "group_gap_kmh": gap, "group_ci_lo": ci[0], "group_ci_hi": ci[1],
                 "reg_extra_kmh": c * scale, "reg_p": p, "bigmiss_odds": o ** scale, "bigmiss_p": po, "gbm_loss_if_hidden_pct": imp, "gbm_ci_lo": implo,
                 "same_dir_2023_24_25": same, "checks_passed": int(sum(checks)), "verdict": "Accepted" if sum(checks) >= 4 else ("Rejected" if sum(checks) <= 1 else "Not confirmed"),
                 **{f"chk{i+1}": bool(v) for i, v in enumerate(checks)}})
g = pd.DataFrame(rows); g.to_csv(OUT / "t_factor_checks_spring_marapr.csv", index=False)
json.dump({"ols_r2": ols.rsquared, "gbm_r2_train": r2_tr, "gbm_r2_test": r2_te, "n_rows": len(x), "n_days": int(x.target_date.nunique()),
           "big_miss_rate": float(x.big.mean())}, open(OUT / "t_factor_summary_spring_marapr.json", "w"), indent=1)
pd.set_option("display.width", 250); print(g.drop(columns=[c for c in g if c.startswith("chk")]).round(3).to_string())
print(json.load(open(OUT / "t_factor_summary_spring_marapr.json")))
