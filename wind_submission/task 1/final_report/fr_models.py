"""Final report (wind): model comparison and tuning for Task 1(b), same design as the temperature section.
Outcome: miss distance (km/h outside HKO's band). Factors: the six PM3 factors (lead, sheltered, semi-open, strong forecast,
spring, northeast wind, 3+ revisions). 6-fold GroupKFold by calendar month on 2023-24; best settings refitted; tested once on 2025.
"""
import itertools, json, time, sys, os
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
x = pd.read_csv("../pm3/tables/p3_features.csv.gz", parse_dates=["target_date"])
r = pd.read_csv("../pm3/tables/p1_rows.csv.gz", parse_dates=["target_date"])[["station", "target_date", "lead", "hko_lo", "hko_hi"]]
x = x.merge(r, on=["station", "target_date", "lead"])
x["miss"] = np.where(x.obs_speed < x.hko_lo, x.hko_lo - x.obs_speed, np.where(x.obs_speed >= x.hko_hi, x.obs_speed - x.hko_hi, 0.0))
EXP, SHE = ["TC", "GI", "WGL", "CCH", "SC"], ["KP", "SHA", "TKL", "JKB"]
x["sheltered"] = x.station.isin(SHE).astype(int); x["semiopen"] = (~x.station.isin(EXP + SHE)).astype(int)
x["strong_fc"] = (x.force >= 4.5).astype(int); x["spring"] = x.target_date.dt.month.isin([3, 4]).astype(int); x["rev3"] = (x.revisions >= 3).astype(int)
F = ["lead", "sheltered", "semiopen", "strong_fc", "spring", "direction_NE", "rev3"]
tr, te = x[x.year < 2025].reset_index(drop=True), x[x.year == 2025].reset_index(drop=True)
grp = tr.target_date.dt.strftime("%Y-%m")
cv = list(GroupKFold(n_splits=6).split(tr, groups=grp))
mae = lambda y, p: float(np.mean(np.abs(y - p)))
r2 = lambda y, p: float(1 - np.mean((y - p) ** 2) / np.var(y))
def cvscore(make):
    return float(np.mean([mae(tr.miss.values[b], make().fit(tr.loc[a, F], tr.miss.values[a]).predict(tr.loc[b, F])) for a, b in cv]))
res = [] if PART != "b" else json.load(open("tables/_part_a.json"))
if PART != "b":
  med = np.median(tr.miss); res.append({"model": "Baseline (median miss)", "settings": "-", "cv_mae": np.nan, "test_mae": mae(te.miss, med), "test_r2": r2(te.miss.values, np.full(len(te), med))})
  lr = lambda: LinearRegression()
  m = lr().fit(tr[F], tr.miss); res.append({"model": "Linear regression", "settings": "-", "cv_mae": cvscore(lr), "test_mae": mae(te.miss, m.predict(te[F])), "test_r2": r2(te.miss.values, m.predict(te[F]))})
  pm3 = lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=50, n_jobs=-1, random_state=0)
  m = pm3().fit(tr[F], tr.miss); res.append({"model": "Random forest (PM3 settings)", "settings": "150 trees, min leaf 50", "cv_mae": cvscore(pm3), "test_mae": mae(te.miss, m.predict(te[F])), "test_r2": r2(te.miss.values, m.predict(te[F]))})
  best = None
  for d, l in itertools.product([3, 5, 8, None], [20, 50, 100]):
    mk = lambda d=d, l=l: RandomForestRegressor(n_estimators=60, max_depth=d, min_samples_leaf=l, n_jobs=-1, random_state=0)
    s = cvscore(mk); print("rf", d, l, round(s, 4), flush=True)
    if best is None or s < best[0]: best = (s, d, l)
  s, d, l = best; m = RandomForestRegressor(n_estimators=300, max_depth=d, min_samples_leaf=l, n_jobs=-1, random_state=0).fit(tr[F], tr.miss)
  res.append({"model": "Random forest (tuned)", "settings": f"depth {d or 'unlimited'}, min leaf {l}", "cv_mae": s, "test_mae": mae(te.miss, m.predict(te[F])), "test_r2": r2(te.miss.values, m.predict(te[F]))})
  json.dump(res, open("tables/_part_a.json", "w")); print("part a done", flush=True)
if PART == "a": sys.exit()
best = None
for lrt, dep, it, leaf in itertools.product([0.03, 0.1], [2, 3, None], [100, 300], [20, 50]):
    mk = lambda lrt=lrt, dep=dep, it=it, leaf=leaf: HistGradientBoostingRegressor(learning_rate=lrt, max_depth=dep, max_iter=it, min_samples_leaf=leaf, random_state=0)
    s = cvscore(mk); print("gb", lrt, dep, it, leaf, round(s, 4), flush=True)
    if best is None or s < best[0]: best = (s, lrt, dep, it, leaf)
s, lrt, dep, it, leaf = best; m = HistGradientBoostingRegressor(learning_rate=lrt, max_depth=dep, max_iter=it, min_samples_leaf=leaf, random_state=0).fit(tr[F], tr.miss)
res.append({"model": "Gradient boosting (tuned)", "settings": f"rate {lrt}, depth {dep or 'unlimited'}, {it} iterations, min leaf {leaf}", "cv_mae": s, "test_mae": mae(te.miss, m.predict(te[F])), "test_r2": r2(te.miss.values, m.predict(te[F]))})
# without the location factors: how much is explained by the other factors alone?
F2 = [c for c in F if c not in ("sheltered", "semiopen")]
m = LinearRegression().fit(tr[F2], tr.miss); res.append({"model": "Linear regression without location", "settings": "-", "cv_mae": np.nan, "test_mae": mae(te.miss, m.predict(te[F2])), "test_r2": r2(te.miss.values, m.predict(te[F2]))})
out = pd.DataFrame(res); out.to_csv("tables/t_model_comparison.csv", index=False)
print(out.round(4).to_string(index=False)); print("rows train/test", len(tr), len(te), "fold sd of linear CV:", round(float(np.std([mae(tr.miss.values[b], LinearRegression().fit(tr.loc[a, F], tr.miss.values[a]).predict(tr.loc[b, F])) for a, b in cv])), 3))
