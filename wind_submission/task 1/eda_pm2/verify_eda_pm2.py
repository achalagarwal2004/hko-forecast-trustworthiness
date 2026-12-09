"""Independent re-check of the PM2 EDA numbers.
Uses only the csv module + math (no pandas, no pipeline code): re-reads the raw
13-station download and the Task-1 main table, re-types HKO's rule for a hit,
re-implements Spearman's rank correlation, and compares with key_numbers.json."""
import csv, gzip, json, math
from collections import defaultdict
from pathlib import Path
B = Path(__file__).resolve().parent.parent
K = json.loads((B / "eda_pm2/key_numbers.json").read_text())
obs = {}
with open(B / "data/raw/actuals_multistation/hko_wind_13stations_daily.csv") as f:
    for r in csv.DictReader(f):
        if r["var"] != "WSPD": continue
        try: v = float(r["value"])
        except ValueError: continue
        obs[(r["station"], f"{int(r['year']):04d}-{int(r['month']):02d}-{int(r['day']):02d}")] = v
fc = {}
with open(B / "data/wind_forecast_actual.csv") as f:
    for r in csv.DictReader(f):
        if r["station"] != "WGL" or r["is_gale_or_above"] == "True": continue
        fc[(r["target_date"], int(r["lead_time_days"]))] = (float(r["expected_speed_min_kmh"]), float(r["expected_speed_max_kmh"]), float(r["forecast_force_repr"]), r["has_exposed_caveat"] == "True", r["exposed_force_max"], int(r["forecast_force_min"]), int(r["forecast_force_max"]))
stations = list(K["hit_range_by_station"])
def ranks(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and a[o[j + 1]] == a[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r
def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
ok = True
def check(name, mine, theirs, tol):
    global ok
    good = abs(mine - theirs) <= tol; ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name:38s} recomputed {mine:8.3f}  reported {theirs:8.3f}")
for s in stations:
    hits = n = 0; fx, oy = [], []
    for (d, L), (lo, hi, rep, *_ ) in fc.items():
        if not 1 <= L <= 8 or (s, d) not in obs: continue
        y = obs[(s, d)]; n += 1; hits += lo <= y < hi; fx.append(rep); oy.append(y)
    check(f"hit% leads1-8 {s}", 100 * hits / n, K["hit_range_by_station"][s], .05)
    check(f"spearman rho {s}", pearson(ranks(fx), ranks(oy)), K["rho_by_station"][s], .002)
# offshore caveat widening at WGL
BF = {0:(0,1),1:(2,6),2:(7,12),3:(13,19),4:(20,30),5:(31,40),6:(41,51),7:(52,62),8:(63,75),9:(76,87),10:(88,103),11:(104,117)}
g = w = n = 0
for (d, L), (lo, hi, rep, cav, exf, fmin, fmax) in fc.items():
    if not (1 <= L <= 8 and cav and ("WGL", d) in obs): continue
    y = obs[("WGL", d)]; top = max(fmax, int(float(exf)) if exf else 0)
    n += 1; g += lo <= y < hi; w += lo <= y < BF[top][1] + .5
check("WGL caveat: general band hit%", 100 * g / n, K["offshore_caveat"]["WGL"]["hit_general"], .05)
check("WGL caveat: with offshore force hit%", 100 * w / n, K["offshore_caveat"]["WGL"]["hit_with_offshore"], .05)
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
