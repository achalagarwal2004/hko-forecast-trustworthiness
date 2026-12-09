"""Why does the season effect flip between Waglan and the Airport? (PM2 surprise 2)
Run after eda_pm2.py. Writes tables/t14_*.csv, t15_*.csv and prints the tests."""
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
H = Path(__file__).resolve().parent
x = pd.read_csv(H / "tables/multistation_scored.csv.gz", parse_dates=["target_date"])
S = ["WGL", "GI", "CCH", "SC", "HKA", "LFS", "KP"]
# 1. forecast band vs observed wind, by month (forecasts 1-3 days ahead)
n = x[x.lead_time_days.between(1, 3)]
band = n[n.station == "WGL"].groupby("month").agg(forecast_force=("forecast_force_repr", "mean"),
        band_lo=("expected_speed_min_kmh", "mean"), band_hi=("expected_speed_max_kmh", "mean"))
obs = n.drop_duplicates(["station", "target_date"]).pivot_table(index="month", columns="station", values="obs_speed")[S]
t14 = pd.concat([band, obs.add_prefix("obs_"), obs.div(obs.WGL, axis=0).drop(columns="WGL").add_prefix("ratio_to_WGL_")], axis=1).round(2)
t14.to_csv(H / "tables/t14_monthly_band_vs_station_wind.csv"); print(t14.to_string())
# 2. Airport / Waglan wind ratio by Waglan's prevailing direction and season
d = x.drop_duplicates(["station", "target_date"]).pivot_table(index="target_date", columns="station", values=["obs_speed", "obs_dir"])
df = pd.DataFrame({"WGL": d["obs_speed"]["WGL"], "HKA": d["obs_speed"]["HKA"],
                   "sector": ((d["obs_dir"]["WGL"] + 22.5) % 360 // 45).map(dict(enumerate("N NE E SE S SW W NW".split())))}).dropna()
df["season"] = df.index.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
df["ratio"] = df.HKA / df.WGL
t15 = df.pivot_table(index="sector", columns="season", values="ratio", aggfunc="median").round(2)
t15n = df.pivot_table(index="sector", columns="season", values="ratio", aggfunc="size")
t15.join(t15n, rsuffix="_n_days").to_csv(H / "tables/t15_airport_waglan_ratio_by_direction.csv")
print(t15.to_string()); print(t15n.to_string())
# 3. formal tests (leads 1-8): likelihood-ratio test for season x exposure, and a
#    date-block-bootstrap difference-in-differences (winter - spring, WGL vs HKA)
p = x[x.lead_time_days.between(1, 8)]
f0 = "hit ~ C(exposure) + C(season) + lead_time_days + forecast_force_repr + has_change + has_exposed_caveat"
m0 = smf.logit(f0, data=p).fit(disp=0); m1 = smf.logit(f0 + " + C(exposure):C(season)", data=p).fit(disp=0)
lr = 2 * (m1.llf - m0.llf); k = m1.df_model - m0.df_model
print(f"LR test season x exposure: chi2 = {lr:.1f}, df = {k:.0f}, p = {stats.chi2.sf(lr, k):.1e}")
y = p[p.station.isin(["WGL", "HKA"]) & p.season.isin(["Winter", "Spring"])]
def did(z):
    t = z.groupby(["station", "season"]).hit.mean()
    return (t["WGL", "Winter"] - t["WGL", "Spring"]) - (t["HKA", "Winter"] - t["HKA", "Spring"])
groups = {k: v for k, v in y.groupby("target_date")}; dates = list(groups); rng = np.random.default_rng(1)
bs = [did(pd.concat([groups[dates[i]] for i in rng.integers(0, len(dates), len(dates))])) for _ in range(1000)]
print(f"Difference-in-differences = {did(y)*100:.1f} pp, 95% CI {np.percentile(bs, 2.5)*100:.1f} to {np.percentile(bs, 97.5)*100:.1f}")
print(y.groupby(["station", "season"]).hit.mean().mul(100).round(1).to_string())
