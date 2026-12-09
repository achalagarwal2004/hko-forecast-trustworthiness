"""H1 test: is the gap between HKO's wind forecast and each station a STABLE,
CORRECTABLE offset?

Design (out-of-sample, split by time):
  train = target dates 2023-01-01 .. 2024-12-31
  test  = target dates 2025-01-01 .. 2026-01-09   (never seen during fitting)
  leads 1-8 (balanced panel), gale days already removed upstream.

Three 80% bands are scored on the TEST set at every station:
  HKO        - HKO's own km/h band from the forecast text (unchanged)
  Climatology- station's 10th-90th percentile for that calendar month, from all
               observations BEFORE 2025 (ignores the forecast)
  Corrected  - per-station quantile regression (q = 0.10 and 0.90) of observed
               speed on HKO forecast force + season + lead, fitted on train only

Score = Winkler interval score (alpha = 0.2; lower is better) =
        width + (2/alpha) * distance outside the band. Coverage and width are
        reported raw as well.
Skill vs X = 1 - IS_corrected / IS_X. 95% CIs by bootstrapping TEST DATES
(1,000 reps) - a date is the unit, because all stations/leads share a day's weather.
Stability = the force coefficient of the median (q=0.5) fit on 2023 alone vs 2024 alone.

Pass rule (fixed before running): corrected beats BOTH HKO and climatology with a
CI excluding 0 at >= 10 of 13 stations, and 2023/2024 slopes agree.
"""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
H = Path(__file__).resolve().parent
B = H.parent
ALPHA = 0.2
RNG = np.random.default_rng(2026)

x = pd.read_csv(H / "tables/multistation_scored.csv.gz", parse_dates=["target_date"])
x = x[x.lead_time_days.between(1, 8)].dropna(subset=["obs_speed"]).copy()
x["season"] = pd.Categorical(x.season, ["Spring", "Summer", "Autumn", "Winter"])
train = x[x.target_date < "2025-01-01"].copy()
test = x[x.target_date >= "2025-01-01"].copy()
assert train.target_date.max() < test.target_date.min()            # no overlap

# ---- climatology from the raw record, strictly before 2025
raw = pd.read_csv(B / "data/raw/actuals_multistation/hko_wind_13stations_daily.csv")
raw = raw[raw["var"] == "WSPD"].copy()
raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
raw["date"] = pd.to_datetime(dict(year=raw.year, month=raw.month, day=raw.day))
raw = raw[(raw.date < "2025-01-01")].dropna(subset=["value"])
clim = (raw.groupby(["station", "month"]).value
        .quantile([.1, .9]).unstack().rename(columns={.1: "clim_lo", .9: "clim_hi"}).reset_index())
clim_years = raw.groupby("station").date.agg(["min", "max"])
test = test.merge(clim, on=["station", "month"], how="left")

# ---- corrected band: per-station quantile regression on TRAIN only
F = "obs_speed ~ forecast_force_repr + C(season) + lead_time_days"
coefs, parts = [], []
for s, tr in train.groupby("station"):
    te = test[test.station == s].copy()
    fits = {q: smf.quantreg(F, tr).fit(q=q, max_iter=5000) for q in (.1, .5, .9)}
    te["cor_lo"] = fits[.1].predict(te)
    te["cor_hi"] = fits[.9].predict(te)
    te["cor_mid"] = fits[.5].predict(te)
    lo, hi = te[["cor_lo", "cor_hi"]].min(axis=1).clip(lower=0), te[["cor_lo", "cor_hi"]].max(axis=1)
    te["cor_lo"], te["cor_hi"] = lo, hi                               # guard against crossing
    parts.append(te)
    # stability: median fit per year
    row = {"station": s}
    for yr in (2023, 2024):
        f = smf.quantreg(F, tr[tr.target_date.dt.year == yr]).fit(q=.5, max_iter=5000)
        row[f"slope_{yr}"] = f.params["forecast_force_repr"]
        row[f"slope_{yr}_lo"], row[f"slope_{yr}_hi"] = f.conf_int().loc["forecast_force_repr"]
    row["slope_2023_24"] = fits[.5].params["forecast_force_repr"]
    coefs.append(row)
t = pd.concat(parts)
stab = pd.DataFrame(coefs)
stab["ci_overlap"] = (stab.slope_2023_lo <= stab.slope_2024_hi) & (stab.slope_2024_lo <= stab.slope_2023_hi)

def interval_score(lo, hi, y):
    return (hi - lo) + (2 / ALPHA) * (lo - y).clip(lower=0) + (2 / ALPHA) * (y - hi).clip(lower=0)

y = t.obs_speed
for k, lo, hi in [("hko", t.expected_speed_min_kmh, t.expected_speed_max_kmh),
                  ("clim", t.clim_lo, t.clim_hi), ("cor", t.cor_lo, t.cor_hi)]:
    t[f"{k}_is"] = interval_score(lo, hi, y)
    t[f"{k}_hit"] = ((y >= lo) & (y < hi)).astype(float)
    t[f"{k}_width"] = hi - lo
t.to_csv(H / "tables/h1_test_rows.csv.gz", index=False, compression="gzip")

# ---- per-station summary + date-block bootstrap of skill
STN_ORDER = ["TC", "GI", "WGL", "CCH", "SC", "HKA", "LFS", "SE", "SF", "KP", "SHA", "TKL", "JKB"]
rows = []
for s in STN_ORDER:
    g = t[t.station == s]
    d = g.groupby("target_date")[["hko_is", "clim_is", "cor_is"]].agg(["sum"]).droplevel(1, axis=1)
    n = g.groupby("target_date").size().values
    S = d.values; ND = len(d)
    W = RNG.multinomial(ND, np.ones(ND) / ND, size=1000)          # bootstrap weights over dates
    tot = W @ S; cnt = W @ n
    m = tot / cnt[:, None]
    sk_h = 1 - m[:, 2] / m[:, 0]; sk_c = 1 - m[:, 2] / m[:, 1]
    r = {"station": s, "exposure": g.exposure.iloc[0], "n_rows": len(g), "n_dates": ND}
    for k in ("hko", "clim", "cor"):
        r[f"{k}_hit_pct"] = g[f"{k}_hit"].mean() * 100
        r[f"{k}_width"] = g[f"{k}_width"].mean()
        r[f"{k}_is"] = g[f"{k}_is"].mean()
    r["skill_vs_hko"] = 1 - r["cor_is"] / r["hko_is"]
    r["skill_vs_hko_lo"], r["skill_vs_hko_hi"] = np.percentile(sk_h, [2.5, 97.5])
    r["skill_vs_clim"] = 1 - r["cor_is"] / r["clim_is"]
    r["skill_vs_clim_lo"], r["skill_vs_clim_hi"] = np.percentile(sk_c, [2.5, 97.5])
    r["mae_cor_median"] = (g.obs_speed - g.cor_mid).abs().mean()
    rows.append(r)
R = pd.DataFrame(rows).merge(stab, on="station")
R.to_csv(H / "tables/t16_h1_station_scores.csv", index=False)

beats_hko = int((R.skill_vs_hko_lo > 0).sum()); beats_clim = int((R.skill_vs_clim_lo > 0).sum())
stable = int(R.ci_overlap.sum())
verdict = ("SUPPORTED" if beats_hko >= 10 and beats_clim >= 10 and stable >= 10 else
           "PARTLY SUPPORTED" if beats_hko >= 10 else "NOT SUPPORTED")
# ranking still holds out of sample (does the forecast carry information?)
rho_test = {s: round(float(t[t.station == s][["forecast_force_repr", "obs_speed"]].corr("spearman").iloc[0, 1]), 3) for s in STN_ORDER}
K = {"train_dates": [str(train.target_date.min().date()), str(train.target_date.max().date())],
     "test_dates": [str(test.target_date.min().date()), str(test.target_date.max().date())],
     "n_train_rows": int(len(train)), "n_test_rows": int(len(t)), "n_test_dates": int(t.target_date.nunique()),
     "climatology_years": {s: [str(a.date()), str(b.date())] for s, (a, b) in clim_years.iterrows()},
     "stations_beating_hko": beats_hko, "stations_beating_climatology": beats_clim,
     "stations_stable_slope": stable, "verdict": verdict,
     "overall_hit_pct": {k: round(t[f"{k}_hit"].mean() * 100, 1) for k in ("hko", "clim", "cor")},
     "overall_width": {k: round(t[f"{k}_width"].mean(), 1) for k in ("hko", "clim", "cor")},
     "overall_is": {k: round(t[f"{k}_is"].mean(), 1) for k in ("hko", "clim", "cor")},
     "rho_test_2025": rho_test}
(H / "h1_key_numbers.json").write_text(json.dumps(K, indent=1))
pd.set_option("display.width", 250)
print(R[["station", "hko_hit_pct", "hko_width", "hko_is", "clim_hit_pct", "clim_width", "clim_is",
         "cor_hit_pct", "cor_width", "cor_is", "skill_vs_hko", "skill_vs_hko_lo", "skill_vs_clim",
         "skill_vs_clim_lo", "skill_vs_clim_hi"]].round(2).to_string(index=False))
print(R[["station", "slope_2023", "slope_2023_lo", "slope_2023_hi", "slope_2024", "slope_2024_lo", "slope_2024_hi", "ci_overlap"]].round(2).to_string(index=False))
print(json.dumps(K, indent=1))

# ---- robustness: (a) does the 2023-vs-2024 slope drift matter in practice?
#      fit on ONE training year only and score the same 2025 test set.
#      (b) the headline at lead 1 only.
rob = []
for s in STN_ORDER:
    te = t[t.station == s]
    r = {"station": s, "cor_is_2023_24": te.cor_is.mean()}
    for yr in (2023, 2024):
        tr = train[(train.station == s) & (train.target_date.dt.year == yr)]
        lo_ = smf.quantreg(F, tr).fit(q=.1, max_iter=5000).predict(te)
        hi_ = smf.quantreg(F, tr).fit(q=.9, max_iter=5000).predict(te)
        lo2, hi2 = np.minimum(lo_, hi_).clip(lower=0), np.maximum(lo_, hi_)
        r[f"cor_is_{yr}_only"] = interval_score(lo2, hi2, te.obs_speed).mean()
    r["clim_is"] = te.clim_is.mean(); r["hko_is"] = te.hko_is.mean()
    l1 = te[te.lead_time_days == 1]
    r["lead1_hko_hit"] = l1.hko_hit.mean() * 100; r["lead1_cor_hit"] = l1.cor_hit.mean() * 100
    r["lead1_hko_width"] = l1.hko_width.mean(); r["lead1_cor_width"] = l1.cor_width.mean()
    rob.append(r)
RB = pd.DataFrame(rob)
RB["either_year_beats_clim"] = (RB[["cor_is_2023_only", "cor_is_2024_only"]].max(axis=1) < RB.clim_is)
RB.to_csv(H / "tables/t17_h1_robustness.csv", index=False)
print(RB.round(2).to_string(index=False))
K["single_year_models_beat_climatology"] = int(RB.either_year_beats_clim.sum())
K["lead1_hit_pct"] = {"hko": round(t[t.lead_time_days == 1].hko_hit.mean() * 100, 1),
                      "cor": round(t[t.lead_time_days == 1].cor_hit.mean() * 100, 1)}
(H / "h1_key_numbers.json").write_text(json.dumps(K, indent=1))
