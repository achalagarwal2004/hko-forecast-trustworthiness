"""PM3 Pillar 2 - Take the Task 1 metrics apart.

(a) Error decomposition (Murphy 1988) of HKO's point forecast (band midpoint, km/h):
      MSE = (mean_f - mean_o)^2            bias          -> removable by shifting
          + (s_f - r * s_o)^2              scaling error -> removable by stretching
          + s_o^2 * (1 - r^2)              unexplained   -> left after any straight-line correction
    Shares of MSE per station. "Removable share" = bias + scaling.
(b) Metric sensitivity: does "HKO beats climatology?" depend on the scoring rule?
    Interval score alpha = 0.1 / 0.2 / 0.5 and MAE (midpoint vs climatological median),
    for raw and corrected HKO. Verdict per station: better / worse / not significant.
(c) Revision value: when HKO changes its forecast force between lead k+1 and lead k
    (same target day), does the band midpoint move towards the observed wind?
    Share of revisions toward the truth (ties excluded); upward vs downward revisions.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; TB = H / "tables"; RNG = np.random.default_rng(2026)
ORDER = ["TC", "GI", "WGL", "CCH", "SC", "HKA", "LFS", "SE", "SF", "KP", "SHA", "TKL", "JKB"]
x = pd.read_csv(TB / "p1_rows.csv.gz", parse_dates=["target_date"])
x["mid"] = (x.hko_lo + x.hko_hi) / 2; x["cor_mid"] = (x.cor_lo + x.cor_hi) / 2
K = {}

# (a) Murphy decomposition
dec = []
for st, g in x.groupby("station"):
    f, o = g.mid.values, g.obs_speed.values
    mse = np.mean((f - o) ** 2); sf, so = f.std(), o.std(); r = np.corrcoef(f, o)[0, 1]
    b2, sc, un = (f.mean() - o.mean()) ** 2, (sf - r * so) ** 2, so ** 2 * (1 - r ** 2)
    dec.append({"station": st, "exposure": g.exposure.iloc[0], "MSE": mse, "RMSE": np.sqrt(mse), "bias_kmh": f.mean() - o.mean(),
                "corr": r, "bias_share": 100 * b2 / mse, "scaling_share": 100 * sc / mse, "unexplained_share": 100 * un / mse,
                "check_sum": (b2 + sc + un) / mse, "RMSE_after_linear_fix": np.sqrt(un)})
dec = pd.DataFrame(dec).set_index("station").loc[ORDER].reset_index(); dec.to_csv(TB / "p2_error_decomposition.csv", index=False)
K["decomposition"] = dec[["station", "bias_share", "scaling_share", "unexplained_share", "RMSE", "RMSE_after_linear_fix"]].round(2).to_dict("records")

# (b) metric sensitivity
def ci(g, a, b):
    d = g.groupby("target_date")[[a, b]].sum(); n = len(d)
    W = RNG.multinomial(n, np.ones(n) / n, size=1000); t = W @ d.values; s = 1 - t[:, 0] / t[:, 1]
    return 1 - d[a].sum() / d[b].sum(), np.percentile(s, 2.5), np.percentile(s, 97.5)
x["mae_hko"] = (x.mid - x.obs_speed).abs(); x["mae_cor"] = (x.cor_mid - x.obs_speed).abs(); x["mae_clim"] = (x.clim_med - x.obs_speed).abs()
METRICS = {"IS a=0.1": "1", "IS a=0.2": "2", "IS a=0.5": "5", "MAE": None}
sens = []
for st, g in x.groupby("station"):
    for fc in ("hko", "cor"):
        for m, sfx in METRICS.items():
            a, b = (f"is_{fc}_{sfx}", f"is_clim_{sfx}") if sfx else (f"mae_{fc}", "mae_clim")
            v, lo, hi = ci(g, a, b)
            sens.append({"station": st, "forecast": fc, "metric": m, "skill_vs_clim": v, "lo": lo, "hi": hi,
                         "verdict": "better" if lo > 0 else ("worse" if hi < 0 else "n.s.")})
sens = pd.DataFrame(sens); sens.to_csv(TB / "p2_metric_sensitivity.csv", index=False)
vt = sens.pivot_table(index="station", columns=["forecast", "metric"], values="verdict", aggfunc="first").loc[ORDER]
vt.to_csv(TB / "p2_metric_verdicts.csv")
K["verdict_changes_raw"] = int((vt["hko"].nunique(axis=1) > 1).sum()); K["verdict_changes_cor"] = int((vt["cor"].nunique(axis=1) > 1).sum())

# (c) revision value
w = x[["station", "exposure", "target_date", "lead", "forecast_force_repr", "mid", "obs_speed", "hit_hko"]]
nxt = w.rename(columns={"forecast_force_repr": "f_prev", "mid": "mid_prev", "hit_hko": "hit_prev"})[["station", "target_date", "lead", "f_prev", "mid_prev", "hit_prev"]]
nxt["lead"] -= 1                                       # forecast made one day earlier (lead k+1) placed against lead k
rv = w.merge(nxt, on=["station", "target_date", "lead"])
rv = rv[rv.forecast_force_repr != rv.f_prev].copy()
rv["toward"] = (rv.mid - rv.obs_speed).abs() < (rv.mid_prev - rv.obs_speed).abs()
rv["away"] = (rv.mid - rv.obs_speed).abs() > (rv.mid_prev - rv.obs_speed).abs()
rv["direction"] = np.where(rv.forecast_force_repr > rv.f_prev, "up (windier)", "down (calmer)")
def share(g):
    d = g.groupby("target_date")[["toward", "away"]].sum(); n = len(d)
    W = RNG.multinomial(n, np.ones(n) / n, size=1000); s = (W @ d.toward.values) / (W @ (d.toward + d.away).values)
    return pd.Series({"revisions": int(len(g)), "toward_pct": 100 * d.toward.sum() / (d.toward.sum() + d.away.sum()),
                      "lo": 100 * np.percentile(s, 2.5), "hi": 100 * np.percentile(s, 97.5),
                      "hit_before": 100 * g.hit_prev.mean(), "hit_after": 100 * g.hit_hko.mean()})
rvs = rv.groupby("station").apply(share).loc[ORDER]; rvs.to_csv(TB / "p2_revision_value_by_station.csv")
rvd = rv.groupby(["exposure", "direction"]).apply(share); rvd.to_csv(TB / "p2_revision_value_by_direction.csv")
n_rev_dates = rv.drop_duplicates(["target_date", "lead"]).shape[0]
K["revisions_territory_wide"] = int(n_rev_dates)
K["revision_share_of_pairs_pct"] = float(100 * n_rev_dates / x.drop_duplicates(["target_date", "lead"]).query("lead<8").shape[0])
json.dump(K, open(H / "p2_key_numbers.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250)
print(dec.round(2).to_string()); print(vt.to_string()); print(rvs.round(1).to_string()); print(rvd.round(1).to_string())
print({k: v for k, v in K.items() if not isinstance(v, list)})
