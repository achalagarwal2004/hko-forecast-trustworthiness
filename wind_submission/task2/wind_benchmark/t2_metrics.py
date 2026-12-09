"""Task 2 (wind) step 3: apply the benchmark to HKO, JMA and GFS.

Benchmark criteria (each answers a different question about a wind forecast):
  C1 As-issued accuracy    raw band hit rate, width, interval score (what a reader gets)
  C2 Information content   station-calibrated interval score (fair: same correction for all)
  C3 Added information     does adding a model to HKO improve the calibrated score?
  C4 Ranking               Spearman rho forecast vs observed; AUC for station-relative windy days
  C5 Stability             lead-k vs lead-1 rank consistency; normalised revision size
  C6 Typhoon behaviour     calibrated score on typhoon days; +/-1 day shift test for timing errors
  C7 Direction             circular absolute error at exposed stations
Uncertainty: date-clustered bootstrap (2,000 resamples of whole target dates).
Window: matched rows, target dates 2024-25, leads 1-7, all 13 stations.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
H = Path(__file__).resolve().parent; TB = H / "tables"
RNG = np.random.default_rng(2026); B = 2000; ALPHA = .2
ORDER = ["TC", "GI", "WGL", "CCH", "SC", "HKA", "LFS", "SE", "SF", "KP", "SHA", "TKL", "JKB"]
c = pd.read_csv(TB / "benchmark_calibrated_rows.csv.gz", parse_dates=["target_date"])
c["station"] = pd.Categorical(c.station, ORDER, ordered=True)
y = c.obs_speed
KEY = {}

def iscore(lo, hi, y):
    return (hi - lo) + (2 / ALPHA) * (lo - y).clip(lower=0) + (2 / ALPHA) * (y - hi).clip(lower=0)
def add(prefix, lo, hi):
    c[f"{prefix}_is"] = iscore(lo, hi, y)
    c[f"{prefix}_hit"] = np.where(lo.notna(), ((y >= lo) & (y < hi)).astype(float), np.nan)
    c[f"{prefix}_w"] = hi - lo

# raw bands (as issued / as a reader would convert a km/h number to a Beaufort force)
for s in ("hko", "jma", "gfs"):
    add(f"raw_{s}", c[f"{s}_lo"], c[f"{s}_hi"])
CAL = ["hko", "jma", "gfs", "hko_jma", "hko_gfs", "jma_lag", "gfs_lag", "clim"]
for s in CAL:
    add(f"cal_{s}", c[f"{s}_clo"], c[f"{s}_chi"])

def boot_mean_ratio(df, num, den):
    """CI for 1 - mean(num)/mean(den), resampling whole target dates."""
    d = df.dropna(subset=[num, den]).groupby("target_date")[[num, den]].sum(); n = len(d)
    W = RNG.multinomial(n, np.ones(n) / n, size=B); t = W @ d.values
    sk = 1 - t[:, 0] / t[:, 1]
    return 1 - d[num].sum() / d[den].sum(), *np.percentile(sk, [2.5, 97.5])
def boot_diff(df, a, b):
    """CI for mean(a) - mean(b)."""
    d = df.groupby("target_date").agg(sa=(a, "sum"), sb=(b, "sum"), n=(a, "size")); n = len(d)
    W = RNG.multinomial(n, np.ones(n) / n, size=B)
    diff = (W @ d.sa.values - W @ d.sb.values) / (W @ d.n.values)
    return (d.sa.sum() - d.sb.sum()) / d.n.sum(), *np.percentile(diff, [2.5, 97.5])

# ---------------- C1 raw + C2 calibrated, per station
rows = []
for st, g in c.groupby("station", observed=True):
    r = {"station": st, "exposure": g.exposure.iloc[0], "n": len(g)}
    for s in ("hko", "jma", "gfs"):
        r[f"raw_{s}_hit"] = 100 * g[f"raw_{s}_hit"].mean(); r[f"raw_{s}_is"] = g[f"raw_{s}_is"].mean()
        r[f"raw_{s}_w"] = g[f"raw_{s}_w"].mean()
    for s in CAL:
        r[f"cal_{s}_is"] = g[f"cal_{s}_is"].mean(); r[f"cal_{s}_cov"] = 100 * g[f"cal_{s}_hit"].mean()
        r[f"cal_{s}_w"] = g[f"cal_{s}_w"].mean()
    for s in ("jma", "gfs", "hko_jma", "hko_gfs", "clim"):
        r[f"skill_{s}_vs_hko"], r[f"skill_{s}_lo"], r[f"skill_{s}_hi"] = boot_mean_ratio(g, f"cal_{s}_is", "cal_hko_is")
    r["mean_obs"] = g.obs_speed.mean()
    for s, col in (("hko", "hko_mid"), ("jma", "jma_spd"), ("gfs", "gfs_spd")):
        r[f"bias_{s}"] = (g[col] - g.obs_speed).mean()          # + = forecast windier than station
    rows.append(r)
st = pd.DataFrame(rows); st.to_csv(TB / "t2_1_station_scores.csv", index=False)

# overall + exposure gap
ov = {}
for s in ("hko", "jma", "gfs"):
    ov[f"raw_{s}_hit"] = 100 * c[f"raw_{s}_hit"].mean(); ov[f"raw_{s}_is"] = c[f"raw_{s}_is"].mean()
    ov[f"raw_{s}_w"] = c[f"raw_{s}_w"].mean()
    e, sh = c[c.exposure == "Exposed"], c[c.exposure == "Sheltered"]
    ov[f"raw_{s}_gap_pp"] = 100 * (e[f"raw_{s}_hit"].mean() - sh[f"raw_{s}_hit"].mean())
    ov[f"cal_{s}_gap_pp"] = 100 * (e[f"cal_{s}_hit"].mean() - sh[f"cal_{s}_hit"].mean())
for s in CAL:
    ov[f"cal_{s}_is"] = c[f"cal_{s}_is"].mean(); ov[f"cal_{s}_cov"] = 100 * c[f"cal_{s}_hit"].mean()
    ov[f"cal_{s}_w"] = c[f"cal_{s}_w"].mean()
for s in ("jma", "gfs", "hko_jma", "hko_gfs", "jma_lag", "gfs_lag", "clim"):
    v, lo, hi = boot_mean_ratio(c, f"cal_{s}_is", "cal_hko_is"); ov[f"skill_{s}_vs_hko"] = [v, lo, hi]
for s in ("jma", "gfs"):
    v, lo, hi = boot_diff(c, f"raw_{s}_is", "raw_hko_is"); ov[f"raw_is_diff_{s}_minus_hko"] = [v, lo, hi]
ov["n_rows"] = len(c); ov["n_dates"] = int(c.target_date.nunique())
ov["skill_counts"] = {s: {"beats_hko_sig": int((st[f"skill_{s}_lo"] > 0).sum()),
                          "worse_sig": int((st[f"skill_{s}_hi"] < 0).sum())}
                      for s in ("jma", "gfs", "hko_jma", "hko_gfs", "clim")}
KEY["overall"] = ov

# by exposure group and by lead (calibrated IS)
grp = c.groupby("exposure")[[f"raw_{s}_hit" for s in ("hko", "jma", "gfs")] +
                            [f"cal_{s}_is" for s in ("hko", "jma", "gfs", "hko_gfs", "clim")]].mean()
grp.to_csv(TB / "t2_2_by_exposure.csv")
bl = c.groupby("lead")[[f"cal_{s}_is" for s in ("hko", "jma", "gfs", "hko_gfs", "jma_lag", "gfs_lag", "clim")] +
                       [f"raw_{s}_hit" for s in ("hko", "jma", "gfs")]].mean()
bl.to_csv(TB / "t2_3_by_lead.csv")

# ---------------- C4 ranking: Spearman rho and AUC for station-relative windy days
def auc(score, event):
    score, event = np.asarray(score), np.asarray(event, bool)
    r = rankdata(score); n1 = event.sum(); n0 = len(event) - n1
    return (r[event].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
p90 = c.groupby("station", observed=True).obs_speed.quantile(.9)   # within-sample threshold (same for all sources)
c["windy"] = c.obs_speed >= c.station.map(p90).astype(float)
rk = []
for st_, g in c.groupby("station", observed=True):
    r = {"station": st_}
    for s, col in (("hko", "hko_force"), ("jma", "jma_spd"), ("gfs", "gfs_spd")):
        r[f"rho_{s}"] = spearmanr(g[col], g.obs_speed).statistic
        r[f"auc_{s}"] = auc(g[col], g.windy)
    rk.append(r)
rk = pd.DataFrame(rk); rk.to_csv(TB / "t2_4_ranking.csv", index=False)
# bootstrap the 13-station mean rho difference (model - HKO) over dates
dates = c.target_date.unique(); idx = {d: i for i, d in enumerate(dates)}
c["di"] = c.target_date.map(idx)
def mean_rho(sub):
    return {s: np.mean([spearmanr(g[col], g.obs_speed).statistic for _, g in sub.groupby("station", observed=True)])
            for s, col in (("hko", "hko_force"), ("jma", "jma_spd"), ("gfs", "gfs_spd"))}
bs = []
for _ in range(200):                                     # 200 reps: spearman per station is slow
    pick = RNG.choice(len(dates), len(dates)); cnt = np.bincount(pick, minlength=len(dates))
    sub = c.loc[c.di.map(lambda i: cnt[i]).values.astype(bool)].copy()
    sub = sub.loc[sub.index.repeat(cnt[sub.di.values])]
    bs.append(mean_rho(sub))
bs = pd.DataFrame(bs)
KEY["ranking"] = {"mean_rho": rk[["rho_hko", "rho_jma", "rho_gfs"]].mean().to_dict(),
                  "mean_auc": rk[["auc_hko", "auc_jma", "auc_gfs"]].mean().to_dict(),
                  "rho_diff_jma_minus_hko_ci": np.percentile(bs.jma - bs.hko, [2.5, 97.5]).tolist(),
                  "rho_diff_gfs_minus_hko_ci": np.percentile(bs.gfs - bs.hko, [2.5, 97.5]).tolist(),
                  "rho_gfs_gt_hko_stations": int((rk.rho_gfs > rk.rho_hko).sum()),
                  "rho_jma_gt_hko_stations": int((rk.rho_jma > rk.rho_hko).sum())}

# ---------------- C5 stability across leads (one territory-wide value per date)
d1 = c.drop_duplicates(["target_date", "lead"])[["target_date", "lead", "hko_force", "jma_spd", "gfs_spd"]]
stab = []
for s, col in (("hko", "hko_force"), ("jma", "jma_spd"), ("gfs", "gfs_spd")):
    w = d1.pivot(index="target_date", columns="lead", values=col).dropna()
    sd = w[1].std()
    for k in range(2, 8):
        stab.append({"source": s, "lead": k, "rank_consistency": spearmanr(w[k], w[1]).statistic,
                     "norm_revision": (w[k] - w[1]).abs().mean() / sd})
    rev = np.sign(w.diff(axis=1).iloc[:, 1:].values)        # revision directions lead k -> k+1
    flips = [(np.abs(np.diff(r[r != 0])) == 2).sum() if (r != 0).sum() > 1 else 0 for r in rev]
    stab.append({"source": s, "lead": "flipflops_per_day", "rank_consistency": np.nan, "norm_revision": np.mean(flips)})
stab = pd.DataFrame(stab); stab.to_csv(TB / "t2_5_stability.csv", index=False)

# ---------------- C6 typhoon days: calibrated score + shift test (exposed stations)
ex = c[c.exposure == "Exposed"].copy()
ty = ex.groupby("typhoon")[[f"cal_{s}_is" for s in ("hko", "jma", "gfs", "clim")] +
                           [f"cal_{s}_hit" for s in ("hko", "jma", "gfs")] +
                           [f"raw_{s}_hit" for s in ("hko", "jma", "gfs")]].mean()
ty.to_csv(TB / "t2_6_typhoon_scores.csv")
def shift_test(df, s, lo_c, hi_c):
    """Of the misses on day d, share rescued by the same-lead band made for d-1 or d+1."""
    base = df[["station", "lead", "target_date", lo_c, hi_c]]
    out = df.copy()
    for k, nm in ((-1, "prev"), (1, "next")):
        sh = base.copy(); sh["target_date"] = sh.target_date - pd.Timedelta(days=k)   # band made for d+k, placed on d
        out = out.merge(sh.rename(columns={lo_c: f"lo_{nm}", hi_c: f"hi_{nm}"}), on=["station", "lead", "target_date"], how="left")
    yy = out.obs_speed
    miss = ~((yy >= out[lo_c]) & (yy < out[hi_c]))
    resc = ((yy >= out.lo_prev) & (yy < out.hi_prev)) | ((yy >= out.lo_next) & (yy < out.hi_next))
    out["miss"], out["rescued"] = miss, resc & miss
    return out[out.miss & out.lo_prev.notna() & out.lo_next.notna()]
sh_rows = []; KEY["shift"] = {}
for s in ("hko", "jma", "gfs"):
    for kind, lo_c, hi_c in (("cal", f"{s}_clo", f"{s}_chi"), ("raw", f"{s}_lo", f"{s}_hi")):
        mm = shift_test(ex, s, lo_c, hi_c)
        d = mm.groupby(["target_date", "typhoon"]).agg(r=("rescued", "sum"), n=("rescued", "size")).reset_index()
        T, O = d[d.typhoon], d[~d.typhoon]
        def boot(dd):
            W = RNG.multinomial(len(dd), np.ones(len(dd)) / len(dd), size=B)
            return (W @ dd.r.values) / (W @ dd.n.values)
        bt, bo = boot(T), boot(O)
        rt, ro = T.r.sum() / T.n.sum(), O.r.sum() / O.n.sum()
        rec = {"source": s, "band": kind, "typhoon_misses": int(T.n.sum()), "ordinary_misses": int(O.n.sum()),
               "rescue_typhoon_pct": 100 * rt, "rescue_ordinary_pct": 100 * ro,
               "excess_pp": 100 * (rt - ro), "excess_lo": 100 * np.percentile(bt - bo, 2.5),
               "excess_hi": 100 * np.percentile(bt - bo, 97.5)}
        sh_rows.append(rec)
sh_tab = pd.DataFrame(sh_rows); sh_tab.to_csv(TB / "t2_7_typhoon_shift_test.csv", index=False)

# ---------------- C7 direction (exposed stations, valid observed direction)
def cdiff(a, b):
    return np.abs((a - b + 180) % 360 - 180)
dv = ex[(ex.obs_dir > 0) & (ex.obs_dir <= 360) & ex.hko_dir.notna()].copy()
dirr = {s: {"circ_mae": float(cdiff(dv[col], dv.obs_dir).mean()),
            "within_45_pct": float(100 * (cdiff(dv[col], dv.obs_dir) <= 45).mean())}
        for s, col in (("hko", "hko_dir"), ("jma", "jma_dir"), ("gfs", "gfs_dir"))}
dirr["n"] = len(dv); KEY["direction"] = dirr

KEY["stability"] = stab.to_dict("records"); KEY["typhoon_shift"] = sh_tab.to_dict("records")
KEY["typhoon_scores"] = ty.reset_index().to_dict("records")
json.dump(KEY, open(H / "t2_key_numbers.json", "w"), indent=1, default=float)

pd.set_option("display.width", 220)
print("OVERALL", {k: (np.round(v, 3) if not isinstance(v, dict) else v) for k, v in ov.items()})
print(st[["station", "raw_hko_hit", "raw_jma_hit", "raw_gfs_hit", "cal_hko_is", "cal_jma_is", "cal_gfs_is",
          "cal_hko_gfs_is", "cal_clim_is", "skill_gfs_vs_hko", "skill_gfs_lo", "skill_gfs_hi",
          "skill_jma_vs_hko", "skill_hko_gfs_vs_hko", "bias_hko", "bias_jma", "bias_gfs"]].round(2).to_string())
print(rk.round(3).to_string()); print(KEY["ranking"])
print(stab.round(3).to_string()); print(ty.round(2).to_string()); print(sh_tab.round(1).to_string()); print(dirr)
print(bl.round(2).to_string()); print(grp.round(2).to_string())
