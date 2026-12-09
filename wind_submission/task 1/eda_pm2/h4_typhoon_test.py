"""H4 test: do tropical cyclones (typhoons) cause a disproportionate share of
the biggest wind-forecast misses, and do they explain 2023's lower score?

Independent event list: HKO's official Tropical Cyclone Warning Signal database
(hko.gov.hk warndb, tc.dat) -> data/raw/tc_signals/hko_signals_2023_2026jan.csv
(139 records; row count and checksum matched the HKO file). It also lists the
Strong Monsoon Signal (MSN), used as a non-typhoon strong-wind comparison.

Definitions (fixed before running):
  TC-affected day  = a calendar day with Signal No. 3 or higher in force, +/- 1 day
                     (the +/-1 catches arrival/departure timing errors)
  Monsoon-signal day = Strong Monsoon Signal in force that day (and not TC-affected)
  Miss size = how far the observed daily mean fell OUTSIDE HKO's band (km/h; 0 = hit)
  Big miss  = top 5% of miss sizes at the station (leads 1-8)
Primary station: Waglan (the band fits it, so misses reflect forecast error,
not shelter). Robustness: all 5 exposed stations; other windows / signal levels.
Pass rule: TC-affected days hold > 25% of big misses AND removing them closes
>= half of the 2023-vs-2024 gap in hit rate at Waglan.
Note: forecasts of force >= 8 were removed upstream (out of scope), so the most
extreme typhoon forecasts are not in the scored data - this makes the test conservative.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; B = H.parent
RNG = np.random.default_rng(2026)

sig = pd.read_csv(B / "data/raw/tc_signals/hko_signals_2023_2026jan.csv")
def days(r):
    s = pd.Timestamp(int(r.start_y), int(r.start_m), int(r.start_d)); e = pd.Timestamp(int(r.end_y), int(r.end_m), int(r.end_d))
    return pd.date_range(s, e, freq="D")
def dayset(df, pad=0):
    out = set()
    for _, r in df.iterrows():
        for d in days(r):
            for k in range(-pad, pad + 1):
                out.add(d + pd.Timedelta(days=k))
    return out
tc = sig[sig.type != "MSN"]
TC3 = dayset(tc[tc.signal >= 3], pad=1)
VARIANTS = {"signal>=3 +/-1 day (main)": TC3,
            "signal>=1, same day": dayset(tc[tc.signal >= 1], 0),
            "signal>=3, same day": dayset(tc[tc.signal >= 3], 0),
            "signal>=8 +/-2 days": dayset(tc[tc.signal >= 8], 2)}
MSN = dayset(sig[sig.type == "MSN"], 0) - TC3

x = pd.read_csv(H / "tables/multistation_scored.csv.gz", parse_dates=["target_date"])
x = x[x.lead_time_days.between(1, 8)].dropna(subset=["obs_speed"]).copy()
x["miss"] = np.where(x.below == 1, x.expected_speed_min_kmh - x.obs_speed,
             np.where(x.above == 1, x.obs_speed - x.expected_speed_max_kmh, 0.0))
x["signed_miss"] = np.where(x.below == 1, -x.miss, x.miss)       # + = windier than band
x["tc"] = x.target_date.isin(TC3); x["msn"] = x.target_date.isin(MSN)
x["regime"] = np.where(x.tc, "Typhoon-affected", np.where(x.msn, "Strong monsoon", "Ordinary"))

def big_share(g, flagcol):
    thr = g.miss.quantile(.95)
    big = g.miss > thr if (g.miss > thr).sum() > 0 else g.miss >= thr
    return big, thr

def summarise(st, flag):
    g = x[x.station == st].copy(); g["flag"] = g.target_date.isin(flag)
    big, thr = big_share(g, "flag")
    days_share = g.drop_duplicates("target_date").flag.mean()
    share_big = g.loc[big, "flag"].mean()
    # bootstrap over dates
    dates = g.target_date.unique(); D = len(dates); idx = {d: i for i, d in enumerate(dates)}
    di = g.target_date.map(idx).values
    nb = np.bincount(di, weights=big.values, minlength=D); nbf = np.bincount(di, weights=(big & g.flag).values, minlength=D)
    fd = pd.Series(g.drop_duplicates("target_date").set_index("target_date").flag).reindex(dates).values.astype(float)
    W = RNG.multinomial(D, np.ones(D) / D, size=2000)
    sb = (W @ nbf) / (W @ nb); sd = (W @ fd) / D
    return {"station": st, "threshold_kmh": thr, "n_big": int(big.sum()), "days_share_pct": days_share * 100,
            "big_miss_share_pct": share_big * 100, "big_lo": np.percentile(sb, 2.5) * 100, "big_hi": np.percentile(sb, 97.5) * 100,
            "over_representation": share_big / days_share,
            "or_lo": np.percentile(sb / sd, 2.5), "or_hi": np.percentile(sb / sd, 97.5),
            "hit_flag_pct": g[g.flag].hit.mean() * 100, "hit_other_pct": g[~g.flag].hit.mean() * 100,
            "mean_miss_flag": g[g.flag].miss.mean(), "mean_miss_other": g[~g.flag].miss.mean()}

EXPOSED = ["WGL", "TC", "GI", "CCH", "SC"]
main = pd.DataFrame([summarise(s, TC3) for s in EXPOSED + ["HKA", "KP"]])
main.to_csv(H / "tables/t20_h4_big_miss_share.csv", index=False)
pd.set_option("display.width", 250)
print(f"TC-affected target days (signal>=3 +/-1) in study period: {len([d for d in TC3 if pd.Timestamp('2023-01-01') <= d <= pd.Timestamp('2026-01-09')])}")
print(f"Strong-monsoon-only days: {len([d for d in MSN if pd.Timestamp('2023-01-01') <= d <= pd.Timestamp('2026-01-09')])}")
print(main.round(2).to_string(index=False))

var = pd.DataFrame([{**summarise("WGL", v), "definition": k} for k, v in VARIANTS.items()] +
                   [{**summarise("WGL", MSN), "definition": "Strong monsoon signal (comparison)"}])
var.to_csv(H / "tables/t21_h4_definitions.csv", index=False)
print(var[["definition", "days_share_pct", "big_miss_share_pct", "big_lo", "big_hi", "over_representation", "hit_flag_pct", "hit_other_pct"]].round(1).to_string(index=False))

# regime summary at Waglan: hit, mean miss, direction of miss
w = x[x.station == "WGL"].copy()
reg = w.groupby("regime").agg(days=("target_date", "nunique"), hit_pct=("hit", "mean"), below_pct=("below", "mean"),
                              above_pct=("above", "mean"), mean_miss_kmh=("miss", "mean"))
reg[["hit_pct", "below_pct", "above_pct"]] *= 100
reg.to_csv(H / "tables/t22_h4_regimes_wgl.csv"); print(reg.round(1).to_string())

# hit by lead, typhoon vs ordinary (timing signature)
bl = w.pivot_table(index="lead_time_days", columns="regime", values="hit", aggfunc="mean") * 100
bl.to_csv(H / "tables/t23_h4_hit_by_lead_regime.csv"); print(bl.round(1).to_string())

# year gap with and without typhoon-affected days (Waglan and exposed group)
w["year"] = w.target_date.dt.year
yr = pd.DataFrame({"all_days": w[w.year.isin([2023, 2024, 2025])].groupby("year").hit.mean() * 100,
                   "without_tc": w[w.year.isin([2023, 2024, 2025]) & ~w.tc].groupby("year").hit.mean() * 100,
                   "tc_days_per_year": w[w.tc].drop_duplicates("target_date").groupby(w.target_date.dt.year).size()})
ex = x[x.station.isin(EXPOSED)].copy(); ex["year"] = ex.target_date.dt.year
yr["exposed_all"] = ex[ex.year.isin([2023, 2024, 2025])].groupby("year").hit.mean() * 100
yr["exposed_without_tc"] = ex[ex.year.isin([2023, 2024, 2025]) & ~ex.tc].groupby("year").hit.mean() * 100
yr.to_csv(H / "tables/t24_h4_year_gap.csv"); print(yr.round(1).to_string())
gap_all = yr.loc[2024, "all_days"] - yr.loc[2023, "all_days"]; gap_wo = yr.loc[2024, "without_tc"] - yr.loc[2023, "without_tc"]
closed = 1 - gap_wo / gap_all
# bootstrap the gap closure (dates)
def gap(dsel):
    a = w[w.target_date.isin(dsel)]
    g1 = a[a.year == 2024].hit.mean() - a[a.year == 2023].hit.mean()
    b = a[~a.tc]; g2 = b[b.year == 2024].hit.mean() - b[b.year == 2023].hit.mean()
    return g1 * 100, g2 * 100
dts = w[w.year.isin([2023, 2024])].target_date.unique()
bs = np.array([gap(set(RNG.choice(dts, len(dts)))) for _ in range(300)])
wm = main.set_index("station").loc["WGL"]
verdict_a = wm.big_miss_share_pct > 25
verdict_b = closed >= .5
verdict = "SUPPORTED" if verdict_a and verdict_b else "PARTLY SUPPORTED" if (verdict_a or verdict_b) else "NOT SUPPORTED"
print(f"\nWaglan: typhoon-affected days = {wm.days_share_pct:.1f}% of days, hold {wm.big_miss_share_pct:.1f}% of big misses "
      f"[{wm.big_lo:.1f}, {wm.big_hi:.1f}], {wm.over_representation:.1f}x over-represented")
print(f"2023->2024 Waglan gap: all days {gap_all:.1f} pp [{np.percentile(bs[:,0],2.5):.1f},{np.percentile(bs[:,0],97.5):.1f}], "
      f"without TC days {gap_wo:.1f} pp [{np.percentile(bs[:,1],2.5):.1f},{np.percentile(bs[:,1],97.5):.1f}] -> closed {closed:.0%}")
print("H4 verdict:", verdict, "| part A (big-miss share > 25%):", verdict_a, "| part B (closes >= half of year gap):", verdict_b)
big_w = w[w.miss > w.miss.quantile(.95)]
print("Big misses at Waglan: direction", (big_w.signed_miss > 0).mean().round(3), "share windier than band")
K = {"verdict": verdict, "part_a": bool(verdict_a), "part_b": bool(verdict_b),
     "wgl": {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in wm.items()},
     "year_gap_all": round(gap_all, 1), "year_gap_without_tc": round(gap_wo, 1), "gap_closed": round(closed, 2),
     "year_gap_ci_all": [round(float(np.percentile(bs[:, 0], q)), 1) for q in (2.5, 97.5)],
     "year_gap_ci_wo": [round(float(np.percentile(bs[:, 1], q)), 1) for q in (2.5, 97.5)],
     "big_misses_windier_share": round(float((big_w.signed_miss > 0).mean()), 3),
     "n_tc_days_study": len([d for d in TC3 if pd.Timestamp('2023-01-01') <= d <= pd.Timestamp('2026-01-09')])}
(H / "h4_key_numbers.json").write_text(json.dumps(K, indent=1, default=float))
