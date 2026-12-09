"""PM3 Pillar 3, step 1: one feature table for the unified factor model.
Response: hit (observed daily mean inside HKO's band), and signed miss = obs - band midpoint.
Factors (each = one PM1/PM2 idea):
  exposure        station's pre-2023 median wind (km/h) - continuous, replaces 13 station dummies
                  (station, exposure group and mean wind are almost the same variable, r = 0.995)
  lead            days ahead (1-8)
  season          spring / summer / autumn / winter
  season_x_exp    season x exposure interaction (H2 season flip)
  force           HKO forecast force (how strong a wind HKO predicts)
  direction       regional wind direction: Waglan observed prevailing direction N-NE-E (H2) vs other
  typhoon         Signal No.3+ in force, +/-1 day (H4)
  monsoon         Strong Monsoon Signal day
  revisions       number of different forces HKO gave the day across leads 1-8 (PM2: discarded)
  year            2023 / 2024 / 2025 (H4 year part: failed) - in-sample test only
Split: train target dates 2023-24, test 2025 (incl. 2026-01 targets).
"""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; T1 = H.parent; TB = H / "tables"
x = pd.read_csv(TB / "p1_rows.csv.gz", parse_dates=["target_date"])
raw = pd.read_csv(T1 / "data/raw/actuals_multistation/hko_wind_13stations_daily.csv")
sp = raw[raw["var"] == "WSPD"].copy(); sp["v"] = pd.to_numeric(sp.value, errors="coerce")
med = sp[sp.year < 2023].groupby("station").v.median()
x["exposure"] = x.station.map(med)
d = raw[(raw["var"] == "PDIR") & (raw.station == "WGL")].copy(); d["v"] = pd.to_numeric(d.value, errors="coerce")
d["target_date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=d.day))
x = x.merge(d[["target_date", "v"]].rename(columns={"v": "wgl_dir"}), on="target_date", how="left")
x["direction_NE"] = (((x.wgl_dir >= 337.5) | (x.wgl_dir <= 112.5)) & (x.wgl_dir > 0)).astype(int)
sig = pd.read_csv(T1 / "data/raw/tc_signals/hko_signals_2023_2026jan.csv")
def dset(df, pad):
    out = set()
    for _, r in df.iterrows():
        for dd in pd.date_range(pd.Timestamp(int(r.start_y), int(r.start_m), int(r.start_d)), pd.Timestamp(int(r.end_y), int(r.end_m), int(r.end_d))):
            for k in range(-pad, pad + 1): out.add(dd + pd.Timedelta(days=k))
    return out
tc = dset(sig[(sig.type != "MSN") & (sig.signal >= 3)], 1); ms = dset(sig[sig.type == "MSN"], 0) - tc
x["typhoon"] = x.target_date.isin(tc).astype(int); x["monsoon"] = x.target_date.isin(ms).astype(int)
nrev = x[x.station == "WGL"].groupby("target_date").forecast_force_repr.nunique().rename("revisions")
x = x.merge(nrev, on="target_date", how="left")
x["force"] = x.forecast_force_repr; x["mid"] = (x.hko_lo + x.hko_hi) / 2; x["signed_miss"] = x.obs_speed - x.mid
x["hit"] = x.hit_hko.astype(int); x["year"] = x.yr.astype(str)
x["test"] = (x.yr == 2025).astype(int)
cols = ["station", "target_date", "lead", "season", "exposure", "force", "direction_NE", "typhoon", "monsoon", "revisions", "year",
        "hit", "signed_miss", "obs_speed", "mid", "test"]
x = x[cols].dropna(); x.to_csv(TB / "p3_features.csv.gz", index=False, compression="gzip")
print(len(x), x.test.value_counts().to_dict()); print(x.describe().T.round(2).to_string())
