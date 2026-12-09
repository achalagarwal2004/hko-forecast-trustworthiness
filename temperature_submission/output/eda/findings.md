# HKO temperature-range forecast — findings (2023–2025)

Canonical forecast: HKO morning bulletin (~07:45 HKT), lead times 0-8.
Target: daily temperature range (max - min) at HKO station.
Merged forecast-outcome pairs: 9,756 over 1,096 days.

## Reliability (do successive forecasts for one day agree?)
- Successive range forecasts for a day are fairly stable: median std of the
  9 issues ~ 0.53 C, typical peak-to-trough ~1.6 C.
- Biggest revision is at the last step (lead 1->0): mean |revision|
  ~ 0.64 C, mostly a correction to the daytime high
  (high revised 0.70 C vs low 0.53 C).
- Leads 8->2 show no real convergence - the forecast wobbles ~0.3 C per
  step without homing in; it nudges slightly wider as the day nears.
- Least stable in spring (0.66 C),
  most stable in summer (0.56 C).
  Flat across 2023/2024/2025 - no improvement over the three years.

## Validity (do forecasts match reality?)
- Range MAE 0.92 C at lead 0 -> 1.31 C at lead 8;
  RMSE 1.17 -> 1.65 C. Within +/-1 C: 64% -> 49%.
- Correlation with outcome: 0.71 (lead 0) -> 0.36 (lead 6) -> 0.21 (lead 8).
- Skill vs 1993-2022 climatology (out-of-sample, MAE 1.28 C) positive
  only to lead ~7; beyond that the range forecast carries no more
  information than a climatology table. Persistence (yesterday's range,
  MAE 1.38-1.77 C) is beaten at every lead.
- Rounding floor: whole-degree forecasts cost ~0.25 C of MAE unavoidably.
- Departures from normal are OVER-stated, increasingly with lead: slope of
  observed-on-forecast anomaly 0.85 (lead 0) -> 0.41 (lead 8).
- No year-to-year trend: 2023/2024/2025 curves overlap at every lead.
- Bias flips with lead: +0.21 C at lead 0 (too wide) to
  -0.26 C by lead 7-8 (too narrow far out).
- Min temp is forecast MORE accurately than max temp at every lead
  (lead 3: min MAE 0.91 vs max MAE 1.29 C); max-temp error is the
  bigger driver of range error.
- Errors worst Feb-Apr, lowest in October.

## Spatial (one citywide forecast vs 8 stations)
- Range MAE at lead 1: 1.01 C at HKO HQ, 1.16 C King's Park (urban),
  1.80 C Sha Tin, 2.90 C Lau Fau Shan, 3.47 C Ta Kwu Ling (rural).
- Rural error is mostly a constant offset from colder nights (urban heat
  island): Ta Kwu Ling min-temp bias +2.38 C; after removing station
  bias its range MAE drops to 2.13 C, and day-to-day correlation
  (0.60) is close to HKO's (0.61).

## What explains the error (Task 1b)
- Day-to-day range volatility is the single biggest driver: mean |error|
  0.88 -> 1.49 C from calmest to churniest quarter of days
  (r ~ 0.30, largest OLS term, Mann-Whitney p << 1e-3).
- Spring is genuinely the hardest season: MAE 1.41 C vs Autumn
  0.96 C (p << 1e-3), concentrated in Mar-Apr (HK frontal
  transition). January is one of the easier months.
- Both unusually narrow and unusually wide days are badly forecast
  (U-shaped error, 1.43 / 1.75 C at the extremes vs
  ~0.75 C for typical days). Mostly regression to the mean - the anomaly
  calibration check shows HKO does NOT under-call departures.
- Rain days add ~0.05-0.15 C error at every lead.
- Model ceiling is low (OLS R^2 ~ 0.13) - most single-day error is
  irreducible. HKO's PSR tag adds little once season + volatility are in.
