# COMP3522 Group A5 — Rainfall occurrence (Lua Xuan Zi)

Is the Hong Kong Observatory's rain forecast trustworthy? This folder evaluates HKO's
**Probability of Significant Rain (PSR)**: its *reliability* (does it stay stable across
issuances?) and *validity* (does it match what happened?), for Task 1, and benchmarks it against
two global models (JMA, GFS) for Task 2. A rain day is a day with **≥ 10 mm**, the same event PSR forecasts.

## Setup

1. Python 3.10+ (tested with Python 3.12, Anaconda).
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Open this folder in Jupyter (`jupyter notebook` or VS Code) so that paths like `data/raw/...` resolve.

## Run order

Run each notebook top to bottom (**Kernel → Restart & Run All**). Each one reads only files created by
the ones before it, and writes its tables to `results/` and its charts to `figures/`.

| # | Notebook | What it does | Main outputs | Runtime |
|---|---|---|---|---|
| 01 | `01_data_pipeline.ipynb` | Cleans 8-station rainfall, merges with PSR forecasts | `data/processed/merged_all_stations.csv` (77,751 rows) | < 1 min |
| 02 | `02_eda.ipynb` | PSR distribution, rain-day rates, first look at reliability/recall | `figures/eda*.png` | < 1 min |
| 03 | `03_reliability_validity.ipynb` | Task 1 reliability; confusion matrix; Brier vs "same as yesterday" and "normal for the date"; station skill; calibration | `figures/t1_*.png`, `results/brier_*`, `validity_by_station.csv` | < 1 min |
| 04 | `04_regression_factors.ipynb` | Clustered regressions: season, lead time, station group | `results/reg_*.csv` | ~1 min |
| 05 | `05_hypothesis_tests.ipynb` | H1–H7, each with 5 checks (group test, regression, bootstrap, every year, random forest); localized-rain test | `results/pm3_verdicts.csv`, `figures/pm3_*.png` | < 1 min |
| 06 | `06_task2_benchmark.ipynb` | Task 2: HKO vs JMA vs GFS, leads 1–7 | `figures/t2_*.png`, `results/t2_*.csv` | ~2 min |

## Data (`data/raw/`)

| File | Source | Used for |
|---|---|---|
| `forecasts_clean.csv` | HKO 9-day forecast RSS archive (data.gov.hk historical archive, 4,264 snapshots), parsed with the group's shared code in `src/` | PSR forecasts, 2023–2025, lead 0–8 |
| `daily_<STN>_RF_ALL.csv` | HKO Climatological Information Services, daily total rainfall | Observations for 8 stations (HKO, KP, SHA, TKL, LFS, HKA, CCH, WGL) and the 1993–2022 "normal for the date" |
| `jma_daily_2023_2025.csv`, `gfs_daily_2023_2025.csv` | Open-Meteo Previous Runs API (JMA Seamless, GFS Seamless), grid point at HKO HQ | Task 2 model forecasts, leads 1–7 |

`forecasts_clean.csv` can be rebuilt from the raw archive with `src/download_forecast_archive.py` and
`src/weather_eval.load_forecasts()` (set `REBUILD = True` in notebook 01).

## Key assumptions

* Seasons follow the group report: Winter Dec–Feb, Spring Mar–Apr, Summer May–Sep, Autumn Oct–Nov ("Shoulder" in the charts = spring + autumn).
* PSR categories → probabilities: Low 15%, Medium Low 37%, Medium 50%, Medium High 62%, High 85% (midpoints; Low/High are open-ended, so 10%/90% is checked in notebook 03).
* "Rain forecast" (yes/no) = PSR Medium High or High (≥ 55%).
* Only rainfall days flagged "C" (complete) are used; "Trace" = 0 mm.
* Regression standard errors are clustered by target date, because one day appears in many rows.
* GFS rain is only available from 20 Jan 2024, and its leads 5–7 look affected by an archive issue (notebook 06, Section 2).

## Figures used in the report

| Report section | Figure |
|---|---|
| EDA | `eda1_psr_distribution`, `eda2_rain_days_by_month`, `eda3_rain_rate_by_station`, `eda4_change_and_recall_by_lead` |
| Task 1 reliability | `t1_1_reliability_by_lead_season` |
| Task 1 validity | `t1_2_recall_precision_by_lead`, `t1_3_brier_vs_baselines_hq`, `t1_4_recall_vs_skill_by_station`, `t1_5_calibration` |
| Task 1 factors (H1–H7) | `pm3_slide1_story`, `pm3_slide2_models` (`pm3_chart1_factors`, `pm3_chart2_models` show all 6 testable hypotheses) |
| Task 2 | `t2_1_skill_by_lead`, `t2_2_pct_wrong_by_month`, `t2_3_skill_published_vs_calibrated` |

## Tested results (for checking the report)

* Reliability: summer (May–Sep) revisions 5.42 points vs winter (Dec–Feb) 0.44 (×12.3); day-0 spike in summer (7.8 points).
* Recall at ≥ 55%, HKO HQ: 69% (day 0) → 6% (day 8). Brier score 0.094 (day 0) → 0.105 (day 8); beats "normal for the date" (0.101) only on days 0–1; "same as yesterday" 0.148–0.211.
* Brier skill vs each station's 1993–2022 normal is positive only at Sha Tin (+0.02) and Ta Kwu Ling (+0.04).
* Task 2 (4,928 matched forecasts, 712 days): wrong calls HKO 12.3%, JMA 14.0%, GFS 13.7%; wet season 22.8% / 26.9% / 25.4%; after calibration Brier 0.093 / 0.097 / 0.096.
