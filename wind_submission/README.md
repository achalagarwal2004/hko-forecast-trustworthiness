# COMP3522 Group A5: Wind (Wu Pei Ying)

Is the Hong Kong Observatory's wind forecast trustworthy? This folder evaluates the wind force in HKO's 9-day forecast: its reliability (does the forecast for a day stay stable as the day approaches?) and its validity (does it match the wind measured at 13 stations?) for Task 1, and it benchmarks HKO against two global models, JMA and GFS, for Task 2. A forecast counts as a hit when the observed daily mean wind speed falls inside the forecast's speed band.

The code rebuilds every wind number, table and figure in the final report (Sections 2.5, 3.5, 4.6, 5.3, 6.3, 7.3, 8.4 and Tables W1 to W11) from the raw data.

## Setup

1. Python 3.10 or later (tested with 3.10 and 3.13).
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Run everything from this folder, so that relative paths such as `task 1/data/raw/...` resolve:
   ```
   python run_wind.py
   ```
   Or open `wind_results.ipynb` in Jupyter or VS Code and choose Run All. Its first cell calls `run_wind.py`, and the cells after it show the main results next to the report tables and figures.

The results are already in `results/` and `figures/`, and the notebook was saved with its outputs, so everything can be checked without running the code first. The full run takes about 5 minutes. If a step fails, the runner says which one; `python run_wind.py --from 4` restarts from step 4, and `--only 4` runs that step alone.

## Run order (Table W11)

`run_wind.py` runs these steps in order, each from the folder its scripts expect, and saves each step's printout to `logs/`. Each step reads only files written by earlier steps.

| # | Folder | Scripts | What it does | Main outputs | Runtime |
|---|---|---|---|---|---|
| 1 | `task 1` | `run_all.py` | Tests the text parser (29 tests), parses 4,264 bulletins into 10,952 forecasts, merges them with observations, then reliability and validity at two stations; ends with `verify_numbers.py` | `data/wind_forecast_actual.csv`, `reliability/`, `validity/` | < 1 min |
| 2 | `task 1/eda_pm2` | `eda_pm2.py`, `season_flip_check.py`, `h1_calibration_test.py`, `h4_typhoon_test.py`, `verify_eda_pm2.py` | 13-station merge (141,617 pairs), EDA, first station-correction test, typhoon days; 29 checks | `tables/`, `*key_numbers.json` | ~1 min |
| 3 | `task 1/pm3` | `p1_baselines.py`, `p2_diagnostics.py`, `p3_prepare.py`, `g5_checks.py` | Reference forecasts, station correction for every year, factor table for Task 1(b), and the earlier factor checks that also tested typhoon and strong-monsoon days | `tables/p1_*`, `tables/p3_features.csv.gz`, `tables/g5_checks.csv` | ~1 min |
| 4 | `task2/wind_benchmark` | `t2_build.py`, `t2_calibrate.py`, `t2_metrics.py`, `t2_aligned.py`, `t2_factor_alignment.py`, `verify_t2.py` | Task 2: HKO against JMA and GFS as published and after the same station correction, combined sources, lagged-run check; 10 checks | `tables/t2_*`, `t2_key_numbers.json` | ~1 min |
| 5 | `task2/pm4_v6` | `pm4_v6_wind.py` | Task 2 by lead time, month, season and year | `tables/t2_wind_patterns_by_time.csv` | < 1 min |
| 6 | `task 1/final_report` | `fr_tables.py`, `fr_factor_checks.py`, `fr_models.py`, `fr_figures.py`, `fr_extra_numbers.py` | Revisions, accuracy by lead time, the five checks per factor, model tuning, Figures W1 to W5, and the few numbers quoted only in the text (see below) | `tables/`, `figures/` | ~1.5 min |
| 7 | (this folder) | built into `run_wind.py` | Copies the report figures and the tables behind the report into one place | `figures/`, `results/` | < 1 s |

## Data

Everything the code reads is in this folder, so nothing is downloaded during a run.

| File | Source | Used for |
|---|---|---|
| `task 1/data/raw/forecast_rss/` (4,264 files) | HKO 9-day forecast RSS feed, DATA.GOV.HK historical archive | Wind forecasts issued 2023 to 2025, lead times 0 to 9 |
| `task 1/data/raw/actuals_multistation/hko_wind_13stations_daily.csv` | HKO Open Data, daily mean wind speed and prevailing direction | Observations at 13 stations; years before 2023 only for the "normal for the date" reference |
| `task 1/data/raw/actuals/` | The same HKO data for King's Park and Waglan Island | First two-station pipeline (step 1) |
| `task 1/data/raw/tc_signals/hko_signals_2023_2026jan.csv` | HKO tropical cyclone warning database | Typhoon-affected days |
| `task2/data/model_forecasts/jma_daily_2023_2025.csv`, `gfs_daily_2023_2025.csv` | Open-Meteo Previous Runs API (JMA and GFS), grid point at HKO Headquarters | Task 2 model forecasts, lead times 1 to 7 |

`task 1/data/data_dictionary.md` describes the columns of the main table. The raw HKO files can be downloaded again with `python run_all.py --download` from `task 1` (about 15 minutes, needs `requests`), and the model forecasts with `task2/data/model_forecasts/fetch_multimodel_13stations.py` (see the two README files in that folder).

## Key assumptions

* Wind force to speed: HKO's Beaufort table, with each band edge widened by 0.5 km/h so that bands meet (force 3 = 12.5 to 19.5 km/h). Gale and storm forecasts (70 forecasts, 0.18%) are outside these bands and were removed.
* For each issue date the earliest bulletin was kept (normally the ~00:00 issue), which lists lead times 0 to 9. The analysis uses the general force, not the "offshore" caveat.
* The 13 stations are grouped by site setting and typical wind: exposed (Tate's Cairn, Waglan Island, Green Island, Cheung Chau, Sha Chau), semi-open (Airport, Lau Fau Shan, Kai Tak, Star Ferry) and sheltered (King's Park, Sha Tin, Tseung Kwan O, Ta Kwu Ling).
* Interval score = band width + 10 × km/h outside the band (α = 0.2). "Normal for the date" = 10th to 90th percentile of the station's daily mean wind within 7 days of the date, in years before 2023. "Same as yesterday" = the Beaufort band of the wind observed the day before the forecast was issued.
* Reliability uses quadratic weighted kappa against the same-day forecast, with each range represented by its midpoint in half-force steps.
* Seasons follow the group report: Winter Dec–Feb, Spring Mar–Apr, Summer May–Sep, Autumn Oct–Nov.
* Station correction: per-station quantile regressions (10th and 90th percentiles) of observed wind on forecast force, season and lead time. Each year is corrected with models fitted on the other years (Task 1), or on the other year (Task 2).
* Models are fitted on 2023–24 and tested on 2025. Tests use one value per day or standard errors and bootstrap resamples grouped by target date, because one day appears in many rows.
* GFS wind is only archived from 20 January 2024, so Task 2 covers 2024–25. Model lead k+1 is compared with HKO lead k as a check that the models' fresher runs do not drive the result.

## Figures used in the report

| Report | Figure (in `figures/`) |
|---|---|
| Section 5.3, Figure W1 | `W1_band_vs_station_wind.png` |
| Section 6.3.1, Figure W2 | `W2_reliability.png` |
| Section 6.3.2, Figure W3 | `W3_validity.png` |
| Section 7.3, Figure W4 | `W4_factors.png` |
| Section 8.4, Figure W5 | `W5_benchmark.png` |

The tables behind the report are in `results/`, named after the report table where there is one (for example `W2_accuracy_by_lead.csv`, `W5_model_comparison.csv`, `W6_W8_task2_key_numbers.json`). The original files stay in each step's `tables/` folder.

A few numbers appear only in the text, not in a table. `fr_extra_numbers.py` computes them and `results/numbers_quoted_in_text.json` lists them: the share of observations that would fall between HKO's whole-number ranges (13.1%, Section 4.6), reliability on typhoon-affected and ordinary days (weighted kappa 0.52 and 0.69; 2.2 and 1.7 force changes per day, Section 6.3.1), and the corrected interval scores on ordinary and typhoon-affected days (HKO 14.1 and 30.2, JMA 13.9 and 31.2, GFS 13.7 and 29.8, Section 8.4.3). The earlier factor test that also included typhoon and strong-monsoon days (each passed one of five checks, Section 7.3.3) is in `results/factor_checks_with_typhoon_and_monsoon.csv`.

## Tested results (for checking the report)

* Reliability: weighted kappa against the same-day forecast is 0.89 one day ahead and 0.48 nine days ahead; 99% of one-day and 90% of nine-day forecasts are within one force.
* Hit rate (1 to 8 days ahead): 67% at Tate's Cairn and Green Island, 2% at Tseung Kwan O; the correlation with each station's mean wind is 0.995. At King's Park 89% of observations fall below the band.
* Interval score, HKO as published 62.5 (1 day) to 68.0 (7 days), against 18.5 to 19.1 for the normal for the date and 36.4 to 40.9 for same as yesterday. After the station correction: 14.6 to 18.2, with a hit rate of about 78% at every lead time.
* Factors (Table W4): sheltered site +6.9 km/h (odds of a big miss ×25.3), strong-wind forecast +2.3 km/h (×4.0) and 7 vs 1 day ahead +0.7 km/h (×1.6) pass all five checks; spring, northeast wind and frequent revisions do not. Linear regression explains 35.5% of the 2025 variation and the tree models about 40%.
* Task 2 (64,247 forecasts on 712 days): interval score as published HKO 62.7, JMA 40.8, GFS 46.4; after the same correction 16.05, 15.91 and 15.50. GFS is 3.4% better than HKO (95% interval 0.3 to 6.3), which drops to 0.1% with lagged runs; HKO and GFS combined are 8.1% better than HKO alone.

## Checks

`task 1/verify_numbers.py`, `task 1/eda_pm2/verify_eda_pm2.py` and `task2/wind_benchmark/verify_t2.py` recompute key numbers independently and print PASS or FAIL for each. The first two end with "ALL CHECKS PASSED" and the third with "10/10 PASS"; the printouts are in `logs/` and `task 1/logs/`.

I tested the folder from a fresh unzip on my laptop with Python 3.10 (pandas 2.3, scikit-learn 1.7, statsmodels 0.15), and every saved result was reproduced exactly. On another set of package versions, a few corrected scores can differ in the fourth decimal place because of small numerical differences in the quantile regression, and in Table W5 cross-validation can then pick a different but equally good setting. The rounded numbers in the report do not change. The folder names `task 1` and `task2` match the paths in the report's Table W11, so I kept them as they are, including the space.
