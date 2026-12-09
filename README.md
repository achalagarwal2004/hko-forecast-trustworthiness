# Is the Hong Kong Observatory's forecast trustworthy?

Group project for **COMP3522 Real-Life Data Science** (The University of Hong Kong, Fall 2026), Group A5.
The full write-up is in [`report/A5_Final_Report.pdf`](report/A5_Final_Report.pdf) (52 pages).

**Final report: Assessing Forecast Trustworthiness Across Temperature, Rainfall and Wind:
A Case Study of the Hong Kong Observatory**

Is the Hong Kong Observatory's (HKO) 9-day forecast trustworthy? We evaluate three forecast variables
over 2023–2025. Task 1(a): *reliability* (does the forecast for a day stay stable as the day
approaches?) and *validity* (does it match what happened?). Task 1(b): which factors explain the
errors? Task 2: a benchmark against two global weather models, Japan's JMA and the US GFS, using the
Open-Meteo archive.

| Member | Part |
|---|---|
| Achal Agarwal | Temperature (Task 1 and Task 2); forecast archive parser |
| Lua Xuan Zi (Lea) | Rainfall (Task 1 and Task 2) |
| Wu Pei Ying (Penny) | Wind (Task 1 and Task 2) |
| Chung Dawon | Task 2 data (Open-Meteo); data collection overview; overall conclusion |

## Key findings

* **Pipeline:** three full years (2023–2025) of HKO 9-day forecasts rebuilt from the government's archived
  RSS text feed (the only archived form of the forecast) and matched with observations:
  9,756 temperature, 77,751 rainfall (8 stations) and 10,952 wind (13 stations) forecast–outcome pairs.
* **Temperature:** the forecast daily range changes by only ~0.3 °C between updates, has a mean error of
  ~1.0–1.2 °C up to a week ahead, beats climatology and persistence baselines, and beats JMA and GFS even
  after both models are bias-corrected.
* **Rainfall:** HKO's Probability of Significant Rain is stable in winter, beats the normal for the date on
  the day and one day ahead, and makes fewer wrong rain calls than JMA and GFS (12% vs 14%), although the
  three tie after calibration.
* **Wind:** the forecast force is stable but describes open-sea wind; a station correction fixes most of
  the gap, after which HKO is close to JMA and GFS.
* **Why forecasts fail:** larger errors when the weather changes suddenly, in spring, at longer leads and
  when sunshine differs from the forecast. These factors explain only ~10% of the error, so most misses
  come from weather that could not have been foreseen.

**Methods:** reliability (revision size, spread across lead times, weighted kappa), validity
(MAE/RMSE/bias, hit rate, interval and Brier scores, skill vs climatology and persistence), day-clustered
OLS and logistic regression, random forests and gradient boosting tuned with grouped cross-validation
(train 2023–24, test 2025), Mann–Whitney tests, bootstrap confidence intervals.

## Folder structure

```
hko-forecast-trustworthiness/
├── README.md                   this file
├── report/                     final report (PDF)
├── temperature_submission/     daily temperature range (max − min) at HKO Headquarters
├── rain_submission/            Probability of Significant Rain (PSR), 8 stations
└── wind_submission/            wind force (Beaufort band), 13 stations
```

Each subfolder is **self-contained**: it has its own `README.md`, `requirements.txt`, code, raw data and
saved results, and runs on its own. Nothing is downloaded during a run. Every notebook was saved with
its outputs, so all results can be checked without running any code.

## How to run

All three need Python 3.10 or later and the usual scientific packages (numpy, pandas, scipy,
matplotlib, scikit-learn, statsmodels, jupyter). For each variable, `cd` into its folder first; the
paths inside each folder are relative to it.

| Variable | Folder | Setup | Run | Runtime |
|---|---|---|---|---|
| Temperature | `temperature_submission/` | `pip install -r requirements.txt` | Open `Temperature_Final.ipynb` → Run All (main results); `Temperature_EDA.ipynb` → Run All (EDA, Section 5.1) | ~1 min |
| Rainfall | `rain_submission/` | `pip install -r requirements.txt` | Open notebooks `01_…` to `06_…` in order → Run All each | ~2 min |
| Wind | `wind_submission/` | `pip install -r requirements.txt` | `python run_wind.py` (runs all steps), or open `wind_results.ipynb` → Run All (its first cell runs `run_wind.py`) | ~5–7 min |

Each folder's own README gives the run order, the data sources, the key assumptions, and which file
produces each figure and table in the report.

## Where each part of the report comes from

| Report section | Temperature | Rainfall | Wind |
|---|---|---|---|
| 2–4 Definitions, data, cleaning | `src/forecast_parser.py`, `src/weather_eval.py` | `01_data_pipeline.ipynb` | `task 1/run_all.py` |
| 5 Exploratory data analysis | `Temperature_EDA.ipynb` | `02_eda.ipynb` | `task 1/eda_pm2/` |
| 6 Task 1(a) reliability and validity | `Temperature_Final.ipynb` §2–3 | `03_reliability_validity.ipynb` | `task 1/run_all.py`, `task 1/final_report/` |
| 7 Task 1(b) factors, model tuning | `Temperature_Final.ipynb` §4–5 | `04_regression_factors.ipynb`, `05_hypothesis_tests.ipynb` | `task 1/pm3/`, `task 1/final_report/` |
| 8 Task 2 benchmark | `Temperature_Final.ipynb` §6 | `06_task2_benchmark.ipynb` | `task2/wind_benchmark/`, `task2/pm4_v6/` |
| Report figures and tables | `figures/`, `results/` | `figures/`, `results/` | `figures/`, `results/` |

## Data sources (shared by all three parts)

| Data | Source |
|---|---|
| HKO 9-day forecast, 4,264 archived bulletins (2023–2025) | HKO RSS feed `SeveralDaysWeatherForecast_v2.xml`, DATA.GOV.HK historical archive API |
| Observed daily temperature, rainfall and wind | HKO Open Data / Climatological Information Services |
| JMA and GFS model forecasts, lead times 1–7 days | Open-Meteo Previous Runs API |

Each folder keeps its own copy of the data it needs, so the three parts can be run independently.

## Testing and known differences

Before submission, the whole folder was unzipped into a clean location, every generated file
(results, figures, processed data, logs) was deleted, and all three parts were run again from the raw
data. All notebooks and scripts ran to the end without errors, and all built-in checks passed. This
was done with Python 3.13 (pandas 2.3.3, scikit-learn 1.7.2) and again with the newest packages
(pandas 3.1, scikit-learn 1.9); temperature was also run with Python 3.10.

* **Temperature:** every result file was reproduced exactly (Python 3.10 and 3.13). With the newest
  packages every number quoted in the report is unchanged at the precision reported.
* **Rainfall:** 38 of 39 result files were reproduced exactly. The exception is
  `results/tuning_comparison.csv` (Table R9). The saved file and the saved notebook
  `05_hypothesis_tests.ipynb` match the report, but a re-run gives slightly different
  cross-validation scores on every set of package versions tried (for example, baseline CV R² −0.9%
  instead of −1.6%; tuned random forest tested on 2025, 7.5% instead of 7.9%, with a different chosen
  setting). The conclusion of Section 7.2.5 does not change: every model stays within about 0.3
  percentage points (R²) or 0.01 (AUC) of the simple regression.
* **Rainfall Figure R5** in the report is a presentation version of
  `rain_submission/figures/t1_4_recall_vs_skill_by_station.png`: same data, different panel titles.
* **Wind:** as its README says, a few corrected scores differ in the last digit between package
  versions (for example 10.52 → 10.51), and in Table W5 cross-validation can pick a different but
  equally good setting. The rounded numbers in the report do not change.

## Notes

* Each part was developed by its author in their own environment; tested package versions are in each
  `requirements.txt` or README.
* Common definitions across the three parts: window 2023-01-01 to 2025-12-31; seasons Winter Dec–Feb,
  Spring Mar–Apr, Summer May–Sep, Autumn Oct–Nov; models fitted on 2023–24 and tested on 2025; standard
  errors and bootstrap resamples grouped by target date.

## Data attribution

* Forecasts and observations: Hong Kong Observatory, via [DATA.GOV.HK](https://data.gov.hk) and HKO Open Data.
  Reproduced under the DATA.GOV.HK terms of use.
* JMA and GFS model forecasts: [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
