# COMP3522 Group A5 — Temperature (Achal Agarwal)

Is the Hong Kong Observatory's temperature forecast trustworthy? This folder evaluates the **daily
temperature range** (maximum − minimum) in HKO's 9-day forecast at HKO Headquarters, 2023–2025: its
*reliability* (does the forecast for a day stay stable as the day approaches?) and *validity* (does it
match what happened?) for Task 1(a), which factors explain the misses for Task 1(b), and a benchmark
against two global models (JMA, GFS) for Task 2.

The code rebuilds every temperature number, table and figure in the final report (Sections 2.3, 3.1–3.3,
4.1–4.4, 5.1, 6.1, 7.1, 8.2 and 9.1; Tables 9–16; Figures 1–4) from the raw data.

## Setup

1. Python 3.10 or later (tested with Python 3.10, 3.13 and 3.14).
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Open this folder in Jupyter (`jupyter notebook`) or VS Code, so that paths like `src/` and
   `data/raw/...` resolve.

## Run order

Open each notebook and choose **Run All** (or **Kernel → Restart & Run All**). Both notebooks were
saved with their outputs, so the results can be checked without running anything. The results are also
already in `results/` and `figures/`.

| # | Notebook | What it does | Main outputs | Runtime |
|---|---|---|---|---|
| 1 | `Temperature_Final.ipynb` | **Main notebook.** Parses the 4,264 archived bulletins, merges them with observations, then Task 1(a) reliability and accuracy, Task 1(b) factors (5 hypotheses × 4 methods), model tuning and experiments, Task 2 benchmark and fair test; the last section copies the report figures and tables | `data/processed/merged_forecast_actual.csv` (9,756 rows), `output/`, `results/`, `figures/` | ~1 min |
| 2 | `Temperature_EDA.ipynb` | Exploratory analysis behind Section 5.1: the observed range, errors by month and lead time, rounding, the 8-station comparison | `output/eda/` | < 1 min |

The two notebooks are independent; each builds the merged table from the raw data itself.
Command-line alternative: `python -m nbconvert --to notebook --execute --inplace Temperature_*.ipynb`

The main notebook calls these scripts in `src/`, in this order. Each step reads only files written by
earlier steps.

| Notebook section | Script (in `src/`) | What it does | Output |
|---|---|---|---|
| 1 Data engineering | `forecast_parser.py`, `weather_eval.py` | Text parser for the RSS bulletins (year inferred, Dec → Jan handled); keeps the morning bulletin (lead 0–8); merges with observations; adds "normal for the date" (1993–2022) and "same as yesterday" | `data/processed/merged_forecast_actual.csv` |
| 2–3 Task 1(a) | `weather_eval.py`, `pm4_task1_charts.py`, `report_outputs.py` | Revision between consecutive forecasts; error by lead time against both simple forecasts; Figure 1 | `output/pm4/figures/`, `output/eda/figures/` |
| 4 Task 1(b) | `task1b_factors.py` | H1–H5: group tests (one value per day), regression with errors grouped by day, big-miss logistic model, Random Forest (train 2023–24, test 2025), same direction every year | `output/pm3/` |
| 5 Tuning and experiments | `final_model_experiments.py` | 6-fold cross-validation on 2023–24 with whole months as groups (GroupKFold), grid search for Random Forest and gradient boosting, one test on 2025; forecast-time-only models and the model-disagreement flag | `output/final/` |
| 6 Task 2 | `task2_temperature.py`, `pm4_task2_by_month.py`, `pm4_temperature.py` | HKO vs JMA vs GFS on the same 7,420 forecast–day pairs (leads 1–7); patterns by year, season, month and lead; fair test (each source corrected on 2023–24, scored on 2025) | `output/task2/`, `output/pm4/` |
| 8 Report outputs | `report_outputs.py` | Copies the report figures to `figures/` and the tables behind the report to `results/` | `figures/`, `results/` |

The folder names `pm3`, `pm4` and `final` are the progress meetings where each step was first presented;
the code was kept as it was for those meetings.

## Data (`data/raw/`)

Everything the code reads is in this folder, so nothing is downloaded during a run.

| File | Source | Used for |
|---|---|---|
| `forecast_archive/<year>/*.xml` (4,264 files) | HKO 9-day forecast RSS feed (`SeveralDaysWeatherForecast_v2.xml`), DATA.GOV.HK historical archive API, about 4 snapshots per day | HKO temperature forecasts issued 2023–2025, lead times 0–8 |
| `CLMMAXT_<STN>_.csv`, `CLMMINT_<STN>_.csv` | HKO Open Data, daily maximum and minimum temperature | Ground truth at HKO HQ; 1993–2022 for the "normal for the date"; 7 other stations (KP, SHA, TKL, LFS, HKA, CCH, WGL) for the spatial check |
| `RYES_daily_2023_2025.csv` | HKO daily weather report (King's Park sunshine; HKO rain and humidity) | Sunshine surprise (H4) and rain days |
| `open_meteo_jma/jma_daily_2023_2025.csv`, `open_meteo_gfs/gfs_daily_2023_2025.csv` | Open-Meteo Previous Runs API (JMA Seamless, GFS Seamless), grid point at HKO HQ, adjusted to station height | Task 2 model forecasts, leads 1–7 (each folder has a README with columns and caveats) |

The raw data can be downloaded again with the scripts in `src/` (they need `requests`):
`download_forecast_archive.py` (HKO archive, about 5 minutes), `download_daily_sunshine.py` and
`download_openmeteo.py jma|gfs` (about 3 minutes each; also writes the hourly files, which are not
needed for the analysis and are left out here to keep the folder small).

## Key assumptions

* **One forecast per day:** the morning bulletin (~07:45 HKT; the last bulletin before noon that still
  lists today), giving lead times 0–8. 8 of 1,096 days have no morning bulletin and are dropped.
* **Range** = forecast maximum − forecast minimum (HKO gives whole degrees). **Error** = forecast −
  observed; accuracy uses the mean absolute error (MAE).
* **Baselines:** "normal for the date" = 1993–2022 day-of-year average (the 30 years before the window,
  so it never sees the days it is scored on); "same as yesterday" = the last fully observed day before
  the forecast was issued.
* **Seasons** follow the group report: Winter Dec–Feb, Spring Mar–Apr, Summer May–Sep, Autumn Oct–Nov.
* **Sudden change** = the observed range moves ≥ 1.9 °C from the day before (top 25%). **Sunshine
  surprise** = King's Park sunshine ≥ 3 h different from what the forecast sky wording implies. A **big
  miss** is a range error of 2 °C or more.
* Standard errors and bootstrap resamples are grouped by target date, because one day appears in up to
  nine rows. Models are fitted on 2023–24 and tested once on 2025.
* Task 2 uses only days where all three sources have a forecast (7,420 forecast–day pairs).

## Figures and tables used in the report

| Report | File |
|---|---|
| Figure 1 (Section 5.1) | `figures/Figure_1_error_by_month_and_lead.png` |
| Figure 2 (Section 6.1.2) | `figures/Figure_2_error_vs_simple_forecasts.png` |
| Figure 3 (Section 7.1.3) | `figures/Figure_3_problem_days.png` |
| Figure 4 (Section 8.2.4) | `figures/Figure_4_fair_test_2025.png` |
| Table 9, Table 10 | `results/Table_9_reliability_by_lead.csv`, `results/Table_10_accuracy_by_lead.csv` |
| Table 12 and Section 7.1.4 | `results/Table_12_*.csv`, `results/Section_7.1.4_explained_step_by_step.csv` |
| Table 13 | `results/Table_13_model_comparison.csv` |
| Table 15 | `results/Table_15_task2_accuracy_by_lead.csv`, `results/Table_15_task2_head_to_head.csv` |
| Table 16 | `results/Table_16_fair_test_2025.csv` |
| Section 5.1 (8 stations) | `output/eda/station_validity.csv` |

The full output of every step stays in `output/<step>/`.

## Tested results (for checking the report)

* Reliability: the forecast range changes by 0.27–0.34 °C per update and stays the same 68–74% of the
  time; the final update (1 day → same day) changes it by 0.64 °C (54% of days).
* Accuracy: range MAE 0.92 °C on the day → 1.31 °C eight days ahead. HKO beats "normal for the date"
  (≈ 1.28 °C) up to 7 days ahead and "same as yesterday" at every lead.
* Factors: H1 lead time, H2 sudden change, H3 spring and H4 sunshine surprise pass all five checks; rain
  is rejected and PSR not confirmed. Together they explain 10.6% of the variation in error.
* Tuning (2025): linear regression 9.2%, Random Forest 6.4% → 7.8% after tuning, gradient boosting 4.4%.
  With forecast-time information only, at most 3% (big-miss AUC ≈ 0.60); forecasts flagged as top-20%
  risk by model disagreement had big misses on 28% of days, against 14% otherwise.
* Task 2 (7,420 pairs): range MAE one day ahead HKO 1.02, GFS 1.44, JMA 1.67 °C; HKO is better at
  every lead. Fair test on 2025: HKO 1.12, corrected GFS 1.20, corrected JMA 1.21 °C; combining all
  three (1.09) is not a significant gain.

## Reproducibility

The analysis uses fixed random seeds, and the cross-validation folds (whole calendar months) are
written out in `src/final_model_experiments.py`, so they do not depend on how a computer breaks ties
between months of equal size. A fresh run of this folder from a clean copy reproduced the merged table
and every result file exactly with Python 3.10 and 3.13 (pandas 2.3.3, scikit-learn 1.7.2, statsmodels
0.15.0). With the newest packages (pandas 3.1, scikit-learn 1.9) everything runs and every number
quoted in the report is unchanged at the precision reported. A few unrounded values move slightly:
model-tuning scores in the third decimal place, and the share of days on which HKO is closer than a
model by up to 0.6 percentage points (some days are near-ties).
