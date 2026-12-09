Open-Meteo GFS forecasts for Hong Kong, 2023-2025
==================================================
Made by: Project/Task 2/Code/download_openmeteo.py gfs  (Open-Meteo Previous Runs API, model gfs_seamless)
Same layout and column names as ../open_meteo_jma/, so the two models can be compared directly.

FILES
  gfs_daily_2023_2025.csv    one row per (date, lead_days): 1,096 days x 8 leads = 8,768 rows
  gfs_hourly_2023_2025.csv   one row per (HKT hour, lead_days): raw hourly values

SETTINGS
  Model      GFS (US National Weather Service global model)
  Location   asked for HKO HQ (22.302 N, 114.174 E); nearest GFS point 22.32 N 114.26 E (~9 km east)
             temperatures height-adjusted to HKO HQ (32 m)
  Time zone  Asia/Hong_Kong; a "date" is the HKT calendar day 00:00-23:59
  lead_days  k = value forecast 24*k hours before each hour (0 = latest run, 7 = a week before)

COVERAGE  (important)
  Temperature        2023-01-01 to 2025-12-31, except a gap 2023-12-30 to 2024-01-19 (21 days)
  Everything else    only from 2024-01-20 (lead 1) / 2024-01-26 (lead 7) to 2025-12-31;
                     the archive does not hold GFS rain, wind, cloud etc. for 2023.
  -> rain and wind comparisons with GFS can only use 2024-2025.
  A daily value is blank unless all 24 hours exist.

DAILY COLUMNS
  Same as the JMA file (see ../open_meteo_jma/README.txt), plus four GFS-only columns:
  wind_gust_max_kmh      strongest gust of the day (JMA has no gusts)
  sunshine_hours         forecast hours of sunshine
  shortwave_sum_MJ_m2    total solar radiation
  cape_max_J_kg          max CAPE (atmospheric instability; high = thunderstorm risk)

CAVEATS
  - GFS outputs hourly for the first 5 days and every 3 hours after; later hours are interpolated.
  - Runs about 1.5 C cold on daily highs vs HKO HQ (grid point mixes sea, hills and suburbs).
