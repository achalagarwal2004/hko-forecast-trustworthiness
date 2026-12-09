Open-Meteo JMA forecasts for Hong Kong, 2023-2025
==================================================
Made by: Project/Task 2/Code/download_openmeteo.py jma  (Open-Meteo Previous Runs API, model jma_seamless)

FILES
  jma_daily_2023_2025.csv    one row per (date, lead_days): 1,096 days x 8 leads = 8,768 rows
  jma_hourly_2023_2025.csv   one row per (HKT hour, lead_days): 210,432 rows (raw hourly values)

SETTINGS
  Location   HKO HQ (22.302 N, 114.174 E), temperatures height-adjusted to 32 m
  Grid cell  JMA global model, 0.5 deg (~55 km), cell centred at 22.5 N 114.0 E (near Shenzhen Bay)
  Time zone  Asia/Hong_Kong; a "date" is the HKT calendar day 00:00-23:59
  lead_days  k = value forecast 24*k hours before each hour (0 = latest run, 7 = a week before).
             JMA has no lead 8. HKO's lead k is one bulletin issued ~07:45, k days before.

DAILY COLUMNS
  temp_max_C / temp_min_C / temp_range_C / temp_mean_C   2 m air temperature (max-min = range)
  apparent_temp_max_C / apparent_temp_min_C              "feels like" temperature
  wet_bulb_max_C                                          wet-bulb temperature (heat stress)
  rh_min_pct / rh_max_pct / rh_mean_pct                   relative humidity (HKO forecasts an RH range too)
  dew_point_mean_C, vpd_mean_kPa                          dew point, vapour pressure deficit (dryness)
  precip_total_mm / precip_max_hourly_mm / precip_hours   rain total, wettest hour, hours with >= 0.1 mm
  weather_code_max                                        most severe WMO code of the day (0-3 dry/cloud,
                                                          51-55 drizzle, 61-65 rain; JMA never gives thunderstorm codes)
  cloud_cover_mean_pct                                    total cloud cover (no low/mid/high split for JMA)
  pressure_msl_mean_hPa / surface_pressure_mean_hPa       air pressure
  wind_mean_kmh / wind_max_kmh                            10 m wind speed (hourly means, not gusts)
  wind_dir_circmean_deg                                   average direction, every hour counted equally
  wind_dir_dominant_deg                                   average direction weighted by wind speed

CAVEATS
  - JMA's global model outputs every 6 h (02, 08, 14, 20 HKT); the hours between are interpolated,
    so daily max/min rest on 4 real values per day and tend to miss the true peak/low.
  - The 55 km grid cell is part sea, part countryside; expect a cold bias vs urban HKO HQ
    (daily max about -1 C, daily min about -0.8 C at lead 1).
  - Not available from JMA for Hong Kong: wind gusts, sunshine/radiation, rain probability,
    visibility, low/mid/high cloud, upper-air levels. rain/showers/snowfall were left out because
    rain = precipitation, and showers and snowfall are always 0 here.
  - Rain and wind match Dawon's first files exactly (and fill their 11 blank rain cells);
    temperatures are 0.2 C lower because they are adjusted to 32 m instead of sea level.
