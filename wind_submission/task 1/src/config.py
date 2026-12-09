"""Shared configuration for Task 1 - HKO wind forecast reliability & validity.

COMP3522 group project - wind sub-scope, team-standard window 2023-2025.
All paths are relative to the Task 1 folder, so the folder is self-contained.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # .../task 1

# ---- inputs (raw downloads) ---------------------------------------------
DATA_DIR = BASE_DIR / "data"
DATA_RAW = DATA_DIR / "raw"
RAW_FORECASTS = DATA_RAW / "forecast_rss"      # archived 9-day forecast RSS snapshots
RAW_ACTUALS = DATA_RAW / "actuals"             # HKO daily observation CSVs

# ---- outputs, grouped by what they are for ------------------------------
INTERMEDIATE = DATA_DIR / "intermediate"       # working tables, not results
RELIABILITY = BASE_DIR / "reliability"
VALIDITY = BASE_DIR / "validity"
SEASONAL = BASE_DIR / "seasonal"
LOGS = BASE_DIR / "logs"

MAIN_TABLE = DATA_DIR / "wind_forecast_actual.csv"          # the handoff table
PARSED_TABLE = INTERMEDIATE / "forecast_wind_parsed.csv"
SCORED_TABLE = INTERMEDIATE / "validity_scored.csv"

for _d in (RAW_FORECASTS, RAW_ACTUALS, INTERMEDIATE, RELIABILITY, VALIDITY, SEASONAL, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

# ---- forecast side --------------------------------------------------------
# The data.gov.hk historical archive stores the 9-day forecast as the RSS feed.
# The dataType=fnd JSON endpoint is NOT archived (version-count 0).
FORECAST_RSS_URL = "https://rss.weather.gov.hk/rss/SeveralDaysWeatherForecast_v2.xml"
ARCHIVE_LIST_API = "https://api.data.gov.hk/v1/historical-archive/list-file-versions"
ARCHIVE_GET_API = "https://api.data.gov.hk/v1/historical-archive/get-file"
ARCHIVE_FIRST_DAY = "20210413"   # archive coverage begins here

# Study window = forecast ISSUE dates (bulletins published 2023-01-01..2025-12-31).
# This is the same definition the temperature/rainfall scopes use (same 4,264
# archived bulletins). Because a bulletin looks 0-9 days ahead, bulletins
# issued in late Dec 2025 forecast days up to 2026-01-09.
STUDY_START = "20230101"
STUDY_END = "20251231"

# ---- observation side -----------------------------------------------------
# Station "HKO" (Observatory HQ) publishes NO wind data, so two substitutes:
STATIONS = {"KP": "King's Park", "WGL": "Waglan Island"}
PRIMARY_STATION = "KP"   # reliability compares forecast with forecast; the
                         # forecast text is identical for both stations
CIS_CSV_URL = "https://data.weather.gov.hk/cis/csvfile/{stn}/ALL/daily_{stn}_{var}_ALL.csv"
