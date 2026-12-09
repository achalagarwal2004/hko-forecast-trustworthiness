# Data dictionary — Task 1 wind sub-scope (bulletins issued 2023–2025)

## Main table: `data/wind_forecast_actual.csv`

Built by `src/build_dataset.py`. **One row per (target_date, lead_time_days, station)** — 21,904 rows.
Only the **first bulletin of each issue day** is used (HKO updates ~4 times a day).
The window is defined by **issue date** (2023-01-01 → 2025-12-31, the same 4,264 archived bulletins the
temperature/rainfall scopes use), so target dates run 2023-01-01 → 2026-01-09.

| Column | Meaning | Notes |
|---|---|---|
| `target_date` | The day being forecast | Season is taken from this date |
| `lead_time_days` | Days between issue date and target date, 0–9 | Lead 0 and 9 have fewer rows by design (later bulletins drop "today" and add a 9th day) |
| `station` | `KP` King's Park (urban, sheltered) or `WGL` Waglan Island (offshore, exposed) | HKO HQ has no wind data. The forecast text is identical for both stations; only the observation differs |
| `forecast_wind_category` | HKO word for the forecast (calm/light/moderate/fresh/strong/gale/storm/hurricane) | From HKO's Beaufort table (light = 1–2, moderate = 3–4, fresh = 5, strong = 6–7); for a range, the midpoint rounded half up. A label only — not used in any result |
| `actual_wind_speed_kmh` | Observed daily mean wind speed, km/h | HKO CIS; blank during station outages |
| `actual_wind_direction_deg` | Observed daily prevailing direction, degrees | 360 = North; 0 never occurs |
| `forecast_force_min` / `_max` / `_repr` | Beaufort force range in the text, and its midpoint | e.g. "force 3 to 4" → 3, 4, 3.5. `_repr` is used for reliability |
| `expected_speed_min_kmh` / `_max_kmh` | km/h band implied by the force range, **[min, max)** | HKO table in whole km/h, rounded: force 4 = 20–30 km/h → 19.5 ≤ speed < 30.5 |
| `exposed_force_max` | Stronger force HKO gave for "offshore / high ground" only | Kept out of the band |
| `direction_center_deg` / `direction_half_width_deg` | Forecast compass sector | One direction = 45° wide; "east to northeast" = 90° wide |
| `has_direction` | Forecast states a direction | 3.3% of forecasts don't; those are left out of the direction test |
| `has_change` | Forecast changes during the day ("becoming…") | Band covers both parts, so it is wider |
| `has_exposed_caveat` | Forecast mentions offshore/high ground | 25.2% of forecasts |
| `is_gale_or_above` | Force ≥ 8 (typhoon winds) | Out of scope: 36 rows removed before every result |
| `is_variable`, `used_qualitative_fallback` | Rare parser flags | 2 of 38,376 forecasts used the word-based fallback |
| `*_flag` | HKO completeness flag: `C` complete, `#` incomplete day | `#` days are kept |

## Seasons (Hong Kong)

Spring Mar–May · Summer Jun–Aug · Autumn Sep–Nov · Winter (NE monsoon) Dec–Feb.

## Other tables

| File | One row per | Made by |
|---|---|---|
| `data/intermediate/forecast_wind_parsed.csv` | bulletin × forecast day (38,376) — before keeping one bulletin per day | `build_dataset.py` |
| `data/intermediate/validity_scored.csv` | speed-test row, with hit flag, band width, Winkler score, observed force | `metrics_advanced.py` |
| `reliability/reliability_by_lead.csv` | lead time | `analyse.py` |
| `validity/validity_by_lead.csv`, `validity_overall.csv`, `direction_by_*.csv` | station × lead / station | `analyse.py` |
| `validity/interval_scores.csv`, `skill_vs_baselines.csv`, `direction_circular_stats.csv`, `driver_odds_ratios.csv` | station / model term | `metrics_advanced.py` |
| `seasonal/seasonal_reliability.csv`, `seasonal_validity.csv` | season / season × station | `seasonal_analysis.py` |

## Data-quality facts (full audit: `data/data_quality_report.txt`)

- 1,096 of 1,096 issue days covered; 128 days have fewer than 4 archived bulletins (harmless: only the first is used).
- King's Park outage: direction missing 2025-09-26 → 2025-10-30, speed missing 2025-10-09 → 2025-10-30.
- Waglan outage: 2023-08-11 → 2023-08-15 (both variables).
