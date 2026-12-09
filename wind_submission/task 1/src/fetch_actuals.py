"""Download HKO daily mean wind speed (WSPD) and prevailing direction (PDIR).

NOTE: station code "HKO" (Observatory HQ) has NO wind data - the URL 301s to
www.hko.gov.hk and 404s there. HKO HQ is absent from all 29 stations in both
the daily mean wind speed and daily prevailing wind direction datasets, so the
wind sub-scope cannot use the same reference station as the temperature and
rainfall sub-scopes. See README for the substitution and its consequences.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def fetch(stn: str, var: str) -> Path:
    url = cfg.CIS_CSV_URL.format(stn=stn, var=var)
    r = requests.get(url, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"{stn}/{var}: HTTP {r.status_code} for {url}")
    out = cfg.RAW_ACTUALS / f"daily_{stn}_{var}_ALL.csv"
    out.write_bytes(r.content)
    print(f"[ok] {out.name}  {len(r.content):,} bytes")
    return out


def main() -> None:
    for stn in cfg.STATIONS:
        for var in ("WSPD", "PDIR"):
            fetch(stn, var)


if __name__ == "__main__":
    main()
