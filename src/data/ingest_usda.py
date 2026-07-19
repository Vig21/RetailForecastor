"""Ingestion clients for the three live data sources.

1. USDA Market News (My Market News / MARS) — terminal market produce prices.
   Production path: the official MARS API with a free API key
   (https://mymarketnews.ams.usda.gov/mymarketnews-api) —
   `MarsClient` below. The same data is served keylessly by the MMN site's
   public-data endpoint (used for the initial browser-driven backfill):

     GET /public_data/ajax-search-data-by-report-section/{slug_id}/{b64section}
         ?q=report_begin_date=MM/DD/YYYY:MM/DD/YYYY;commodity=NAME

   where b64section = base64("Report Details"). Responses cap at 1,500 rows;
   the harvester splits date windows adaptively when truncated.

2. USDA AgTransport (Socrata SODA, keyless):
     rfpn-7etz  Refrigerated Truck Volumes (daily, origin district x commodity)
     acar-e3r8  Refrigerated Truck Rates & Availability (weekly, O-D lanes)

3. Open-Meteo archive API (keyless) — daily weather at origin growing regions.
"""
from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import requests

MMN_BASE = "https://mymarketnews.ams.usda.gov"
MARS_BASE = "https://marsapi.ams.usda.gov/services/v1.2"
AGT_BASE = "https://agtransport.usda.gov/resource"
METEO_BASE = "https://archive-api.open-meteo.com/v1/archive"

DETAILS_B64 = base64.b64encode(b"Report Details").decode()

# origin growing regions used for weather features (lat, lon)
ORIGIN_REGIONS = {
    "Salinas_CA": (36.68, -121.66),      # leafy greens, strawberries, broccoli
    "Oxnard_CA": (34.20, -119.18),       # strawberries, celery
    "Central_FL": (27.99, -81.76),       # tomatoes, oranges, watermelons
    "Yuma_AZ": (32.69, -114.62),         # winter vegetables
    "Yakima_WA": (46.60, -120.51),       # apples, grapes
    "Idaho_Falls_ID": (43.49, -112.03),  # potatoes
}


@dataclass
class MarsClient:
    """Official MARS API client (production path; free key via USDA eAuth)."""
    api_key: str
    base: str = MARS_BASE

    def report(self, slug_id: int, begin: str, end: str,
               commodity: str | None = None) -> pd.DataFrame:
        q = f"report_begin_date={begin}:{end}"
        if commodity:
            q += f";commodity={commodity}"
        url = f"{self.base}/reports/{slug_id}/Report Details?q={q}"
        r = requests.get(url, auth=(self.api_key, ""), timeout=60)
        r.raise_for_status()
        return pd.DataFrame(r.json().get("results", []))


def fetch_agtransport(dataset: str, soql: str, page_size: int = 50000,
                      max_pages: int = 100, pause: float = 0.3) -> pd.DataFrame:
    """Paginated SODA pull, e.g. dataset='rfpn-7etz'."""
    frames = []
    for page in range(max_pages):
        url = (f"{AGT_BASE}/{dataset}.json?{soql}"
               f"&$limit={page_size}&$offset={page * page_size}")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        chunk = r.json()
        if not chunk:
            break
        frames.append(pd.DataFrame(chunk))
        if len(chunk) < page_size:
            break
        time.sleep(pause)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_weather(start: str, end: str) -> pd.DataFrame:
    """Daily weather for all origin regions (Open-Meteo archive, keyless)."""
    frames = []
    for name, (lat, lon) in ORIGIN_REGIONS.items():
        r = requests.get(METEO_BASE, params={
            "latitude": lat, "longitude": lon,
            "start_date": start, "end_date": end,
            "daily": "temperature_2m_max,temperature_2m_min,"
                     "precipitation_sum,wind_speed_10m_max",
            "timezone": "America/Chicago",
        }, timeout=120)
        r.raise_for_status()
        d = r.json()["daily"]
        df = pd.DataFrame(d).rename(columns={"time": "date"})
        df["region"] = name
        frames.append(df)
        time.sleep(0.5)
    return pd.concat(frames, ignore_index=True)
