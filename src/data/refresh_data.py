"""Refresh raw data from the live sources (run on any machine with
open internet; AgTransport and Open-Meteo need no credentials)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import load_config, resolve                      # noqa: E402
from src.data.ingest_usda import (fetch_agtransport, fetch_weather,  # noqa: E402
                                  MarsClient)

COMMS = ("('Strawberries','Apples','Grapes','Oranges','Cantaloupes',"
         "'Avocados','Watermelons','Tomatoes','Cucumbers','Celery',"
         "'Broccoli','Potatoes')")


def main() -> None:
    cfg = load_config()
    raw = resolve(cfg["data"]["raw_dir"]); raw.mkdir(parents=True, exist_ok=True)

    vol = fetch_agtransport(
        "rfpn-7etz",
        "$select=date,commodity,region,origin,district,sum(tenkunits) as vol"
        f"&$where=commodity in {COMMS} and date>='2018-01-01'"
        "&$group=date,commodity,region,origin,district&$order=date")
    vol.to_csv(raw / "usda_reefer_volumes.csv", index=False)
    print("volumes:", len(vol))

    rates = fetch_agtransport(
        "acar-e3r8",
        "$where=destination in('CHICAGO','LOS ANGELES','ATLANTA','NEW YORK')"
        " and date>='2018-01-01'&$order=date")
    rates.to_csv(raw / "usda_reefer_rates.csv", index=False)
    print("rates:", len(rates))

    wx = fetch_weather("2018-01-01", str(cfg.get("end_date", "2026-07-17")))
    wx.to_csv(raw / "origin_weather.csv", index=False)
    print("weather:", len(wx))

    import os
    key = os.environ.get("MARS_API_KEY")
    if key:
        client = MarsClient(key)
        frames = []
        for slug in cfg["scope"]["markets"]:
            for comm in cfg["scope"]["commodities"]:
                frames.append(client.report(int(slug), "01/01/2022",
                                            "12/31/2026", comm))
        import pandas as pd
        pd.concat(frames).to_csv(raw / "usda_terminal_prices_raw.csv",
                                 index=False)
        print("prices: pulled via MARS API")
    else:
        print("prices: set MARS_API_KEY to pull via the official API "
              "(or use the browser-harvest path in ingest_usda.py)")


if __name__ == "__main__":
    main()
