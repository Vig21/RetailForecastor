# Raw data (pulled live — not committed)

| file | source | contents |
|---|---|---|
| `usda_reefer_volumes.csv` | USDA AgTransport `rfpn-7etz` (Socrata) | daily refrigerated shipment volumes by commodity x origin district, 2018+ |
| `usda_reefer_rates.csv` | USDA AgTransport `acar-e3r8` | weekly reefer truck rates + availability, major O-D lanes |
| `origin_weather.csv` | Open-Meteo archive | daily weather, 6 origin growing regions |
| `usda_terminal_prices.csv` | USDA Market News (MMN) | daily terminal-market wholesale price aggregates by commodity/origin/organic |

Re-pull: `python src/data/refresh_data.py` (AgTransport + weather are keyless;
Market News prices use the MARS API with a free key, or the browser-harvest
path documented in `src/data/ingest_usda.py`).
