# Perishable Produce Demand Forecasting & Cold-Chain Simulation Engine

End-to-end demand forecasting and spoilage-aware inventory optimization for
fresh produce, built entirely on **live U.S. government data pulled from
source APIs** — no prepared/competition datasets.

**Stack:** Python · PySpark · Prophet · LightGBM · SHAP · NumPy Monte Carlo ·
BigQuery · Tableau

## Data (all real, all pulled live)

| source | what | grain |
|---|---|---|
| **USDA AgTransport** (Socrata `rfpn-7etz`) | refrigerated truck/rail shipment volumes | daily x commodity x origin district, 2018–present |
| **USDA AgTransport** (`acar-e3r8`) | reefer truck rates & availability | weekly O-D lanes |
| **USDA Market News** (My Market News / MARS) | terminal-market wholesale prices | daily x commodity x origin x organic, Chicago & LA |
| **Open-Meteo** archive | origin-region weather | daily, 6 growing regions |

12 commodities: strawberries, tomatoes, avocados, broccoli, celery,
cucumbers, grapes, apples, oranges, cantaloupes, watermelons, potatoes.

```
 AgTransport ─┐                       ┌─ Prophet (per commodity,
 Market News ─┤   PySpark ETL         │   weather regressors)
 Open-Meteo  ─┴─► feature store ──────┼─ LightGBM (panel, direct
                  (37k daily rows,    │   28-day, leak-free lags)
                   weather + freight  │       │
                   + price layers)    │     SHAP
                                      ▼       ▼
                        Spoilage-aware Monte Carlo cold-chain sim
                        (age-tracked FIFO, shelf-life write-offs,
                         stochastic reefer lead times, 10k runs)
                                      │
                          BigQuery mart + Tableau workbook
```

## Results (28-day holdout, executed July 2026)

**Volume forecasting** (daily national refrigerated shipments, 12 commodities):

| model | RMSE | wMAPE |
|---|---|---|
| **LightGBM** | **474** | **0.274** |
| same-weekday-4wk mean | 485 | 0.293 |
| naive lag-28 | 591 | 0.359 |
| 28-day moving average | 937 | 0.574 |

Prophet (with origin-weather regressors) beats seasonal-naive on **8 of 12**
commodities — e.g. strawberries 0.138 vs 0.183, avocados 0.467 vs 0.899.
Transition-season commodities (cantaloupes) remain hard and are flagged for
per-series model selection.

**Cold-chain simulation** (order-up-to policy, 3-day review, stochastic 2–7
day reefer transit, age-tracked FIFO with commodity shelf lives 7–90 days,
10,000 Monte Carlo runs per cell):

| safety stock z | fill rate | spoilage waste | 28-day portfolio cost |
|---|---|---|---|
| 0.00 | 95.3% | 0.5% | $44.0M |
| 1.65 | 98.6% | 1.4% | $24.9M |
| 1.96 | 98.8% | 1.6% | **$24.7M** (grid minimum) |
| 2.33 | 99.0% | 1.9% | $25.1M (waste overtakes service) |
| **per-commodity optimal mix** | **98.8%** | **0.6%** | **$21.0M (−52%)** |

The interior optimum is the perishables signature: unlike durable goods,
raising safety stock past z≈2 *increases* total cost because spoilage growth
outpaces stockout savings. Short-shelf commodities (strawberries, 7 days)
optimize differently than long-shelf ones (potatoes, 90 days) — the
per-commodity policy table is `results/simulation_optimal.csv`.

**SHAP drivers:** demand momentum (`lag_28`, `swd_mean_4`), harvest breadth
(`active_districts` — number of shipping districts, a supply-season signal),
commodity identity, then week-of-year and origin weather.

## Repo layout
```
config.yaml                     scope, shelf lives, model + sim parameters
run_pipeline.py                 etl → prophet → lgbm → shap → simulate → figures → tableau
src/data/ingest_usda.py         MARS/AgTransport/Open-Meteo clients + endpoint docs
src/data/refresh_data.py        one-command live re-pull
src/etl/spark_pipeline.py       PySpark feature store build
src/models/{prophet,lgbm}_forecaster.py
src/explain/shap_analysis.py
src/simulation/monte_carlo.py   spoilage-aware perishable inventory sim
src/export/{figures,tableau_extracts}.py
bigquery/                       schema DDL, loader, analytical SQL
tableau/                        extracts + 4-dashboard build guide
results/, reports/figures/      executed outputs (committed for reference)
```

## Quickstart
```bash
pip install -r requirements.txt      # Java 11/17 for PySpark
python src/data/refresh_data.py      # live pull (AgTransport + weather keyless)
python run_pipeline.py
```
Prices: register free at https://mymarketnews.ams.usda.gov for a MARS API
key (`MARS_API_KEY=... python src/data/refresh_data.py`), or see the keyless
browser-harvest path documented in `src/data/ingest_usda.py`.

## Design notes
- **Leak-free direct multi-horizon:** all demand lags ≥ 28-day horizon; one
  model scores the whole holdout with no recursion.
- **Weather as a supply covariate:** each commodity maps to its dominant
  origin growing region; 7-day trailing temperature/precip enter both models.
- **Empirical uncertainty:** Monte Carlo demand = forecast + bootstrapped
  residuals (fat tails preserved), lead times ~ Triangular(2,4,7).
- **Spoilage modeled honestly:** age-bucket FIFO inventory; expired stock is
  written off at salvage value — this is what creates the interior optimum.
- **Live-source ingestion:** every byte traces to a public government API;
  `ingest_usda.py` documents endpoints, caps, and the adaptive
  window-splitting used to respect them.

## Data licenses
USDA Market News and AgTransport data are U.S. public domain. Open-Meteo is
CC-BY 4.0 (non-commercial use).
