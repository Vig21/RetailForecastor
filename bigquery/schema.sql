-- ============================================================
-- BigQuery schema: cold-chain forecasting mart
-- Run: bq query --use_legacy_sql=false < bigquery/schema.sql
-- ============================================================
CREATE SCHEMA IF NOT EXISTS `coldchain_forecasting`
OPTIONS (location='US', description='USDA produce demand & cold-chain mart');

CREATE OR REPLACE TABLE `coldchain_forecasting.fact_shipments` (
  date            DATE NOT NULL,
  commodity       STRING NOT NULL,
  region          STRING,
  origin          STRING,
  district        STRING,
  volume_10klb    FLOAT64
) PARTITION BY date CLUSTER BY commodity;

CREATE OR REPLACE TABLE `coldchain_forecasting.fact_truck_rates` (
  date        DATE NOT NULL,
  origin      STRING,
  destination STRING,
  distance_mi FLOAT64,
  commodity_group STRING,
  week_low    FLOAT64,
  week_high   FLOAT64,
  rate_per_mile FLOAT64,
  availability  FLOAT64
) PARTITION BY date;

CREATE OR REPLACE TABLE `coldchain_forecasting.fact_terminal_prices` (
  date        DATE NOT NULL,
  slug_id     STRING,          -- USDA report id (market)
  commodity   STRING,
  organic     STRING,
  origin      STRING,
  n_quotes    INT64,
  avg_low     FLOAT64,
  avg_high    FLOAT64,
  avg_mostly_low  FLOAT64,
  avg_mostly_high FLOAT64
) PARTITION BY date CLUSTER BY commodity;

CREATE OR REPLACE TABLE `coldchain_forecasting.dim_weather` (
  date   DATE NOT NULL,
  region STRING,
  tmax FLOAT64, tmin FLOAT64, precip FLOAT64, wind FLOAT64
) PARTITION BY date;

CREATE OR REPLACE TABLE `coldchain_forecasting.forecasts` (
  date DATE, commodity STRING, model STRING,
  yhat FLOAT64, yhat_lower FLOAT64, yhat_upper FLOAT64, actual FLOAT64
) PARTITION BY date CLUSTER BY model, commodity;

CREATE OR REPLACE TABLE `coldchain_forecasting.simulation_policies` (
  commodity STRING, z FLOAT64, shelf_life INT64, order_up_to FLOAT64,
  fill_rate FLOAT64, waste_frac FLOAT64, stockout_days FLOAT64,
  holding_cost FLOAT64, stockout_cost FLOAT64, spoilage_cost FLOAT64,
  ordering_cost FLOAT64, total_cost FLOAT64, total_cost_p95 FLOAT64,
  is_optimal BOOL
);
