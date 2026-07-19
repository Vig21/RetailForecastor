"""Load raw pulls + model outputs into BigQuery (see schema.sql).

pip install google-cloud-bigquery ; gcloud auth application-default login
GCP_PROJECT=<proj> python bigquery/load_to_bigquery.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve  # noqa: E402

from google.cloud import bigquery  # noqa: E402


def load(client, ds, table, df, part=None):
    cfgj = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    if part:
        cfgj.time_partitioning = bigquery.TimePartitioning(field=part)
    client.load_table_from_dataframe(df, f"{ds}.{table}", job_config=cfgj).result()
    print(f"{table}: {len(df):,} rows")


def main() -> None:
    cfg = load_config()
    raw = resolve(cfg["data"]["raw_dir"]); res = resolve(cfg["data"]["results_dir"])
    project = os.environ.get("GCP_PROJECT", cfg["bigquery"]["project"])
    client = bigquery.Client(project=project)
    ds = f"{project}.{cfg['bigquery']['dataset']}"
    bq_ds = bigquery.Dataset(ds); bq_ds.location = cfg["bigquery"]["location"]
    client.create_dataset(bq_ds, exists_ok=True)

    vol = pd.read_csv(raw / "usda_reefer_volumes.csv", parse_dates=["date"])
    vol = vol.rename(columns={"vol": "volume_10klb"})
    load(client, ds, "fact_shipments", vol, part="date")

    rates = pd.read_csv(raw / "usda_reefer_rates.csv", parse_dates=["date"])
    rates = rates.rename(columns={"distance": "distance_mi",
                                  "commodity": "commodity_group",
                                  "weeklow": "week_low", "weekhigh": "week_high",
                                  "rpm": "rate_per_mile"})
    load(client, ds, "fact_truck_rates",
         rates[["date", "origin", "destination", "distance_mi",
                "commodity_group", "week_low", "week_high",
                "rate_per_mile", "availability"]], part="date")

    wx = pd.read_csv(raw / "origin_weather.csv")
    wx.columns = [c.split(" ")[0] for c in wx.columns]
    wx = wx.rename(columns={"time": "date", "temperature_2m_max": "tmax",
                            "temperature_2m_min": "tmin",
                            "precipitation_sum": "precip",
                            "wind_speed_10m_max": "wind"})
    wx["date"] = pd.to_datetime(wx["date"])
    load(client, ds, "dim_weather", wx, part="date")

    prices_path = raw / "usda_terminal_prices.csv"
    if prices_path.exists():
        p = pd.read_csv(prices_path)
        p["date"] = pd.to_datetime(p["report_date"], format="%m/%d/%Y")
        load(client, ds, "fact_terminal_prices", p.drop(columns=["report_date"]),
             part="date")

    lg = pd.read_csv(res / "lgbm_forecasts.csv", parse_dates=["date"])
    pr = pd.read_csv(res / "prophet_forecasts.csv", parse_dates=["date"])
    fc = pd.concat([
        lg.rename(columns={"volume": "actual"}).assign(
            model="lightgbm", yhat_lower=pd.NA, yhat_upper=pd.NA),
        pr.rename(columns={"volume": "actual"}).assign(model="prophet"),
    ])[["date", "commodity", "model", "yhat", "yhat_lower", "yhat_upper", "actual"]]
    load(client, ds, "forecasts", fc, part="date")

    simres = pd.read_csv(res / "simulation_results.csv")
    opt = pd.read_csv(res / "simulation_optimal.csv")[["commodity", "z"]]
    opt["is_optimal"] = True
    simres = simres.merge(opt, on=["commodity", "z"], how="left")
    simres["is_optimal"] = simres["is_optimal"].fillna(False)
    load(client, ds, "simulation_policies", simres)
    print("done:", ds)


if __name__ == "__main__":
    main()
