"""PySpark ETL for the perishable cold-chain engine.

Inputs (data/raw/):
    usda_reefer_volumes.csv  daily refrigerated shipment volumes by
                             commodity x origin district (USDA AgTransport,
                             10,000-lb units)
    usda_reefer_rates.csv    weekly refrigerated truck rates by O-D lane
    origin_weather.csv       daily weather at 6 origin growing regions
    usda_terminal_prices.csv daily terminal-market price aggregates
                             (USDA Market News, browser-harvested)

Output: data/processed/feature_store (Parquet) — a daily commodity panel
with leak-safe demand lags, weather, freight-cost and calendar features.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from pyspark.sql import SparkSession, functions as F, Window  # noqa: E402

from src.config import load_config, resolve  # noqa: E402

# commodity -> dominant origin weather region (simplification: primary
# US growing region by volume; see notebook for the volume-share analysis)
COMMODITY_REGION = {
    "Strawberries": "Oxnard_CA", "Broccoli": "Salinas_CA",
    "Celery": "Oxnard_CA", "Cucumbers": "Central_FL",
    "Tomatoes": "Central_FL", "Watermelons": "Central_FL",
    "Oranges": "Central_FL", "Cantaloupes": "Yuma_AZ",
    "Grapes": "Yakima_WA", "Apples": "Yakima_WA",
    "Avocados": "Oxnard_CA", "Potatoes": "Idaho_Falls_ID",
}


def build_spark(cfg: dict) -> SparkSession:
    return (
        SparkSession.builder.appName("produce-etl")
        .master(cfg["spark"]["master"])
        .config("spark.driver.memory", cfg["spark"]["driver_memory"])
        .config("spark.sql.shuffle.partitions", cfg["spark"]["shuffle_partitions"])
        .getOrCreate()
    )


def load_volumes(spark, raw):
    v = spark.read.csv(str(raw / "usda_reefer_volumes.csv"), header=True)
    v = (v.withColumn("date", F.to_date(F.substring("date", 1, 10)))
          .withColumn("vol", F.col("vol").cast("double")))
    # daily national volume per commodity (all origins, TRUCK+RAIL modes)
    daily = (v.groupBy("commodity", "date")
              .agg(F.sum("vol").alias("volume"),
                   F.countDistinct("district").alias("active_districts")))
    return daily


def load_rates(spark, raw):
    r = spark.read.csv(str(raw / "usda_reefer_rates.csv"), header=True)
    r = (r.withColumn("date", F.to_date(F.substring("date", 1, 10)))
          .withColumn("rpm", F.col("rpm").cast("double"))
          .withColumn("availability", F.col("availability").cast("double")))
    # weekly national freight index: mean rate-per-mile + availability
    wk = (r.groupBy(F.weekofyear("date").alias("woy"),
                    F.year("date").alias("yr"))
           .agg(F.avg("rpm").alias("reefer_rpm"),
                F.avg("availability").alias("reefer_avail")))
    return wk


def load_weather(spark, raw):
    w = spark.read.csv(str(raw / "origin_weather.csv"), header=True)
    cols = {c: c.split(" ")[0] for c in w.columns}
    for old, new in cols.items():
        w = w.withColumnRenamed(old, new)
    return (w.withColumn("date", F.to_date("time"))
             .select("region", "date",
                     F.col("temperature_2m_max").cast("double").alias("tmax"),
                     F.col("temperature_2m_min").cast("double").alias("tmin"),
                     F.col("precipitation_sum").cast("double").alias("precip"),
                     F.col("wind_speed_10m_max").cast("double").alias("wind")))


def load_prices(spark, raw):
    p_path = raw / "usda_terminal_prices.csv"
    if not p_path.exists():
        return None
    p = spark.read.csv(str(p_path), header=True)
    p = (p.withColumn("date", F.to_date("report_date", "MM/dd/yyyy"))
          .withColumn("avg_low", F.col("avg_low").cast("double"))
          .withColumn("avg_high", F.col("avg_high").cast("double")))
    # national daily wholesale mid-price per commodity (across markets/origins)
    return (p.groupBy("commodity", "date")
             .agg(F.avg((F.col("avg_low") + F.col("avg_high")) / 2)
                   .alias("wholesale_mid"),
                  F.sum("n_quotes").alias("n_quotes")))


def engineer(daily, wk_rates, weather, prices, cfg):
    # dense calendar grid per commodity (volumes are ~business-daily)
    cal = (daily.groupBy("commodity")
                .agg(F.min("date").alias("d0"), F.max("date").alias("d1"))
                .withColumn("date", F.explode(F.sequence("d0", "d1")))
                .select("commodity", "date"))
    df = (cal.join(daily, ["commodity", "date"], "left")
             .withColumn("volume", F.coalesce("volume", F.lit(0.0)))
             .withColumn("active_districts",
                         F.coalesce("active_districts", F.lit(0))))

    # calendar features
    df = (df.withColumn("dow", F.dayofweek("date"))
            .withColumn("month", F.month("date"))
            .withColumn("woy", F.weekofyear("date"))
            .withColumn("yr", F.year("date"))
            .withColumn("is_weekend", F.dayofweek("date").isin(1, 7).cast("int")))

    # weather at the commodity's dominant origin, plus 7-day trailing stats
    region_map = F.create_map(*sum(
        ([F.lit(k), F.lit(v)] for k, v in COMMODITY_REGION.items()), []))
    df = df.withColumn("region", region_map[F.col("commodity")])
    df = df.join(weather, ["region", "date"], "left")
    wwin = (Window.partitionBy("commodity").orderBy("date")
                  .rowsBetween(-6, 0))
    for c in ["tmax", "tmin", "precip"]:
        df = df.withColumn(f"{c}_7d", F.avg(c).over(wwin))

    # freight cost (weekly index)
    df = df.join(wk_rates, ["woy", "yr"], "left")

    # wholesale price layer (if harvested)
    if prices is not None:
        df = df.join(prices, ["commodity", "date"], "left")

    # leak-safe volume lags + rollings on lag-28
    w = Window.partitionBy("commodity").orderBy("date")
    for lag in cfg["features"]["lags"]:
        df = df.withColumn(f"lag_{lag}", F.lag("volume", lag).over(w))
    for win in cfg["features"]["rolling_windows"]:
        rw = (Window.partitionBy("commodity").orderBy("date")
                    .rowsBetween(-(win - 1), 0))
        df = df.withColumn(f"rmean_28_{win}", F.avg("lag_28").over(rw))
        df = df.withColumn(f"rstd_28_{win}", F.stddev("lag_28").over(rw))

    # same-weekday-last-4-weeks mean (strong weekly pattern in shipments)
    df = df.withColumn(
        "swd_mean_4",
        (F.col("lag_28")
         + F.lag("volume", 35).over(w)
         + F.lag("volume", 42).over(w)
         + F.lag("volume", 49).over(w)) / 4.0)
    return df


def main() -> None:
    cfg = load_config()
    spark = build_spark(cfg)
    spark.sparkContext.setLogLevel("ERROR")
    raw = resolve(cfg["data"]["raw_dir"])

    daily = load_volumes(spark, raw)
    wk = load_rates(spark, raw)
    weather = load_weather(spark, raw)
    prices = load_prices(spark, raw)

    df = engineer(daily, wk, weather, prices, cfg)
    out = resolve(cfg["data"]["processed_dir"]) / "feature_store"
    df.repartition(4).write.mode("overwrite").parquet(str(out))
    n = spark.read.parquet(str(out)).count()
    print(f"feature store written: {out} ({n:,} rows)")
    spark.stop()


if __name__ == "__main__":
    main()
