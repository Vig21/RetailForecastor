"""LightGBM panel forecaster: daily shipment volume, all commodities.

Direct 28-day design (all lags >= horizon). Weather, freight-cost and
calendar covariates. Residuals feed the Monte Carlo cold-chain simulation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import load_config, resolve   # noqa: E402
from src.models.evaluate import summarize     # noqa: E402

CATEGORICALS = ["commodity"]


def feature_columns(cfg) -> list[str]:
    feats = [f"lag_{l}" for l in cfg["features"]["lags"]]
    for w in cfg["features"]["rolling_windows"]:
        feats += [f"rmean_28_{w}", f"rstd_28_{w}"]
    feats += ["swd_mean_4", "dow", "month", "woy", "is_weekend",
              "tmax", "tmin", "precip", "wind", "tmax_7d", "tmin_7d",
              "precip_7d", "reefer_rpm", "reefer_avail", "active_districts"]
    return feats + CATEGORICALS


def load_data(cfg):
    store = resolve(cfg["data"]["processed_dir"]) / "feature_store"
    df = pd.read_parquet(store)
    df["date"] = pd.to_datetime(df["date"])
    df["commodity"] = df["commodity"].astype("category")
    return df.dropna(subset=[f"lag_{max(cfg['features']['lags'])}"])


def main() -> None:
    cfg = load_config()
    df = load_data(cfg)
    holdout = cfg["scope"]["holdout_days"]
    cut = df["date"].max() - pd.Timedelta(days=holdout)
    inner = cut - pd.Timedelta(days=holdout)
    feats = feature_columns(cfg)

    tr = df[df["date"] <= inner]
    es = df[(df["date"] > inner) & (df["date"] <= cut)]
    va = df[df["date"] > cut]

    dtr = lgb.Dataset(tr[feats], tr["volume"], categorical_feature=CATEGORICALS)
    des = lgb.Dataset(es[feats], es["volume"], reference=dtr)
    booster = lgb.train(cfg["lightgbm"]["params"], dtr,
                        num_boost_round=cfg["lightgbm"]["num_boost_round"],
                        valid_sets=[des],
                        callbacks=[lgb.early_stopping(
                            cfg["lightgbm"]["early_stopping_rounds"], verbose=False),
                            lgb.log_evaluation(100)])

    pred = np.clip(booster.predict(va[feats]), 0, None)
    out = va[["commodity", "date", "volume"]].copy()
    out["yhat"] = pred

    metrics = pd.DataFrame([
        summarize(out["volume"], out["yhat"], "lightgbm"),
        summarize(out["volume"], va["lag_28"], "naive_lag28"),
        summarize(out["volume"], va["swd_mean_4"], "same_weekday_mean4"),
        summarize(out["volume"], va["rmean_28_28"], "moving_avg_28"),
    ])
    print(metrics.to_string(index=False))

    res = resolve(cfg["data"]["results_dir"]); res.mkdir(parents=True, exist_ok=True)
    out.to_csv(res / "lgbm_forecasts.csv", index=False)
    metrics.to_csv(res / "lgbm_metrics.csv", index=False)
    out.assign(residual=out["volume"] - out["yhat"]).to_csv(
        res / "lgbm_residuals.csv", index=False)
    booster.save_model(str(res / "lgbm_model.txt"))
    (pd.DataFrame({"feature": booster.feature_name(),
                   "gain": booster.feature_importance("gain")})
       .sort_values("gain", ascending=False)
       .to_csv(res / "lgbm_feature_importance.csv", index=False))
    print("saved ->", res)


if __name__ == "__main__":
    main()
