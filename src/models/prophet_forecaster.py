"""Prophet baselines: one model per commodity on daily shipment volume.

Origin-region weather (7-day trailing max temp, precip) enters as extra
regressors — supply of perishables is weather-driven at origin.
"""
from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import load_config, resolve   # noqa: E402
from src.models.evaluate import summarize     # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

from prophet import Prophet  # noqa: E402

REGRESSORS = ["tmax_7d", "precip_7d"]


def main() -> None:
    cfg = load_config()
    store = resolve(cfg["data"]["processed_dir"]) / "feature_store"
    df = pd.read_parquet(store, columns=["commodity", "date", "volume"] + REGRESSORS)
    df["date"] = pd.to_datetime(df["date"])
    holdout = cfg["scope"]["holdout_days"]

    forecasts, metrics = [], []
    for comm, g in df.groupby("commodity"):
        g = g.sort_values("date").dropna(subset=REGRESSORS)
        cut = g["date"].max() - pd.Timedelta(days=holdout)
        train, test = g[g["date"] <= cut], g[g["date"] > cut]

        p = cfg["prophet"]
        m = Prophet(weekly_seasonality=p["weekly_seasonality"],
                    yearly_seasonality=p["yearly_seasonality"],
                    daily_seasonality=False,
                    seasonality_mode=p["seasonality_mode"],
                    uncertainty_samples=p["uncertainty_samples"])
        for reg in REGRESSORS:
            m.add_regressor(reg)
        m.fit(train.rename(columns={"date": "ds", "volume": "y"})
                   [["ds", "y"] + REGRESSORS])
        fc = m.predict(test.rename(columns={"date": "ds"})[["ds"] + REGRESSORS])

        out = test[["commodity", "date", "volume"]].reset_index(drop=True)
        out["yhat"] = np.clip(fc["yhat"].values, 0, None)
        out["yhat_lower"] = np.clip(fc["yhat_lower"].values, 0, None)
        out["yhat_upper"] = np.clip(fc["yhat_upper"].values, 0, None)
        forecasts.append(out)

        naive = test["date"].map(
            g.set_index("date")["volume"].shift(freq="28D")).values
        mm = summarize(out["volume"], out["yhat"], "prophet"); mm["commodity"] = comm
        mn = summarize(test["volume"], naive, "seasonal_naive"); mn["commodity"] = comm
        metrics += [mm, mn]
        print(f"  {comm}: prophet wMAPE={mm['wmape']:.3f} naive={mn['wmape']:.3f}")

    res = resolve(cfg["data"]["results_dir"]); res.mkdir(parents=True, exist_ok=True)
    pd.concat(forecasts).to_csv(res / "prophet_forecasts.csv", index=False)
    pd.DataFrame(metrics).to_csv(res / "prophet_metrics.csv", index=False)
    print("saved ->", res)


if __name__ == "__main__":
    main()
