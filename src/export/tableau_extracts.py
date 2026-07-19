"""Tableau-ready extracts (see tableau/DASHBOARD_GUIDE.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import load_config, resolve  # noqa: E402


def main() -> None:
    cfg = load_config()
    res = resolve(cfg["data"]["results_dir"])
    out = resolve("tableau/extracts"); out.mkdir(parents=True, exist_ok=True)

    lg = pd.read_csv(res / "lgbm_forecasts.csv")
    pr = pd.read_csv(res / "prophet_forecasts.csv")
    daily = lg.rename(columns={"yhat": "lgbm"}).merge(
        pr.rename(columns={"yhat": "prophet"})[
            ["commodity", "date", "prophet", "yhat_lower", "yhat_upper"]],
        on=["commodity", "date"], how="outer")
    daily.to_csv(out / "forecast_vs_actual_daily.csv", index=False)

    pm = pd.read_csv(res / "prophet_metrics.csv")
    lm = pd.read_csv(res / "lgbm_metrics.csv"); lm["commodity"] = "ALL"
    pd.concat([pm, lm]).to_csv(out / "forecast_accuracy.csv", index=False)

    for f, name in [("simulation_results.csv", "simulation_policies.csv"),
                    ("simulation_optimal.csv", "simulation_optimal.csv"),
                    ("shap_importance.csv", "shap_importance.csv")]:
        src = res / f
        if src.exists():
            pd.read_csv(src).to_csv(out / name, index=False)

    # full historical series for the demand monitor dashboard
    store = resolve(cfg["data"]["processed_dir"]) / "feature_store"
    hist = pd.read_parquet(store, columns=[
        "commodity", "date", "volume", "tmax", "precip", "reefer_rpm"])
    hist.to_csv(out / "historical_volumes.csv", index=False)
    print("extracts ->", out)
    for p in sorted(out.glob("*.csv")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
