"""Headline report figures."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import load_config, resolve  # noqa: E402


def main() -> None:
    cfg = load_config()
    res = resolve(cfg["data"]["results_dir"])
    figs = resolve(cfg["data"]["figures_dir"]); figs.mkdir(parents=True, exist_ok=True)

    fc = pd.read_csv(res / "prophet_forecasts.csv", parse_dates=["date"])
    lg = pd.read_csv(res / "lgbm_forecasts.csv", parse_dates=["date"])
    for comm in ["Strawberries", "Tomatoes"]:
        p = fc[fc["commodity"] == comm].sort_values("date")
        l = lg[lg["commodity"] == comm].sort_values("date")
        plt.figure(figsize=(10, 5))
        plt.fill_between(p["date"], p["yhat_lower"], p["yhat_upper"],
                         alpha=0.2, color="tab:blue", label="Prophet 80% interval")
        plt.plot(p["date"], p["yhat"], "b--", lw=1.6, label="Prophet")
        plt.plot(l["date"], l["yhat"], "g-.", lw=1.8, label="LightGBM")
        plt.plot(p["date"], p["volume"], "k-", lw=2, label="actual")
        plt.title(f"{comm} — daily US refrigerated shipments, 28-day holdout")
        plt.ylabel("volume (10,000-lb units)"); plt.legend(); plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(figs / f"forecast_{comm.lower()}.png", dpi=150); plt.close()

    lm = pd.read_csv(res / "lgbm_metrics.csv")
    plt.figure(figsize=(7.5, 4.5))
    colors = ["tab:green"] + ["tab:gray"] * (len(lm) - 1)
    plt.bar(lm["model"], lm["wmape"], color=colors)
    for i, v in enumerate(lm["wmape"]):
        plt.text(i, v + .005, f"{v:.3f}", ha="center")
    plt.ylabel("wMAPE (28-day holdout, 12 commodities)")
    plt.title("Volume forecast accuracy vs baselines")
    plt.xticks(rotation=15); plt.tight_layout()
    plt.savefig(figs / "model_accuracy_comparison.png", dpi=150); plt.close()
    print("figures ->", figs)


if __name__ == "__main__":
    main()
