"""SHAP explainability for the volume forecaster."""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import load_config, resolve                        # noqa: E402
from src.models.lgbm_forecaster import feature_columns, load_data  # noqa: E402


def main() -> None:
    cfg = load_config()
    res = resolve(cfg["data"]["results_dir"])
    figs = resolve(cfg["data"]["figures_dir"]); figs.mkdir(parents=True, exist_ok=True)

    booster = lgb.Booster(model_file=str(res / "lgbm_model.txt"))
    df = load_data(cfg)
    feats = feature_columns(cfg)
    X = df.sample(n=min(cfg["shap"]["sample_rows"], len(df)), random_state=42)[feats]

    sv = shap.TreeExplainer(booster).shap_values(X)
    shap.summary_plot(sv, X, show=False, max_display=18)
    plt.tight_layout(); plt.savefig(figs / "shap_summary.png", dpi=150); plt.close()
    shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=18)
    plt.tight_layout(); plt.savefig(figs / "shap_bar.png", dpi=150); plt.close()

    imp = (pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(0)})
             .sort_values("mean_abs_shap", ascending=False))
    imp.to_csv(res / "shap_importance.csv", index=False)

    for feat in ["tmax_7d", "precip_7d", "reefer_rpm"]:
        shap.dependence_plot(feat, sv, X, show=False, interaction_index=None)
        plt.tight_layout()
        plt.savefig(figs / f"shap_dependence_{feat}.png", dpi=150); plt.close()
    print(imp.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
