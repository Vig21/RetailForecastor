"""Shared evaluation metrics for forecast models."""
from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def wmape(y_true, y_pred) -> float:
    """Weighted MAPE — robust to zero-demand days (intermittent retail)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denom) if denom else np.nan


def bias(y_true, y_pred) -> float:
    """Mean forecast bias (positive = over-forecast)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float((y_pred - y_true).mean())


def summarize(y_true, y_pred, label: str) -> dict:
    return {
        "model": label,
        "rmse": round(rmse(y_true, y_pred), 4),
        "mae": round(mae(y_true, y_pred), 4),
        "wmape": round(wmape(y_true, y_pred), 4),
        "bias": round(bias(y_true, y_pred), 4),
    }
