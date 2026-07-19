"""Shared configuration loader for the forecasting engine."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | os.PathLike | None = None) -> dict:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    raw_override = os.environ.get("M5_RAW_DIR")
    if raw_override:
        cfg["data"]["raw_dir"] = raw_override
    return cfg


def resolve(cfg_rel_path: str) -> Path:
    """Resolve a config-relative path against the project root."""
    p = Path(cfg_rel_path)
    return p if p.is_absolute() else PROJECT_ROOT / p
