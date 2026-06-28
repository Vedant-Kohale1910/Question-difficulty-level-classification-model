"""
utils.py
========
Small shared helpers: configuration loading and difficulty-band mapping.
Kept dependency-light so every module (training, inference, web app) can use it.
"""
from __future__ import annotations

import os
from functools import lru_cache

import yaml

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Default bands; overridden by config.yaml when present.
DEFAULT_BANDS = [
    {"name": "Foundational", "min": 0, "max": 10, "color": "#16a34a"},
    {"name": "Easy", "min": 11, "max": 25, "color": "#eab308"},
    {"name": "Intermediate", "min": 26, "max": 50, "color": "#f97316"},
    {"name": "Advanced", "min": 51, "max": 75, "color": "#ef4444"},
    {"name": "Expert", "min": 76, "max": 100, "color": "#b91c1c"},
]


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    """Load ``config.yaml`` (defaults to the one next to this file)."""
    path = path or os.path.join(PROJECT_ROOT, "config.yaml")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_bands(config: dict | None = None) -> list[dict]:
    if config and config.get("bands"):
        return config["bands"]
    return DEFAULT_BANDS


def band_for_level(level: int, bands: list[dict] | None = None) -> dict:
    """Return the band dict for a difficulty level (0..100)."""
    bands = bands or DEFAULT_BANDS
    level = int(max(0, min(100, level)))
    for band in bands:
        if band["min"] <= level <= band["max"]:
            return band
    return bands[-1]


def band_name_for_level(level: int, bands: list[dict] | None = None) -> str:
    return band_for_level(level, bands)["name"]


def resolve_path(rel: str) -> str:
    """Resolve a path relative to the project root."""
    if os.path.isabs(rel):
        return rel
    return os.path.join(PROJECT_ROOT, rel)
