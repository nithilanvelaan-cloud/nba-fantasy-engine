"""Floor (20th percentile), median and ceiling (80th) for a player's next game.

Trained by src/factors/backtest_factors.py. The app uses them as RATIOS of the
normal projection, so they work with any league's scoring.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.factors.phase8c import ewma

MODEL_FILE = Path(__file__).resolve().parents[1] / "models" / "quantile_model.joblib"
LEVELS = (0.2, 0.5, 0.8)
MIN_GAMES = 5
FEATURES = ["projection", "average", "points_last5", "points_last10", "spread_last10",
            "low_last10", "high_last10", "minutes_last5", "minutes_spread_last10",
            "points_per_minute", "games"]


def features(rows: pd.DataFrame, multiplier: float) -> list[float]:
    """rows: the player's past games, oldest first, with minutes and production."""
    points, minutes = rows["production"].to_numpy(float), rows["minutes"].to_numpy(float)
    last = points[-10:]
    average = float(points.mean())
    return [average * multiplier, average, ewma(points, 5), ewma(points, 10), float(last.std()),
            float(last.min()), float(last.max()), ewma(minutes, 5), float(minutes[-10:].std()),
            float(points.sum() / max(minutes.sum(), 1.0)), float(len(points))]


@lru_cache(maxsize=1)
def load(path: Path = MODEL_FILE):
    """OUR saved models, or None. Only load files you made: joblib files can run code."""
    try:
        bundle = joblib.load(path)
        if bundle["features"] != FEATURES:
            return None
        return bundle["models"]
    except Exception:  # missing, damaged, or from another library version
        return None


def predict(models, table: np.ndarray) -> np.ndarray:
    """One row per game: floor, median, ceiling, never out of order."""
    out = np.column_stack([models[level].predict(table) for level in LEVELS])
    return np.sort(out, axis=1)


def ratios(rows: pd.DataFrame | None, multiplier: float) -> tuple[float, float, float] | None:
    """(floor, median, ceiling) as multiples of the normal projection."""
    models = load()
    if models is None or rows is None or len(rows) < MIN_GAMES:
        return None
    row = features(rows, multiplier)
    if row[0] <= 5:  # too little production for a ratio to mean anything
        return None
    values = predict(models, np.array([row]))[0] / row[0]
    return tuple(float(min(max(v, 0.1), 2.5)) for v in values)
