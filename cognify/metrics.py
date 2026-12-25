"""Forecast scores shared by tuning, the model contest and the published report."""
from __future__ import annotations

import numpy as np


def deviance(actual: np.ndarray, forecast: np.ndarray, power: float = 1.5) -> float:
    """Tweedie deviance: a proper score for the average of lumpy, often-zero demand. Lower is better.

    Unlike the absolute error, it cannot be improved by always forecasting low.
    """
    f = np.maximum(forecast, 1e-3).astype(np.float64)
    a, p = np.asarray(actual, np.float64), power
    return float(2 * np.mean(a ** (2 - p) / ((1 - p) * (2 - p)) - a * f ** (1 - p) / (1 - p) + f ** (2 - p) / (2 - p)))


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Total absolute miss as a share of units sold."""
    return float(np.abs(actual - forecast).sum() / actual.sum())


def pinball(actual: np.ndarray, quantile: np.ndarray, level: float) -> float:
    """What a wrong stock level costs when shortages weigh ``level`` and leftovers ``1 - level``."""
    d = actual - quantile
    return float(np.mean(np.maximum(level * d, (level - 1) * d)))
