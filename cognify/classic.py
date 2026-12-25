"""Standard statistical forecasts. They enter the contest so the learned models have something real to beat."""
from __future__ import annotations

import numpy as np

from .data import Panel
from .features import OriginStats


def moving_average(panel: Panel, stats: OriginStats) -> np.ndarray:
    return np.repeat(stats.mean_28[:, None], 28, 1)


def same_day_last_week(panel: Panel, stats: OriginStats) -> np.ndarray:
    return np.tile(stats.weekday_last, (1, 4))


def smoothing(panel: Panel, stats: OriginStats) -> np.ndarray:
    """Exponential smoothing for the level, times the weekday pattern of the department in that store."""
    return stats["slow_average"][:, None] * np.tile(stats.shelf_weekday[panel.shelf], (1, 4))


def intermittent(panel: Panel, stats: OriginStats, alpha: float = 0.05, beta: float = 0.02) -> np.ndarray:
    """TSB, the usual method for slow sellers: how often it sells times how much sells when it does."""
    past = panel.sales[:, stats.origin - 364:stats.origin].astype(np.float32)
    chance, size = (past[:, :28] > 0).mean(1), np.maximum(stats["size_when_sold"], 1)
    for d in range(28, past.shape[1]):
        y = past[:, d]
        sold = y > 0
        size = np.where(sold, size + alpha * (y - size), size)
        chance += beta * (sold - chance)
    return np.repeat((chance * size)[:, None], 28, 1) * np.tile(stats.shelf_weekday[panel.shelf], (1, 4))


MAKERS = {"moving_average": moving_average, "same_day_last_week": same_day_last_week,
          "smoothing": smoothing, "intermittent": intermittent}
