"""How much stock to aim for."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np


def service_target(stockout_rate: float, holding_rate_weekly: float, review_days: int) -> float:
    """Newsvendor critical ratio: the in-stock probability where one more unit stops paying.

    Running short of a unit costs ``stockout_rate`` of its price. Carrying one spare
    costs ``holding_rate_weekly`` per week until the next review can correct it.
    """
    over = holding_rate_weekly * review_days / 7
    return float(np.clip(stockout_rate / (stockout_rate + over), 0.5, 0.995))


def whole_units(x: np.ndarray) -> np.ndarray:
    """Demand is whole units, so P(D <= x) equals P(D <= floor(x)): rounding down loses nothing."""
    return np.floor(np.maximum(x, 0) + 1e-6)


def textbook_target(mean_28: np.ndarray, std_28: np.ndarray, days: int, level: float) -> np.ndarray:
    """What most planning tools do: recent average plus normally distributed safety stock."""
    return np.ceil(np.maximum(days * mean_28 + NormalDist().inv_cdf(level) * std_28 * np.sqrt(days), 0) - 1e-6)
