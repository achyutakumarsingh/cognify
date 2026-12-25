"""Turn point forecasts into demand distributions, calibrated on recent forecast errors.

For a series at origin t and a window of H days:

    score = (actual units in window - forecast units in window) / spread

``spread`` is the typical size of the miss, predicted by the model in
``uncertainty.py`` before the outcome was known. Scores are pooled over completed windows within groups of similar series, and the demand
quantile at level q is ``forecast + score_quantile(group, H, q) * spread``. This
is split conformal prediction with a normalised score and one calibration set per
group, recalibrated every week using only windows that have already finished.

Coverage is guaranteed only if errors are exchangeable between calibration and
use. Demand drifts, so that is an approximation: the backtest reports what
coverage actually was.
"""
from __future__ import annotations

import numpy as np

LEVELS = np.array([0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7,
                   0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995])
KNOTS = np.array([1, 3, 7, 10, 14, 21, 28])          # window lengths, in days, the spread is predicted for
VOLUME_EDGES = np.array([1.0, 3.0, 7.0, 20.0])       # forecast units per week
VOLUME_LABELS = ["under 1 a week", "1-3 a week", "3-7 a week", "7-20 a week", "20+ a week"]


def volume_band(path: np.ndarray) -> np.ndarray:
    """Group by forecast volume. ``path`` is (..., 28) daily expected units."""
    return np.searchsorted(VOLUME_EDGES, path.sum(-1) / 4, side="right")


def spread_for(scale: np.ndarray, days: int) -> np.ndarray:
    """Spread of a total over ``days`` from (..., knots) predictions, interpolated on log scales."""
    if not KNOTS[0] <= days <= KNOTS[-1]:
        raise ValueError(f"days must be between {KNOTS[0]} and {KNOTS[-1]}")
    j = int(np.searchsorted(KNOTS, days))
    if KNOTS[j] == days:
        return scale[..., j]
    w = np.log(days / KNOTS[j - 1]) / np.log(KNOTS[j] / KNOTS[j - 1])
    return np.exp((1 - w) * np.log(scale[..., j - 1]) + w * np.log(scale[..., j]))


def score_quantiles(scores: np.ndarray, groups: np.ndarray, n_groups: int, levels: np.ndarray = LEVELS) -> np.ndarray:
    """(n_groups, len(levels)) finite-sample quantiles: the ceil((n + 1) q)-th smallest score."""
    table = np.empty((n_groups, len(levels)), np.float32)
    pooled = np.sort(scores)
    for g in range(n_groups):
        s = np.sort(scores[groups == g])
        s = s if len(s) >= 200 else pooled            # too few to calibrate a tail on their own
        rank = np.ceil((len(s) + 1) * levels).astype(int)
        table[g] = s[np.clip(rank, 1, len(s)) - 1]
    return table


def interpolate(table: np.ndarray, level: float, levels: np.ndarray = LEVELS) -> np.ndarray:
    """Score quantile at any level, for each group. Levels outside the grid are clamped."""
    level = float(np.clip(level, levels[0], levels[-1]))
    j = min(int(np.searchsorted(levels, level, side="right")), len(levels) - 1)
    w = (level - levels[j - 1]) / (levels[j] - levels[j - 1])
    return (1 - w) * table[..., j - 1] + w * table[..., j]


def probability_exceeds(units: np.ndarray, forecast: np.ndarray, spread_: np.ndarray, rows: np.ndarray,
                        levels: np.ndarray = LEVELS) -> np.ndarray:
    """P(demand > units) from each series' score quantiles; ``rows`` is (N, len(levels))."""
    z = (units - forecast) / spread_
    j = (rows <= z[:, None]).sum(1)                   # how many quantiles lie at or below z
    lo, hi = np.clip(j - 1, 0, len(levels) - 1), np.clip(j, 0, len(levels) - 1)
    a, b = np.take_along_axis(rows, lo[:, None], 1)[:, 0], np.take_along_axis(rows, hi[:, None], 1)[:, 0]
    w = np.where(b > a, (z - a) / np.where(b > a, b - a, 1), 0)
    below = levels[lo] + np.clip(w, 0, 1) * (levels[hi] - levels[lo])
    below = np.where(j == 0, levels[0] / 2, below)
    return 1 - below
