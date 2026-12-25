"""Gradient-boosted trees: one model for every series, forecasting 1 to 28 days ahead."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from .data import Panel
from .features import CATEGORICAL, FIRST_ORIGIN, NAMES, OriginStats, id_codes, origin_stats, target_features

FEATURE_TYPES = ["c" if n in CATEGORICAL else "q" for n in NAMES]
MATRIX = dict(feature_names=NAMES, feature_types=FEATURE_TYPES, enable_categorical=True)


def training_rows(panel: Panel, train_end: int, n_origins: int, max_rows: int, rng, members: np.ndarray | None = None):
    """Random (series, origin, days ahead) examples whose target day is on or before ``train_end``."""
    codes = id_codes(panel)
    origins = [t for t in (train_end - 7 * k for k in range(1, n_origins + 1)) if t >= FIRST_ORIGIN]
    per_origin = max_rows // len(origins)
    size = per_origin * len(origins)
    x, y, m = np.empty((size, len(NAMES)), np.float32), np.empty(size, np.float32), np.empty(size, np.float32)
    for k, t in enumerate(origins):
        stats = origin_stats(panel, t)
        pool = np.flatnonzero(stats.active if members is None else stats.active & members)
        reach = min(28, train_end - t)                    # the newest origins can only teach short horizons
        rows, h = rng.choice(pool, per_origin), rng.integers(1, reach + 1, per_origin)
        part = slice(k * per_origin, (k + 1) * per_origin)
        x[part], m[part] = target_features(panel, stats, rows, h, codes)
        y[part] = panel.sales[rows, t + h - 1]
    return x, y, m, len(origins)


def train(panel: Panel, train_end: int, settings: dict, seed: int = 42, members: np.ndarray | None = None):
    """Fit on sales up to ``train_end`` only. The number of trees was fixed beforehand, on earlier data."""
    x, y, m, n_origins = training_rows(panel, train_end, settings["origins"], settings["rows"],
                                       np.random.default_rng(seed + train_end), members)
    params = dict(settings["params"], objective="reg:tweedie", tree_method="hist", seed=seed)
    weight = 0.5 ** (np.repeat(np.arange(1, n_origins + 1), len(y) // n_origins) / settings["half_life_weeks"])
    data = xgb.QuantileDMatrix(x, y, base_margin=m, weight=weight, **MATRIX)
    del x                                                 # binned copy is a quarter of the size
    return xgb.train(params, data, settings["trees"])


def predict_path(booster: xgb.Booster, panel: Panel, stats: OriginStats, horizon: int = 28,
                 members: np.ndarray | None = None) -> np.ndarray:
    """Expected units for each series on each of the next ``horizon`` days. Inactive series get 0."""
    rows = np.flatnonzero(stats.active if members is None else stats.active & members)
    out = np.zeros((len(stats.active), horizon), np.float32)
    x, m = target_features(panel, stats, np.repeat(rows, horizon),
                           np.tile(np.arange(1, horizon + 1), len(rows)), id_codes(panel))
    out[rows] = booster.predict(xgb.DMatrix(x, base_margin=m, **MATRIX)).reshape(len(rows), horizon)
    return out
