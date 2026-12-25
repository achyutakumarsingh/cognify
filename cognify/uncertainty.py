"""Learn how far off each forecast is likely to be.

A second model studies finished forecasts and predicts the typical size of the miss for a
product, given what was known when the forecast was made: how lumpy its sales are, how much
the competing models disagree, price moves, holidays ahead and so on. The conformal step in
``conformal.py`` then turns that size into stock levels with a checked chance of being enough.

Every four weeks the model is refitted on forecasts whose window had already finished, and
only then applied to new ones. So no miss is ever used to predict itself.
"""
from __future__ import annotations

import numpy as np

from .conformal import KNOTS
from .data import Panel
from .features import OriginStats

NAMES = ["forecast", "days", "forecast_vs_recent", "std_28", "std_vs_forecast", "disagreement", "zero_share_28", "zero_share_112",
         "size_when_sold", "max_vs_mean", "days_since_sale", "trend_7_28", "trend_28_112", "last_year_ratio", "mean_364_vs_recent",
         "item_trend", "shelf_trend", "price", "price_change", "discount", "weeks_at_price", "age", "holidays", "snap_days", "dept", "store"]
TYPES = ["c" if n in ("dept", "store") else "q" for n in NAMES]
MATRIX = dict(feature_names=NAMES, feature_types=TYPES, enable_categorical=True)


def simple_scale(forecast: np.ndarray) -> np.ndarray:
    """Starting guess: counts scatter by about their square root, plus a share of the level."""
    return np.sqrt(1.5 * forecast + 0.04 * forecast ** 2 + 0.05)


def formula_scale(stats: list[OriginStats], path: np.ndarray, actual_cum: np.ndarray, origins: np.ndarray, until: int) -> np.ndarray:
    """The rival: version 1's four-number formula, with its numbers fitted on forecasts finished by ``until``.

    Squared miss = a * forecast + b * forecast^2 + c * days * variance of daily sales + d.
    """
    from scipy.optimize import nnls

    std, scale = np.stack([s["std_28"] for s in stats]), []
    for days in KNOTS:
        f = path[:, :, :days].sum(2)
        terms = np.stack([f, f ** 2, days * std ** 2, np.ones_like(f)], axis=-1)
        done = np.flatnonzero(origins + days <= until)
        square = (actual_cum[done, :, days - 1] - f[done]) ** 2
        weight = 1 / (f[done] + 0.5)                      # stops the biggest sellers dominating
        numbers = nnls((terms[done] * weight[..., None]).reshape(-1, 4), (np.minimum(square, np.quantile(square, 0.999)) * weight).ravel())[0]
        scale.append(np.sqrt(np.maximum((terms * numbers).sum(-1), 0.05)))
    return np.stack(scale, axis=2).astype(np.float32)


def describe(panel: Panel, stats: OriginStats, members: np.ndarray, path: np.ndarray, rows: np.ndarray, days: int) -> np.ndarray:
    """What the spread model sees for a total over ``days``. ``members`` is (models, N, 28), ``path`` (N, 28)."""
    t, f = stats.origin, path[rows, :days].sum(1)
    each = np.log(members[:, rows, :days].sum(2, dtype=np.float32) + 0.1)
    s = lambda name: stats[name][rows]
    recent = days * s("mean_28") + 0.1
    price = np.nan_to_num(panel.price[rows, t:t + days], nan=np.nan)
    now = stats.origin_price[rows]
    ahead = np.where(np.isfinite(price), price, now[:, None]).mean(1)
    out = np.column_stack([
        f, np.full(len(rows), days), f / recent, s("std_28"), s("std_28") * np.sqrt(days) / (f + 0.1), each.std(0),
        s("zero_share_28"), s("zero_share_112"), s("size_when_sold"), s("max_28") / (s("mean_28") + 0.1), s("days_since_sale"),
        s("trend_7_28"), s("trend_28_112"), s("last_year_ratio"), (s("mean_364") + 0.05) / (s("mean_28") + 0.05),
        s("item_trend"), s("shelf_trend"), now, ahead / np.maximum(now, 0.01), s("discount"), s("weeks_at_price"), s("age"),
        np.full(len(rows), (panel.holiday[t:t + days] > 0).sum()), panel.snap[rows, t:t + days].sum(1),
        panel.codes("dept_id")[rows], panel.codes("store_id")[rows]])
    return out.astype(np.float32)


def fit(x: np.ndarray, miss: np.ndarray, start: np.ndarray, settings: dict, seed: int):
    """Gamma regression of the size of the miss, starting from the simple guess."""
    import xgboost as xgb

    data = xgb.QuantileDMatrix(x, np.abs(miss) + 0.02, base_margin=np.log(start), **MATRIX)
    return xgb.train(dict(settings["params"], objective="reg:gamma", tree_method="hist", seed=seed), data, settings["trees"])


def predict(booster, x: np.ndarray, start: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    return booster.predict(xgb.DMatrix(x, base_margin=np.log(start), **MATRIX))


def rolling_scale(panel: Panel, stats: list[OriginStats], members: np.ndarray, path: np.ndarray, actual_cum: np.ndarray,
                  origins: np.ndarray, refits: list[int], settings: dict, seed: int = 42):
    """(O, N, knots) predicted size of the miss. ``members`` is (models, O, N, 28); returns the last model too."""
    n = path.shape[1]
    scale = np.empty((len(origins), n, len(KNOTS)), np.float32)
    everyone, booster, rng = np.arange(n), None, np.random.default_rng(seed)
    lessons = {}                                           # (origin, window) -> inputs, miss, starting guess
    for r, refit in enumerate(refits):
        until = refits[r + 1] if r + 1 < len(refits) else np.inf
        for o in np.flatnonzero(origins < refit):
            for days in KNOTS:
                if origins[o] + days <= refit and (o, days) not in lessons:      # only windows that had finished
                    live = np.flatnonzero(stats[o].active)
                    rows = rng.choice(live, min(settings["rows_per_window"], len(live)), replace=False)
                    f = path[o][rows, :days].sum(1)
                    lessons[o, days] = (describe(panel, stats[o], members[:, o], path[o], rows, days),
                                        actual_cum[o, rows, days - 1] - f, simple_scale(f))
        if lessons:
            booster = fit(*(np.concatenate(part) for part in zip(*lessons.values())), settings, seed)
        for o in np.flatnonzero((origins >= refit) & (origins < until)):
            for k, days in enumerate(KNOTS):
                start = simple_scale(path[o][:, :days].sum(1))
                scale[o, :, k] = start if booster is None else predict(
                    booster, describe(panel, stats[o], members[:, o], path[o], everyone, days), start)
    return scale, booster
