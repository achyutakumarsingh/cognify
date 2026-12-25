"""Why the tree model forecasts what it does: exact Shapley values, grouped into plain reasons."""
from __future__ import annotations

import numpy as np

from .data import Panel
from .features import NAMES, OriginStats, id_codes, target_features

REASONS = {
    "Recent sales level": ["mean_7", "mean_14", "mean_28", "mean_56", "mean_112", "mean_364", "fast_average", "slow_average", "last_day",
                           "max_28", "size_when_sold"],
    "Sales trend": ["trend_7_28", "trend_28_112", "item_trend", "shelf_trend"],
    "Gaps between sales": ["zero_share_28", "zero_share_112", "days_since_sale", "std_28"],
    "Day of the week": ["weekday_mean_8w", "weekday_mean_3w", "weekday_last", "weekday_ratio", "shelf_weekday", "weekday"],
    "Price": ["price", "price_vs_recent", "price_vs_origin", "discount", "price_vs_shelf", "price_vs_other_stores", "weeks_at_price"],
    "Season and holidays": ["last_year_ratio", "shelf_last_year", "month", "day_of_month", "holiday", "holiday_tomorrow", "event_sporting",
                            "event_cultural", "event_national", "event_religious", "event_tomorrow"],
    "Food-benefit days": ["snap", "snap_lift"],
    "Sales in other stores": ["item_mean_28", "share_of_item"],
    "Store, dept. and age": ["dept", "store", "age", "horizon"],
}


def reasons(booster, panel: Panel, stats: OriginStats, rows: np.ndarray, days: tuple[int, ...]) -> np.ndarray:
    """(rows, reasons) effect of each reason on the forecast, as logs of a multiplier.

    Together with a constant they add up to log(forecast / recent average), averaged over ``days`` ahead.
    """
    import xgboost as xgb

    from .model import MATRIX

    x, base = target_features(panel, stats, np.repeat(rows, len(days)), np.tile(days, len(rows)), id_codes(panel))
    parts = booster.predict(xgb.DMatrix(x, base_margin=base, **MATRIX), pred_contribs=True)[:, :-1]
    parts = parts.reshape(len(rows), len(days), -1).mean(1)
    return np.stack([parts[:, [NAMES.index(f) for f in fs]].sum(1) for fs in REASONS.values()], axis=1)
