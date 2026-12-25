"""Features for a forecast issued at an origin.

The rule that makes the results trustworthy: everything derived from sales is
computed from ``sales[:, :origin]`` and nothing else. Calendar and price for the
target day are allowed because a retailer sets or knows them in advance.
``tests/test_no_leakage.py`` scrambles the future and checks nothing changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Panel

WINDOW = 112            # longest look-back for day-level statistics
YEAR = 364              # 52 whole weeks, so weekdays line up
FIRST_ORIGIN = YEAR + 28

LEVEL = [               # one value per series and origin
    "mean_7", "mean_28", "mean_56", "mean_112", "std_28", "zero_share_28", "days_since_sale",
    "trend_7_28", "last_year_ratio",
    "mean_14", "mean_364", "fast_average", "slow_average", "zero_share_112", "size_when_sold", "max_28", "last_day",
    "trend_28_112", "item_mean_28", "item_trend", "share_of_item", "shelf_trend", "snap_lift",
    "discount", "price_vs_shelf", "price_vs_other_stores", "weeks_at_price", "age",
]
TARGET = [              # depends on the day being forecast
    "weekday_mean_8w", "weekday_last", "weekday_ratio", "weekday_mean_3w", "shelf_weekday", "shelf_last_year",
    "price", "price_vs_recent", "price_vs_origin", "snap",
    "event_sporting", "event_cultural", "event_national", "event_religious", "event_tomorrow",
    "holiday", "holiday_tomorrow", "horizon", "weekday", "day_of_month", "month", "dept", "store",
]
NAMES = LEVEL + TARGET
CATEGORICAL = {"weekday", "dept", "store", "holiday", "holiday_tomorrow"}
_AT = {n: i for i, n in enumerate(LEVEL)}


@dataclass
class OriginStats:
    """What is known about each series at one origin."""
    origin: int
    level: np.ndarray           # (N, len(LEVEL)) per-series statistics
    weekday_mean: np.ndarray    # (N, 7) mean by days-ahead modulo 7
    weekday_near: np.ndarray    # (N, 7) the same over the last 3 weeks
    weekday_last: np.ndarray    # (N, 7)
    shelf_weekday: np.ndarray   # (shelves, 7) weekday pattern of the department in the store
    shelf_last_year: np.ndarray  # (shelves, 28) how sales moved over the same days last year
    recent_price: np.ndarray
    origin_price: np.ndarray
    active: np.ndarray          # listed, and sold at least once in the window

    def __getitem__(self, name: str) -> np.ndarray:
        return self.level[:, _AT[name]]

    @property
    def mean_28(self) -> np.ndarray:
        return self["mean_28"]

    @property
    def std_28(self) -> np.ndarray:
        return self["std_28"]

    @property
    def base(self) -> np.ndarray:
        """Recent daily average. Every model learns corrections to this, so one model fits 0.1 and 100 a day."""
        return 0.5 * self["mean_28"] + 0.3 * self["mean_56"] + 0.2 * self["mean_112"] + 0.03


def _group_mean(x: np.ndarray, group: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    w = np.ones(len(x)) if weight is None else weight.astype(float)
    n = group.max() + 1
    return (np.bincount(group, np.where(w > 0, x, 0) * w, n) / np.maximum(np.bincount(group, w, n), 1)).astype(np.float32)


def origin_stats(panel: Panel, origin: int) -> OriginStats:
    if origin < FIRST_ORIGIN:
        raise ValueError(f"origin needs at least {FIRST_ORIGIN} days of history")
    year = panel.sales[:, origin - YEAR:origin].astype(np.float32)
    past = year[:, -WINDOW:]
    age = np.clip(origin - panel.first_listed, 0, None)
    mean = {w: past[:, -w:].mean(1) for w in (7, 14, 28, 56, 112)}
    mean_364 = year.sum(1) / np.clip(age, 28, YEAR)
    sold = past > 0
    since = np.where(sold.any(1), sold[:, ::-1].argmax(1), WINDOW).astype(np.float32)
    size = past.sum(1) / np.maximum(sold.sum(1), 1)

    def decay(a: float) -> np.ndarray:
        """Average that fades by ``a`` a day (exponential smoothing)."""
        w = (1 - a) ** np.arange(WINDOW, dtype=np.float32)[::-1]
        return np.einsum("ij,j->i", past, w / w.sum())

    # Same four weeks one year (52 weeks) earlier, relative to the four before them.
    ly = year[:, :28].mean(1)
    ly_before = panel.sales[:, origin - YEAR - 28:origin - YEAR].mean(1, dtype=np.float32)

    # The same product in other stores, and the department around it.
    item_7, item_28 = (_group_mean(mean[w], panel.item)[panel.item] for w in (7, 28))
    shelf = panel.shelf_sales[:, :origin]
    shelf_trend = (shelf[:, -7:].mean(1) + 1) / (shelf[:, -28:].mean(1) + 1)
    weeks = shelf[:, -56:].reshape(len(shelf), 8, 7).mean(1)
    # Days origin+1..origin+28 one year ago, smoothed over a week, against the four weeks before them.
    run = np.stack([shelf[:, origin - YEAR + h - 3:min(origin - YEAR + h + 4, origin)].mean(1) for h in range(28)], axis=1)
    shelf_last_year = (run + 1) / (shelf[:, origin - YEAR - 28:origin - YEAR].mean(1, keepdims=True) + 1)

    snap = panel.snap[:, origin - WINDOW:origin].astype(np.float32)
    on, off = (past * snap).sum(1), (past * (1 - snap)).sum(1)
    n_on = snap.sum(1)
    snap_lift = ((on + 3 * mean[112]) / (n_on + 3) + 0.05) / ((off + 3 * mean[112]) / (WINDOW - n_on + 3) + 0.05)

    price_year = panel.price[:, origin - YEAR:origin]
    price_past = price_year[:, -WINDOW:]
    listed = np.isfinite(price_past)
    recent_price = np.where(listed, price_past, 0).sum(1) / np.maximum(listed.sum(1), 1)
    origin_price = panel.price[:, origin - 1]
    known = np.isfinite(origin_price)
    top = np.where(np.isfinite(price_year), price_year, 0).max(1)
    weekly = price_year[:, ::-1][:, ::7]                    # one price a week, newest first
    same = np.abs(weekly - weekly[:, :1]) < 0.005
    at_price = np.where(same.all(1), same.shape[1], (~same).argmax(1))
    active = known & sold.any(1)
    price0 = np.where(known, origin_price, 0)
    ratio = lambda a, b: np.where(known & (b > 0), a / np.maximum(b, 0.01), 1)

    columns = {
        "mean_7": mean[7], "mean_14": mean[14], "mean_28": mean[28], "mean_56": mean[56], "mean_112": mean[112],
        "mean_364": mean_364, "std_28": past[:, -28:].std(1), "zero_share_28": 1 - sold[:, -28:].mean(1),
        "zero_share_112": 1 - sold.mean(1), "days_since_sale": since, "size_when_sold": size,
        "max_28": past[:, -28:].max(1), "last_day": past[:, -1], "fast_average": decay(0.2), "slow_average": decay(0.05),
        "trend_7_28": (mean[7] + 0.1) / (mean[28] + 0.1), "trend_28_112": (mean[28] + 0.1) / (mean[112] + 0.1),
        "last_year_ratio": np.clip((ly + 0.1) / (ly_before + 0.1), 0.1, 10),
        "item_mean_28": item_28, "item_trend": (item_7 + 0.05) / (item_28 + 0.05),
        "share_of_item": (mean[28] + 0.02) / (item_28 + 0.02), "shelf_trend": shelf_trend[panel.shelf],
        "snap_lift": snap_lift, "discount": ratio(price0, top),
        "price_vs_shelf": ratio(price0, _group_mean(price0, panel.shelf, known)[panel.shelf]),
        "price_vs_other_stores": ratio(price0, _group_mean(price0, panel.item, known)[panel.item]),
        "weeks_at_price": at_price, "age": np.minimum(age, 1500),
    }
    level = np.stack([columns[n] for n in LEVEL], axis=1).astype(np.float32)
    by_week = past[:, -56:].reshape(len(past), 8, 7)      # column j is j+1 days after a multiple of 7
    return OriginStats(origin, level, by_week.mean(1), by_week[:, -3:].mean(1), by_week[:, -1],
                       ((weeks + 1) / (weeks.mean(1, keepdims=True) + 1)).astype(np.float32),
                       np.clip(shelf_last_year, 0.1, 10).astype(np.float32), recent_price.astype(np.float32),
                       origin_price, active)


def target_features(panel: Panel, stats: OriginStats, rows: np.ndarray, h: np.ndarray,
                    codes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix and log-scale starting point for (series, days-ahead) pairs; h is 1-based."""
    day, slot, shelf = stats.origin + h - 1, (h - 1) % 7, panel.shelf[rows]
    after = np.minimum(day + 1, len(panel.dates) - 1)
    price = panel.price[rows, day]
    price = np.where(np.isfinite(price), price, stats.origin_price[rows])
    dates = panel.dates[day]
    month0 = dates.astype("datetime64[M]")
    wd_mean = stats.weekday_mean[rows, slot]
    x = np.empty((len(rows), len(NAMES)), np.float32)
    x[:, :len(LEVEL)] = stats.level[rows]
    rest = [
        wd_mean, stats.weekday_last[rows, slot], (wd_mean + 0.1) / (stats["mean_56"][rows] + 0.1),
        stats.weekday_near[rows, slot], stats.shelf_weekday[shelf, slot], stats.shelf_last_year[shelf, h - 1],
        price, price / np.maximum(stats.recent_price[rows], 0.01),
        price / np.maximum(stats.origin_price[rows], 0.01), panel.snap[rows, day],
        *panel.events[day].T, panel.events[after].max(1), panel.holiday[day], panel.holiday[after],
        h, (dates.astype("datetime64[D]").astype(np.int64) + 3) % 7,
        (dates - month0).astype(np.int64) + 1, month0.astype(np.int64) % 12 + 1,
        codes[0][rows], codes[1][rows],
    ]
    for j, column in enumerate(rest, len(LEVEL)):
        x[:, j] = column
    return x, np.log(stats.base[rows]).astype(np.float32)


def id_codes(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    return panel.codes("dept_id"), panel.codes("store_id")
