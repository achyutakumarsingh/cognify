"""The one place decisions are computed. The published report and the app both call this."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import conformal as cf
from .config import ARTIFACTS, load_config
from .policy import service_target, textbook_target, whole_units
from .simulate import Result, simulate, summarise

POLICIES = {
    "cognify": "Cognify",
    "textbook": "Moving average + safety stock",
    "forecast_only": "Forecast with no buffer",
}


def _compact(x: np.ndarray) -> np.ndarray:
    """float16 with the last 3 mantissa bits dropped: under 0.5% error, much smaller file."""
    bits = np.asarray(x, np.float16).view(np.uint16).astype(np.uint32) + 4
    return (bits & 0xFFF8).astype(np.uint16).view(np.float16)


@dataclass(frozen=True)
class Policy:
    lead: int = 3
    review: int = 7
    holding: float = 0.01        # weekly, share of price
    stockout: float = 0.40       # share of price per unmet unit
    level: float | None = None   # in-stock target; None derives it from the two costs

    @classmethod
    def default(cls) -> "Policy":
        p = load_config()["policy"]
        return cls(p["lead_time_days"], p["review_days"], p["holding_rate_weekly"], p["stockout_rate"])

    @property
    def window(self) -> int:
        """Days an order placed now has to cover: until the next order can arrive."""
        return self.lead + self.review

    @property
    def target_level(self) -> float:
        return self.level if self.level is not None else service_target(self.stockout, self.holding, self.review)


@dataclass
class Engine:
    series: pd.DataFrame         # item_id, dept_id, cat_id, store_id, state_id, price
    origins: np.ndarray          # weekly test origins, then today
    path: np.ndarray             # (O, N, 28) expected units per day
    mean_28: np.ndarray          # (O, N)
    std_28: np.ndarray           # (O, N)
    sales: np.ndarray            # (N, K) most recent K days of actual sales
    tables: np.ndarray           # (O, 28, groups, levels) score quantiles by window length
    scale: np.ndarray            # (O, N, knots) predicted size of the miss, by window length
    last_date: np.datetime64
    reasons: np.ndarray | None = None    # (N, reasons) what moves today's forecast, see explain.py
    report: dict = field(default_factory=dict)

    def __post_init__(self):
        self.cat_code = np.unique(self.series["cat_id"].to_numpy(str), return_inverse=True)[1]
        self.group = cf.volume_band(self.path) + 5 * self.cat_code[None, :]
        self.price = self.series["price"].to_numpy(np.float32)
        self.test_days = int(self.origins[-1] - self.origins[0])

    # -- storage ----------------------------------------------------------------
    def save(self, folder: Path = ARTIFACTS) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        extra = {} if self.reasons is None else dict(reasons=self.reasons.astype(np.float16))
        np.savez_compressed(
            folder / "engine.npz", **extra, origins=self.origins, path=_compact(self.path),
            mean_28=_compact(self.mean_28), std_28=_compact(self.std_28),
            sales=self.sales.astype(np.int16), tables=self.tables.astype(np.float32),
            scale=_compact(self.scale), last_date=self.last_date)
        self.series.to_parquet(folder / "series.parquet", index=False)
        (folder / "report.json").write_text(json.dumps(self.report, indent=1))

    @classmethod
    def load(cls, folder: Path = ARTIFACTS) -> "Engine":
        report = folder / "report.json"
        with np.load(folder / "engine.npz") as z:
            a = {k: z[k] for k in z.files}
        for k in ("path", "mean_28", "std_28", "scale"):
            a[k] = a[k].astype(np.float32)
        return cls(series=pd.read_parquet(folder / "series.parquet"), last_date=a.pop("last_date")[()],
                   report=json.loads(report.read_text()) if report.exists() else {}, **a)

    # -- demand distribution ----------------------------------------------------
    def forecast(self, o: int, days: int) -> np.ndarray:
        return self.path[o, :, :days].sum(1)

    def spread(self, o: int, days: int) -> np.ndarray:
        return cf.spread_for(self.scale[o], days)

    def quantile(self, o: int, days: int, level: float) -> np.ndarray:
        """Units that demand over the next ``days`` stays within, with probability ``level``."""
        q = cf.interpolate(self.tables[o, days - 1], level)[self.group[o]]
        return np.maximum(self.forecast(o, days) + q * self.spread(o, days), 0)

    def running_demand(self, o: int, row: int, levels) -> dict[float, np.ndarray]:
        """For one series: total demand after 1..28 days, at each probability level."""
        f = np.cumsum(self.path[o, row])
        s = np.array([cf.spread_for(self.scale[o, row], d + 1) for d in range(len(f))])
        q = self.tables[o, :, self.group[o, row]]
        return {lv: np.maximum.accumulate(np.maximum(f + cf.interpolate(q, lv) * s, 0)) for lv in levels}

    def chance_above(self, o: int, days: int, units: np.ndarray) -> np.ndarray:
        rows = self.tables[o, days - 1][self.group[o]]
        return cf.probability_exceeds(units, self.forecast(o, days), self.spread(o, days), rows)

    def expected_short(self, o: int, days: int, units: np.ndarray) -> np.ndarray:
        """Average unmet units if only ``units`` are available for the next ``days``."""
        rows = self.tables[o, days - 1][self.group[o]]
        demand = np.maximum(self.forecast(o, days)[:, None] + rows * self.spread(o, days)[:, None], 0)
        edges = np.concatenate([[0], (cf.LEVELS[1:] + cf.LEVELS[:-1]) / 2, [1]])
        return (np.maximum(demand - units[:, None], 0) * np.diff(edges)).sum(1)

    # -- decisions --------------------------------------------------------------
    def target_stock(self, o: int, policy: Policy, kind: str = "cognify") -> np.ndarray:
        if kind == "cognify":
            return whole_units(self.quantile(o, policy.window, policy.target_level))
        if kind == "textbook":
            return textbook_target(self.mean_28[o], self.std_28[o], policy.window, policy.target_level)
        if kind == "forecast_only":
            return np.round(self.forecast(o, policy.window))
        raise KeyError(kind)

    def test_demand(self, shift: float = 0.0) -> np.ndarray:
        """Actual sales over the test period, optionally scaled to stress the policies."""
        demand = self.sales[:, -self.test_days:].astype(np.float32)
        if shift:
            scaled = demand * (1 + shift)
            demand = np.floor(scaled + np.random.default_rng(0).random(scaled.shape, np.float32))
        return demand

    def replay(self, policy: Policy, kind: str = "cognify", shift: float = 0.0, warmup: int | None = None) -> Result:
        step = policy.review // 7
        if policy.review % 7 or policy.window > 28:
            raise ValueError("review must be whole weeks, and lead time plus review at most 28 days")
        warmup = load_config()["backtest"]["warmup_days"] if warmup is None else warmup
        targets = np.stack([self.target_stock(o, policy, kind)
                            for o in range(0, len(self.origins) - 1, step)], axis=1)
        return simulate(self.test_demand(shift), targets, policy.lead, policy.review, warmup)

    def compare(self, policy: Policy, kinds=tuple(POLICIES), shift: float = 0.0) -> dict[str, dict]:
        return {k: summarise(self.replay(policy, k, shift), self.price, policy.holding, policy.stockout)
                for k in kinds}

    def frontier(self, policy: Policy, kinds=("cognify", "textbook"),
                 levels=(0.7, 0.8, 0.9, 0.95, 0.975, 0.99), shift: float = 0.0) -> pd.DataFrame:
        """Stock held against sales met, sweeping the in-stock target for each policy."""
        rows = []
        for level in levels:
            p = Policy(policy.lead, policy.review, policy.holding, policy.stockout, level)
            rows += [dict(policy=k, level=level, **v) for k, v in self.compare(p, kinds, shift).items()]
        return pd.DataFrame(rows)

    def orders(self, policy: Policy, stock: pd.DataFrame | None = None) -> pd.DataFrame:
        """What to order today.

        M5 has no stock records, so opening stock is what the textbook policy would
        be holding after the replay. ``stock`` (item_id, store_id, on_hand and
        optionally on_order) replaces it for the series it lists.
        """
        now = len(self.origins) - 1
        r = self.replay(policy, "textbook")
        on_hand, on_order = r.on_hand.copy(), r.on_order.sum(1)
        source = np.full(len(self.series), "simulated", object)
        if stock is not None and len(stock):
            key = pd.MultiIndex.from_frame(self.series[["item_id", "store_id"]].astype(str))
            at = key.get_indexer(pd.MultiIndex.from_frame(stock[["item_id", "store_id"]].astype(str)))
            ok = at >= 0
            on_hand[at[ok]] = stock["on_hand"].to_numpy(np.float32)[ok]
            on_order[at[ok]] = stock["on_order"].to_numpy(np.float32)[ok] if "on_order" in stock else 0
            source[at[ok]] = "uploaded"
        position = on_hand + on_order
        target = self.target_stock(now, policy)
        expected = self.forecast(now, policy.window)
        short = self.expected_short(now, policy.window, position)
        out = self.series[["item_id", "store_id", "cat_id", "dept_id", "price"]].copy()
        out["on_hand"], out["on_order"], out["stock_source"] = on_hand, on_order, source
        out["expected_demand"], out["target_stock"] = expected, target
        out["order_units"] = np.maximum(target - position, 0)
        out["order_value"] = out["order_units"] * self.price
        out["days_of_cover"] = self._cover(now, on_hand)
        out["run_out_chance"] = self.chance_above(now, policy.window, position)
        out["sales_at_risk"] = short * self.price
        out["risk"] = np.select([out["run_out_chance"] >= 0.5, out["run_out_chance"] >= 0.2], ["High", "Medium"], "Low")
        out["trend"] = (self.path[now, :, :7].mean(1) + 0.02) / (self.mean_28[now] + 0.02) - 1
        return out

    def fit_budget(self, origin: int, policy: Policy, position: np.ndarray, most: np.ndarray, budget: float):
        """Share ``budget`` out over orders of up to ``most`` units. Returns (targets, units, in-stock target).

        One more unit of a product earns its missed-sale cost times the chance it is needed, and both
        that and its price scale with price. So a dollar does most good wherever running out is likeliest,
        and the best plan lowers the in-stock target by the same amount everywhere until the money fits.
        """
        def plan(level: float):
            target = whole_units(self.quantile(origin, policy.window, level))
            units = np.minimum(np.maximum(target - position, 0), most)
            return target, units, float((units * self.price).sum())

        low, high = float(cf.LEVELS[0]), policy.target_level
        target, units, spend = plan(low)
        if spend <= budget:
            for _ in range(30):
                mid = (low + high) / 2
                low, high = (mid, high) if plan(mid)[2] <= budget else (low, mid)
            return *plan(low)[:2], low
        # Not even the lowest level fits: serve the products furthest below it first.
        short = self.expected_short(origin, policy.window, position.astype(np.float32))
        rank = np.lexsort((-short * self.price, -self.chance_above(origin, policy.window, position.astype(np.float32))))
        spent = np.cumsum((units * self.price)[rank], dtype=float)
        stop = int((spent <= budget).sum())               # the first that does not fit gets what is left
        left = budget - (spent[stop - 1] if stop else 0)
        units[rank[stop + 1:]] = 0
        units[rank[stop]] = np.floor(left / self.price[rank[stop]])
        return target, units, low

    def within_budget(self, orders: pd.DataFrame, policy: Policy, budget: float) -> tuple[pd.DataFrame, float]:
        """Cut today's orders to fit ``budget``. Returns them and the in-stock target they reach."""
        if orders["order_value"].sum() <= budget:
            return orders, policy.target_level
        position = (orders["on_hand"] + orders["on_order"]).to_numpy()
        target, units, level = self.fit_budget(len(self.origins) - 1, policy, position, orders["order_units"].to_numpy(), budget)
        return orders.assign(target_stock=target, order_units=units, order_value=units * self.price), level

    def still_at_risk(self, orders: pd.DataFrame, policy: Policy) -> float:
        """Average value of sales missed over the window once ``orders`` are placed."""
        have = (orders["on_hand"] + orders["on_order"] + orders["order_units"]).to_numpy(np.float32)
        return float((self.expected_short(len(self.origins) - 1, policy.window, have) * self.price).sum())

    def _cover(self, o: int, on_hand: np.ndarray) -> np.ndarray:
        """Days until expected demand uses up the stock on hand, capped at 28."""
        return (np.cumsum(self.path[o], axis=1) <= on_hand[:, None]).sum(1)
