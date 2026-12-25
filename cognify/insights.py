"""Plain-language numbers and explanations, computed from results rather than typed in."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import conformal as cf
from .engine import Engine, Policy
from .policy import whole_units

MODEL_NAMES = {
    "trees": "Trees, all products together", "specialists": "Trees, one set per category",
    "mixer": "Dense neural network", "recurrent": "Recurrent neural network",
    "smoothing": "Exponential smoothing", "intermittent": "Slow-seller method (TSB)",
    "moving_average": "Average of the last 4 weeks", "same_day_last_week": "Same weekday last week",
}


def product_reasons(e: Engine, i: int, least: float = 0.01) -> tuple[list[str], np.ndarray]:
    """What pushes today's forecast above or below this product's recent average, as shares."""
    from .explain import REASONS

    effect = np.expm1(e.reasons[i].astype(float))
    keep = np.abs(effect) >= least
    return [n for n, k in zip(REASONS, keep) if k], effect[keep]


def headline(report: dict) -> dict:
    ours, book = report["policies"]["cognify"], report["policies"]["textbook"]
    at90 = next(r for r in report["calibration"]["levels"] if r["level"] == 0.9)
    same = min(report["fair"]["same_service"], key=lambda r: abs(r["fill_rate"] - book["fill_rate"]))
    acc = report["accuracy"]
    return dict(
        series=report["portfolio"]["series"],
        cost_cut=1 - ours["total_cost"] / book["total_cost"],
        cost_saved=book["total_cost"] - ours["total_cost"],
        best_cost_cut=1 - report["fair"]["cognify_best_cost"] / report["fair"]["textbook_best_cost"],
        stock_cut_same_service=1 - same["cognify_stock"] / same["textbook_stock"], same_service=same["fill_rate"],
        fill_ours=ours["fill_rate"], fill_book=book["fill_rate"],
        lost_cut=1 - ours["lost_units"] / book["lost_units"],
        stock_change=ours["stock_value"] / book["stock_value"] - 1,
        cover90_ours=at90["cognify"], cover90_book=at90["textbook"],
        error_cut=1 - acc["cognify"]["window_wape"] / acc["moving_average"]["window_wape"],
        days=ours["days"], windows=report["calibration"]["windows"])


def explain_order(row: pd.Series, policy: Policy) -> list[str]:
    """Why this order, using only this product's own numbers."""
    units = lambda x: f"{x:,.0f} unit{'' if round(x) == 1 else 's'}"
    expected, target = row["expected_demand"], row["target_stock"]
    cover = "more than four weeks" if row["days_of_cover"] >= 28 else \
        "less than a day" if row["days_of_cover"] < 1 else f"about {row['days_of_cover']:.0f} days"
    out = [
        f"An order placed now has to last {policy.window} days: {policy.lead} until it arrives, "
        f"then {policy.review} until the next one can take over.",
        f"Expected demand over those days is {expected:,.1f} units. Stock on hand covers {cover}"
        + (f", with {units(row['on_order'])} already on order." if row["on_order"] >= 0.5 else "."),
        f"A {policy.target_level:.1%} chance of staying in stock needs {units(target)}: "
        + (f"the expected demand plus a buffer of {units(target - expected)}." if target - expected >= 0.5
           else "sales are slow enough that expected demand needs no extra buffer." if policy.target_level >= 0.5
           else "less than expected demand, because the budget allows no more."),
    ]
    if abs(row["trend"]) >= 0.15 and expected >= 1:
        out.append(f"The coming week is forecast {abs(row['trend']):.0%} {'above' if row['trend'] > 0 else 'below'} "
                   "this product's four-week average.")
    if row["order_units"] < 0.5:
        short = target - row["on_hand"] - row["on_order"] >= 0.5
        out.append("The budget runs out before this product's turn." if short else
                   "Stock on hand and on order already reaches that level, so no order is needed.")
    return out


def parse_stock(raw: bytes, known: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate an uploaded stock file. Returns usable rows and notes on what was dropped."""
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
        heading = text.split("\n", 1)[0]
        sep = max(",;\t", key=heading.count)              # spreadsheets do not all export commas
        df = pd.read_csv(io.StringIO(text), sep=sep, thousands=",", dtype={"item_id": str, "store_id": str})
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as err:
        raise ValueError("This file could not be read as a CSV.") from err
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in ("item_id", "store_id", "on_hand") if c not in df]
    if missing:
        raise ValueError(f"Missing column{'s' if len(missing) > 1 else ''}: {', '.join(missing)}.")
    df = df[[c for c in ("item_id", "store_id", "on_hand", "on_order") if c in df]].copy()
    for c in ("item_id", "store_id"):
        df[c] = df[c].astype(str).str.strip().str.upper()
    if "on_order" not in df:
        df["on_order"] = 0
    df["on_order"] = df["on_order"].fillna(0)
    notes = []

    def drop(mask, why):
        nonlocal df
        if mask.any():
            notes.append(f"{int(mask.sum()):,} row{'s' if mask.sum() > 1 else ''} skipped: {why}.")
            df = df[~mask]

    nums = df[["on_hand", "on_order"]].apply(pd.to_numeric, errors="coerce").astype(float)
    df[["on_hand", "on_order"]] = nums
    drop(~np.isfinite(nums).all(axis=1) | (nums < 0).any(axis=1), "stock must be a number, zero or more")
    drop(df.duplicated(["item_id", "store_id"], keep="last"), "repeated product and store, last one kept")
    key = pd.MultiIndex.from_frame(known[["item_id", "store_id"]].astype(str))
    drop(~pd.Series(pd.MultiIndex.from_frame(df[["item_id", "store_id"]]).isin(key), index=df.index),
         "product and store not in this portfolio")
    return df.reset_index(drop=True), notes


def demo_cases(e: Engine, policy: Policy, n: int = 40, least: float = 15, seed: int = 42) -> dict:
    """Real product weeks for the landing page, drawn at random from the test period.

    Only products expected to sell at least ``least`` units are drawn, so there is something to see.
    ``dots`` are 100 equally likely demand totals; ``stock`` is the order-up-to level at 50%, 51%, ... 99%.
    """
    days, levels = policy.window, np.arange(50, 100)
    first = e.sales.shape[1] - e.test_days
    done = [o for o in range(len(e.origins) - 1) if e.origins[o] + days <= e.origins[-1]]
    pool = [(o, i) for o in done for i in np.flatnonzero(e.forecast(o, days) >= least)]
    cases = []
    for k in np.random.default_rng(seed).choice(len(pool), min(n, len(pool)), replace=False):
        o, i = pool[k]
        f = float(e.path[o, i, :days].sum())
        s = float(cf.spread_for(e.scale[o, i], days))
        at = lambda q: whole_units(f + np.interp(q, cf.LEVELS, e.tables[o, days - 1, e.group[o, i]]) * s).astype(int).tolist()
        start = first + int(e.origins[o] - e.origins[0])
        row = e.series.iloc[i]
        cases.append(dict(item=str(row.item_id), store=str(row.store_id), kind=str(row.cat_id).capitalize(), series=int(i),
                          date=f"{pd.Timestamp(e.last_date) - pd.Timedelta(days=int(e.origins[-1] - e.origins[o]) - 1):%-d %B %Y}",
                          expected=f, dots=at((np.arange(100) + 0.5) / 100), stock=at(levels / 100),
                          sold=int(e.sales[i, start:start + days].sum())))
    cases.sort(key=lambda c: -c["expected"])             # busiest first
    curve = [[r["cognify"], r["textbook"]] for r in e.report["calibration"]["curve"]]
    return dict(cases=cases, first=int(levels[0]), start=95, curve=curve, total=e.report["calibration"]["windows"])


def one_product(e: Engine, policy: Policy, i: int, orders: pd.DataFrame) -> dict:
    """Everything the "how it works" drawings need about one product, today."""
    days, now = policy.window, len(e.origins) - 1
    first = e.sales.shape[1] - e.test_days
    done = [o for o in range(now) if e.origins[o] + days <= e.origins[-1]]
    f = float(e.path[now, i, :days].sum())
    s = float(cf.spread_for(e.scale[now, i], days))
    table = e.tables[now, days - 1, e.group[now, i]]
    demand = np.maximum(f + np.interp((np.arange(400) + 0.5) / 400, cf.LEVELS, table) * s, 0)
    levels = np.arange(60, 100) / 100
    stock = whole_units(f + np.interp(levels, cf.LEVELS, table) * s)
    price, row = float(e.price[i]), orders.iloc[i]
    cost = [price * (policy.holding * np.maximum(x - demand, 0).mean() + policy.stockout * np.maximum(demand - x, 0).mean()) for x in stock]
    return dict(item=str(row.item_id), store=str(row.store_id), sold=e.sales[i, -42:].astype(float), ahead=e.path[now, i].astype(float),
                past=[(float(e.path[o, i, :days].sum()), float(e.sales[i, (a := first + int(e.origins[o] - e.origins[0])):a + days].sum())) for o in done],
                levels=levels, cost=np.array(cost), target_level=policy.target_level, expected=f, target=float(row.target_stock),
                position=float(row.on_hand + row.on_order), order=float(row.order_units))
