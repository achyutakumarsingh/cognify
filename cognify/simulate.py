"""Replay ordering decisions day by day against what customers actually bought.

Periodic review with lost sales. Every ``review`` days each series orders up to
its target, counting stock on hand and already on order. An order placed at the
end of day t is on the shelf for day t + 1 + lead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    demand: np.ndarray        # per series, after warm-up
    lost: np.ndarray
    unit_days: np.ndarray     # units held overnight, summed over days
    ordered: np.ndarray
    out_days: np.ndarray      # days on which some demand went unmet
    days: int
    on_hand: np.ndarray       # closing stock
    on_order: np.ndarray      # (N, lead) arrivals due 1..lead days ahead


def simulate(demand: np.ndarray, targets: np.ndarray, lead: int, review: int = 7, warmup: int = 0) -> Result:
    """``demand`` is (N, days); ``targets`` is (N, reviews), one column per review day."""
    n, days = demand.shape
    reviews = -(-days // review)
    if targets.shape != (n, reviews):
        raise ValueError(f"need targets of shape {(n, reviews)}, got {targets.shape}")
    demand = demand.astype(np.float32, copy=False)
    due = np.zeros((n, days + lead + 1), np.float32)
    on_hand, position = targets[:, 0].astype(np.float32).copy(), targets[:, 0].astype(np.float32).copy()
    out = {k: np.zeros(n, np.float32) for k in ("demand", "lost", "unit_days", "ordered", "out_days")}
    for d in range(days):
        if d % review == 0:
            order = np.maximum(targets[:, d // review] - position, 0)
            due[:, d + lead] += order
            position += order
            if d >= warmup:
                out["ordered"] += order
        on_hand += due[:, d]
        sold = np.minimum(on_hand, demand[:, d])
        on_hand -= sold
        position -= sold
        if d >= warmup:
            missed = demand[:, d] - sold
            out["demand"] += demand[:, d]
            out["lost"] += missed
            out["out_days"] += missed > 0
            out["unit_days"] += on_hand
    return Result(**out, days=days - warmup, on_hand=on_hand, on_order=due[:, days:days + lead])


def summarise(r: Result, price: np.ndarray, holding_rate_weekly: float, stockout_rate: float) -> dict:
    holding = float((r.unit_days * price).sum() * holding_rate_weekly / 7)
    stockout = float((r.lost * price).sum() * stockout_rate)
    demand = float(r.demand.sum())
    return dict(
        fill_rate=1 - float(r.lost.sum()) / max(demand, 1e-9),
        in_stock_days=1 - float(r.out_days.sum()) / (len(price) * r.days),
        lost_units=float(r.lost.sum()), demand_units=demand,
        stock_value=float((r.unit_days * price).sum() / r.days),
        holding_cost=holding, stockout_cost=stockout, total_cost=holding + stockout, days=r.days)
