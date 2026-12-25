"""Cached access to the engine. Pages never touch files or recompute policies themselves."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from cognify.engine import Engine, Policy
from cognify.insights import demo_cases, headline, one_product
from dashboard.drawings import hundred


@st.cache_resource(show_spinner="Loading forecasts")
def engine() -> Engine:
    return Engine.load()


def report() -> dict:
    return engine().report


def numbers() -> dict:
    return headline(report())


@st.cache_data(show_spinner=False, max_entries=8)
def orders(policy: Policy, stock: pd.DataFrame | None = None) -> pd.DataFrame:
    return engine().orders(policy, stock)


@st.cache_data(show_spinner=False, max_entries=16)
def within_budget(policy: Policy, stock: pd.DataFrame | None, budget: float) -> tuple[pd.DataFrame, float, float]:
    """Orders cut to the budget, the in-stock target they reach, and the sales still at risk."""
    cut, level = engine().within_budget(orders(policy, stock), policy, budget)
    return cut, level, engine().still_at_risk(cut, policy)


@st.cache_data(show_spinner=False, max_entries=4)
def budget_curve(policy: Policy, stock: pd.DataFrame | None) -> pd.DataFrame:
    full = float(orders(policy, stock).order_value.sum())
    spend = np.linspace(0, full, 21)
    return pd.DataFrame({"spend": spend, "at_risk": [within_budget(policy, stock, b)[2] for b in spend]})


@st.cache_data(show_spinner=False, max_entries=64)
def compare(policy: Policy, shift: float = 0.0) -> dict:
    return engine().compare(policy, ("cognify", "textbook"), shift)


@st.cache_data(show_spinner=False, max_entries=32)
def frontier(policy: Policy, shift: float = 0.0) -> pd.DataFrame:
    return engine().frontier(policy, shift=shift)


@st.cache_data(show_spinner=False, max_entries=2)
def landing_data(policy: Policy) -> dict:
    demo, today = demo_cases(engine(), policy), orders(policy)
    # Spare stock of one product cannot fill the gap left by another
    have = np.minimum(today.on_hand + today.on_order, today.target_stock).groupby(today.dept_id, observed=True).sum()
    return dict(demo=demo, product=one_product(engine(), policy, demo["cases"][0]["series"], today),
                open_orders=int((today.order_units > 0).sum()), hundred=hundred(today),
                full=(have / today.groupby("dept_id", observed=True).target_stock.sum()).to_dict(),
                stores=today.groupby("store_id", observed=True).sales_at_risk.sum(),
                urgent=today[today.order_units > 0].sort_values("sales_at_risk", ascending=False).drop_duplicates("dept_id").head(3))
