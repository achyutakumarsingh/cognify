"""One product: as a pin on a board, and up close."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from cognify.engine import Policy
from cognify.insights import explain_order, product_reasons
from dashboard import stage
from dashboard.components import charts
from dashboard.components.ui import badge, heading, money, note, tiles
from dashboard.data_loader import engine

PLAIN = {"displayModeBar": False}


def approve(rows, by_hand=()) -> None:
    """Record approvals. ``by_hand`` holds the products whose quantity the user chose."""
    log, hand = st.session_state.setdefault("approved", {}), st.session_state.setdefault("by_hand", set())
    for item, store, units in rows:
        key = (item, store)
        (hand.add if key in by_hand else hand.discard)(key)
        if units > 0:
            log[key] = int(round(units))
        else:
            log.pop(key, None)
    st.session_state["editor_round"] = st.session_state.get("editor_round", 0) + 1


def undo(item: str, store: str) -> None:
    approve([(item, store, 0)])


def units(x: float) -> str:
    return f"{x:,.0f} unit{'' if round(x) == 1 else 's'}"


def detail(row: pd.Series, policy: Policy, key: str) -> None:
    e, i = engine(), int(row.name)
    now, days = len(e.origins) - 1, np.arange(1, 29)
    art, text = st.columns([1, 3], gap="medium", vertical_alignment="center")
    with art, st.container(key=f"art_{row.cat_id.lower()}_{key}"):
        stage.product(row, f"{key}_stage", (row.item_id, row.store_id) in st.session_state.get("approved", {}))
    with text:
        st.html(f'<h2 class="close-title">{row.item_id}</h2><p class="close-store">Store {row.store_id} {badge(row.risk)}</p>')
        tiles([
            ("Order today", f"{row.order_units:,.0f}", f"units, {money(row.order_value)} at ${row.price:,.2f} each", "butter"),
            ("Chance of running out", f"{row.run_out_chance:.0%}", "if you skip this order", "peach"),
            ("Sales at risk", f"${row.sales_at_risk:,.0f}", f"over {policy.window} days", "peach"),
            ("On the shelf", f"{row.on_hand:,.0f}", f"and {row.on_order:,.0f} more on order, {row.stock_source} stock", "mist"),
        ])
    left, right = st.columns([3, 2], gap="large")
    band = e.running_demand(now, i, (0.1, 0.5, 0.9))
    position = row.on_hand + row.on_order
    with left:
        heading("Will the stock last?", "Demand adds up from tomorrow. Stock runs out where demand crosses it.")
        st.plotly_chart(charts.run_down(days, dict(lo=band[0.1], mid=band[0.5], hi=band[0.9]), position, position + row.order_units,
                                        policy.lead, policy.window), width="stretch", config=PLAIN, key=f"{key}_run")
    with right:
        heading("Why this order")
        st.html('<ul class="cog-why">' + "".join(f"<li>{t}</li>" for t in explain_order(row, policy)) + "</ul>")
    left, right = st.columns([3, 2], gap="large")
    with left:
        heading("Recent sales and the forecast")
        past = e.last_date - np.arange(83, -1, -1).astype("timedelta64[D]")
        st.plotly_chart(charts.history(past, e.sales[i, -84:], e.last_date + days.astype("timedelta64[D]"), e.path[now, i]),
                        width="stretch", config=PLAIN, key=f"{key}_past")
    with right:
        heading("What moves this forecast", "How far each reason pushes it from the product's recent average, in the tree model.")
        names, effects = product_reasons(e, i)
        if names:
            st.plotly_chart(charts.reasons(names, effects), width="stretch", config=PLAIN, key=f"{key}_why")
        else:
            note("Nothing unusual: the forecast stays close to the recent average.")


@st.dialog("Up close", width="large")
def close_up(row: pd.Series, policy: Policy) -> None:
    detail(row, policy, "dialog")


def product_pin(row: pd.Series, policy: Policy, key: str) -> None:
    """Approving pours the order in: the container fills to its target."""
    done = st.session_state.get("approved", {}).get((row.item_id, row.store_id))
    with st.container(key=f"product_{row.cat_id.lower()}_{key}"):
        st.html('<span class="cog-badge"><i></i>Approved</span>' if done else badge(row.risk))
        stage.product(row, f"stage_{key}", bool(done))
        st.html(f"""<div class="product"><p class="product-order">Order {done or row.order_units:,.0f}</p>
            <p class="product-name">{row.item_id}</p>
            <p class="product-facts">Store {row.store_id}, {money(row.order_value)}<br>{row.on_hand + row.on_order:,.0f} in stock or coming
            <br>{row.expected_demand:,.0f} expected to sell</p></div>""")
        with st.container(horizontal=True, gap="small", key=f"act_{key}"):
            if done:
                st.button("Undo", key=f"undo_{key}", on_click=undo, args=(row.item_id, row.store_id), width="stretch")
            else:
                st.button("Approve", type="primary", key=f"yes_{key}", on_click=approve, args=([(row.item_id, row.store_id, row.order_units)],), width="stretch")
            if st.button("Look closer", key=f"open_{key}", width="stretch"):
                close_up(row, policy)
