"""Simulator: replays real sales through the real engine for whatever settings are chosen."""
from __future__ import annotations

import streamlit as st

from cognify.engine import Policy
from dashboard.components import charts
from dashboard.components.ui import heading, money, note, tiles, title
from dashboard.data_loader import compare, frontier, report


def render() -> None:
    r, d = report(), Policy.default()
    title("Simulator", f"Every change replays {r['period']['days']} days of real sales for {r['portfolio']['series']:,} "
                       "product and store pairs, ordering with Cognify and with the textbook method: a moving average plus safety stock. "
                       "The first two weeks only settle the starting stock, so they are not counted.")
    c = st.columns(3)
    lead = c[0].slider("Delivery takes (days)", 1, 14, d.lead, key="s_lead")
    review = c[1].segmented_control("Orders are placed", ["Weekly", "Every two weeks"], default="Weekly", key="s_review") or "Weekly"
    shift = c[2].slider("Demand differs from what happened by (%)", -30, 50, 0, 5, key="s_shift",
                        help="Scales actual sales after the forecasts were made, so neither method sees it coming")
    c = st.columns(3)
    holding = c[0].slider("Holding a unit for a week costs (% of price)", 0.25, 5.0, d.holding * 100, 0.25, key="s_hold")
    stockout = c[1].slider("Missing a sale costs (% of price)", 10, 150, int(d.stockout * 100), 5, key="s_out")
    manual = c[2].toggle("Set the in-stock target myself", key="s_manual")
    level = c[2].slider("In-stock target (%)", 50.0, 99.5, 95.0, 0.5, key="s_level") / 100 if manual else None

    policy = Policy(lead, 7 if review == "Weekly" else 14, holding / 100, stockout / 100, level)
    res = compare(policy, shift / 100)
    ours, book = res["cognify"], res["textbook"]
    saved = book["total_cost"] - ours["total_cost"]
    tiles([
        ("Demand met", f"{ours['fill_rate']:.1%}", f"{book['fill_rate']:.1%} with the textbook method"),
        ("Average stock held", money(ours["stock_value"]), f"{money(book['stock_value'])} with the textbook method"),
        (f"Total cost over {ours['days']} days", money(ours["total_cost"]), f"{money(book['total_cost'])} with the textbook method"),
        ("Saved" if saved >= 0 else "Extra cost", money(abs(saved)), f"{abs(saved) / book['total_cost']:.1%} {'less' if saved >= 0 else 'more'} than the textbook method"),
    ])
    st.caption(f"In-stock target: {policy.target_level:.1%}" + (", set by you." if manual else ", worked out from the two costs above."))

    left, right = st.columns(2, gap="large")
    with left:
        heading("Service against stock", "Higher and further left is better: more demand met with less money tied up.")
        st.plotly_chart(charts.frontier(frontier(policy, shift / 100), ours), width="stretch", config={"displayModeBar": False})
    with right:
        heading("Where the cost comes from", f"Over {ours['days']} days at your settings.")
        st.plotly_chart(charts.cost_bars(res), width="stretch", config={"displayModeBar": False})
    if saved < 0:
        note("At these settings the textbook method is cheaper. That tends to happen when demand falls well short of the "
             "forecast, or when the target is set far from what the costs call for.")
