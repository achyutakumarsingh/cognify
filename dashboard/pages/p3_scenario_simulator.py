"""Simulator: replays real sales through the real engine for whatever settings are chosen."""
from __future__ import annotations

import streamlit as st

from cognify.engine import Policy
from dashboard import drawings, stage
from dashboard.components import charts
from dashboard.components.products import PLAIN
from dashboard.components.ui import board, heading, money, note, pin, stat, title
from dashboard.data_loader import compare, frontier, report


def _controls(d: Policy) -> tuple[Policy, float, bool]:
    heading("Your settings")
    lead = st.slider("Delivery takes (days)", 1, 14, d.lead, key="s_lead")
    review = st.segmented_control("Orders are placed", ["Weekly", "Every two weeks"], default="Weekly", required=True, key="s_review")
    shift = st.slider("Demand differs from what happened by (%)", -30, 50, 0, 5, key="s_shift",
                      help="Scales actual sales after the forecasts were made, so neither method sees it coming")
    holding = st.slider("Holding a unit for a week costs (% of price)", 0.25, 5.0, d.holding * 100, 0.25, key="s_hold")
    stockout = st.slider("Missing a sale costs (% of price)", 10, 150, int(d.stockout * 100), 5, key="s_out")
    manual = st.toggle("Set the in-stock target myself", key="s_manual")
    level = st.slider("In-stock target (%)", 50.0, 99.5, 95.0, 0.5, key="s_level") / 100 if manual else None
    policy = Policy(lead, 7 if review == "Weekly" else 14, holding / 100, stockout / 100, level)
    st.html(f'<p class="pin-text">In-stock target: <b>{policy.target_level:.1%}</b>' + (", set by you." if manual else ", worked out from the two costs above.") + "</p>")
    return policy, shift / 100, manual


def render() -> None:
    r = report()
    title("Try it your way", f"Every change replays {r['period']['days']} days of real sales for {r['portfolio']['series']:,} "
                             "product and store pairs, ordering with Cognify and with the textbook method: a moving average plus safety stock. "
                             "The first two weeks only settle the starting stock, so they are not counted.")
    with st.container(key="sim"):
        side, main = st.columns([4, 8], gap="medium")
        with side, pin("controls"):
            policy, shift, _ = _controls(Policy.default())
        res = compare(policy, shift)
        ours, book = res["cognify"], res["textbook"]
        saved = book["total_cost"] - ours["total_cost"]
        with main, board("sim"):
            with pin("saved", "pine" if saved >= 0 else "peach"):
                stage.mount("saved_jars", '<div class="with-jars">' + stat(
                    money(abs(saved)), "saved" if saved >= 0 else "extra cost",
                    f"{abs(saved) / book['total_cost']:.1%} {'less' if saved >= 0 else 'more'} than the textbook method over {ours['days']} days. "
                    "The jars show the total cost of each.") + '<div data-scene="cost"></div></div>',
                    cost=stage.pair(ours["total_cost"], book["total_cost"], "Total cost", money, cap="#FFD976" if saved >= 0 else drawings.INK))
            with pin("met", "pistachio"):
                st.html(stat(f"{ours['fill_rate']:.1%}", "demand met", f"{book['fill_rate']:.1%} with the textbook method"))
            with pin("held", "sky"):
                st.html(stat(money(ours["stock_value"]), "average stock held", f"{money(book['stock_value'])} with the textbook method"))
            if saved < 0:
                note("At these settings the textbook method is cheaper. That tends to happen when demand falls well short of the "
                     "forecast, or when the target is set far from what the costs call for.")
            with pin("spent"):
                heading("Where the cost comes from", f"Over {ours['days']} days at your settings.")
                st.plotly_chart(charts.cost_bars(res), width="stretch", config=PLAIN)
            with pin("frontier"):
                heading("Service against stock", "Higher and further left is better: more demand met with less money tied up.")
                st.plotly_chart(charts.frontier(frontier(policy, shift), ours), width="stretch", config=PLAIN)
