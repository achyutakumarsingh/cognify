"""Overview: today's position and what the policy is worth."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from cognify.engine import Policy
from dashboard import drawings, stage
from dashboard.components import charts
from dashboard.components.products import PLAIN, product_pin
from dashboard.components.ui import board, go, heading, money, pin, stat, title
from dashboard.data_loader import numbers, orders, report

CATEGORIES = {"FOODS": "Foods", "HOUSEHOLD": "Household", "HOBBIES": "Hobbies"}
RISKS = [("High", "more likely than not to run out before the next order can arrive"), ("Medium", "20% to 50% chance of running out"),
         ("Low", "under 20%")]


def _risk_split(o: pd.DataFrame) -> str:
    n = o.risk.value_counts()
    return '<div class="split"><h2>How likely each one is to run out</h2>' + "".join(
        f'<div class="split-row {level}"><b>{int(n.get(level, 0)):,}</b><span class="split-bar"><i style="width:{n.get(level, 0) / len(o):.1%}"></i></span>'
        f'<p><strong>{level} risk</strong> {text}</p></div>' for level, text in RISKS) + "</div>"


def render() -> None:
    n, r, policy = numbers(), report(), Policy.default()
    stock = st.session_state.get("stock")
    o = orders(policy, stock)
    source = (f"Using the stock levels you uploaded for {len(stock):,} products; the rest are simulated." if stock is not None else
              "The data has no stock records, so opening stock is simulated until you upload your own on the Orders page.")
    high = o[o.risk == "High"]
    title(f"{len(high):,} products will probably run out if nothing is ordered today",
          f"Position at close on {pd.Timestamp(r['period']['last_day']):%d %B %Y}, counting each product in each store separately. {source}")

    with board("overview"):
        with pin("shelves", "pine"):
            stage.wall(drawings.hundred(o), 10, "overview_wall")
            st.html('<p class="pin-text">All your products as 100 containers. Clear glass will probably run out.</p><ul class="cats">'
                    + "".join(f'<li class="{k.lower()}">{name}</li>' for k, name in CATEGORIES.items()) + "</ul>")
        with pin("todo", "butter"):
            st.html(stat(f"{int((o.order_units > 0).sum()):,}", "orders recommended today", f"{o.order_units.sum():,.0f} units worth {money(o.order_value.sum())}"))
            if st.button("Review the orders", type="primary", key="overview_orders"):
                go("orders")
        with pin("loss", "peach"):
            st.html(stat(money(o.sales_at_risk.sum()), "sales at risk without them", f"over the next {policy.window} days"))
        with pin("split", "lilac"):
            st.html(_risk_split(o))

    st.html('<h2 class="board-title">Start with these</h2><p class="board-lede">The four products with the most sales at risk. '
            "Each container is as full as today's stock. Approve an order to fill it up.</p>")
    with board("top"):
        for k, (_, row) in enumerate(o[o.order_units > 0].nlargest(4, "sales_at_risk").iterrows()):
            product_pin(row, policy, f"top{k}")

    st.html('<h2 class="board-title">Where the risk sits</h2>'
            f'<p class="board-lede">Expected lost sales over {policy.window} days if nothing is ordered.</p>')
    with board("where"):
        with pin("stores"):
            heading("By store")
            s = o.groupby("store_id").sales_at_risk.sum()
            st.plotly_chart(charts.bars(list(s.index), s.to_numpy()), width="stretch", config=PLAIN)
        with pin("departments"):
            heading("By department", "Coloured by category, as on the shelves above.")
            s = o.groupby("dept_id").sales_at_risk.sum()
            st.plotly_chart(charts.bars([d.replace("_", " ").capitalize() for d in s.index], s.to_numpy(),
                                        colours=[drawings.DEEP[d.rsplit("_", 1)[0]] for d in s.index]), width="stretch", config=PLAIN)

    st.html('<h2 class="board-title">What the policy was worth in testing</h2>'
            f'<p class="board-lede">Both methods placed weekly orders for {n["series"]:,} product and store pairs, and were charged for stock held '
            f'and sales missed over {n["days"]} days of real demand.</p>')
    with board("worth"):
        with pin("costs"):
            st.plotly_chart(charts.cost_bars({k: r["policies"][k] for k in ("cognify", "textbook")}), width="stretch", config=PLAIN)
        with pin("saved", "pistachio"):
            st.html(stat(f"{n['cost_cut']:.1%}", f"lower cost, {money(n['cost_saved'])} in all",
                         f"It held {n['stock_change']:.0%} more stock and missed {n['lost_cut']:.0%} fewer sales."))
            st.html(f'<p class="pin-text">At equal service it needed <b>{n["stock_cut_same_service"]:.1%} less stock</b>. Even if the textbook method could pick '
                    f'its best safety level in hindsight, Cognify at its best would still cost {n["best_cost_cut"]:.1%} less.</p>')

    with st.expander("Assumptions behind these figures"):
        p = r["policy"]
        st.markdown(f"""
- Orders are placed every **{p['review']} days** and arrive **{p['lead']} days** later. Sales missed are lost, not delayed.
- Holding a unit for a week costs **{p['holding']:.1%}** of its price. Missing a sale costs **{p['stockout']:.0%}** of its price.
- Those two costs set the target of a **{p['level']:.1%}** chance of staying in stock.
- These are planning assumptions, not Walmart's figures. The Simulator page lets you change all of them.
""")
