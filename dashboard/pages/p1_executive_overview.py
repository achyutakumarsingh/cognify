"""Overview: today's position and what the policy is worth."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from cognify.engine import Policy
from dashboard.components import charts
from dashboard.components.ui import heading, money, note, tiles, title
from dashboard.data_loader import numbers, orders, report


def render() -> None:
    n, r, policy = numbers(), report(), Policy.default()
    stock = st.session_state.get("stock")
    o = orders(policy, stock)
    source = (f"Using the stock levels you uploaded for {len(stock):,} products; the rest are simulated." if stock is not None else
              "The data has no stock records, so opening stock is simulated until you upload your own on the Orders page.")
    high = o[o.risk == "High"]
    title(f"{len(high):,} products will probably run out if nothing is ordered today",
          f"Position at close on {pd.Timestamp(r['period']['last_day']):%d %B %Y}, counting each product in each store separately. {source}")
    tiles([
        ("Orders recommended today", f"{int((o.order_units > 0).sum()):,}", f"{o.order_units.sum():,.0f} units worth {money(o.order_value.sum())}"),
        ("Sales at risk without them", money(o.sales_at_risk.sum()), f"over the next {policy.window} days"),
        ("High risk", f"{len(high):,}", "more likely than not to run out before the next order can arrive"),
        ("Medium risk", f"{int((o.risk == 'Medium').sum()):,}", "20% to 50% chance of running out"),
    ])

    left, right = st.columns(2, gap="large")
    with left:
        heading("Sales at risk by store", f"Expected lost sales over {policy.window} days if nothing is ordered.")
        s = o.groupby("store_id").sales_at_risk.sum()
        st.plotly_chart(charts.bars(list(s.index), s.to_numpy()), width="stretch", config={"displayModeBar": False})
    with right:
        heading("Sales at risk by department", "Same measure, grouped by product department.")
        s = o.groupby("dept_id").sales_at_risk.sum()
        names = [d.replace("_", " ").capitalize() for d in s.index]
        st.plotly_chart(charts.bars(names, s.to_numpy()), width="stretch", config={"displayModeBar": False})

    heading("What the policy was worth in testing",
            f"Both methods placed weekly orders for {n['series']:,} product and store pairs, and were charged for "
            f"stock held and sales missed over {n['days']} days of real demand.")
    st.plotly_chart(charts.cost_bars({k: r["policies"][k] for k in ("cognify", "textbook")}), width="stretch",
                    config={"displayModeBar": False})
    note(f"At the same settings Cognify cost <b>{n['cost_cut']:.1%} less</b> ({money(n['cost_saved'])}), by holding "
         f"{n['stock_change']:.0%} more stock and missing {n['lost_cut']:.0%} fewer sales. Compared at equal service, it needed "
         f"<b>{n['stock_cut_same_service']:.1%} less stock</b>. Even if the textbook method could pick its best safety level "
         f"in hindsight, Cognify at its best would still cost {n['best_cost_cut']:.1%} less.")

    with st.expander("Assumptions behind these figures"):
        p = r["policy"]
        st.markdown(f"""
- Orders are placed every **{p['review']} days** and arrive **{p['lead']} days** later. Sales missed are lost, not delayed.
- Holding a unit for a week costs **{p['holding']:.1%}** of its price. Missing a sale costs **{p['stockout']:.0%}** of its price.
- Those two costs set the target of a **{p['level']:.1%}** chance of staying in stock.
- These are planning assumptions, not Walmart's figures. The Simulator page lets you change all of them.
""")
