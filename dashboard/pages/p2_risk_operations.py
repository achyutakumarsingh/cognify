"""Orders: review, adjust, approve and export."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from cognify.engine import Policy
from cognify.insights import explain_order, parse_stock, product_reasons
from dashboard.components import charts
from dashboard.components.ui import badge, heading, money, note, tiles, title
from dashboard.data_loader import budget_curve, engine, orders, within_budget

SORTS = {"Sales at risk": ("sales_at_risk", False), "Chance of running out": ("run_out_chance", False),
         "Order value": ("order_value", False), "Days of cover": ("days_of_cover", True)}
SHOWN = 100


def _upload_key() -> str:
    return f"stock_file_{st.session_state.get('stock_round', 0)}"


def _read_upload() -> None:
    """Runs when a file is added or removed, so the stock survives moving between pages."""
    for k in ("stock", "stock_notes", "stock_error"):
        st.session_state.pop(k, None)
    file = st.session_state.get(_upload_key())
    if file is None:
        return
    try:
        df, notes = parse_stock(file.getvalue(), engine().series)
    except ValueError as err:
        st.session_state["stock_error"] = f"{err} Check the file against the example and upload it again."
        return
    st.session_state["stock_notes"] = notes
    if df.empty:
        st.session_state["stock_error"] = "No rows matched this portfolio, so simulated stock is still in use."
    else:
        st.session_state["stock"] = df


def _stock() -> pd.DataFrame | None:
    state = st.session_state
    with st.expander("Use your own stock levels", expanded=any(k in state for k in ("stock", "stock_error"))):
        st.markdown("Upload a CSV with `item_id`, `store_id`, `on_hand` and, if you have it, `on_order`. "
                    "Products you leave out keep their simulated stock. The file stays in this session.")
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        c1.file_uploader("Stock file", type=["csv", "tsv", "txt"], key=_upload_key(), on_change=_read_upload)
        sample = orders(Policy.default())[["item_id", "store_id", "on_hand", "on_order"]].head(50)
        c2.download_button("Download example file", sample.to_csv(index=False), "stock_example.csv", "text/csv", width="stretch")
        if "stock_error" in state:
            st.error(state["stock_error"])
        if state.get("stock_notes"):
            st.warning("  \n".join(state["stock_notes"]))
        if "stock" in state:
            left, right = st.columns([3, 1], vertical_alignment="center")
            left.success(f"Using your stock levels for {len(state['stock']):,} products.")
            if right.button("Use simulated stock", width="stretch"):
                for k in ("stock", "stock_notes", "stock_error"):
                    state.pop(k, None)
                state["stock_round"] = state.get("stock_round", 0) + 1       # a new key empties the upload box
                st.rerun()
    return state.get("stock")


def _budget(o: pd.DataFrame, policy: Policy, stock: pd.DataFrame | None) -> tuple[pd.DataFrame, Policy]:
    """Optional spending limit. Returns the orders and the policy they now follow."""
    full = float(o.order_value.sum())
    if not st.toggle("Limit today's spend", key="limit", help=f"Without a limit, today's orders come to {money(full)}. "
                     "Orders are valued at selling price, because the data has no purchase costs."):
        return o, policy
    left, right = st.columns([2, 3], gap="large")
    budget = left.number_input("Budget ($)", min_value=0, value=int(round(full / 2, -4)), step=25_000, key="budget")
    cut, level, at_risk = within_budget(policy, stock, float(budget))
    before = float(o.sales_at_risk.sum())
    if budget >= full:
        left.html(f'<p class="cog-lede">This covers every recommended order, {money(full)} in all.</p>')
    else:
        reach = f"Every product is ordered up to the same {level:.0%} in-stock target instead of {policy.target_level:.1%}, so each dollar " \
                "goes where running out is likeliest." if level > 0.03 else "There is only enough for the products most certain to run out."
        left.html(f'<p class="cog-lede">Sales at risk fall from {money(before)} to <b>{money(at_risk)}</b>. {reach}</p>')
    right.plotly_chart(charts.budget_curve(budget_curve(policy, stock), min(budget, full), at_risk), width="stretch", config={"displayModeBar": False})
    return cut, replace(policy, level=level)


def _order_list(o: pd.DataFrame) -> None:
    c = st.columns([1, 1, 1, 1.3, 1.3])
    store = c[0].selectbox("Store", ["All"] + sorted(o.store_id.unique()), key="f_store")
    cat = c[1].selectbox("Category", ["All"] + sorted(o.cat_id.unique()), key="f_cat")
    risk = c[2].selectbox("Risk", ["All", "High", "Medium", "Low"], key="f_risk")
    sort = c[3].selectbox("Sort by", list(SORTS), key="f_sort")
    find = c[4].text_input("Product code", placeholder="FOODS_3_090", key="f_find")

    d = o
    if store != "All": d = d[d.store_id == store]
    if cat != "All": d = d[d.cat_id == cat]
    if risk != "All": d = d[d.risk == risk]
    if find: d = d[d.item_id.str.contains(find.strip().upper(), regex=False)]
    by, ascending = SORTS[sort]
    scope = d.sort_values(by, ascending=ascending)
    d = scope[scope.order_units > 0]
    if d.empty:
        note("No orders match. Clear a filter or raise the budget to see more.")
        return

    st.caption(f"{len(d):,} orders, {money(d.order_value.sum())} in total."
               + (f" Showing the first {SHOWN}; approving all includes every one." if len(d) > SHOWN else ""))
    view = d.head(SHOWN)
    table = pd.DataFrame({
        "Approve": False, "Product": view.item_id, "Store": view.store_id, "Risk": view.risk,
        "Chance of running out": view.run_out_chance * 100, "Sales at risk": view.sales_at_risk,
        "On hand": view.on_hand, "On order": view.on_order, "Expected demand": view.expected_demand,
        "Order": view.order_units, "Order value": view.order_value})
    edited = st.data_editor(
        table, hide_index=True, width="stretch", height=430,
        key=f"editor_{store}_{cat}_{risk}_{sort}_{find}_{st.session_state.get('editor_round', 0)}_{d.order_value.sum():.0f}",
        disabled=[x for x in table if x not in ("Approve", "Order")],
        column_config={
            "Chance of running out": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100,
                help="If you place no order today, before the next order could arrive"),
            "Sales at risk": st.column_config.NumberColumn(format="dollar"),
            "Expected demand": st.column_config.NumberColumn(format="%.1f"),
            "Product": st.column_config.TextColumn(width=145),
            "On hand": st.column_config.NumberColumn(format="localized"), "On order": st.column_config.NumberColumn(format="localized"),
            "Order": st.column_config.NumberColumn(format="localized", min_value=0, step=1, required=True, help="Units. You can change this."),
            "Order value": st.column_config.NumberColumn(format="dollar", help="At the recommended quantity")})

    picked = edited[edited["Approve"]]
    changed = edited[edited["Order"] != table["Order"]]
    touched = dict(zip(zip(changed["Product"], changed["Store"]), changed["Order"]))
    b1, b2, _ = st.columns([1.2, 1.4, 2])
    if b1.button(f"Approve {len(picked):,} selected", type="primary", disabled=picked.empty, width="stretch"):
        _approve(zip(picked["Product"], picked["Store"], picked["Order"]), touched)
    if b2.button(f"Approve all {len(d):,} orders", width="stretch"):
        # Quantities set by hand stand. Everything else on this list follows today's recommendation,
        # so an order approved before a budget was set is cut or dropped along with the rest.
        log, by_hand = st.session_state.get("approved", {}), st.session_state.get("by_hand", set())
        mine = {k: log[k] for k in by_hand if k in log} | touched
        _approve(((i, s, mine.get((i, s), q)) for i, s, q in zip(scope.item_id, scope.store_id, scope.order_units)), mine)


def _approve(rows, by_hand) -> None:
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
    st.rerun()


def _approved(o: pd.DataFrame) -> None:
    log = st.session_state.get("approved", {})
    heading("Approved orders")
    if not log:
        note("Nothing approved yet. Tick orders above, then approve them to build an order file.")
        return
    price = o.set_index(["item_id", "store_id"]).price
    out = pd.DataFrame([(i, s, u) for (i, s), u in log.items()], columns=["item_id", "store_id", "order_units"])
    out["unit_price"] = price.reindex(pd.MultiIndex.from_frame(out[["item_id", "store_id"]])).to_numpy()
    out["order_value"] = (out.order_units * out.unit_price).round(2)
    st.caption(f"{len(out):,} orders, {out.order_units.sum():,} units, {money(out.order_value.sum())}. "
               "Kept in this session only, so download the file before you leave.")
    over = float(out.order_value.sum()) - st.session_state["budget"] if st.session_state.get("limit") else 0
    if over >= 1:
        note(f"These come to <b>{money(over)} over today's budget</b>. Approve the whole list again to bring them in line, or clear them and start over.")
    st.dataframe(out, hide_index=True, width="stretch", height=min(38 + 35 * len(out), 250), column_config={
        "item_id": "Product", "store_id": "Store", "order_units": "Units",
        "unit_price": st.column_config.NumberColumn("Unit price", format="dollar"),
        "order_value": st.column_config.NumberColumn("Value", format="dollar")})
    b1, b2, _ = st.columns([1.3, 1, 2])
    b1.download_button("Download order file (CSV)", out.to_csv(index=False), "cognify_orders.csv", "text/csv", type="primary", width="stretch")
    if b2.button("Clear approved", width="stretch"):
        st.session_state["approved"], st.session_state["by_hand"] = {}, set()
        st.rerun()


def _product(o: pd.DataFrame, policy: Policy) -> None:
    e, now = engine(), len(engine().origins) - 1
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", sorted(o.store_id.unique()), key="p_store")
    here = o[o.store_id == store].sort_values("sales_at_risk", ascending=False)
    item = c2.selectbox("Product, highest sales at risk first", here.item_id, key="p_item")
    row = here[here.item_id == item].iloc[0]
    i = int(row.name)

    st.html(f'<h2 class="cog-title" style="font-size:20px;margin-top:10px">{item} in {store} &nbsp; {badge(row.risk)}</h2>')
    tiles([
        ("Order today", f"{row.order_units:,.0f} units", f"{money(row.order_value)} at ${row.price:,.2f} each"),
        ("Chance of running out", f"{row.run_out_chance:.0%}", "if you skip this order"),
        ("Sales at risk", f"${row.sales_at_risk:,.2f}", f"expected loss over {policy.window} days"),
        ("On hand", f"{row.on_hand:,.0f} units", f"{row.on_order:,.0f} more on order, {row.stock_source} stock"),
    ])
    left, right = st.columns([3, 2], gap="large")
    days = np.arange(1, 29)
    band = e.running_demand(now, i, (0.1, 0.5, 0.9))
    position = row.on_hand + row.on_order
    with left:
        heading("Will the stock last?", "Demand adds up from tomorrow. Stock runs out where demand crosses it.")
        st.plotly_chart(charts.run_down(days, dict(lo=band[0.1], mid=band[0.5], hi=band[0.9]), position, position + row.order_units,
                                        policy.lead, policy.window), width="stretch", config={"displayModeBar": False})
    with right:
        heading("Why this order")
        st.html('<ul class="cog-why">' + "".join(f"<li>{t}</li>" for t in explain_order(row, policy)) + "</ul>")
    left, right = st.columns([3, 2], gap="large")
    with left:
        heading("Recent sales and the forecast")
        past = e.last_date - np.arange(83, -1, -1).astype("timedelta64[D]")
        st.plotly_chart(charts.history(past, e.sales[i, -84:], e.last_date + days.astype("timedelta64[D]"), e.path[now, i]),
                        width="stretch", config={"displayModeBar": False})
    with right:
        heading("What moves this forecast", "How far each reason pushes it from the product's recent average, in the tree model.")
        names, effects = product_reasons(e, i)
        if names:
            st.plotly_chart(charts.reasons(names, effects), width="stretch", config={"displayModeBar": False})
        else:
            note("Nothing unusual: the forecast stays close to the recent average.")


def render() -> None:
    policy = Policy.default()
    title("Orders", f"Recommended for today. Each one covers demand for {policy.window} days, until the order after it can arrive.")
    stock = _stock()
    o, policy = _budget(orders(policy, stock), policy, stock)
    t1, t2 = st.tabs(["Order list", "One product"])
    with t1:
        _order_list(o)
        _approved(o)
    with t2:
        _product(o, policy)
