"""Orders: review, adjust, approve and export."""
from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from cognify.engine import Policy
from cognify.insights import parse_stock
from dashboard.components import charts
from dashboard.components.products import PLAIN, approve, detail, product_pin
from dashboard.components.ui import board, money, note, title
from dashboard.data_loader import budget_curve, engine, orders, within_budget

SORTS = {"Sales at risk": ("sales_at_risk", False), "Chance of running out": ("run_out_chance", False),
         "Order value": ("order_value", False), "Days of cover": ("days_of_cover", True)}
CATEGORIES = {"All": "Everything", "FOODS": "Foods", "HOUSEHOLD": "Household", "HOBBIES": "Hobbies"}
SHOWN, PINS = 100, 12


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
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        c1.file_uploader("Stock file", type=["csv", "tsv", "txt"], key=_upload_key(), on_change=_read_upload)
        sample = orders(Policy.default())[["item_id", "store_id", "on_hand", "on_order"]].head(50)
        c2.download_button("Download example file", sample.to_csv(index=False), "stock_example.csv", "text/csv", width="stretch")
        if "stock_error" in state:
            st.error(state["stock_error"])
        if state.get("stock_notes"):
            st.warning("  \n".join(state["stock_notes"]))
        if "stock" in state:
            left, right = st.columns([3, 2], vertical_alignment="center")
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
    words, chart = st.columns([4, 6], gap="medium", vertical_alignment="center")
    budget = words.number_input("Budget ($)", min_value=0, value=int(round(full / 2, -4)), step=25_000, key="budget")
    cut, level, at_risk = within_budget(policy, stock, float(budget))
    before = float(o.sales_at_risk.sum())
    if budget >= full:
        words.html(f'<p class="pin-text">This covers every recommended order, {money(full)} in all.</p>')
    else:
        reach = f"Every product is ordered up to the same {level:.0%} in-stock target instead of {policy.target_level:.1%}, so each dollar " \
                "goes where running out is likeliest." if level > 0.03 else "There is only enough for the products most certain to run out."
        words.html(f'<p class="pin-text">Sales at risk fall from {money(before)} to <b>{money(at_risk)}</b>. {reach}</p>')
    chart.plotly_chart(charts.budget_curve(budget_curve(policy, stock), min(budget, full), at_risk), width="stretch", config=PLAIN)
    return cut, replace(policy, level=level)


def _filters(o: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    """The orders in view, sorted, a name for the choice made, and how to show them."""
    with st.container(key="filters"):
        with st.container(key="chips", horizontal=True, vertical_alignment="bottom", horizontal_alignment="distribute"):
            cat = st.pills("Category", list(CATEGORIES), default="All", required=True, format_func=CATEGORIES.get, key="f_cat")
            risk = st.pills("Risk", ["All", "High", "Medium", "Low"], default="All", required=True, key="f_risk")
            shown_as = st.segmented_control("Show as", ["Board", "List"], default="Board", required=True, key="f_view")
        c = st.columns([1, 1.3, 1.7])
        store = c[0].selectbox("Store", ["All"] + sorted(o.store_id.unique()), key="f_store")
        sort = c[1].selectbox("Sort by", list(SORTS), key="f_sort")
        find = c[2].text_input("Find a product", placeholder="FOODS_3_090", key="f_find")
    d = o
    if store != "All": d = d[d.store_id == store]
    if cat != "All": d = d[d.cat_id == cat]
    if risk != "All": d = d[d.risk == risk]
    if find: d = d[d.item_id.str.contains(find.strip().upper(), regex=False)]
    by, ascending = SORTS[sort]
    return d.sort_values(by, ascending=ascending), f"{store}_{cat}_{risk}_{sort}_{find}", shown_as


def _pins(d: pd.DataFrame, policy: Policy, choice: str) -> None:
    if st.session_state.get("pins_for") != choice:                                   # a new choice starts from the top again
        st.session_state["pins_for"], st.session_state["pins"] = choice, PINS
    show = st.session_state["pins"]
    with board("orders"):
        for i, row in d.head(show).iterrows():
            product_pin(row, policy, str(i))
    if len(d) > show:
        with st.container(key="more", horizontal=True, horizontal_alignment="center"):
            if st.button(f"Show {min(PINS, len(d) - show)} more", key="pins_more"):
                st.session_state["pins"] = show + PINS
                st.rerun()


def _table(d: pd.DataFrame, choice: str) -> dict:
    """The list, with quantities that can be changed. Returns the quantities set by hand."""
    view = d.head(SHOWN)
    table = pd.DataFrame({
        "Approve": False, "Product": view.item_id, "Store": view.store_id, "Risk": view.risk,
        "Chance of running out": view.run_out_chance * 100, "Sales at risk": view.sales_at_risk,
        "On hand": view.on_hand, "On order": view.on_order, "Expected demand": view.expected_demand,
        "Order": view.order_units, "Order value": view.order_value})
    edited = st.data_editor(
        table, hide_index=True, width="stretch", height=460, row_height=40,
        key=f"editor_{choice}_{st.session_state.get('editor_round', 0)}_{d.order_value.sum():.0f}",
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
    picked, changed = edited[edited["Approve"]], edited[edited["Order"] != table["Order"]]
    touched = dict(zip(zip(changed["Product"], changed["Store"]), changed["Order"]))
    if st.button(f"Approve {len(picked):,} selected", type="primary", disabled=picked.empty):
        approve(list(zip(picked["Product"], picked["Store"], picked["Order"])), touched)
        st.rerun()
    return touched


def _order_list(o: pd.DataFrame, policy: Policy) -> None:
    scope, choice, shown_as = _filters(o)
    d = scope[scope.order_units > 0]
    if d.empty:
        note("No orders match. Clear a filter or raise the budget to see more.")
        return
    with st.container(key="order_bar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html(f'<p class="order-count"><b>{len(d):,} orders</b>, {money(d.order_value.sum())} in total</p>')
        every = st.button(f"Approve all {len(d):,} orders", key="approve_all")
    if shown_as == "Board":
        st.html('<p class="order-key">Each container is as full as today\'s stock, and approving an order fills it up. The data has codes instead of names, '
                "so a shape stands for a department.</p>")
        _pins(d, policy, choice)
        touched = {}
    else:
        if len(d) > SHOWN:
            st.caption(f"Showing the first {SHOWN}; approving all includes every one.")
        touched = _table(d, choice)
    if every:
        # Quantities set by hand stand. Everything else on this list follows today's recommendation,
        # so an order approved before a budget was set is cut or dropped along with the rest.
        log, by_hand = st.session_state.get("approved", {}), st.session_state.get("by_hand", set())
        mine = {k: log[k] for k in by_hand if k in log} | touched
        approve([(i, s, mine.get((i, s), q)) for i, s, q in zip(scope.item_id, scope.store_id, scope.order_units)], mine)
        st.rerun()


def _approved(o: pd.DataFrame) -> None:
    """A bar that stays in view while there is something to download."""
    log = st.session_state.get("approved", {})
    if not log:
        st.html('<p class="order-key">Nothing approved yet. Approve orders above to build an order file.</p>')
        return
    price = o.set_index(["item_id", "store_id"]).price
    out = pd.DataFrame([(i, s, u) for (i, s), u in log.items()], columns=["item_id", "store_id", "order_units"])
    out["unit_price"] = price.reindex(pd.MultiIndex.from_frame(out[["item_id", "store_id"]])).to_numpy()
    out["order_value"] = (out.order_units * out.unit_price).round(2)
    total = float(out.order_value.sum())
    over = total - st.session_state["budget"] if st.session_state.get("limit") else 0
    with st.expander("See approved orders"):
        st.dataframe(out, hide_index=True, width="stretch", height=min(38 + 35 * len(out), 320), column_config={
            "item_id": "Product", "store_id": "Store", "order_units": "Units",
            "unit_price": st.column_config.NumberColumn("Unit price", format="dollar"),
            "order_value": st.column_config.NumberColumn("Value", format="dollar")})
    with st.container(key="basket", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html(f'<p class="basket-count"><b>{len(out):,} approved</b>, {out.order_units.sum():,} units for {money(total)}. ' + (
            f"That is <b>{money(over)} over today's budget</b>: approve the whole list again, or clear and start over.</p>" if over >= 1 else
            "Kept in this session only, so download the file before you leave.</p>"))
        with st.container(horizontal=True, width="content", key="basket_actions"):
            if st.button("Clear approved"):
                st.session_state["approved"], st.session_state["by_hand"] = {}, set()
                st.rerun()
            st.download_button("Download order file", out.to_csv(index=False), "cognify_orders.csv", "text/csv", type="primary")


def _product(o: pd.DataFrame, policy: Policy) -> None:
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", sorted(o.store_id.unique()), key="p_store")
    here = o[o.store_id == store].sort_values("sales_at_risk", ascending=False)
    item = c2.selectbox("Product, highest sales at risk first", here.item_id, key="p_item")
    detail(here[here.item_id == item].iloc[0], policy, "page")


def render() -> None:
    policy = Policy.default()
    title("What to order today", f"Each order covers demand for {policy.window} days, until the one after it can arrive.")
    # The budget chart needs the full width; the switch alone does not
    left, right = (st.container(), st.container()) if st.session_state.get("limit") else st.columns(2, gap="small")
    with left:
        stock = _stock()
    with right, st.container(key="limit_box"):
        o, policy = _budget(orders(policy, stock), policy, stock)
    t1, t2 = st.tabs(["Today's orders", "Any product"])
    with t1:
        _order_list(o, policy)
        _approved(o)
    with t2:
        _product(o, policy)
