"""Landing page: the idea, tried on a real product, then the measured evidence for it."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from cognify.engine import Policy
from dashboard import drawings, figures, stage
from dashboard.components.ui import board, go, money, pin, stat
from dashboard.data_loader import engine, landing_data, numbers, report

HERE = Path(__file__).parent
QUESTIONS = [
    ("overview", "lilac", "Which stores are about to run short?", "Sales at risk by store and department, if nothing is ordered today."),
    ("orders", "butter", "What should I order today?", "A quantity and a reason for every product. Set a budget, adjust, approve and download."),
    ("simulator", "peach", "What if deliveries slow down or costs change?", "Replays 12 weeks of real sales under your settings."),
    ("evidence", "sky", "Why should I believe it?", "Promises against results, forecast error, and the limits of the method."),
]


def _shelf_demo():
    read = lambda ext: (HERE / f"shelf_demo.{ext}").read_text()
    return st.components.v2.component("shelf_demo", html=read("html"), css=read("css"), js=read("js"))


def _drawn_html():
    """st.html removes inline SVG, so sections with drawings are mounted this way. Only our own markup goes in."""
    return st.components.v2.component("drawn_html", isolate_styles=False, html='<div class="drawn"></div>',
                                      js="export default ({data, parentElement}) => { parentElement.querySelector('.drawn').innerHTML = data; }")


def _hero(full: dict[str, float]) -> None:
    with st.container(key="land_hero"):
        left, right = st.columns([6, 6], gap="large", vertical_alignment="center")
        with left:
            st.html("""<div class="land-hero"><h1>Forecasts that know when they don’t know.</h1>
            <p>Cognify tells each store how much of every product to order. It measures how wrong its own forecasts
            tend to be, then sizes the stock to match.</p></div>""")
            with st.container(key="land_actions", horizontal=True):
                if st.button("See today's orders", type="primary", key="land_orders"):
                    go("orders")
                if st.button("Check the evidence", key="land_evidence"):
                    go("evidence")
        with right, st.container(key="land_stage"):
            stage.shelf(full)
            st.html('<p class="land-small">How full each department is today, against the stock it needs for the next ten days. <span class="if-3d">Drag the shelf to turn it.</span></p>')


def _try_it(demo: dict) -> None:
    with st.container(key="land_try"):
        left, right = st.columns([5, 7], gap="large", vertical_alignment="center")
        left.html("""<div class="land-try"><h2>Pick how sure you want to be</h2>
            <p>Nobody knows exactly what will sell. So Cognify lays out 100 ways the next ten days could go, and lets you choose how many
            of them your stock should survive.</p>
            <p>The product is real, and so is what happened next. Move the slider, then check what it really sold.</p></div>""")
        with right:
            _shelf_demo()(data=demo, key="shelf")


def _results(n: dict, r: dict) -> None:
    ours, book = r["policies"]["cognify"], r["policies"]["textbook"]
    line = lambda name, a, b, best: (f'<tr><th scope="row">{name}</th><td class="{"best" if best else ""}">{a}</td>'
                                     f'<td class="{"" if best else "best"}">{b}</td></tr>')
    race = lambda name, p, cls: (f'<div class="{cls}"><span>{name}</span><i style="width:{p["total_cost"] / book["total_cost"]:.1%}"><b>{money(p["total_cost"])}</b></i></div>')
    percent = "{:.0%}".format
    stage.mount("results", f"""<section class="land-results">
      <div class="tile pine r-cost"><h2>{n['cost_cut']:.1%} cheaper to keep the shelves full</h2>
        <p>Both methods ordered every week for {n['series']:,} product and store pairs, with the same costs and a
        {r['policy']['lead']}-day delivery. Neither could see the sales ahead.</p>
        <div class="race">{race("Cognify", ours, "ours")}{race("Moving average + safety stock", book, "rival")}</div></div>
      <div class="tile butter r-missed">{stat(f"{n['lost_cut']:.0%}", "fewer missed sales", f"By holding {n['stock_change']:.0%} more stock.")}<div data-scene="missed"></div></div>
      <div class="tile pistachio r-stock">{stat(f"{n['stock_cut_same_service']:.1%}", "less stock at the same service", "When both methods meet the same share of demand.")}<div data-scene="held"></div></div>
      <div class="tile sky r-kept">{stat(f"{n['cover90_ours']:.1%}", "of orders lasted", "The promise was 90%. Each dot is one order in a hundred.")}{drawings.kept(n['cover90_ours'])}</div>
      <div class="tile mist r-table"><table><thead><tr><th scope="col">Over {ours['days']} days</th><th scope="col">Cognify</th><th scope="col">Moving average<br>+ safety stock</th></tr></thead><tbody>
      {line("Total cost", money(ours['total_cost']), money(book['total_cost']), True)}
      {line("Missed sales", money(ours['stockout_cost']), money(book['stockout_cost']), True)}
      {line("Holding stock", money(ours['holding_cost']), money(book['holding_cost']), False)}
      {line("Demand met", f"{ours['fill_rate']:.1%}", f"{book['fill_rate']:.1%}", True)}
      </tbody></table></div>
    </section>""", missed=stage.pair(ours["stockout_cost"], book["stockout_cost"], "Missed sales", money),
                held=stage.pair(1 - n["stock_cut_same_service"], 1.0, "Stock held", percent))


def _method(p: dict) -> None:
    steps = [
        ("pistachio", "Forecast every day", "Four models, two of them neural networks, predict daily sales four weeks ahead for every product in every store. Each counts as much as its record deserves.",
         figures.forecast(p)),
        ("peach", "Predict the miss", "Another model learns which forecasts tend to be wrong, and by how much. Each week the last 12 finished forecasts check that it stays honest.",
         figures.misses(p)),
        ("lilac", "Work out how sure to be", "Running out loses a sale. Overstocking ties up cash. The target sits where the two balance.",
         figures.cost(p)),
        ("butter", "Order the difference", "The order tops stock up to that target, after counting what is on the shelf and on its way.",
         figures.order(p)),
    ]
    _drawn_html()(key="method", data='<section class="land-method"><h2>How an order is worked out</h2><ol>' + "".join(
        f'<li class="{tone}"><h3>{name}</h3><p>{text}</p>{fig}</li>' for tone, name, text, fig in steps)
        + f'</ol><p class="land-small">All four drawings use one real product, {p["item"]} in store {p["store"]}.</p></section>')


def _questions(data: dict, r: dict) -> None:
    p, d = r["policy"], Policy.default()
    pictures = {"overview": drawings.store_bars(data["stores"]),
                "simulator": drawings.sliders([(d.lead - 1) / 13, (p["holding"] * 100 - 0.25) / 4.75, (p["stockout"] * 100 - 10) / 140]),
                "evidence": drawings.promises(r["calibration"]["levels"])}
    st.html('<h2 class="land-h2">Four questions it answers</h2>')
    with board("questions"):
        for page, tone, question, answer in QUESTIONS:
            with pin(f"q_{page}", tone):
                if page == "orders":
                    stage.products(data["urgent"], "q_products")
                else:
                    st.html(f'<div class="land-q-art">{pictures[page]}</div>')
                st.html(f'<div class="land-q"><h3>{question}</h3><p>{answer}</p></div>')
                if st.button(f"Open {page}", key=f"land_{page}_open"):
                    go(page)


def _answers(r: dict) -> None:
    day = lambda k: f"{pd.Timestamp(r['period'][k]):%-d %B %Y}"
    policy = r["policy"]
    items = [
        ("Has it run in a real store?",
         "Not yet. Orders were replayed against real sales. The data has no stock records or costs, so stock is simulated and "
         f"costs are assumptions: {policy['holding']:.0%} of price to hold a unit for a week, {policy['stockout']:.0%} for a missed sale. "
         "You can change both in the simulator."),
        ("Could the models see the sales they were tested on?",
         f"No. They were tested from {day('first_day')} to {day('last_day')}, and retrained every four weeks on earlier sales only, as a store would. "
         "An automated test scrambles every later sale and checks that nothing the models read has changed."),
        ("Can I use my own stock levels?",
         "Yes. Upload a CSV on the Orders page and the recommendations update. The file stays in your session and is not saved."),
        ("Why not just hold more of everything?",
         "Because each extra unit costs more than it saves past a point. Drag the slider above to 99% to see how much stock the last few percent takes."),
        ("Where does it fall short?",
         "Recorded sales understate demand when a shelf was empty. A sudden change in buying habits breaks the promise until the next weeks "
         "of errors come in. New products need another method."),
    ]
    st.html('<section class="land-faq"><h2>Straight answers</h2><div>' + "".join(
        f"<details{' open' if k == 0 else ''}><summary>{q}</summary><p>{a}</p></details>" for k, (q, a) in enumerate(items)) + "</div></section>")


def render() -> None:
    n, r = numbers(), report()
    data = landing_data(Policy.default())
    _hero(data["full"])
    _try_it(data["demo"])
    _results(n, r)
    _method(data["product"])
    _questions(data, r)
    _answers(r)
    with st.container(key="land_close"):
        st.html(f"<h2>{data['open_orders']:,} orders are waiting for a decision</h2>")
        if st.button("Review today's orders", type="primary", key="land_close_orders"):
            go("orders")
        stage.wall(data["hundred"], 20, "close_wall")
    st.html(f'<p class="land-foot">Sales data: M5 Forecasting competition, Walmart, 2011 to 2016. "Today" is {pd.Timestamp(engine().last_date):%-d %B %Y}, '
            'the last day in the data. Cognify is not affiliated with Walmart.</p>')
