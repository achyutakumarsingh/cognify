"""Landing page: the idea, tried on a real product, then the measured evidence for it."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from cognify.engine import Policy
from dashboard import figures
from dashboard.components.ui import money
from dashboard.data_loader import engine, landing_data, numbers, report

HERE = Path(__file__).parent
QUESTIONS = [
    ("overview", "Which stores are about to run short?", "Sales at risk by store and department, if nothing is ordered today."),
    ("orders", "What should I order today?", "A quantity and a reason for every product. Set a budget, adjust, approve and download."),
    ("simulator", "What if deliveries slow down or costs change?", "Replays 12 weeks of real sales under your settings."),
    ("evidence", "Why should I believe it?", "Promises against results, forecast error, and the limits of the method."),
]


@st.cache_resource(show_spinner=False)
def _shelf_demo():
    read = lambda ext: (HERE / f"shelf_demo.{ext}").read_text()
    return st.components.v2.component("shelf_demo", html=read("html"), css=read("css"), js=read("js"))


@st.cache_resource(show_spinner=False)
def _drawn_html():
    """st.html removes inline SVG, so sections with drawings are mounted this way. Only our own markup goes in."""
    return st.components.v2.component("drawn_html", isolate_styles=False, html='<div class="drawn"></div>',
                                      js="export default ({data, parentElement}) => { parentElement.querySelector('.drawn').innerHTML = data; }")


def _go(page: str) -> None:
    st.switch_page(st.session_state["pages"][page])


def _hero(demo: dict) -> None:
    with st.container(key="land_hero"):
        left, right = st.columns([5, 7], gap="large", vertical_alignment="center")
        with left:
            st.html("""<div class="land-hero"><h1>Forecasts that know when they don't know.</h1>
            <p>Cognify tells each store how much of every product to order. It measures how wrong its own forecasts
            tend to be, then sizes the stock to match.</p></div>""")
            with st.container(key="land_actions", horizontal=True):
                if st.button("See today's orders", type="primary", key="land_orders"):
                    _go("orders")
                if st.button("Check the evidence", key="land_evidence"):
                    _go("evidence")
            st.html('<p class="land-small">Runs on five years of public Walmart sales. The product shown is real: '
                    'move the slider, then see what it sold.</p>')
        with right:
            _shelf_demo()(data=demo, key="shelf")


def _results(n: dict, r: dict) -> None:
    ours, book = r["policies"]["cognify"], r["policies"]["textbook"]
    line = lambda name, a, b, best: (f'<tr><th scope="row">{name}</th><td class="{"best" if best else ""}">{a}</td>'
                                     f'<td class="{"" if best else "best"}">{b}</td></tr>')
    st.html(f"""
    <section class="land-results">
      <div><h2>{n['cost_cut']:.1%} cheaper to keep the shelves full</h2>
      <p>Both methods ordered every week for {n['series']:,} product and store pairs, with the same costs and a
      {r['policy']['lead']}-day delivery. Neither could see the sales ahead.</p>
      <p>Cognify holds more stock, and misses {n['lost_cut']:.0%} fewer sales. Held to the same service, it needs
      <b>{n['stock_cut_same_service']:.1%} less stock</b>.</p></div>
      <table><thead><tr><th scope="col">Over {ours['days']} days</th><th scope="col">Cognify</th><th scope="col">Moving average<br>+ safety stock</th></tr></thead><tbody>
      {line("Total cost", money(ours['total_cost']), money(book['total_cost']), True)}
      {line("Missed sales", money(ours['stockout_cost']), money(book['stockout_cost']), True)}
      {line("Holding stock", money(ours['holding_cost']), money(book['holding_cost']), False)}
      {line("Demand met", f"{ours['fill_rate']:.1%}", f"{book['fill_rate']:.1%}", True)}
      </tbody></table>
    </section>""")


def _method(p: dict) -> None:
    steps = [
        ("Forecast every day", "Four models, two of them neural networks, predict daily sales four weeks ahead for every product in every store. Each counts as much as its record deserves.",
         figures.forecast(p)),
        ("Predict the miss", "Another model learns which forecasts tend to be wrong, and by how much. Each week the last 12 finished forecasts check that it stays honest.",
         figures.misses(p)),
        ("Work out how sure to be", "Running out loses a sale. Overstocking ties up cash. The target sits where the two balance.",
         figures.cost(p)),
        ("Order the difference", "The order tops stock up to that target, after counting what is on the shelf and on its way.",
         figures.order(p)),
    ]
    _drawn_html()(key="method", data='<section class="land-method"><h2>How an order is worked out</h2><ol>' + "".join(
        f"<li><div><h3>{name}</h3><p>{text}</p></div>{fig}</li>" for name, text, fig in steps)
        + f'</ol><p class="land-small">All four drawings use one real product, {p["item"]} in store {p["store"]}.</p></section>')


def _questions() -> None:
    st.html('<h2 class="land-h2">Four questions it answers</h2>')
    with st.container(key="land_questions"):
        for page, question, answer in QUESTIONS:
            with st.container(key=f"land_q_{page}"):
                a, b = st.columns([5, 1.3], vertical_alignment="center")
                a.html(f'<div class="land-q"><h3>{question}</h3><p>{answer}</p></div>')
                if b.button(f"Open {page}", key=f"land_{page}_open", width="stretch"):
                    _go(page)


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
    _hero(data["demo"])
    _results(n, r)
    _method(data["product"])
    _questions()
    _answers(r)
    with st.container(key="land_close"):
        st.html(f"<h2>{data['open_orders']:,} orders are waiting for a decision.</h2>")
        if st.button("Review today's orders", type="primary", key="land_close_orders"):
            _go("orders")
    st.html(f'<p class="land-foot">Sales data: M5 Forecasting competition, Walmart, 2011 to 2016. "Today" is {pd.Timestamp(engine().last_date):%-d %B %Y}, '
            'the last day in the data. Cognify is not affiliated with Walmart.</p>')
