"""Cognify dashboard. Run with: streamlit run app.py"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard import landing
from dashboard.data_loader import numbers
from dashboard.pages import p1_executive_overview, p2_risk_operations, p3_scenario_simulator, p4_technical_engine

st.set_page_config(page_title="Cognify", page_icon=str(Path(__file__).parent / "dashboard" / "favicon.png"), layout="wide", initial_sidebar_state="collapsed")
st.html(f"<style>{(Path(__file__).parent / 'dashboard' / 'theme.css').read_text()}</style>")

PAGES = {
    "home": st.Page(landing.render, title="Cognify", url_path="home", default=True),
    "overview": st.Page(p1_executive_overview.render, title="Overview", url_path="overview"),
    "orders": st.Page(p2_risk_operations.render, title="Orders", url_path="orders"),
    "simulator": st.Page(p3_scenario_simulator.render, title="Simulator", url_path="simulator"),
    "evidence": st.Page(p4_technical_engine.render, title="Evidence", url_path="evidence"),
}
TOUR = ["overview", "orders", "simulator", "evidence"]
st.session_state["pages"] = PAGES
current = st.navigation(list(PAGES.values()), position="hidden")


def tour_text(step: str) -> str:
    n = numbers()
    return {
        "overview": f"This is the portfolio today. In testing, ordering this way cost {n['cost_cut']:.1%} less than a moving average plus safety stock.",
        "orders": "Each pin is a recommended order. Approve a few, look closer at one, or switch to the list to change quantities. Then download the file.",
        "simulator": "Move a slider. Twelve weeks of real sales are replayed each time, so nothing here is pre-calculated.",
        "evidence": f"When Cognify promised 90%, it delivered {n['cover90_ours']:.1%}. The limits are listed on the last tab.",
    }[step]


def header() -> None:
    with st.container(key="header", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        with st.container(key="brand", width="content"):
            st.page_link(PAGES["home"], label="Cognify")
        with st.container(key="nav", horizontal=True, width="content", gap=None):
            for key in TOUR:
                with st.container(key="nav_active" if current.url_path == key else f"nav_{key}", width="content"):
                    st.page_link(PAGES[key], label=PAGES[key].title)
        touring = st.session_state.get("tour", False)
        if st.button("End tour" if touring else "Take the tour", key="tour_toggle"):
            st.session_state["tour"] = not touring
            if touring:
                st.rerun()
            st.switch_page(PAGES[TOUR[0]])


def tour_banner() -> None:
    if not st.session_state.get("tour") or current.url_path not in TOUR:
        return
    i = TOUR.index(current.url_path)
    with st.container(key="tour_banner"):
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.markdown(f"**{i + 1} of {len(TOUR)}.** {tour_text(TOUR[i])}")
        if i + 1 < len(TOUR):
            if right.button("Next", type="primary", width="stretch", key="tour_next"):
                st.switch_page(PAGES[TOUR[i + 1]])
        elif right.button("Finish", type="primary", width="stretch", key="tour_done"):
            st.session_state["tour"] = False
            st.rerun()


header()
tour_banner()
current.run()
