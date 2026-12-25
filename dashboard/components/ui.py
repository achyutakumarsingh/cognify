"""HTML building blocks. st.html is used throughout so indentation can never turn markup into a code block.

A page is a board of pins. ``board`` lays them out and ``pin`` colours one; the sizes live in theme.css.
"""
from __future__ import annotations

from html import escape

import streamlit as st


def go(page: str) -> None:
    st.switch_page(st.session_state["pages"][page])


def board(name: str):
    return st.container(key=f"board_{name}")


def pin(name: str, tone: str = "mist"):
    return st.container(key=f"pin_{tone}_{name}")


def title(text: str, lede: str = "") -> None:
    st.html(f'<h1 class="cog-title">{text}</h1>' + (f'<p class="cog-lede">{lede}</p>' if lede else ""))


def heading(text: str, note: str = "") -> None:
    st.html(f'<h2 class="cog-h2">{text}</h2>' + (f'<p class="cog-h2-note">{note}</p>' if note else ""))


def stat(value: str, label: str, note: str = "") -> str:
    """A number big enough to read across the room, then what it is."""
    return f'<div class="stat"><p class="stat-value">{value}</p><p class="stat-label">{label}</p>' + (f'<p class="stat-note">{note}</p>' if note else "") + "</div>"


def tiles(items: list[tuple[str, str, str, str]]) -> None:
    """(label, value, note, tone) in a row that wraps on narrow screens."""
    st.html('<div class="tiles">' + "".join(f'<div class="tile {tone}">{stat(value, label, note)}</div>' for label, value, note, tone in items) + "</div>")


def note(text: str) -> None:
    st.html(f'<div class="cog-note">{text}</div>')


def badge(level: str) -> str:
    return f'<span class="cog-badge {escape(level)}"><i></i>{escape(level)} risk</span>'


def money(x: float) -> str:
    sign, x = ("-" if x < 0 else ""), abs(x)
    if x >= 1e6:
        return f"{sign}${x / 1e6:,.2f}M"
    return f"{sign}${x / 1e3:,.0f}K" if x >= 1e4 else f"{sign}${x:,.0f}"
