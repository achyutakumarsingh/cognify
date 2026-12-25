"""HTML building blocks. st.html is used throughout so indentation can never turn markup into a code block."""
from __future__ import annotations

from html import escape

import streamlit as st


def title(text: str, lede: str = "") -> None:
    st.html(f'<h1 class="cog-title">{text}</h1>' + (f'<p class="cog-lede">{lede}</p>' if lede else ""))


def heading(text: str, note: str = "") -> None:
    st.html(f'<h2 class="cog-h2">{text}</h2>' + (f'<p class="cog-h2-note">{note}</p>' if note else ""))


def tiles(items: list[tuple[str, str, str]]) -> None:
    """(label, value, note) stat tiles that wrap on narrow screens."""
    st.html('<div class="cog-tiles">' + "".join(
        f'<div class="cog-tile"><div class="cog-tile-label">{label}</div>'
        f'<div class="cog-tile-value">{value}</div><div class="cog-tile-note">{note}</div></div>'
        for label, value, note in items) + "</div>")


def note(text: str) -> None:
    st.html(f'<div class="cog-note">{text}</div>')


def badge(level: str) -> str:
    return f'<span class="cog-badge {escape(level)}"><i></i>{escape(level)} risk</span>'


def money(x: float) -> str:
    sign, x = ("-" if x < 0 else ""), abs(x)
    if x >= 1e6:
        return f"{sign}${x / 1e6:,.2f}M"
    return f"{sign}${x / 1e3:,.0f}K" if x >= 1e4 else f"{sign}${x:,.0f}"
