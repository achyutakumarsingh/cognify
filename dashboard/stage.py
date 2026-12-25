"""3D scenes. Each one gets real stock levels and a flat drawing to fall back on where 3D is not available."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard import drawings

NAMES = {"FOODS": "Foods", "HOUSEHOLD": "Household", "HOBBIES": "Hobbies"}


def _component():
    """Declared on every use, not cached: Streamlit keeps its list of components per running app."""
    return st.components.v2.component("stage", isolate_styles=False, html='<div class="stages"></div>', js=(Path(__file__).parent / "stage.js").read_text())


def mount(key: str, html: str = '<div data-scene="only"></div>', **scenes: dict) -> None:
    """Shows our own markup, with a 3D scene inside each element whose data-scene names one."""
    _component()(key=key, data=dict(html=html, scenes=scenes))


def _item(dept: str, level: float, **more) -> dict:
    return dict(shape=dept, deep=drawings.DEEP[dept.rsplit("_", 1)[0]], level=round(float(level), 4)) | more


def department(dept: str) -> str:
    category, number = dept.rsplit("_", 1)
    return f"{NAMES[category]} {number}"


def shelf(full: dict[str, float]) -> None:
    """One container for each department, as full as the department is today."""
    rows = [[_item(d, full[d], name=department(d), text=f"{full[d]:.0%}") for d in drawings.SHAPES if d.startswith(c)] for c in NAMES]
    flat = '<div class="stage-flat-shelf">' + "".join(drawings.img(drawings.container(d, full[d]), "") for d in drawings.SHAPES) + "</div>"
    label = "How full each department is today, against the stock it needs: " + ", ".join(f"{department(d)} {full[d]:.0%}" for d in drawings.SHAPES)
    mount("shelf3d", only=dict(kind="shelf", rows=rows, label=label, flat=flat))


def wall(items: list[tuple[str, bool]], per_row: int, key: str) -> None:
    """The whole portfolio as 100 containers. Glass ones will probably run out."""
    label = f"One hundred products on shelves. {sum(e for _, e in items)} are empty glass: they will probably run out if nothing is ordered"
    mount(key, only=dict(kind="wall", items=[list(i) for i in items], per_row=per_row, tints=drawings.TINT, label=label,
                         shape=f"by{per_row}", flat=drawings.shelves(items, per_row)))


def product(row: pd.Series, key: str, approved: bool = False) -> None:
    """Filled to today's stock, or to the target once the order is approved."""
    target = max(row.target_stock, 1.0)
    have = min((row.on_hand + row.on_order) / target, 1.0)
    level = min((row.on_hand + row.on_order + row.order_units) / target, 1.0) if approved else have
    label = f"{row.item_id}: stock covers {have:.0%} of the level it needs" + (", and the approved order fills it" if approved else "")
    mount(key, only=dict(kind="product", items=[_item(row.dept_id, level)], label=label, flat=drawings.product(row, approved)))


def products(rows: pd.DataFrame, key: str) -> None:
    items = [_item(r.dept_id, min((r.on_hand + r.on_order) / max(r.target_stock, 1.0), 1.0)) for _, r in rows.iterrows()]
    mount(key, only=dict(kind="product", items=items, shape="several", label="Three products waiting for an order", flat=drawings.three(rows)))


def pair(ours: float, book: float, what: str, show, cap: str = drawings.INK) -> dict:
    """A scene of two jars, the textbook method and Cognify. The larger amount fills its jar."""
    top = max(ours, book, 1e-9)
    jar = lambda name, v, colour: _item("FOODS_1", v / top, name=name, text=show(v), cap=cap) | {"deep": colour}
    return dict(kind="product", shape="pair", items=[jar("Textbook", book, drawings.TANGERINE), jar("Cognify", ours, drawings.TEAL)],
                label=f"{what}: {show(book)} with the textbook method, {show(ours)} with Cognify", flat=drawings.pair(ours / top, book / top, what))
