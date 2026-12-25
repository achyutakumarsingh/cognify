"""Pictures made from real numbers. A container is as full as its stock, and an empty one is about to run out.

M5 names no products, so a shape stands for a department and nothing more.
Everything here is returned as an <img>, which st.html keeps (it strips inline SVG).
"""
from __future__ import annotations

from base64 import b64encode

import numpy as np
import pandas as pd

INK, PINE, TEAL, TANGERINE = "#12332E", "#0E4A43", "#008B7A", "#D2601A"
TINT = {"FOODS": "#CFE5B5", "HOUSEHOLD": "#BFE0F0", "HOBBIES": "#FFC9D9"}
DEEP = {"FOODS": "#4E9A3A", "HOUSEHOLD": "#2F7FC8", "HOBBIES": "#C2477A"}

# (outline, cap, height where the inside starts); all drawn in a 100 by 120 box, standing on y = 116
SHAPES = {
    "FOODS_1": ("M25 29h50c8 3 12 9 12 17v56c0 8-6 14-14 14H27c-8 0-14-6-14-14V46c0-8 4-14 12-17z", '<rect x="22" y="8" width="56" height="17" rx="6"/>', 29),
    "FOODS_2": ("M20 50 34 26h32l14 24v56c0 6-4 10-10 10H30c-6 0-10-4-10-10z", '<rect x="31" y="9" width="38" height="13" rx="4"/>', 26),
    "FOODS_3": ("M40 24h20v11c12 5 21 14 21 28v41c0 7-5 12-12 12H31c-7 0-12-5-12-12V63c0-14 9-23 21-28z", '<rect x="36" y="5" width="28" height="15" rx="5"/>', 24),
    "HOUSEHOLD_1": ("M41 38h20c11 6 19 16 19 30v36c0 7-5 12-12 12H33c-7 0-12-5-12-12V68c0-14 9-24 20-30z", '<path d="M32 5h32c7 0 11 4 11 10v5H62v14H41V20h-7l-7 9h-5l5-14c1-6 2-10 5-10z"/>', 38),
    "HOUSEHOLD_2": ("M35 36h30c10 0 16 6 16 16v52c0 7-5 12-12 12H31c-7 0-12-5-12-12V52c0-10 6-16 16-16z", '<path d="M22 6h33c4 0 6 2 6 6v4h-6v8h9v8H36v-8h9v-8H31c-5 0-9-4-9-10z"/>', 36),
    "HOBBIES_1": ("M14 42h72l-4 63c0 6-5 11-11 11H29c-6 0-11-5-11-11z", '<rect x="9" y="29" width="82" height="12" rx="6"/><path d="M18 29C22-1 78-1 82 29" fill="none" stroke-width="5"/>', 42),
    "HOBBIES_2": ("M50 24a46 46 0 1 1 0 92a46 46 0 1 1 0-92z", '<path d="M50 24c-20 24-20 68 0 92M50 24c20 24 20 68 0 92" fill="none" stroke-width="3" opacity=".35"/>', 24),
}


def img(svg: str, alt: str, cls: str = "") -> str:
    return f'<img class="{cls}" alt="{alt}" src="data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}">'


def _svg(w: float, h: float, body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}">{body}</svg>'


def container(dept: str, have: float, target: float | None = None) -> str:
    """One department's container. Solid is stock, dots are what today's order adds; both as shares of the target."""
    outline, cap, top = SHAPES[dept]
    deep = DEEP[dept.rsplit("_", 1)[0]]
    y = lambda share: 116 - min(max(share, 0), 1) * (116 - top)
    wave = lambda at: f"M0 {at:.1f}q12.5-5 25 0t25 0 25 0 25 0V120H0z"
    dots = "" if target is None else f'<path d="{wave(y(target))}" fill="url(#d)"/>'
    stock = f'<path d="{wave(y(have))}" fill="{deep}"/>' if have > 0.005 else ""
    return _svg(100, 120,
                f'<defs><clipPath id="c"><path d="{outline}"/></clipPath><pattern id="d" width="8" height="8" patternUnits="userSpaceOnUse">'
                f'<circle cx="2.2" cy="2.2" r="1.5" fill="{deep}"/><circle cx="6.2" cy="6.2" r="1.5" fill="{deep}"/></pattern></defs>'
                f'<g clip-path="url(#c)"><rect width="100" height="120" fill="#fff"/>{dots}{stock}</g>'
                f'<g fill="{INK}" stroke="{INK}" stroke-width="0" stroke-linecap="round">{cap}</g>'
                f'<path d="{outline}" fill="none" stroke="{INK}" stroke-width="3.5" stroke-linejoin="round"/>')


def product(row: pd.Series, approved: bool = False) -> str:
    have, target = row.on_hand + row.on_order + (row.order_units if approved else 0), max(row.target_stock, 1.0)
    alt = f"Stock covers {min(have / target, 1):.0%} of the level this product needs"
    return img(container(row.dept_id, have / target, 1.0 if row.order_units > 0 else None), alt, "")


def pair(ours: float, book: float, what: str) -> str:
    """Two jars side by side, the textbook method and Cognify, filled to these shares."""
    outline, cap, top = SHAPES["FOODS_1"]
    def jar(level: float, fill: str) -> str:
        y = 116 - level * (116 - top)
        return _svg(100, 120, f'<defs><clipPath id="c"><path d="{outline}"/></clipPath></defs><g clip-path="url(#c)"><rect width="100" height="120" fill="#fff"/>'
                    f'<path d="M0 {y + 3:.1f}q12.5-5 25 0t25 0 25 0 25 0V120H0z" fill="{fill}"/></g><g fill="{INK}">{cap}</g>'
                    f'<path d="{outline}" fill="none" stroke="{INK}" stroke-width="3.5"/>')
    return (f'<div class="pair"><figure>{img(jar(book, TANGERINE), f"{what}, textbook method: {book:.0%}")}<figcaption>Textbook</figcaption></figure>'
            f'<figure>{img(jar(ours, TEAL), f"{what}, Cognify: {ours:.0%}")}<figcaption>Cognify</figcaption></figure></div>')


def hundred(o: pd.DataFrame) -> list[tuple[str, bool]]:
    """100 containers in the same proportions as the portfolio: (department, will probably run out)."""
    size = o.groupby(["dept_id", o.risk == "High"], observed=True).size() / len(o) * 100
    n = np.floor(size).astype(int)
    n[(size - n).sort_values(ascending=False).index[:100 - int(n.sum())]] += 1
    rng, out = np.random.default_rng(4), []
    for dept in SHAPES:
        here = [(dept, empty) for empty in (False, True) for _ in range(int(n.get((dept, empty), 0)))]
        rng.shuffle(here)
        out += here
    return out


def shelves(items: list[tuple[str, bool]], per_row: int) -> str:
    """The whole portfolio as 100 containers on shelves. Hollow ones will probably run out."""
    w, h = 58, 84
    rows, body = -(-len(items) // per_row), ""
    for k, (dept, empty) in enumerate(items):
        outline, cap, _ = SHAPES[dept]
        tint = TINT[dept.rsplit("_", 1)[0]]
        x, y = (k % per_row) * w + 4, (k // per_row) * h
        look = (f'<g opacity=".55" fill="none" stroke="{tint}" stroke-width="5" stroke-linejoin="round"><path d="{outline}"/></g>' if empty else
                f'<path d="{outline}" fill="{tint}"/><g fill="{tint}" stroke="{tint}" stroke-width="0">{cap}</g>')
        body += f'<g transform="translate({x} {y + 4}) scale(.5 .6)">{look}</g>'
    width = per_row * w
    body += "".join(f'<rect x="0" y="{r * h + 75}" width="{width}" height="4" rx="2" fill="#4F8A80"/>' for r in range(rows))
    empty = sum(e for _, e in items)
    return img(_svg(width, rows * h, body), f"One hundred products on shelves. {empty} are empty: they will probably run out if nothing is ordered", "shelves")


def store_bars(values: pd.Series) -> str:
    v = values.sort_values(ascending=False)
    row = 15
    return img(_svg(220, row * len(v), "".join(
        f'<rect x="0" y="{k * row}" width="{x / v.iloc[0] * 220:.1f}" height="10" rx="5" fill="{PINE if k < 3 else "#8A7CC2"}"/>' for k, x in enumerate(v))), "", "mini")


def three(rows: pd.DataFrame) -> str:
    return '<div class="trio">' + "".join(product(r) for _, r in rows.iterrows()) + "</div>"


def sliders(shares: list[float]) -> str:
    return img(_svg(220, 40 * len(shares), "".join(
        f'<rect x="0" y="{k * 40 + 14}" width="220" height="10" rx="5" fill="#fff"/><rect x="0" y="{k * 40 + 14}" width="{s * 196 + 12:.0f}" height="10" rx="5" fill="{PINE}"/>'
        f'<circle cx="{s * 196 + 12:.0f}" cy="{k * 40 + 19}" r="12" fill="#fff" stroke="{PINE}" stroke-width="5"/>' for k, s in enumerate(shares))), "", "mini")


def promises(levels: list[dict]) -> str:
    at = lambda v: (v - 0.45) / 0.55
    x, y = lambda v: 10 + at(v) * 200, lambda v: 140 - at(v) * 130
    line = lambda k: " ".join(f'{x(r["level"]):.1f},{y(r[k]):.1f}' for r in levels)
    return img(_svg(220, 150, f'<path d="M{x(.45):.1f} {y(.45):.1f}L{x(1):.1f} {y(1):.1f}" stroke="{INK}" stroke-width="2" stroke-dasharray="5 6" opacity=".5"/>'
                    f'<polyline points="{line("cognify")}" fill="none" stroke="{PINE}" stroke-width="4" stroke-linejoin="round"/>'
                    + "".join(f'<circle cx="{x(r["level"]):.1f}" cy="{y(r["cognify"]):.1f}" r="7" fill="{PINE}" stroke="#BFE0F0" stroke-width="3"/>' for r in levels)), "", "mini")


def kept(share: float) -> str:
    """Ten by ten dots, as many filled as the promise was kept."""
    n = round(share * 100)
    dot = lambda k: (f'<circle cx="{k % 20 * 20 + 10}" cy="{k // 20 * 20 + 10}" r="7.5" ' + ('fill="url(#b)"/>' if k < n else f'fill="none" stroke="{TANGERINE}" stroke-width="2.5"/>'))
    ball = '<defs><radialGradient id="b" cx=".36" cy=".3" r=".75"><stop stop-color="#6FD0C1"/><stop offset=".5" stop-color="#0E7A6C"/><stop offset="1" stop-color="#0A4A43"/></radialGradient></defs>'
    return img(_svg(400, 100, ball + "".join(dot(k) for k in range(100))), f"{n} dots of 100 filled", "kept-dots")
