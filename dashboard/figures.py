"""Small line drawings for the landing page, made from one product's real numbers."""
from __future__ import annotations

import numpy as np

W, H = 460, 132


def _svg(body: str, label: str) -> str:
    return f'<svg class="fig" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">{body}</svg>'


def _line(xs, ys, cls: str) -> str:
    return f'<polyline class="{cls}" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)) + '"/>'


def _text(x: float, y: float, s: str, cls: str = "", anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{s}</text>'


def forecast(p: dict) -> str:
    n, m = len(p["sold"]), len(p["ahead"])
    top = max(p["sold"].max(), p["ahead"].max())
    x = lambda k: 4 + k / (n + m - 1) * (W - 8)
    y = lambda v: H - 24 - v / top * (H - 34)
    split = x(n - 0.5)
    return _svg(_line([x(k) for k in range(n)], [y(v) for v in p["sold"]], "past")
                + f'<line class="split" x1="{split:.1f}" x2="{split:.1f}" y1="4" y2="{H - 22}"/>'
                + _line([x(n + k) for k in range(m)], [y(v) for v in p["ahead"]], "ours")
                + _text(4, H - 5, "Six weeks of sales") + _text(split + 8, H - 5, "Four weeks forecast", "ours"),
                f"Six weeks of daily sales of {p['item']}, then the forecast for the next four weeks")


def misses(p: dict) -> str:
    low, top = min(map(min, p["past"])), max(map(max, p["past"]))
    y = lambda v: H - 38 - (v - low) / max(top - low, 1) * (H - 52)
    out, gap = "", (W - 24) / (len(p["past"]) - 1)
    for k, (f, a) in enumerate(p["past"]):
        x = 12 + k * gap
        out += (f'<line class="{"over" if a > f else "under"}" x1="{x:.1f}" x2="{x:.1f}" y1="{y(f):.1f}" y2="{y(a):.1f}"/>'
                f'<circle class="guess" cx="{x:.1f}" cy="{y(f):.1f}" r="5"/><circle class="real" cx="{x:.1f}" cy="{y(a):.1f}" r="4"/>')
    key = (f'<circle class="guess" cx="9" cy="{H - 9}" r="5"/>' + _text(20, H - 5, "Forecast")
           + f'<circle class="real" cx="92" cy="{H - 9}" r="4"/>' + _text(102, H - 5, "Sold"))
    return _svg(out + key, f"Forecast against actual ten-day sales of {p['item']} for the last {len(p['past'])} finished weeks")


def cost(p: dict) -> str:
    c, lv = p["cost"], p["levels"]
    x = lambda q: 8 + (q - lv[0]) / (lv[-1] - lv[0]) * (W - 16)
    y = lambda v: H - 30 - (v - c.min()) / max(c.max() - c.min(), 1e-9) * (H - 62)
    best = float(np.interp(p["target_level"], lv, c))
    bx, by = x(p["target_level"]), y(best)
    return _svg(_line([x(q) for q in lv], [y(v) for v in c], "ours")
                + f'<line class="split" x1="{bx:.1f}" x2="{bx:.1f}" y1="{by - 40:.1f}" y2="{by:.1f}"/><circle class="best" cx="{bx:.1f}" cy="{by:.1f}" r="5.5"/>'
                + _text(bx, by - 46, f"Cheapest at {p['target_level']:.1%}", "strong", "end")
                + _text(8, 16, "Average cost") + _text(8, H - 5, f"{lv[0]:.0%} sure") + _text(W - 8, H - 5, f"{lv[-1]:.0%} sure", "", "end"),
                f"Average cost of {p['item']} falls until the store is {p['target_level']:.1%} sure of lasting, then rises")


def order(p: dict) -> str:
    x = lambda v: 4 + v / p["target"] * (W - 8)
    e, have = x(min(p["expected"], p["target"])), x(min(p["position"], p["target"]))
    row = lambda y, a, b, cls: f'<rect class="{cls}" x="{a:.1f}" y="{y}" width="{max(b - a - 2, 0):.1f}" height="22" rx="3"/>'
    return _svg(
        _text(4, 14, f"Expected demand {p['expected']:,.0f}") + _text(W - 4, 14, f"Buffer {p['target'] - p['expected']:,.0f}", "", "end")
        + row(22, 4, e, "need") + row(22, e, W - 4, "buffer")
        + row(66, 4, have, "have") + row(66, have, W - 4, "buy")
        + _text(4, 106, f"In stock {p['position']:,.0f}") + _text(W - 4, 106, f"Order {p['order']:,.0f}", "strong", "end"),
        f"Target of {p['target']:,.0f} units is expected demand plus a buffer. Stock covers {p['position']:,.0f}, so the order is {p['order']:,.0f}")
