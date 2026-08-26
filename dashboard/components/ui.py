"""
dashboard/components/ui.py
Reusable UI primitives: KPI cards, metric tables, colour helpers, etc.
"""
from __future__ import annotations
import streamlit as st
import pandas as pd

# ── Palette constants (mirrors the CSS custom properties in app.py) ───────────
# Plotly can't read CSS variables, so chart colours are re-declared here.
TEXT_PRIMARY   = "#EBECEE"
TEXT_SECONDARY = "#999CA6"
TEXT_MUTED     = "#64666F"
SURFACE_1      = "#131417"
SURFACE_2      = "#1A1C20"
ACCENT         = "#4F958F"
ACCENT_LIGHT   = "#86BDB6"
DANGER         = "#C4645C"
WARNING        = "#C99A52"
SUCCESS        = "#5FA888"


def apply_cognify_theme(fig, title=""):
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif", color=TEXT_SECONDARY, size=12),
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=13.5, color=TEXT_PRIMARY),
            x=0, xanchor='left', pad=dict(b=16)
        ),
        xaxis=dict(
            gridcolor='rgba(255,255,255,0.045)',
            linecolor='rgba(255,255,255,0.09)',
            tickfont=dict(size=11, color=TEXT_MUTED),
            title_font=dict(size=12, color=TEXT_SECONDARY),
        ),
        yaxis=dict(
            gridcolor='rgba(255,255,255,0.045)',
            linecolor='rgba(255,255,255,0.09)',
            tickfont=dict(size=11, color=TEXT_MUTED),
            title_font=dict(size=12, color=TEXT_SECONDARY),
        ),
        legend=dict(
            bgcolor='rgba(19,20,23,0.9)',
            bordercolor='rgba(255,255,255,0.07)',
            borderwidth=1,
            font=dict(size=12, color=TEXT_SECONDARY),
        ),
        margin=dict(l=0, r=0, t=48, b=0),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=SURFACE_1,
            bordercolor=ACCENT,
            font=dict(family="Inter", size=12, color=TEXT_PRIMARY),
        ),
    )
    return fig


def kpi_card(value, label, delta=None, delta_direction="up", color="default"):
    color_map = {
        "red": ("var(--red-alert)", "var(--red-dim)"),
        "amber": ("var(--amber-warn)", "var(--amber-dim)"),
        "green": ("var(--green-safe)", "var(--green-dim)"),
        "default": ("var(--cognify-blue)", "var(--cognify-blue-dim)"),
    }
    accent, bg = color_map.get(color, color_map["default"])
    delta_html = ""
    if delta:
        arrow = "↑" if delta_direction == "up" else "↓"
        cls = "cog-delta-up" if delta_direction == "up" else "cog-delta-down"
        delta_html = f'<div class="{cls}">{arrow} {delta}</div>'

    return (
        f'<div style="background:var(--surface-1);border:1px solid var(--border);'
        f'border-top:2px solid {accent};border-radius:10px;padding:18px 22px;height:100%;">'
        f'<div class="cog-kpi-value" style="color:{accent}">{value}</div>'
        f'<div class="cog-kpi-label">{label}</div>'
        f'{delta_html}'
        f'</div>'
    )


def _dot(color):
    """A precise CSS-drawn status dot — sharper and more consistent than an emoji glyph."""
    return f'<span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:{color};margin-right:1px;"></span>'


def risk_badge(level):
    config = {
        "CRITICAL": ("var(--red-alert)", "var(--red-dim)"),
        "HIGH":     ("var(--amber-warn)", "var(--amber-dim)"),
        "MEDIUM":   ("var(--cognify-blue)", "var(--cognify-blue-dim)"),
        "LOW":      ("var(--green-safe)", "var(--green-dim)"),
        "URGENT":   ("var(--red-alert)", "var(--red-dim)"),
    }
    level_up = str(level).upper()
    color, bg = config.get(level_up, config["LOW"])
    return (
        f'<span style="display:inline-flex;align-items:center;gap:6px;background:{bg};color:{color};'
        f'border:1px solid {color}45;border-radius:5px;padding:3px 10px 3px 8px;'
        f'font-size:10.5px;font-weight:600;letter-spacing:0.6px;">{_dot(color)}{level_up}</span>'
    )


# Minimal inline SVG icon set — stroke-based, single weight, no external dependency.
_ICONS = {
    "insight": '<path d="M9 18h6M10 22h4M12 2a6 6 0 0 0-6 6c0 2.2 1.2 3.6 2.2 4.6.6.6 1 1.4 1.1 2.4h5.4c.1-1 .5-1.8 1.1-2.4C15.8 11.6 17 10.2 17 8a6 6 0 0 0-6-6Z"/>',
    "warning": '<path d="M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/>',
    "dice": '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M8 8h.01M16 8h.01M8 16h.01M16 16h.01M12 12h.01"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "shield": '<path d="M12 2 4 5v6c0 5 3.4 8.7 8 10 4.6-1.3 8-5 8-10V5l-8-3Z"/><path d="m9 12 2 2 4-4"/>',
    "sliders": '<path d="M4 6h4M12 6h8M4 12h10M18 12h2M4 18h6M14 18h6"/><circle cx="9" cy="6" r="2.3"/><circle cx="15" cy="12" r="2.3"/><circle cx="11" cy="18" r="2.3"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "arrow-right": '<path d="M5 12h14M13 6l6 6-6 6"/>',
}


def _icon_svg(name, color="currentColor", size=16):
    path = _ICONS.get(name, _ICONS["insight"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{path}</svg>'
    )


def icon(name, color="currentColor", size=16):
    """Public accessor for the inline SVG icon set — use in place of emoji glyphs."""
    return _icon_svg(name, color=color, size=size)


def insight_box(text, icon="insight"):
    return (
        f'<div style="background:var(--cognify-blue-dim);border:1px solid var(--border-accent);'
        f'border-radius:8px;padding:14px 18px;margin:16px 0;font-size:14px;color:var(--text-secondary);'
        f'line-height:1.65;display:flex;gap:12px;align-items:flex-start;">'
        f'<span style="flex-shrink:0;margin-top:2px;color:var(--cognify-blue-light)">{_icon_svg(icon)}</span>'
        f'<span>{text}</span></div>'
    )


def section_header(title):
    return (
        f'<div style="margin:32px 0 16px 0;display:flex;align-items:center;gap:12px;">'
        f'<span style="font-size:11px;font-weight:600;color:var(--text-muted);text-transform:uppercase;'
        f'letter-spacing:1.4px;white-space:nowrap;">{title}</span>'
        f'<div style="flex:1;height:1px;background:var(--border)"></div></div>'
    )
