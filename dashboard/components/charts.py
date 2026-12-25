"""Chart builders. A policy keeps the same colour everywhere: teal is Cognify, orange is the textbook method."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

OURS, RIVAL, CONTEXT = "#008B7A", "#D2601A", "#7E948D"
TEXT, TEXT_2, SURFACE = "#12332E", "#3F5F58", "#EFF4F0"
GRID = "rgba(18,51,46,0.09)"
FONT = "Figtree, sans-serif"
NAMES = {"cognify": "Cognify", "textbook": "Moving average + safety stock"}
COLORS = {"cognify": OURS, "textbook": RIVAL}


LABEL_ROOM = 64      # pixels kept free for the value after the longest bar, so it fits on a phone


def _style(fig: go.Figure, height: int, x: str = "", y: str = "", legend: bool = True, hover: str = "x unified") -> go.Figure:
    axis = dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(size=12.5, color=TEXT_2),
                title_font=dict(size=13, color=TEXT_2), automargin=True)
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=TEXT_2), margin=dict(l=4, r=16, t=36 if legend else 12, b=4),
        showlegend=legend, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=13, color=TEXT)),
        hovermode=hover, hoverlabel=dict(bgcolor=TEXT, bordercolor=TEXT, font=dict(family=FONT, size=13, color="#FFFFFF")))
    if legend:                                           # fixed width: Plotly measures before the font loads and would clip the names
        fig.update_layout(legend_entrywidth=7 * max(len(t.name or "") for t in fig.data if t.showlegend is not False) + 8)
    fig.update_xaxes(title_text=x, **axis)
    fig.update_yaxes(title_text=y, **axis)
    return fig


def cost_bars(results: dict) -> go.Figure:
    rows = [("total_cost", "Total cost"), ("stockout_cost", "Missed sales"), ("holding_cost", "Holding stock")]
    fig = go.Figure()
    for k in ("textbook", "cognify"):                    # drawn bottom-up, so Cognify sits on top
        v = [results[k][c] for c, _ in rows]
        fig.add_bar(y=[n for _, n in rows], x=v, name=NAMES[k], orientation="h", marker=dict(color=COLORS[k], cornerradius=8),
                    text=[f"${x / 1000:,.0f}K" for x in v], textposition="outside", textfont=dict(color=TEXT, size=13),
                    cliponaxis=False, hovertemplate="%{y}: $%{x:,.0f}<extra>" + NAMES[k] + "</extra>")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    _style(fig, 270, hover="closest").update_xaxes(tickprefix="$", tickformat="~s", range=[0, max(r["total_cost"] for r in results.values()) * 1.25])
    fig.update_yaxes(categoryorder="array", categoryarray=[n for _, n in reversed(rows)], gridcolor="rgba(0,0,0,0)")
    fig.update_layout(legend_traceorder="reversed")
    return fig


def bars(labels, values, fmt: str = "${:,.0f}", hover: str = "", colours=None) -> go.Figure:
    order = np.argsort(values)
    labels, values = [labels[i] for i in order], [float(values[i]) for i in order]
    colours = [colours[i] for i in order] if colours else OURS
    fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker=dict(color=colours, cornerradius=8), width=0.62,
                           text=[fmt.format(v) for v in values], textposition="outside", cliponaxis=False,
                           textfont=dict(color=TEXT, size=13), hovertemplate="%{y}: %{text}" + hover + "<extra></extra>"))
    _style(fig, 60 + 30 * len(labels), legend=False, hover="closest").update_xaxes(visible=False, range=[0, max(values) or 1])
    fig.update_layout(margin_r=LABEL_ROOM)
    return fig.update_yaxes(gridcolor="rgba(0,0,0,0)")


def frontier(df: pd.DataFrame, current: dict) -> go.Figure:
    fig = go.Figure()
    for k in ("cognify", "textbook"):
        d = df[df.policy == k].sort_values("stock_value")
        fig.add_scatter(x=d.stock_value, y=d.fill_rate, mode="lines+markers", name=NAMES[k],
                        line=dict(color=COLORS[k], width=3), marker=dict(size=8, color=COLORS[k], line=dict(width=2, color=SURFACE)),
                        customdata=d.level, hovertemplate="%{y:.1%} of demand met with $%{x:,.0f} of stock<br>in-stock target %{customdata:.1%}<extra>" + NAMES[k] + "</extra>")
    fig.add_scatter(x=[current["stock_value"]], y=[current["fill_rate"]], mode="markers+text", name="Your settings",
                    marker=dict(size=15, color=TEXT, symbol="diamond", line=dict(width=2, color=SURFACE)), text=["You"],
                    textposition="bottom right", textfont=dict(color=TEXT, size=13), showlegend=False,
                    hovertemplate="%{y:.1%} of demand met with $%{x:,.0f} of stock<extra>Your settings</extra>")
    _style(fig, 380, "Average value of stock held", "Share of demand met", hover="closest")
    fig.update_xaxes(tickprefix="$", tickformat="~s")
    return fig.update_yaxes(tickformat=".0%")


def budget_curve(df: pd.DataFrame, budget: float, at_risk: float) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df.spend, y=df.at_risk, mode="lines", line=dict(color=OURS, width=3),
                               hovertemplate="$%{x:,.0f} spent leaves $%{y:,.0f} at risk<extra></extra>"))
    fig.add_scatter(x=[budget], y=[at_risk], mode="markers", marker=dict(size=13, color=TEXT, symbol="diamond", line=dict(width=2, color=SURFACE)),
                    hovertemplate="Your budget: $%{y:,.0f} still at risk<extra></extra>")
    _style(fig, 230, "Spent on orders", "Sales still at risk", legend=False, hover="closest")
    fig.update_xaxes(tickprefix="$", tickformat="~s")
    return fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")


def run_down(days: np.ndarray, bands: dict, stock: float, after: float, lead: int, window: int) -> go.Figure:
    """Running total of demand from tomorrow, against the stock available to meet it."""
    fig = go.Figure()
    fig.add_scatter(x=days, y=bands["hi"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=days, y=bands["lo"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0,139,122,.18)",
                    name="Demand, 8 times in 10", customdata=np.stack([bands["lo"], bands["hi"]], 1),
                    hovertemplate="%{customdata[0]:.0f} to %{customdata[1]:.0f} units<extra>8 times in 10</extra>")
    fig.add_scatter(x=days, y=bands["mid"], mode="lines", line=dict(color=OURS, width=3), name="Demand, middle estimate",
                    hovertemplate="%{y:.0f} units<extra>Middle estimate</extra>")
    fig.add_scatter(x=[days[0], days[-1]], y=[stock, stock], mode="lines", line=dict(color=RIVAL, width=3),
                    name="Stock on hand and on order", hovertemplate="%{y:.0f} units<extra>Stock now</extra>")
    if after > stock:
        fig.add_scatter(x=[max(lead, 1), days[-1]], y=[after, after], mode="lines", line=dict(color=TEXT, width=3),
                        name="Stock after this order", hovertemplate="%{y:.0f} units<extra>After this order</extra>")
    fig.add_vline(x=window, line=dict(color=TEXT_2, width=1.5, dash="6px,4px"), annotation_text=f"Next order lands, day {window}",
                  annotation_font=dict(color=TEXT_2, size=12), annotation_position="top right" if window < days[-1] / 2 else "top left")
    top = 1.14 * max(np.max(bands["hi"]), stock, after)                      # room for the label above the curves
    return _style(fig, 360, "Days from today", "Units").update_yaxes(range=[0, top]).update_xaxes(range=[days[0] - 0.5, days[-1] + 0.5])


def history(dates, sales, ahead_dates, ahead) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=dates, y=sales, mode="lines", line=dict(color=CONTEXT, width=1.5), name="Units sold",
                    hovertemplate="%{y:.0f} sold<extra></extra>")
    fig.add_scatter(x=ahead_dates, y=ahead, mode="lines", line=dict(color=OURS, width=3), name="Forecast average",
                    hovertemplate="%{y:.1f} expected<extra></extra>")
    return _style(fig, 260, y="Units a day").update_yaxes(rangemode="tozero")


def reliability(levels: list[dict]) -> go.Figure:
    x = [r["level"] for r in levels]
    fig = go.Figure()
    fig.add_scatter(x=[0.45, 1], y=[0.45, 1], mode="lines", line=dict(color=TEXT_2, width=1.5, dash="6px,4px"), name="Promise kept exactly", hoverinfo="skip")
    for k in ("cognify", "textbook"):
        fig.add_scatter(x=x, y=[r[k] for r in levels], mode="lines+markers", name=NAMES[k], line=dict(color=COLORS[k], width=3),
                        marker=dict(size=9, color=COLORS[k], line=dict(width=2, color=SURFACE)),
                        hovertemplate="promised %{x:.1%}, delivered %{y:.1%}<extra>" + NAMES[k] + "</extra>")
    _style(fig, 380, "Promised chance of staying in stock", "How often stock was enough", hover="closest")
    return fig.update_xaxes(tickformat=".0%", range=[0.47, 1.0]).update_yaxes(tickformat=".0%", range=[0.47, 1.01])


def by_band(rows: list[dict], level: float) -> go.Figure:
    d = [r for r in rows if r["level"] == level]
    fig = go.Figure()
    for k in ("textbook", "cognify"):
        fig.add_scatter(x=[r[k] for r in d], y=[r["band"] for r in d], mode="markers", name=NAMES[k],
                        marker=dict(size=12, color=COLORS[k], line=dict(width=2, color=SURFACE)),
                        hovertemplate="%{y}: %{x:.1%}<extra>" + NAMES[k] + "</extra>")
    fig.add_vline(x=level, line=dict(color=TEXT_2, width=1.5, dash="6px,4px"), annotation_text=f"Target {level:.1%}",
                  annotation_font=dict(color=TEXT_2, size=12), annotation_position="top left")
    low = min(min(r["cognify"], r["textbook"]) for r in d)      # a fixed span, so small gaps never look large
    _style(fig, 300, "How often stock was enough", hover="closest").update_xaxes(tickformat=".0%", range=[min(low - 0.02, level - 0.2), min(level + 0.08, 1.0)])
    fig.update_layout(legend_traceorder="reversed")
    return fig.update_yaxes(title_text="Expected sales", range=[-0.5, len(d) - 0.1])


def weekly_coverage(rows: list[dict]) -> go.Figure:
    fig = go.Figure(go.Scatter(x=[r["date"] for r in rows], y=[r["cognify"] for r in rows], mode="lines+markers",
                               line=dict(color=OURS, width=3), marker=dict(size=8, color=OURS, line=dict(width=2, color=SURFACE)),
                               hovertemplate="Decided %{x|%d %b}: %{y:.1%}<extra></extra>"))
    fig.add_hline(y=0.9, line=dict(color=TEXT_2, width=1.5, dash="6px,4px"), annotation_text="Target 90%",
                  annotation_font=dict(color=TEXT_2, size=12), annotation_position="bottom left")
    return _style(fig, 340, legend=False, hover="closest").update_yaxes(tickformat=".0%", range=[0.8, 1.0])


def contest(rows: list[tuple[str, float, str]]) -> go.Figure:
    """(name, error, role) for every forecaster; role is ours, rival or other."""
    rows = sorted(rows, key=lambda r: -r[1])
    colour = {"ours": OURS, "rival": RIVAL, "other": "#A9BBB4"}
    fig = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h", width=0.62,
                           marker=dict(color=[colour[r[2]] for r in rows], cornerradius=8),
                           text=[f"{r[1]:.1%}" for r in rows], textposition="outside", cliponaxis=False,
                           textfont=dict(color=TEXT, size=13), hovertemplate="%{y}: %{text}<extra></extra>"))
    _style(fig, 60 + 31 * len(rows), legend=False, hover="closest").update_xaxes(visible=False, range=[0, rows[0][1]])
    fig.update_layout(margin_r=LABEL_ROOM)
    return fig.update_yaxes(gridcolor="rgba(0,0,0,0)")


def reasons(names: list[str], effects: np.ndarray) -> go.Figure:
    """Percentage each reason moves a forecast up or down."""
    order = np.argsort(np.abs(effects))
    names, effects = [names[i] for i in order], effects[order]
    span = max(float(np.abs(effects).max()), 0.05)
    fig = go.Figure(go.Bar(y=names, x=effects, orientation="h", width=0.6, customdata=[f"{v:+.0%}" for v in effects],
                           marker=dict(color=[OURS if v > 0 else CONTEXT for v in effects], cornerradius=8),
                           hovertemplate="%{y}: %{customdata}<extra></extra>"))
    _style(fig, 50 + 30 * len(names), legend=False, hover="closest").update_xaxes(visible=False, range=[-span, span])
    fig.add_vline(x=0, line=dict(color=TEXT_2, width=1))
    for name, v in zip(names, effects):                  # one column of values, so none can run into a name on a narrow screen
        fig.add_annotation(x=1, xref="paper", xanchor="left", xshift=8, y=name, text=f"{v:+.0%}", showarrow=False, font=dict(color=TEXT, size=13))
    fig.update_layout(margin_r=LABEL_ROOM)
    return fig.update_yaxes(gridcolor="rgba(0,0,0,0)")


MODEL_COLOURS = {"trees": "#2F7FC8", "specialists": "#B9770A", "mixer": "#8B4FC4", "recurrent": "#D6456B"}


def weights(rows: dict[str, dict[str, float]], names: dict[str, str]) -> go.Figure:
    """How much each model counts, as shares of the total, one bar per product category."""
    fig = go.Figure()
    for model, label in names.items():
        share = [w[model] / sum(w.values()) for w in rows.values()]
        fig.add_bar(y=list(rows), x=share, name=label, orientation="h", width=0.55,
                    marker=dict(color=MODEL_COLOURS[model], line=dict(color=SURFACE, width=2)),
                    text=[f"{v:.0%}" if v >= 0.07 else "" for v in share], textposition="inside", insidetextanchor="middle",
                    textfont=dict(color="#FFFFFF", size=13), hovertemplate="%{y}: %{x:.0%}<extra>" + label + "</extra>")
    fig.update_layout(barmode="stack")
    _style(fig, 110 + 46 * len(rows), hover="closest").update_xaxes(visible=False, range=[0, 1])
    fig.update_layout(legend_traceorder="normal")
    return fig.update_yaxes(gridcolor="rgba(0,0,0,0)", autorange="reversed")
