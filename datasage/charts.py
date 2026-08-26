"""
charts.py
---------
Every chart the app draws. Plotly rather than Power BI, because a Plotly figure
serialises to JSON and renders inside the deployed container -- a .pbix file
cannot, without a Power BI tenant and a paid licence. See the README for how the
Power BI artefact fits in alongside this.

The signature chart is `waterfall_chart`: it is the visual form of the argument
this whole project makes, that a movement in a number can be broken into named,
reconciling parts. Everything else here is supporting cast.
"""

from typing import List, Optional

import pandas as pd
import plotly.graph_objects as go

# Palette. Fixed here rather than scattered through the app so a colour never
# means two different things on two different charts.
INK = "#0B1B2B"          # background
PANEL = "#14263A"        # panel fill
GRID = "#20374F"
TEXT = "#E6EDF5"
MUTED = "#8FA5BE"
POSITIVE = "#2FA37C"     # growth
NEGATIVE = "#D3455B"     # decline
ACCENT = "#E8A33D"       # totals and highlights
NEUTRAL = "#5C7C9E"

FONT = "IBM Plex Sans, Segoe UI, system-ui, sans-serif"
MONO = "IBM Plex Mono, SFMono-Regular, Consolas, monospace"


def _base_layout(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply the shared dark-console styling to any figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(family=FONT, size=15, color=TEXT), x=0, xanchor="left"),
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family=FONT, size=12, color=MUTED),
        height=height,
        margin=dict(l=10, r=10, t=46 if title else 16, b=10),
        hoverlabel=dict(font=dict(family=MONO, size=12), bgcolor=INK),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def waterfall_chart(
    effects: pd.DataFrame,
    start_value: float,
    end_value: float,
    prior_label: str,
    current_label: str,
    title: str = "What moved the number",
) -> go.Figure:
    """
    THE SIGNATURE CHART.

    A bridge from the prior period total to the current period total, with one
    bar per driver. Because the four effects reconcile exactly, the bars land
    precisely on the closing total -- the chart is a visual proof that the
    decomposition is arithmetically complete, not an approximation.

    `effects` must have columns: driver, effect, plain_english.
    """
    labels = [prior_label] + effects["driver"].tolist() + [current_label]
    measures = ["absolute"] + ["relative"] * len(effects) + ["total"]
    values = [start_value] + effects["effect"].tolist() + [end_value]

    # Short hover text explaining what each driver means in business terms.
    hover = (
        [f"Opening total: {start_value:,.0f}"]
        + [
            f"{row.driver}: {row.effect:+,.0f}<br>{row.plain_english}"
            for row in effects.itertuples(index=False)
        ]
        + [f"Closing total: {end_value:,.0f}"]
    )

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=[f"{v:+,.0f}" if m == "relative" else f"{v:,.0f}" for v, m in zip(values, measures)],
            textposition="outside",
            textfont=dict(family=MONO, size=11, color=TEXT),
            hovertext=hover,
            hoverinfo="text",
            connector=dict(line=dict(color=GRID, width=1)),
            increasing=dict(marker=dict(color=POSITIVE)),
            decreasing=dict(marker=dict(color=NEGATIVE)),
            totals=dict(marker=dict(color=ACCENT)),
        )
    )
    return _base_layout(fig, title, height=420)


def contribution_bar(contributions: List, top_n: int = 8, title: str = "") -> go.Figure:
    """
    Horizontal bars ranking slices by their contribution to the total change.

    Sorted by absolute contribution, not percentage change -- the ordering is the
    analytical claim, so it must match how the engine ranks.
    """
    rows = contributions[:top_n][::-1]                   # reverse: largest on top
    labels = [c.slice_label for c in rows]
    values = [c.abs_change for c in rows]
    colors = [NEGATIVE if v < 0 else POSITIVE for v in values]
    text = [
        f"{c.abs_change:+,.0f}  ({c.pct_change:+.1%})" if c.pct_change is not None
        else f"{c.abs_change:+,.0f}"
        for c in rows
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=text,
            textposition="auto",
            textfont=dict(family=MONO, size=11, color=TEXT),
            hovertemplate="%{y}<br>change %{x:,.0f}<extra></extra>",
        )
    )
    fig = _base_layout(fig, title, height=max(260, 34 * len(rows) + 90))
    fig.update_xaxes(title="Contribution to total change", title_font=dict(size=11))
    return fig


def trend_line(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    highlight_from: Optional[str] = None,
) -> go.Figure:
    """
    A time series, optionally shading the period under investigation.

    The shading is not decoration: it marks the window the statistical test was
    run on, so the reader can see exactly what was and was not tested.
    """
    fig = go.Figure(
        go.Scatter(
            x=df[x],
            y=df[y],
            mode="lines+markers",
            line=dict(color=ACCENT, width=2),
            marker=dict(size=6, color=ACCENT),
            hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>",
        )
    )
    if highlight_from is not None and highlight_from in set(df[x]):
        fig.add_vrect(
            x0=highlight_from,
            x1=df[x].iloc[-1],
            fillcolor=NEGATIVE,
            opacity=0.10,
            line_width=0,
            annotation_text="period under investigation",
            annotation_position="top left",
            annotation_font=dict(size=10, color=MUTED),
        )
    return _base_layout(fig, title)


def mix_shift_chart(category_detail: List[dict], title: str = "Category mix shift") -> go.Figure:
    """
    Paired bars showing each category's unit share before and after.

    Shares, not absolute volumes: mix is by definition about proportion, and
    plotting absolutes here would let a volume decline masquerade as a mix shift.
    """
    df = pd.DataFrame(category_detail)
    if df.empty:
        return _base_layout(go.Figure(), title)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Before",
            x=df["category"],
            y=df["unit_share_prior"],
            marker=dict(color=NEUTRAL),
            hovertemplate="%{x} before: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="After",
            x=df["category"],
            y=df["unit_share_current"],
            marker=dict(color=ACCENT),
            hovertemplate="%{x} after: %{y:.1%}<extra></extra>",
        )
    )
    fig = _base_layout(fig, title)
    fig.update_layout(barmode="group", showlegend=True,
                      legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)))
    fig.update_yaxes(tickformat=".0%", title="Share of units", title_font=dict(size=11))
    return fig


def kpi_sparkline(values: List[float], positive_is_good: bool = True) -> go.Figure:
    """A tiny inline sparkline for the KPI cards. No axes, no labels, just shape."""
    color = POSITIVE if (values[-1] >= values[0]) == positive_is_good else NEGATIVE
    fig = go.Figure(
        go.Scatter(y=values, mode="lines", line=dict(color=color, width=2), hoverinfo="skip")
    )
    fig.update_layout(
        height=48,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig
