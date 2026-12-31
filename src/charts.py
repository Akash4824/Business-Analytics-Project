"""Executive-grade Plotly chart builders with consistent corporate styling."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats


CORPORATE_PALETTE = [
    "#1B4F72",  # Deep Navy
    "#2E86AB",  # Ocean Blue
    "#00A896",  # Teal
    "#F39C12",  # Amber Gold
    "#C0392B",  # Crimson Accent
    "#6C5CE7",  # Royal Indigo
    "#16A085",  # Emerald
    "#7F8C8D",  # Slate Gray
    "#E67E22",  # Copper Orange
    "#2980B9",  # Sky Steel
]

PALETTE_OPTIONS = {
    "Corporate Navy": CORPORATE_PALETTE,
    "Ocean Teal": px.colors.sequential.Teal,
    "Executive Viridis": px.colors.sequential.Viridis,
    "Warm Amber": px.colors.qualitative.Set2,
    "Vibrant Prism": px.colors.qualitative.Prism,
}


def apply_executive_layout(fig: go.Figure, title: str = "", height: int = 430) -> go.Figure:
    """Apply clean corporate MNC theme styling consistently across every chart."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=16, color="#1C2833", family="Segoe UI, Roboto, Arial, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(size=12, color="#2C3E50", family="Segoe UI, Roboto, Arial, sans-serif"),
        margin=dict(l=48, r=28, t=58, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        hoverlabel=dict(bgcolor="#1C2833", font_size=12, font_color="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D5DBDB", zeroline=False)
    fig.update_yaxes(gridcolor="#EAEDED", linecolor="#D5DBDB", zeroline=False)
    return fig


def plot_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    orientation: str = "v",
    title: str = "",
    palette: Optional[List[str]] = None,
    show_values: bool = False,
    barmode: str = "group",
) -> go.Figure:
    colors = palette or CORPORATE_PALETTE
    kwargs = dict(
        data_frame=df,
        color_discrete_sequence=colors,
        barmode=barmode,
    )
    if orientation == "h":
        kwargs.update(x=y_col, y=x_col, orientation="h")
    else:
        kwargs.update(x=x_col, y=y_col)
    if color_col and color_col != "None":
        kwargs["color"] = color_col
    fig = px.bar(**kwargs)
    if show_values:
        tpl = "%{x:,.2s}" if orientation == "h" else "%{y:,.2s}"
        fig.update_traces(texttemplate=tpl, textposition="outside")
    return apply_executive_layout(fig, title=title)


def plot_line_or_area(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    area: bool = False,
    title: str = "",
    palette: Optional[List[str]] = None,
) -> go.Figure:
    colors = palette or CORPORATE_PALETTE
    kwargs = dict(data_frame=df, x=x_col, y=y_col, color_discrete_sequence=colors)
    if color_col and color_col != "None":
        kwargs["color"] = color_col
    fig = px.area(**kwargs) if area else px.line(**kwargs, markers=True)
    if not area:
        fig.update_traces(line=dict(width=2.6), marker=dict(size=6))
    return apply_executive_layout(fig, title=title)


def plot_pie_or_donut(
    df: pd.DataFrame,
    names_col: str,
    values_col: str,
    donut: bool = True,
    title: str = "",
    palette: Optional[List[str]] = None,
) -> go.Figure:
    colors = palette or CORPORATE_PALETTE
    fig = px.pie(
        df,
        names=names_col,
        values=values_col,
        hole=0.48 if donut else 0.0,
        color_discrete_sequence=colors,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label", hovertemplate="<b>%{label}</b><br>Value: %{value:,.2f}<br>Share: %{percent}<extra></extra>")
    fig = apply_executive_layout(fig, title=title)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def plot_scatter_with_ols(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    add_trendline: bool = True,
    title: str = "",
    palette: Optional[List[str]] = None,
) -> go.Figure:
    colors = palette or CORPORATE_PALETTE
    kwargs = dict(data_frame=df, x=x_col, y=y_col, color_discrete_sequence=colors, opacity=0.78)
    if color_col and color_col != "None":
        kwargs["color"] = color_col
    if size_col and size_col != "None":
        size_series = pd.to_numeric(df[size_col], errors="coerce").fillna(0).clip(lower=0)
        if size_series.max() > 0:
            kwargs["size"] = size_series
            kwargs["size_max"] = 22
    fig = px.scatter(**kwargs)

    if add_trendline:
        clean = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(clean) >= 3 and clean[x_col].nunique() > 1:
            slope, intercept, r_val, _, _ = stats.linregress(clean[x_col], clean[y_col])
            xs = np.linspace(clean[x_col].min(), clean[x_col].max(), 100)
            ys = intercept + slope * xs
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"OLS Trend (R²={r_val**2:.2f})",
                    line=dict(color="#C0392B", width=2.4, dash="dash"),
                )
            )
    return apply_executive_layout(fig, title=title)


def plot_histogram(
    df: pd.DataFrame,
    col: str,
    color_col: Optional[str] = None,
    nbins: int = 30,
    title: str = "",
    palette: Optional[List[str]] = None,
) -> go.Figure:
    colors = palette or CORPORATE_PALETTE
    kwargs = dict(data_frame=df, x=col, nbins=nbins, color_discrete_sequence=colors, marginal="box")
    if color_col and color_col != "None":
        kwargs["color"] = color_col
    fig = px.histogram(**kwargs)
    fig.update_layout(bargap=0.06)
    return apply_executive_layout(fig, title=title, height=460)


def plot_box_or_violin(
    df: pd.DataFrame,
    x_col: Optional[str],
    y_col: str,
    color_col: Optional[str] = None,
    kind: str = "box",
    title: str = "",
    palette: Optional[List[str]] = None,
) -> go.Figure:
    colors = palette or CORPORATE_PALETTE
    kwargs = dict(data_frame=df, y=y_col, color_discrete_sequence=colors)
    if x_col and x_col != "None":
        kwargs["x"] = x_col
    if color_col and color_col != "None":
        kwargs["color"] = color_col
    fig = px.violin(**kwargs, box=True, points="outliers") if kind == "violin" else px.box(**kwargs, points="outliers")
    return apply_executive_layout(fig, title=title)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
    fig = px.imshow(
        corr_matrix.round(2),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_layout(coloraxis_colorbar=dict(title="r"))
    return apply_executive_layout(fig, title=title, height=max(420, len(corr_matrix) * 34 + 120))


def plot_pareto_chart(pareto_df: pd.DataFrame, category_col: str, title: str = "") -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    top_df = pareto_df.head(20)
    fig.add_trace(
        go.Bar(
            x=top_df[category_col],
            y=top_df["Total"],
            name="Total Value",
            marker_color="#1B4F72",
            opacity=0.9,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=top_df[category_col],
            y=top_df["Cumulative %"],
            name="Cumulative %",
            mode="lines+markers",
            line=dict(color="#C0392B", width=2.6),
            marker=dict(size=7),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=80, line_dash="dot", line_color="#00A896", annotation_text="80% Threshold", secondary_y=True)
    fig.update_yaxes(title_text="Total Value", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", range=[0, 108], secondary_y=True, showgrid=False)
    return apply_executive_layout(fig, title=title, height=450)


def plot_hierarchy_chart(
    df: pd.DataFrame,
    path_cols: List[str],
    values_col: str,
    kind: str = "treemap",
    title: str = "",
    palette: Optional[List[str]] = None,
) -> go.Figure:
    colors = palette or CORPORATE_PALETTE
    work = df[path_cols + [values_col]].copy()
    for c in path_cols:
        work[c] = work[c].fillna("Unknown").astype(str)
    work[values_col] = pd.to_numeric(work[values_col], errors="coerce").fillna(0).clip(lower=0)
    grouped = work.groupby(path_cols, as_index=False)[values_col].sum()
    grouped = grouped[grouped[values_col] > 0]
    if kind == "sunburst":
        fig = px.sunburst(grouped, path=path_cols, values=values_col, color_discrete_sequence=colors)
    else:
        fig = px.treemap(grouped, path=path_cols, values=values_col, color_discrete_sequence=colors)
    fig.update_traces(textinfo="label+value+percent root")
    return apply_executive_layout(fig, title=title, height=490)


def plot_forecast_chart(ts_df: pd.DataFrame, fc_df: pd.DataFrame, metric_name: str, title: str = "") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts_df["Period"],
            y=ts_df["Value"],
            mode="lines+markers",
            name="Actual",
            line=dict(color="#1B4F72", width=2.6),
            marker=dict(size=6),
        )
    )
    if "Moving_Avg" in ts_df.columns:
        fig.add_trace(
            go.Scatter(
                x=ts_df["Period"],
                y=ts_df["Moving_Avg"],
                mode="lines",
                name="Moving Avg (3-period)",
                line=dict(color="#00A896", width=2, dash="dot"),
            )
        )
    if not fc_df.empty:
        # Connect last actual point smoothly to forecast
        last_dt = ts_df["Period"].iloc[-1]
        last_val = ts_df["Value"].iloc[-1]
        fc_x = pd.concat([pd.Series([last_dt]), fc_df["Period"]], ignore_index=True)
        fc_y = pd.concat([pd.Series([last_val]), fc_df["Forecast"]], ignore_index=True)

        fig.add_trace(
            go.Scatter(
                x=fc_df["Period"],
                y=fc_df["Upper_95"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_df["Period"],
                y=fc_df["Lower_95"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(243, 156, 18, 0.18)",
                line=dict(width=0),
                name="95% Confidence Band",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=fc_y,
                mode="lines+markers",
                name="Forecast",
                line=dict(color="#E67E22", width=2.6, dash="dash"),
                marker=dict(size=6, symbol="diamond"),
            )
        )
    fig.update_yaxes(title_text=metric_name)
    return apply_executive_layout(fig, title=title, height=460)


def plot_missing_values_bar(df: pd.DataFrame) -> go.Figure:
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    if miss.empty:
        fig = go.Figure()
        fig.add_annotation(text="No missing values found in this dataset!", showarrow=False, font=dict(size=15, color="#16A085"))
        return apply_executive_layout(fig, title="Missing Values by Column", height=240)
    pct = (miss / max(len(df), 1) * 100.0).round(2)
    fig = go.Figure(
        go.Bar(
            x=miss.values,
            y=miss.index,
            orientation="h",
            marker_color="#C0392B",
            text=[f"{int(v):,} ({p:.1f}%)" for v, p in zip(miss.values, pct.values)],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="Missing Count")
    return apply_executive_layout(fig, title="Missing Values by Column", height=max(260, len(miss) * 34 + 90))


def plot_anomaly_scatter(df: pd.DataFrame, metric_col: str, lower: float, upper: float, title: str = "") -> go.Figure:
    work = df[[metric_col]].copy().reset_index(drop=True)
    work["Record"] = work.index + 1
    work["Status"] = np.where((work[metric_col] < lower) | (work[metric_col] > upper), "Anomaly", "Normal")
    fig = px.scatter(
        work,
        x="Record",
        y=metric_col,
        color="Status",
        color_discrete_map={"Normal": "#2E86AB", "Anomaly": "#C0392B"},
        opacity=0.82,
    )
    fig.add_hline(y=upper, line_dash="dash", line_color="#C0392B", annotation_text=f"Upper Bound ({upper:,.2f})")
    fig.add_hline(y=lower, line_dash="dash", line_color="#F39C12", annotation_text=f"Lower Bound ({lower:,.2f})")
    return apply_executive_layout(fig, title=title, height=430)
