"""Chart building, automatic suggestions, KPIs and plain-language insights."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules import quality

PRIMARY = "#4F46E5"
INK = "#0F172A"
GRID = "#EEF2F7"
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"

TIME_NAMES = ("year", "date", "time", "month", "day", "week", "quarter")
MAX_SCATTER_ROWS = 5000

PALETTES: dict[str, list[str]] = {
    "Indigo": ["#4F46E5", "#7C3AED", "#2563EB", "#0EA5E9", "#14B8A6", "#F59E0B", "#EF4444", "#EC4899"],
    "Ocean": ["#0F766E", "#0E7490", "#0369A1", "#1D4ED8", "#4338CA", "#6D28D9", "#0F766E", "#0891B2"],
    "Sunset": ["#EA580C", "#DC2626", "#E11D48", "#DB2777", "#9333EA", "#C026D3", "#F59E0B", "#B91C1C"],
    "Forest": ["#15803D", "#047857", "#0F766E", "#65A30D", "#4D7C0F", "#166534", "#84CC16", "#059669"],
    "Slate": ["#334155", "#475569", "#64748B", "#0F172A", "#1E40AF", "#1E3A8A", "#94A3B8", "#0E7490"],
}

KINDS = {
    "bar": "Bar chart",
    "line": "Line chart",
    "area": "Area chart",
    "scatter": "Scatter plot",
    "histogram": "Histogram",
    "box": "Box plot",
    "violin": "Violin plot",
    "pie": "Donut chart",
    "heatmap": "Correlation heatmap",
}

AGGREGATIONS = {
    "mean": "Mean",
    "sum": "Sum",
    "median": "Median",
    "count": "Count",
    "min": "Min",
    "max": "Max",
}

KPIS = ("Sum", "Mean", "Median", "Min", "Max")


# --------------------------------------------------------------------------- columns

def is_id_like(series: pd.Series) -> bool:
    data = series.dropna()
    return bool(len(data) > 20 and data.nunique() == len(data))


def category_columns(df: pd.DataFrame, types: dict[str, str], limit: int = 15) -> list[str]:
    return [c for c, t in types.items()
            if t in {"categorical", "boolean"} and 2 <= df[c].nunique(dropna=True) <= limit]


def time_columns(df: pd.DataFrame, types: dict[str, str]) -> list[str]:
    explicit = [c for c, t in types.items() if t == "datetime"]
    named = [c for c, t in types.items()
             if t == "numeric" and str(c).lower() in TIME_NAMES]
    return explicit + named


def measure_columns(df: pd.DataFrame, types: dict[str, str]) -> list[str]:
    """Numeric columns that behave like measures, not identifiers or time."""
    time_like = set(time_columns(df, types))
    measures = []
    for column, kind in types.items():
        if kind != "numeric" or column in time_like:
            continue
        label = str(column).lower()
        if re.search(r"(^|_)id$", label) or re.search(r"(^|_)num$", label) or is_id_like(df[column]):
            continue
        measures.append(column)
    return measures


def preferred_kpi_columns(df: pd.DataFrame, types: dict[str, str], limit: int = 4) -> list[str]:
    measures = measure_columns(df, types)
    return (measures or quality.numeric_columns(df))[:limit]


# --------------------------------------------------------------------------- suggestions

def suggest_charts(df: pd.DataFrame, types: dict[str, str]) -> list[dict]:
    """Rule-based chart assistant: returns ready-to-render ideas with a reason."""
    cats = category_columns(df, types)
    times = time_columns(df, types)
    measures = measure_columns(df, types)
    ideas: list[dict] = []

    if times and measures:
        ideas.append({
            "title": f"{measures[0]} over {times[0]}",
            "kind": "line", "x": times[0], "y": measures[0], "color": None,
            "why": f"Follow how {measures[0]} evolves across {times[0]}.",
        })
    if cats and measures:
        ideas.append({
            "title": f"Average {measures[0]} by {cats[0]}",
            "kind": "bar", "x": cats[0], "y": measures[0], "color": None,
            "why": f"Compare {measures[0]} between groups of {cats[0]}.",
        })
        ideas.append({
            "title": f"Spread of {measures[0]} by {cats[0]}",
            "kind": "box", "x": cats[0], "y": measures[0], "color": None,
            "why": "See medians and variability, not just averages.",
        })
    if len(measures) >= 2:
        ideas.append({
            "title": f"{measures[0]} vs {measures[1]}",
            "kind": "scatter", "x": measures[1], "y": measures[0], "color": None,
            "why": "Check whether two measures move together.",
        })
    if measures:
        ideas.append({
            "title": f"Distribution of {measures[0]}",
            "kind": "histogram", "x": measures[0], "y": None, "color": None,
            "why": "Look at shape, skew and unusual values.",
        })
    if len(measures) >= 3:
        ideas.append({
            "title": "Correlation heatmap",
            "kind": "heatmap", "x": None, "y": None, "color": None,
            "why": "Scan all pairwise relationships between numeric measures.",
        })
    if cats and not measures:
        ideas.append({
            "title": f"Number of rows by {cats[0]}",
            "kind": "bar", "x": cats[0], "y": None, "color": None,
            "why": f"See how records are distributed across {cats[0]}.",
        })
    if cats and len(cats) > 1 and measures:
        ideas.append({
            "title": f"{measures[0]} by {cats[0]} and {cats[1]}",
            "kind": "bar", "x": cats[0], "y": measures[0], "color": cats[1],
            "why": "Break a comparison down by a second dimension.",
        })
    return ideas[:6]


# --------------------------------------------------------------------------- charts

def _value_label(y: str | None, agg: str) -> str:
    if y is None:
        return "Number of rows"
    if agg == "count":
        return f"Count of {y}"
    return f"{AGGREGATIONS.get(agg, agg.title())} of {y}"


def _style(fig: go.Figure, title: str | None, xlabel: str | None, ylabel: str | None,
           palette: str, height: int) -> go.Figure:
    colors = PALETTES.get(palette, PALETTES["Indigo"])
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=12, t=58, b=8),
        title=dict(text=title or "", x=0.01, xanchor="left",
                   font=dict(size=16, color=INK, family=FONT)),
        font=dict(family=FONT, size=12, color="#334155"),
        colorway=colors,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=12),
        xaxis=dict(title=xlabel, gridcolor=GRID, zeroline=False),
        yaxis=dict(title=ylabel, gridcolor=GRID, zeroline=False),
    )
    return fig


def build_chart(df: pd.DataFrame, kind: str, x: str | None = None, y: str | None = None,
                color: str | None = None, agg: str = "mean", title: str | None = None,
                xlabel: str | None = None, ylabel: str | None = None,
                palette: str = "Indigo", top_n: int | None = None,
                sort_desc: bool = True, horizontal: bool = False,
                bins: int = 30, height: int = 390) -> go.Figure:
    """Build one Plotly figure from a chart specification."""
    if df.empty:
        raise ValueError("The dataset is empty; nothing to plot.")
    if kind not in KINDS:
        raise ValueError(f"Unknown chart type: {kind}")
    if color and color in {x, y}:
        raise ValueError("Choose a color column different from X and Y.")
    if y is not None and y not in df.columns:
        raise ValueError(f"Column not found: {y}")
    if x is not None and x not in df.columns:
        raise ValueError(f"Column not found: {x}")
    if color is not None and color not in df.columns:
        raise ValueError(f"Column not found: {color}")
    if agg not in AGGREGATIONS:
        raise ValueError(f"Unknown aggregation: {agg}")

    colors = PALETTES.get(palette, PALETTES["Indigo"])
    value_label = _value_label(y, agg)

    if kind == "heatmap":
        numeric = df[quality.numeric_columns(df)]
        if numeric.shape[1] < 2:
            raise ValueError("A correlation heatmap needs at least two numeric columns.")
        corr = numeric.corr(numeric_only=True)
        fig = px.imshow(
            corr.round(2),
            text_auto=".2f" if corr.shape[0] <= 12 else False,
            aspect="auto",
            zmin=-1, zmax=1,
            color_continuous_scale=[[0, "#DC2626"], [0.5, "#F8FAFC"], [1, "#4F46E5"]],
        )
        fig.update_coloraxes(colorbar_title="correlation")
        return _style(fig, title or "Correlation heatmap", xlabel, ylabel, palette, height)

    if kind in {"bar", "line", "area", "pie"}:
        if not x:
            raise ValueError("Choose a column for the X axis.")
    if kind in {"scatter", "box", "violin"} and not y:
        raise ValueError("Choose a numeric column for the Y axis.")
    if kind == "histogram" and not x:
        raise ValueError("Choose a column to show the distribution of.")
    if kind == "scatter" and not x:
        raise ValueError("Choose a numeric column for the X axis.")

    # ---------------- bar ----------------
    if kind == "bar":
        if x == y and y is not None:
            raise ValueError("X and Y must be different columns.")
        data = df.dropna(subset=[x]).copy()
        if data.empty:
            raise ValueError(f"'{x}' has no values to plot.")
        keys = [x] + ([color] if color else [])
        if y is None:
            plot = data.groupby(keys, dropna=False).size().reset_index(name="_value")
            value_col = "_value"
        else:
            if agg == "count":
                plot = data.groupby(keys, dropna=False)[y].count().reset_index()
            else:
                plot = data.groupby(keys, dropna=False)[y].agg(agg).reset_index()
            value_col = y

        order = (plot.groupby(x, dropna=False)[value_col].sum()
                 .sort_values(ascending=sort_desc).index.tolist())
        if top_n and top_n > 0:
            order = order[:top_n]
        plot = plot[plot[x].isin(order)]

        if horizontal:
            flat = plot.rename(columns={x: "_category", value_col: "_value"})
            fig = px.bar(flat, x="_value", y="_category", color=color,
                         orientation="h", barmode="group",
                         color_discrete_sequence=colors,
                         category_orders={"_category": order})
            xt, yt = value_label, xlabel or x
            if ylabel:
                yt = ylabel
        else:
            fig = px.bar(plot, x=x, y=value_col, color=color, barmode="group",
                         color_discrete_sequence=colors, category_orders={x: order})
            xt, yt = xlabel or x, ylabel or value_label
        return _style(fig, title or f"{value_label} by {x}", xt, yt, palette, height)

    # ---------------- line / area ----------------
    if kind in {"line", "area"}:
        data = df.dropna(subset=[x]).copy()
        keys = [x] + ([color] if color else [])
        if y is None:
            plot = data.groupby(keys, dropna=False).size().reset_index(name="_value")
            value_col = "_value"
        elif agg == "count":
            plot = data.groupby(keys, dropna=False)[y].count().reset_index()
            value_col = y
        else:
            plot = data.groupby(keys, dropna=False)[y].agg(agg).reset_index()
            value_col = y
        plot = plot.sort_values(x)
        draw = px.line if kind == "line" else px.area
        fig = draw(plot, x=x, y=value_col, color=color, markers=(kind == "line"),
                   color_discrete_sequence=colors)
        return _style(fig, title or f"{value_label} over {x}", xlabel or x,
                      ylabel or value_label, palette, height)

    # ---------------- scatter ----------------
    if kind == "scatter":
        if not pd.api.types.is_numeric_dtype(df[x]):
            raise ValueError(f"Scatter needs a numeric X axis; '{x}' is not numeric.")
        if not pd.api.types.is_numeric_dtype(df[y]):
            raise ValueError(f"Scatter needs a numeric Y axis; '{y}' is not numeric.")
        data = df.dropna(subset=[x, y])
        if data.empty:
            raise ValueError("No rows have both X and Y values.")
        note = ""
        if len(data) > MAX_SCATTER_ROWS:
            data = data.sample(MAX_SCATTER_ROWS, random_state=0)
            note = f" (sample of {MAX_SCATTER_ROWS:,} rows)"
        fig = px.scatter(data, x=x, y=y, color=color, opacity=0.75,
                         color_discrete_sequence=colors)
        fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="white")))
        return _style(fig, (title or f"{y} vs {x}") + note, xlabel or x,
                      ylabel or y, palette, height)

    # ---------------- histogram ----------------
    if kind == "histogram":
        data = df.dropna(subset=[x])
        if data.empty:
            raise ValueError(f"'{x}' has no values to plot.")
        numeric = pd.api.types.is_numeric_dtype(data[x])
        kwargs = {"x": x, "color": color, "color_discrete_sequence": colors}
        if numeric:
            kwargs["nbins"] = max(5, int(bins))
        fig = px.histogram(data, **kwargs)
        fig.update_layout(bargap=0.05)
        return _style(fig, title or f"Distribution of {x}", xlabel or x,
                      ylabel or ("Frequency" if numeric else ""), palette, height)

    # ---------------- box / violin ----------------
    if kind in {"box", "violin"}:
        if not pd.api.types.is_numeric_dtype(df[y]):
            raise ValueError(f"'{y}' is not numeric, so its spread cannot be drawn.")
        data = df.dropna(subset=[y] + ([x] if x else []))
        if data.empty:
            raise ValueError("No rows left after removing missing values.")
        if kind == "box":
            fig = px.box(data, x=x, y=y, color=color, points="outliers",
                         color_discrete_sequence=colors)
        else:
            fig = px.violin(data, x=x, y=y, color=color, box=True, points="outliers",
                            color_discrete_sequence=colors)
        return _style(fig, title or f"{y} by {x}" if x else f"Distribution of {y}",
                      xlabel or (x or ""), ylabel or y, palette, height)

    # ---------------- pie ----------------
    if kind == "pie":
        data = df.dropna(subset=[x]).copy()
        if y is None:
            plot = data.groupby(x, dropna=False).size().reset_index(name="_value")
            value_col = "_value"
            pie_label = "Number of rows"
        else:
            plot = data.groupby(x, dropna=False)[y].sum().reset_index()
            value_col = y
            pie_label = f"Sum of {y}"
        order = plot.sort_values(value_col, ascending=False)[x].tolist()
        if top_n and top_n > 0:
            order = order[:top_n]
            plot = plot[plot[x].isin(order)]
        fig = px.pie(plot, names=x, values=value_col, hole=0.45,
                     color_discrete_sequence=colors, category_orders={x: order})
        fig.update_traces(textposition="inside", textinfo="percent+label")
        return _style(fig, title or f"{pie_label} by {x}", xlabel, ylabel, palette, height)

    raise ValueError(f"Chart type not implemented: {kind}")


# --------------------------------------------------------------------------- KPIs

def kpi_values(df: pd.DataFrame, column: str) -> dict[str, float]:
    series = pd.to_numeric(df[column], errors="coerce").dropna() if column in df else pd.Series(dtype=float)
    if series.empty:
        return {name: math.nan for name in KPIS}
    return {
        "Sum": float(series.sum()),
        "Mean": float(series.mean()),
        "Median": float(series.median()),
        "Min": float(series.min()),
        "Max": float(series.max()),
    }


def kpi_value(df: pd.DataFrame, column: str, stat: str) -> float:
    series = pd.to_numeric(df[column], errors="coerce").dropna() if column in df else pd.Series(dtype=float)
    if series.empty:
        return math.nan
    stat = stat.lower()
    if stat == "sum":
        return float(series.sum())
    if stat == "mean":
        return float(series.mean())
    if stat == "median":
        return float(series.median())
    if stat == "min":
        return float(series.min())
    if stat == "max":
        return float(series.max())
    if stat == "count":
        return float(series.count())
    return float(series.mean())


def quality_gauge(score: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score, 1),
        number={"suffix": " / 100", "font": {"size": 30, "color": INK}},
        title={"text": "Data quality score", "font": {"size": 15, "color": "#475569"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0},
            "bar": {"color": PRIMARY, "thickness": 0.28},
            "bgcolor": "#F8FAFC",
            "steps": [
                {"range": [0, 50], "color": "#FEE2E2"},
                {"range": [50, 75], "color": "#FEF3C7"},
                {"range": [75, 100], "color": "#D1FAE5"},
            ],
        },
    ))
    fig.update_layout(height=230, margin=dict(l=24, r=24, t=46, b=8),
                      paper_bgcolor="white", font=dict(family=FONT))
    return fig


def missing_chart(report: pd.DataFrame, limit: int = 15) -> go.Figure:
    data = report[report["missing"] > 0].head(limit).iloc[::-1]
    fig = go.Figure()
    if data.empty:
        fig.add_annotation(text="No missing values 🎉", showarrow=False,
                           font=dict(size=15, color="#047857"))
    else:
        fig.add_trace(go.Bar(
            x=data["missing"], y=data["column"], orientation="h",
            marker_color="#F59E0B",
            text=[f"{v:,} ({p:.1f}%)" for v, p in zip(data["missing"], data["missing_%"])],
            textposition="outside",
        ))
    fig.update_layout(template="plotly_white", height=max(220, 46 * max(len(data), 1)),
                      margin=dict(l=8, r=40, t=10, b=8), font=dict(family=FONT),
                      xaxis=dict(title="Missing cells", gridcolor=GRID),
                      yaxis=dict(title=""), paper_bgcolor="white", plot_bgcolor="white",
                      showlegend=False)
    return fig


# --------------------------------------------------------------------------- insights

def insights(df: pd.DataFrame, types: dict[str, str]) -> list[dict]:
    """Short, data-driven observations for the overview page."""
    if df.empty:
        return []
    found: list[dict] = []
    measures = measure_columns(df, types)
    times = time_columns(df, types)

    # 1) trend over time
    if times and measures:
        time_col, measure = times[0], measures[0]
        trend_data = df[[time_col, measure]].dropna()
        if len(trend_data) >= 10:
            grouped = (trend_data.groupby(time_col, dropna=False)[measure].mean()
                       .reset_index().sort_values(time_col))
            if len(grouped) >= 3:
                positions = pd.Series(range(len(grouped)))
                corr = positions.corr(grouped[measure].reset_index(drop=True))
                if corr is not None and not math.isnan(corr) and abs(corr) >= 0.3:
                    direction = "rises" if corr > 0 else "falls"
                    found.append({
                        "icon": "📈",
                        "title": f"{measure} {direction} with {time_col}",
                        "text": f"Trend strength (rank correlation of {len(grouped)} time points) "
                                f"is {corr:+.2f}.",
                    })

    # 2) strongest correlation
    numeric = [c for c in quality.numeric_columns(df) if c not in times
               and not is_id_like(df[c])]
    if len(numeric) >= 2:
        corr = df[numeric].corr(numeric_only=True)
        if corr.size:
            values = corr.to_numpy(dtype=float, copy=True)
            np.fill_diagonal(values, np.nan)
            if np.isfinite(values).any():
                row, col = np.unravel_index(np.nanargmax(np.abs(values)), values.shape)
                value = float(values[row, col])
                if abs(value) >= 0.3:
                    relation = "move together" if value > 0 else "move in opposite directions"
                    found.append({
                        "icon": "🔗",
                        "title": f"{numeric[row]} and {numeric[col]} {relation}",
                        "text": f"Correlation coefficient {value:+.2f} (−1 to +1). "
                                f"Correlation is not causation.",
                    })

    # 3) category comparison
    cats = category_columns(df, types)
    if cats and measures:
        cat, measure = cats[0], measures[0]
        grouped = df.groupby(cat, dropna=False)[measure].mean().dropna()
        if len(grouped) >= 2:
            high, low = grouped.idxmax(), grouped.idxmin()
            found.append({
                "icon": "🏷️",
                "title": f"{cat} has the widest range of average {measure}",
                "text": f"{high} averages {grouped.max():,.2f} versus {grouped.min():,.2f} "
                        f"for {low}.",
            })

    # 4) data quality signal
    missing = df.isna().sum()
    if len(missing) and missing.max() > 0:
        column = missing.idxmax()
        share = missing.max() / len(df) * 100
        found.append({
            "icon": "🩹",
            "title": f"{column} has the most missing values",
            "text": f"{missing.max():,} cells ({share:.1f}%) are empty. "
                    f"Open the Cleaning page to fix them.",
        })
    elif quality.duplicate_count(df):
        found.append({
            "icon": "📑",
            "title": "Duplicate rows detected",
            "text": f"{quality.duplicate_count(df):,} rows repeat exactly. "
                    f"Consider removing them on the Cleaning page.",
        })

    return found[:4]
