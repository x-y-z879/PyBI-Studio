"""Sidebar filters generated from the column types of the working dataset."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st

MAX_CATEGORIES = 40


def filterable_columns(df: pd.DataFrame, types: dict[str, str]) -> list[str]:
    columns = []
    for column, kind in types.items():
        series = df[column]
        if kind == "numeric":
            values = series.replace([np.inf, -np.inf], np.nan).dropna()
            if values.nunique() > 1:
                columns.append(column)
        elif kind == "datetime":
            if series.dropna().nunique() > 1:
                columns.append(column)
        elif kind in {"categorical", "boolean"}:
            unique = series.dropna().nunique()
            if 1 < unique <= MAX_CATEGORIES:
                columns.append(column)
    return columns


def _reset_filters(prefix: str) -> None:
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(prefix):
            del st.session_state[key]


def _format_option(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return f"{value:,.0f}"
    if isinstance(value, float):
        return f"{value:,.4g}"
    return str(value)


def render(df: pd.DataFrame, types: dict[str, str], token: str) -> tuple[pd.DataFrame, list[str]]:
    """Render the filter panel; return the filtered frame and active filter labels."""
    st.sidebar.markdown("#### 🎛️ Filters")
    if df.empty:
        st.sidebar.caption("The working dataset is empty.")
        return df, []

    eligible = filterable_columns(df, types)
    if not eligible:
        st.sidebar.caption("No filterable columns in this dataset.")
        return df, []

    prefix = f"flt_{token}_"
    chosen = st.sidebar.multiselect(
        "Columns to filter",
        eligible,
        key=f"{prefix}cols",
        placeholder="Add a filter…",
        help="Filters apply to the Overview, Charts and Dashboard pages. "
             "Data, Quality and Cleaning always show the full cleaned dataset.",
    )
    out = df.copy()
    active: list[str] = []

    for column in chosen:
        kind = types[column]
        series = df[column]
        label = str(column)

        if kind == "numeric":
            values = series.replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                continue
            low, high = values.min(), values.max()
            if not (math.isfinite(float(low)) and math.isfinite(float(high))) or low == high:
                continue
            if pd.api.types.is_integer_dtype(series):
                picked = st.sidebar.slider(label, int(low), int(high), (int(low), int(high)),
                                           key=f"{prefix}{column}_num")
            else:
                picked = st.sidebar.slider(label, float(low), float(high),
                                           (float(low), float(high)),
                                           key=f"{prefix}{column}_num")
            out = out[out[column].between(picked[0], picked[1]) | out[column].isna()]
            if tuple(picked) != (low, high):
                active.append(f"{label}: {_format_option(picked[0])} – {_format_option(picked[1])}")

        elif kind == "datetime":
            values = series.dropna()
            low, high = values.min(), values.max()
            low_date, high_date = low.date(), high.date()
            if low_date == high_date:
                continue
            picked = st.sidebar.date_input(label, value=(low_date, high_date),
                                           min_value=low_date, max_value=high_date,
                                           key=f"{prefix}{column}_date")
            if isinstance(picked, (tuple, list)) and len(picked) == 2:
                start = pd.Timestamp(picked[0])
                end = pd.Timestamp(picked[1]) + pd.Timedelta(days=1)
                timezone = getattr(series.dt, "tz", None)
                if timezone is not None:
                    start = start.tz_localize(timezone)
                    end = end.tz_localize(timezone)
                out = out[((out[column] >= start) & (out[column] < end)) | out[column].isna()]
                if (picked[0], picked[1]) != (low_date, high_date):
                    active.append(f"{label}: {picked[0]} → {picked[1]}")

        else:
            counts = series.dropna().value_counts()
            if len(counts) > MAX_CATEGORIES:
                st.sidebar.caption(f"'{label}' has too many distinct values to filter.")
                continue
            options = counts.index.tolist()
            picked = st.sidebar.multiselect(
                label, options, key=f"{prefix}{column}_cat",
                format_func=_format_option, placeholder="All values",
            )
            if picked:
                mask = series.isin(picked)
                if series.isna().any():
                    mask = mask | series.isna()
                out = out[mask]
                active.append(f"{label}: {', '.join(_format_option(v) for v in picked[:3])}"
                              + ("…" if len(picked) > 3 else ""))

    st.sidebar.caption(f"**{len(out):,} / {len(df):,}** rows match ({len(out) / len(df):.0%})")
    st.sidebar.button("Reset filters", key=f"{prefix}reset", on_click=_reset_filters,
                      args=(prefix,), width="stretch")
    return out, active
