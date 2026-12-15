"""Data explorer: interactive table, statistics and column profiles."""
from __future__ import annotations

import streamlit as st

from modules import quality, ui

from . import common


def render(ctx: dict) -> None:
    if not common.empty_dataset_guard(ctx, "data_reset"):
        return

    df = ctx["df"]
    types = ctx["types"]
    ui.page_header("Data explorer", "Inspect every row and column without writing code.")

    info = st.columns(4)
    info[0].metric("Rows", ui.fmt_int(df.shape[0]))
    info[1].metric("Columns", ui.fmt_int(df.shape[1]))
    info[2].metric("Memory", ui.fmt_bytes(ctx["memory_bytes"]))
    info[3].metric("Missing", f"{quality.summary(df, types)['missing_pct']:.1f}%")
    st.caption(f"Source: {ctx['source']} · sidebar filters do not affect this page — "
               "it always shows the full cleaned dataset.")

    toolbar = st.columns([2.2, 1, 1.2])
    with toolbar[0]:
        query = st.text_input("Search across all columns", key=f"data_search_{ctx['token']}",
                              placeholder="Type to filter rows, e.g. a name or a category…")
    with toolbar[1]:
        limit = st.selectbox("Rows shown", ["25", "50", "100", "250", "All"], index=2,
                             key=f"data_limit_{ctx['token']}")

    view = df
    if query.strip():
        needle = query.strip()
        mask = df.apply(
            lambda column: column.astype("string").str.contains(
                needle, case=False, na=False, regex=False)
        ).any(axis=1)
        view = df[mask]
        st.caption(f"{len(view):,} matching rows")

    if limit != "All":
        shown = view.head(int(limit))
    else:
        shown = view

    tab_preview, tab_stats, tab_columns = st.tabs(["👀 Preview", "📈 Statistics", "🧬 Columns"])

    with tab_preview:
        if shown.empty:
            ui.empty_state("🔎", "No rows to show",
                           "Adjust the search term or clear the filters on other pages.")
        else:
            column_config = {}
            for column, kind in types.items():
                if kind == "datetime":
                    column_config[column] = st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")
            st.dataframe(
                shown,
                width="stretch",
                hide_index=True,
                height=min(580, 38 * (len(shown) + 1) + 8),
                column_config=column_config,
            )
            st.caption(f"Showing {len(shown):,} of {len(view):,} rows. "
                       "Click a column header to sort or use the table menu to search.")
        st.download_button(
            "⬇️ Download this view (CSV)",
            view.to_csv(index=False).encode("utf-8"),
            file_name="pybi_data.csv",
            mime="text/csv",
            key=f"data_dl_{ctx['token']}",
        )

    with tab_stats:
        numeric = quality.numeric_describe(df)
        if numeric.empty:
            st.info("No numeric columns to summarise.")
        else:
            st.markdown("##### Numeric summary")
            st.dataframe(numeric, width="stretch", hide_index=True)

        categorical = quality.categorical_summary(df, types)
        if categorical.empty:
            st.info("No categorical columns to summarise.")
        else:
            st.markdown("##### Category frequencies (top 5 per column)")
            st.dataframe(categorical, width="stretch", hide_index=True)

    with tab_columns:
        st.markdown("##### Column profile")
        profile = quality.profile(df, types)
        st.dataframe(
            profile,
            width="stretch",
            hide_index=True,
            column_config={
                "missing_%": st.column_config.ProgressColumn(
                    "missing_%", min_value=0, max_value=100, format="%.1f%%"),
                "type": st.column_config.TextColumn("type"),
                "mean": st.column_config.NumberColumn("mean", format="%.3f"),
                "median": st.column_config.NumberColumn("median", format="%.3f"),
                "std": st.column_config.NumberColumn("std", format="%.3f"),
            },
        )
        st.caption("Types are inferred automatically. Use the Cleaning page to convert a column "
                   "if the type looks wrong (for example numbers stored as text).")
