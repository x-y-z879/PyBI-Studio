"""Overview page: dataset header, health metrics, KPIs and instant insights."""
from __future__ import annotations

import streamlit as st

from modules import charts, ui

from . import common


def render(ctx: dict) -> None:
    if not common.empty_dataset_guard(ctx, "ov_reset"):
        return

    df = ctx["df"]
    view = ctx["fdf"]
    types = ctx["types"]
    summary = ctx["summary"]
    filtered = bool(ctx["active_filters"])

    subtitle = (f"{ctx['source']} · {df.shape[0]:,} rows × {df.shape[1]} columns · "
                f"original file preserved")
    ui.hero("Dataset overview", ctx["display_name"], subtitle)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if filtered:
            st.metric("Rows (filtered)", ui.fmt_int(len(view)), help=f"{len(df):,} rows before filters")
        else:
            st.metric("Rows", ui.fmt_int(len(df)))
    with c2:
        st.metric("Columns", ui.fmt_int(df.shape[1]),
                  help=f"{summary['numeric']} numeric · {summary['categorical']} categorical · "
                       f"{summary['datetime']} date")
    with c3:
        st.metric("Missing cells", ui.fmt_int(summary["total_missing"]),
                  help=f"{summary['missing_pct']:.1f}% of all cells")
    with c4:
        st.metric("Duplicate rows", ui.fmt_int(summary["duplicates"]))
    with c5:
        st.metric("Quality score", f"{summary['quality_score']:.0f}/100",
                  help="Blend of missing values, duplicates and IQR outliers")

    if filtered:
        st.caption("Overview indicators and charts use the filtered view. "
                   f"{len(df) - len(view):,} rows are currently hidden by filters.")
    if ctx["errors"]:
        st.warning("Some cleaning steps could not be applied: " + "; ".join(ctx["errors"]))

    if filtered and view.empty:
        st.warning("No rows match the current sidebar filters. Widen or reset them to see "
                   "indicators and charts.")
        return

    working = view if filtered else df
    measures = charts.preferred_kpi_columns(df, types, limit=3)
    if measures:
        ui.section("Key indicators", "Mean values on the current view; sum and median below.", "📌")
        columns = st.columns(len(measures))
        for target, column in zip(columns, measures):
            values = charts.kpi_values(working, column)
            with target:
                st.metric(str(column), ui.fmt_num(values["Mean"]))
                st.caption(f"Sum {ui.fmt_num(values['Sum'])} · "
                           f"Median {ui.fmt_num(values['Median'])}")
    else:
        st.info("This dataset has no numeric measures, so no KPI cards are available yet.")

    st.divider()
    left, right = st.columns([1.05, 1])
    with left:
        ui.section("What stands out", "Automatic observations from the current view.", "💡")
        observations = charts.insights(working, types)
        if observations:
            for item in observations:
                ui.insight(item["icon"], item["title"], item["text"])
        else:
            st.caption("Not enough variation for automatic insights. Explore the Charts page.")
    with right:
        ui.section("Suggested next step", "The assistant picks charts that usually reveal "
                                           "the most about a new dataset.", "🧭")
        suggestions = charts.suggest_charts(working, types) if not working.empty else []
        built = 0
        for idea in suggestions:
            if built >= 2:
                break
            try:
                fig = charts.build_chart(working, idea["kind"], idea["x"], idea["y"],
                                         idea["color"], height=330)
            except Exception:
                continue
            ui.plot(fig, key=f"ov_sug_{built}")
            st.caption(f"{idea['why']}")
            built += 1
        if built == 0:
            st.caption("Add columns or apply cleaning steps to unlock chart suggestions.")

    if view.empty:
        st.warning("The current filters exclude every row. Relax a filter in the sidebar "
                   "to populate the charts.")
    st.markdown(
        f'<div class="pybi-foot">Source: {ctx["source_short"]} · '
        f'last refreshed {ui.timestamp()}</div>',
        unsafe_allow_html=True,
    )
