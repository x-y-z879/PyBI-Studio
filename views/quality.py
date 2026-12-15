"""Quality page: health score, missing data, duplicates, outliers and fixes."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import charts, quality, ui

from . import common


_FIX_STEPS = {
    "numeric": lambda column: {"op": "convert_type", "column": column, "target": "numeric"},
    "datetime": lambda column: {"op": "convert_type", "column": column, "target": "datetime"},
    "trim": lambda column: {"op": "trim_whitespace", "columns": [column]},
    "drop": lambda column: {"op": "drop_columns", "columns": [column]},
}


def render(ctx: dict) -> None:
    if not common.empty_dataset_guard(ctx, "q_reset"):
        return

    df, types = ctx["df"], ctx["types"]
    ui.page_header("Data quality", "Find missing values, duplicates, outliers and inconsistencies "
                                   "before you analyse or model the data.")
    summary = ctx["summary"]
    outliers = quality.outlier_report(df)
    issues = quality.inconsistencies(df, types)

    gauge_col, metric_col = st.columns([1, 2.6])
    with gauge_col, st.container(border=True):
        ui.plot(charts.quality_gauge(summary["quality_score"]), key="q_gauge")
    with metric_col:
        r1 = st.columns(2)
        r1[0].metric("Missing cells", f"{summary['missing_pct']:.1f}%",
                     help=f"{summary['total_missing']:,} empty cells")
        r1[1].metric("Duplicate rows", ui.fmt_int(summary["duplicates"]))
        r2 = st.columns(2)
        r2[0].metric("Outliers (IQR)", ui.fmt_int(summary["outliers"]))
        r2[1].metric("Suggested fixes", ui.fmt_int(len(issues)))
        st.caption("The score blends missing cells (60%), duplicates (20%) and IQR outliers "
                   "(20%). A score above 85 is usually safe for analysis.")

    st.divider()
    st.subheader("🧩 Suggested fixes")
    if issues:
        table = pd.DataFrame([
            {"column": item["column"], "issue": item["issue"], "detail": item["detail"],
             "fix": quality.parse_action_label(item["action"])}
            for item in issues
        ])
        st.dataframe(table, width="stretch", hide_index=True)
        labels = [f"{item['column']} — {quality.parse_action_label(item['action'])}"
                  for item in issues]
        choice = st.selectbox("Apply a suggested fix", range(len(labels)),
                              format_func=lambda index: labels[index],
                              key=f"q_fix_{ctx['token']}")
        if st.button("Apply fix", key=f"q_fix_btn_{ctx['token']}", type="primary"):
            item = issues[int(choice)]
            step = _FIX_STEPS[item["action"]](item["column"])
            common.try_add_step(df, step, f"Applied fix on '{item['column']}'.")
    else:
        st.success("No structural inconsistencies detected. "
                   "Numbers and dates are stored with sensible types.")

    with st.expander("🕳️ Missing values", expanded=False):
        report = quality.missing_report(df, types)
        st.dataframe(report, width="stretch", hide_index=True)
        ui.plot(charts.missing_chart(report), key="q_missing")

    with st.expander("📑 Duplicate rows", expanded=False):
        duplicates = int(df.duplicated().sum())
        if duplicates == 0:
            st.success("No fully duplicated rows.")
        else:
            st.warning(f"{duplicates:,} rows repeat an earlier row exactly.")
            preview = df[df.duplicated(keep=False)].head(20)
            st.dataframe(preview, width="stretch", hide_index=True)
            st.caption(f"Preview shows up to 20 of {len(df[df.duplicated(keep=False)]):,} "
                       "participating rows.")
            if st.button("Remove duplicate rows", key=f"q_dup_{ctx['token']}"):
                common.try_add_step(df, {"op": "drop_duplicates"},
                                    "Removed duplicate rows.")

    with st.expander("🎯 Outliers (IQR rule)", expanded=False):
        if outliers.empty:
            st.info("No numeric columns with enough variation to evaluate.")
        else:
            st.dataframe(outliers.round(3), width="stretch", hide_index=True)
            flagged = outliers[outliers["outliers"] > 0]["column"].tolist()
            if not flagged:
                st.success("No outliers detected in the eligible numeric columns.")
            else:
                st.caption("A value is an outlier if it lies outside "
                           "Q1 − 1.5·IQR … Q3 + 1.5·IQR. Discrete columns are skipped.")
                selected = st.selectbox("Inspect a column", flagged,
                                        key=f"q_out_col_{ctx['token']}")
                try:
                    ui.plot(charts.build_chart(df, "box", None, selected, height=360),
                            key=f"q_out_box_{ctx['token']}")
                except Exception as exc:
                    st.info(str(exc))
                method = st.radio("Treatment", ["Cap to the bounds", "Remove those rows"],
                                  horizontal=True, key=f"q_out_method_{ctx['token']}")
                op = "cap" if method.startswith("Cap") else "remove"
                if st.button("Apply outlier treatment", key=f"q_out_apply_{ctx['token']}"):
                    common.try_add_step(
                        df,
                        {"op": "handle_outliers", "columns": [selected], "method": op},
                        f"Handled outliers in '{selected}'.",
                    )

    st.caption("Every action is recorded as a step in the Cleaning page, where you can undo "
               "or reset it. The uploaded file is never modified.")
