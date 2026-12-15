"""Dashboard page: configurable KPIs, pinned charts and report exports."""
from __future__ import annotations

import streamlit as st

from modules import charts, dashboard, quality, ui

from . import common


def _clear_specs() -> None:
    st.session_state["specs"] = []
    st.session_state.pop("_html_report", None)
    st.session_state.pop("_excel_report", None)


def render(ctx: dict) -> None:
    if not common.empty_dataset_guard(ctx, "dash_reset"):
        return

    df, fdf, token = ctx["df"], ctx["fdf"], ctx["token"]
    specs = list(st.session_state.get("specs", []))
    ui.page_header("Dashboard", "Combine KPIs and charts into a report you can export and share.")

    if ctx["active_filters"]:
        st.caption("Filters are active: " + " · ".join(ctx["active_filters"]))
        ui.chips(ctx["active_filters"], tone="warn")
    else:
        st.caption("No filters applied. Dashboard uses the full cleaned dataset.")
    if fdf.empty:
        st.warning("The sidebar filters exclude every row. Relax or reset a filter to build "
                   "the dashboard.")
        return

    # ---------------- KPI configuration ----------------
    numeric = quality.numeric_columns(df)
    st.markdown("#### Key indicators")
    if not numeric:
        st.info("No numeric columns are available for KPI cards.")
        config = dashboard.kpi_config()
    else:
        defaults = [c for c in ctx["kpi_cols"] if c in numeric][:3]
        kpi_cols = st.columns([3, 1.4])
        selected = kpi_cols[0].multiselect(
            "KPI columns", numeric, default=defaults,
            max_selections=4, key=f"dash_kpi_cols_{token}",
            help="Up to four numeric measures shown as headline cards.",
        )
        stat = kpi_cols[1].selectbox("Statistic", dashboard.KPI_STATS, index=0,
                                     key=f"dash_kpi_stat_{token}")
        config = dashboard.kpi_config(selected, stat)
        kpis = dashboard.kpi_values(fdf, config)
        if not kpis:
            st.caption("Select at least one column to show KPI cards.")
        else:
            cards = st.columns(len(kpis))
            for card, (column, value, stat_label) in zip(cards, kpis):
                with card:
                    st.metric(f"{column} · {stat_label}", ui.fmt_num(value))
                    if stat_label != "Sum":
                        values = charts.kpi_values(fdf, column)
                        st.caption(f"Sum {ui.fmt_num(values['Sum'])} · "
                                   f"Median {ui.fmt_num(values['Median'])}")

    st.divider()
    header = st.columns([3, 1])
    header[0].markdown(f"#### Charts on this dashboard ({len(specs)})")
    if specs:
        header[1].button("Clear all", key=f"dash_clear_{token}", on_click=_clear_specs,
                         width="stretch")

    if not specs:
        ui.empty_state("🧩", "Your dashboard is empty",
                       "Open the Chart Studio, choose a visualization and press "
                       "'Pin to dashboard'. Suggested charts can also be pinned in one click.")
    else:
        figures, errors = dashboard.build_all(fdf, specs)
        for message in errors:
            st.warning(f"Skipped: {message}")
        columns = st.columns(2)
        for position, (spec, fig) in enumerate(figures):
            with columns[position % 2]:
                with st.container(border=True):
                    ui.plot(fig, key=f"dash_{token}_{position}")
                    try:
                        spec_index = specs.index(spec)
                    except ValueError:
                        spec_index = -1
                    meta = st.columns([3, 1])
                    meta[0].caption(f"{dashboard.default_title(spec)}")
                    if spec_index >= 0 and meta[1].button(
                            "Remove", key=f"dash_rm_{token}_{spec_index}"):
                        st.session_state["specs"] = specs[:spec_index] + specs[spec_index + 1:]
                        ui.flash("Chart removed from the dashboard.")
                        st.rerun()

    # ---------------- exports ----------------
    st.divider()
    st.subheader("📤 Export & share")
    st.caption("Reports are generated on demand and respect the current filters and charts. "
               "Rebuild them after making changes.")
    export_cols = st.columns(3)

    with export_cols[0]:
        if st.button("Build HTML report", key=f"dash_html_build_{token}", width="stretch"):
            with st.spinner("Rendering an offline HTML report…"):
                report = dashboard.export_html(
                    fdf, specs, config, ctx["active_filters"],
                    dataset_name=ctx["display_name"],
                )
            st.session_state["_html_report"] = report.encode("utf-8")
        html_bytes = st.session_state.get("_html_report")
        if html_bytes:
            st.download_button(
                "⬇️ Download HTML report", html_bytes,
                file_name="pybi_report.html", mime="text/html",
                key=f"dash_html_dl_{token}", width="stretch",
            )
            st.caption(f"{len(html_bytes) / 1e6:.1f} MB · self-contained, works offline")

    with export_cols[1]:
        if st.button("Build Excel workbook", key=f"dash_xlsx_build_{token}", width="stretch"):
            with st.spinner("Building the workbook…"):
                workbook = dashboard.export_excel(fdf, config, specs)
            st.session_state["_excel_report"] = workbook
        excel_bytes = st.session_state.get("_excel_report")
        if excel_bytes:
            st.download_button(
                "⬇️ Download Excel workbook", excel_bytes,
                file_name="pybi_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"dash_xlsx_dl_{token}", width="stretch",
            )
            st.caption(f"{len(excel_bytes) / 1e3:.0f} KB · data, summary, KPIs and chart list")

    with export_cols[2]:
        st.download_button(
            "⬇️ Dashboard config (JSON)",
            dashboard.to_json(specs),
            file_name="pybi_dashboard.json",
            mime="application/json",
            disabled=not specs,
            key=f"dash_json_dl_{token}", width="stretch",
        )
        st.caption("Save the layout and reload it on another dataset with the same columns.")

    with st.expander("📥 Load a dashboard configuration", expanded=False):
        uploaded = st.file_uploader("Dashboard JSON", type=["json"],
                                    key=f"dash_up_{token}")
        if uploaded is not None and st.button("Apply configuration",
                                              key=f"dash_apply_{token}"):
            try:
                loaded = dashboard.from_json(uploaded.getvalue().decode("utf-8"))
            except Exception as exc:
                st.error(f"Invalid dashboard file: {exc}")
            else:
                st.session_state["specs"] = loaded
                st.session_state.pop("_html_report", None)
                st.session_state.pop("_excel_report", None)
                ui.flash(f"Loaded {len(loaded)} chart(s) into the dashboard.")
                st.rerun()

    st.caption("Charts that reference missing columns are skipped with a warning instead of "
               "breaking the dashboard — useful when you reuse a configuration on new data.")
