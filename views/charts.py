"""Chart studio: live builder, suggestions and pinning to the dashboard."""
from __future__ import annotations

import streamlit as st

from modules import charts as chartlib
from modules import dashboard, quality, ui

from . import common

COUNT_LABEL = "Count of rows"


def _reset_builder(prefix: str) -> None:
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(prefix):
            del st.session_state[key]


def _pin(spec: dict) -> None:
    specs = list(st.session_state.get("specs", []))
    if spec in specs:
        st.info("This exact chart is already pinned to the dashboard.")
        return
    st.session_state["specs"] = specs + [spec]
    st.toast("Chart pinned to the dashboard.", icon="📌")


def render(ctx: dict) -> None:
    if not common.empty_dataset_guard(ctx, "chart_reset"):
        return

    df = ctx["df"]
    fdf = ctx["fdf"]
    types = ctx["types"]
    token = ctx["token"]
    prefix = f"bc_{token}_"

    ui.page_header("Chart studio", "Build a chart, adjust every detail, then pin it to the "
                                   "dashboard or export a full report.")
    st.caption(f"Charts use the filtered view: {len(fdf):,} of {len(df):,} rows."
               + (" Adjust filters in the sidebar." if ctx["active_filters"] else ""))

    all_columns = list(df.columns)
    categorical = chartlib.category_columns(df, types, limit=15)
    numeric = quality.numeric_columns(df)
    measures = chartlib.preferred_kpi_columns(df, types, limit=8)
    if not all_columns:
        ui.empty_state("📊", "No columns available", "Reset the cleaning recipe to recover columns.")
        return

    control, preview = st.columns([0.38, 0.62], gap="large")

    with control:
        st.markdown("##### Chart settings")
        kind = st.selectbox("Chart type", list(chartlib.KINDS),
                            format_func=lambda key: chartlib.KINDS[key],
                            key=prefix + "kind")

        x = y = None
        show_y = kind not in {"histogram", "heatmap"}

        if kind != "heatmap":
            if kind == "scatter":
                x_options = numeric
                x_key = prefix + "x_num"
            elif kind in {"box", "violin"}:
                x_options = [None] + categorical
                x_key = prefix + "x_cat"
            else:
                x_options = all_columns
                x_key = prefix + "x_all"
            if not x_options or (len(x_options) == 1 and x_options[0] is None):
                st.warning("No suitable column for the X axis.")
            else:
                if kind == "scatter":
                    default_x = measures[0] if measures and measures[0] in x_options else x_options[-1]
                else:
                    default_x = categorical[0] if categorical else x_options[0]
                x = st.selectbox(
                    "X axis", x_options,
                    index=x_options.index(default_x) if default_x in x_options else 0,
                    format_func=lambda value: "No grouping" if value is None else str(value),
                    key=x_key,
                )

        if kind in {"scatter", "box", "violin"}:
            if not numeric:
                st.warning("This chart needs at least one numeric column.")
            else:
                default_y = measures[0] if measures and measures[0] in numeric else numeric[0]
                if default_y == x and len(numeric) > 1:
                    default_y = next(column for column in numeric if column != x)
                y = st.selectbox("Y axis (numeric)", numeric,
                                 index=numeric.index(default_y), key=prefix + "y_num")
        elif show_y:
            options = [None] + numeric
            default_y = measures[0] if measures and measures[0] in numeric else None
            if default_y == x:
                default_y = None
            y = st.selectbox(
                "Y axis", options,
                index=options.index(default_y) if default_y in options else 0,
                format_func=lambda value: COUNT_LABEL if value is None else str(value),
                key=prefix + "y",
                help="Pick a numeric measure, or keep 'Count of rows' to count records.",
            )

        color = None
        if kind != "heatmap":
            color_options = [None] + categorical
            color = st.selectbox(
                "Color / split by (optional)", color_options,
                format_func=lambda value: "None" if value is None else str(value),
                key=prefix + "color",
            )
            if color in {x, y}:
                st.caption("Color must differ from X and Y; it will be ignored.")
                color = None

        agg = "mean"
        if kind in {"bar", "line", "area"} and y is not None:
            agg_labels = list(chartlib.AGGREGATIONS.values())
            label = st.selectbox("Aggregation", agg_labels, key=prefix + "agg")
            agg = [key for key, value in chartlib.AGGREGATIONS.items() if value == label][0]

        top_n = 0
        sort_desc = True
        horizontal = False
        if kind == "bar":
            horizontal = st.checkbox("Horizontal bars", key=prefix + "horizontal")
            sort_desc = st.checkbox("Largest first", value=True, key=prefix + "sort")
            top_n = st.number_input("Show top N categories (0 = all)", min_value=0, max_value=100,
                                    value=0, step=1, key=prefix + "topn")

        bins = 30
        if kind == "histogram":
            bins = st.slider("Number of bins", 5, 80, 30, key=prefix + "bins")

        with st.expander("🎨 Title, labels and colours", expanded=False):
            palette = st.selectbox("Palette", list(chartlib.PALETTES),
                                   key=prefix + "palette")
            title = st.text_input("Chart title", key=prefix + "title",
                                  placeholder="Leave empty for an automatic title")
            xlabel = st.text_input("X axis label", key=prefix + "xlabel")
            ylabel = st.text_input("Y axis label", key=prefix + "ylabel")

        st.button("Reset chart options", key=prefix + "reset", on_click=_reset_builder,
                  args=(prefix,), width="stretch")

    fig = None
    error = None
    if kind == "scatter" and x is not None and x == y:
        error = "A scatter plot needs two different numeric columns."
    elif fdf.empty:
        error = "The sidebar filters exclude every row."
    else:
        try:
            fig = chartlib.build_chart(
                fdf, kind, x, y, color, agg,
                title=title.strip() or None,
                xlabel=xlabel.strip() or None,
                ylabel=ylabel.strip() or None,
                palette=palette, top_n=int(top_n) or None,
                sort_desc=sort_desc, horizontal=horizontal, bins=int(bins),
            )
        except Exception as exc:
            error = str(exc)

    with preview:
        st.markdown("##### Preview")
        if error:
            st.warning(error)
        elif fig is not None:
            with st.container(border=True):
                ui.plot(fig, key=prefix + "preview")
            spec = dashboard.make_spec(
                kind=kind, x=x, y=y, color=color, agg=agg,
                title=title.strip() or None,
                xlabel=xlabel.strip() or None,
                ylabel=ylabel.strip() or None,
                palette=palette, top_n=int(top_n) or None,
                sort_desc=sort_desc, horizontal=horizontal, bins=int(bins),
            )
            actions = st.columns([1, 1])
            if actions[0].button("📌 Pin to dashboard", key=prefix + "pin", type="primary"):
                _pin(spec)
            st.caption(f"{len(st.session_state.get('specs', []))} chart(s) currently pinned.")
        else:
            ui.empty_state("📈", "Nothing to draw yet", "Choose compatible columns to preview a chart.")

    st.divider()
    st.subheader("💡 Suggested charts")
    st.caption("Rule-based suggestions from the column types in this dataset. "
               "Pin any chart, then refine it in Dashboard.")
    if fdf.empty:
        st.info("The sidebar filters exclude every row, so there is nothing to suggest.")
        return
    ideas = chartlib.suggest_charts(df, types)
    if not ideas:
        st.info("No suggestions for this dataset. Build a custom chart above.")
        return
    columns = st.columns(2)
    for index, idea in enumerate(ideas):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{idea['title']}**")
                st.caption(idea["why"])
                try:
                    suggestion_fig = chartlib.build_chart(
                        fdf, idea["kind"], idea["x"], idea["y"], idea["color"], height=320)
                except Exception as exc:
                    st.info(f"Unavailable: {exc}")
                else:
                    ui.plot(suggestion_fig, key=f"sug_{token}_{index}")
                    if st.button("📌 Add to dashboard", key=f"sug_pin_{token}_{index}"):
                        _pin(dashboard.make_spec(
                            kind=idea["kind"], x=idea["x"], y=idea["y"],
                            color=idea["color"], title=idea["title"]))
