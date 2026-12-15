"""Cleaning workspace: reversible operations and a replayable recipe."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import quality, recipe, ui

from . import common


def _undo_last() -> None:
    steps = list(st.session_state.get("steps", []))
    if steps:
        st.session_state["steps"] = steps[:-1]


def _remove_step(index: int) -> None:
    steps = list(st.session_state.get("steps", []))
    if 0 <= index < len(steps):
        st.session_state["steps"] = steps[:index] + steps[index + 1:]


def render(ctx: dict) -> None:
    df, types, token = ctx["df"], ctx["types"], ctx["token"]
    original = ctx["original"]
    steps = list(st.session_state.get("steps", []))
    ui.page_header("Data cleaning", "Fix problems with reversible steps. The original upload is "
                                    "never modified.")

    headline = st.columns(4)
    headline[0].metric("Working rows", ui.fmt_int(len(df)))
    headline[1].metric("Columns", ui.fmt_int(df.shape[1] if not df.empty else 0))
    headline[2].metric("Missing cells", ui.fmt_int(int(df.isna().sum().sum())))
    headline[3].metric("Recipe steps", ui.fmt_int(len(steps)))
    st.caption(f"Original dataset: {len(original):,} rows × {original.shape[1]} columns. "
               f"Current dataset: {len(df):,} rows × {df.shape[1]} columns.")

    if ctx["errors"]:
        for message in ctx["errors"]:
            st.warning(message)
    if df.empty:
        st.error("Every row has been removed. Reset the recipe below to recover the data.")
        st.button("Reset cleaning steps", key=f"cl_empty_reset_{token}", type="primary",
                  on_click=common.reset_cleaning)

    missing_columns = [c for c in df.columns if df[c].isna().any()]
    numeric_columns = quality.numeric_columns(df)
    text_columns = [c for c in df.columns
                    if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])]

    left, right = st.columns(2, gap="large")

    with left, st.expander("🕳️ Fill missing values", expanded=not df.empty and bool(missing_columns)):
        if not missing_columns:
            st.success("No missing values in the working dataset.")
        else:
            column = st.selectbox("Column", missing_columns, key=f"cl_fill_col_{token}")
            missing_count = int(df[column].isna().sum())
            st.caption(f"{missing_count:,} missing value(s) in '{column}'.")
            is_numeric = types.get(column) == "numeric"
            methods = ["Mean", "Median", "Mode", "Custom value"] if is_numeric else ["Mode", "Custom value"]
            method_label = st.selectbox("Fill with", methods, key=f"cl_fill_method_{token}_{column}")
            method = {"Mean": "mean", "Median": "median", "Mode": "mode",
                      "Custom value": "value"}[method_label]
            value = None
            if method == "value":
                value = st.text_input("Custom value", key=f"cl_fill_value_{token}_{column}",
                                      placeholder="e.g. 0 or Unknown")
            if st.button("Apply fill", key=f"cl_fill_btn_{token}", type="primary"):
                common.try_add_step(df, {"op": "fill_missing", "column": column,
                                         "method": method, "value": value},
                                    f"Filled missing values in '{column}'.")

    with right, st.expander("📑 Duplicate rows", expanded=False):
        subset = st.multiselect("Compare using these columns (empty = all columns)",
                                list(df.columns), key=f"cl_dup_cols_{token}")
        keep_label = st.radio("Keep", ["First occurrence", "Last occurrence"], horizontal=True,
                              key=f"cl_dup_keep_{token}")
        try:
            duplicates = int(df.duplicated(subset=subset or None,
                                            keep="first" if keep_label.startswith("First") else "last").sum())
        except Exception:
            duplicates = 0
        st.caption(f"{duplicates:,} duplicate row(s) would be removed.")
        if st.button("Remove duplicates", key=f"cl_dup_btn_{token}", type="primary",
                     disabled=duplicates == 0):
            common.try_add_step(
                df,
                {"op": "drop_duplicates", "subset": subset or None,
                 "keep": "first" if keep_label.startswith("First") else "last"},
                "Removed duplicate rows.",
            )

    with left, st.expander("🗑️ Drop rows with missing values", expanded=False):
        subset = st.multiselect("Only these columns (empty = any column)",
                                list(df.columns), key=f"cl_dropna_cols_{token}")
        how_label = st.radio("Require missing values in", ["Any selected column", "All selected columns"],
                             horizontal=True, key=f"cl_dropna_how_{token}")
        st.caption("Rows with missing values are removed from the working dataset. "
                   "The original data stays untouched.")
        if st.button("Drop rows", key=f"cl_dropna_btn_{token}",
                     disabled=df.empty or df.isna().sum().sum() == 0):
            common.try_add_step(df, {"op": "drop_missing_rows",
                                     "columns": subset or None,
                                     "how": "any" if how_label.startswith("Any") else "all"},
                                "Dropped rows with missing values.")

    with right, st.expander("🎯 Outliers", expanded=False):
        candidates = [c for c in numeric_columns if df[c].dropna().nunique() > 10]
        if not candidates:
            st.info("No numeric column with enough variation for the IQR rule.")
        else:
            outlier_table = quality.outlier_report(df)
            flagged = (outlier_table.loc[outlier_table["outliers"] > 0, "column"].tolist()
                       if not outlier_table.empty else [])
            columns = st.multiselect(
                "Numeric columns", candidates,
                default=[c for c in flagged if c in candidates][:5],
                key=f"cl_out_cols_{token}",
            )
            method = st.radio("Treatment", ["Cap values to the bounds", "Remove affected rows"],
                              horizontal=True, key=f"cl_out_method_{token}")
            if st.button("Treat outliers", key=f"cl_out_btn_{token}", disabled=not columns):
                common.try_add_step(
                    df,
                    {"op": "handle_outliers", "columns": columns,
                     "method": "cap" if method.startswith("Cap") else "remove"},
                    f"Treated outliers in {len(columns)} column(s).",
                )

    with left, st.expander("🔄 Convert a column type", expanded=False):
        if not df.columns.empty:
            column = st.selectbox("Column", list(df.columns), key=f"cl_type_col_{token}")
            target_label = st.selectbox("Convert to", ["Numeric", "Date/time", "Boolean", "Text"],
                                        key=f"cl_type_target_{token}")
            target = {"Numeric": "numeric", "Date/time": "datetime",
                      "Boolean": "boolean", "Text": "text"}[target_label]
            st.caption(f"Current type: {types.get(column, 'unknown')}. "
                       "Unparseable values become missing.")
            if st.button("Convert", key=f"cl_type_btn_{token}"):
                step = {"op": "convert_type", "column": column, "target": target}
                try:
                    preview = recipe.apply_step(df, step)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    lost = int(df[column].notna().sum() - preview[column].notna().sum())
                    message = f"Converted '{column}' to {target}."
                    if lost > 0:
                        message += f" {lost:,} value(s) could not be parsed and became missing."
                    common.add_step(step, message)

    with right, st.expander("✍️ Replace a value", expanded=False):
        if not df.columns.empty:
            column = st.selectbox("Column", list(df.columns), key=f"cl_rep_col_{token}")
            old = st.text_input("Existing value", key=f"cl_rep_old_{token}",
                                placeholder="Exact value to find")
            new = st.text_input("New value", key=f"cl_rep_new_{token}",
                                placeholder="Replacement")
            to_missing = st.checkbox("Turn matching cells into missing values",
                                     key=f"cl_rep_missing_{token}")
            if st.button("Replace", key=f"cl_rep_btn_{token}"):
                common.try_add_step(
                    df,
                    {"op": "replace_values", "column": column, "old": old,
                     "new": None if to_missing else new},
                    f"Replaced values in '{column}'.",
                )

    with left, st.expander("✂️ Trim whitespace", expanded=False):
        columns = st.multiselect("Text columns", text_columns, default=text_columns,
                                 key=f"cl_trim_cols_{token}")
        if st.button("Trim whitespace", key=f"cl_trim_btn_{token}", disabled=not columns):
            common.try_add_step(df, {"op": "trim_whitespace", "columns": columns},
                                f"Trimmed whitespace in {len(columns)} column(s).")

    with right, st.expander("🏷️ Rename a column", expanded=False):
        if not df.columns.empty:
            column = st.selectbox("Column", list(df.columns), key=f"cl_ren_col_{token}")
            new_name = st.text_input("New name", key=f"cl_ren_new_{token}")
            if st.button("Rename", key=f"cl_ren_btn_{token}"):
                common.try_add_step(df, {"op": "rename_column", "column": column,
                                         "new_name": new_name},
                                    f"Renamed '{column}'.")

    with left, st.expander("🧱 Drop columns", expanded=False):
        columns = st.multiselect("Columns to drop", list(df.columns),
                                 key=f"cl_drop_cols_{token}")
        st.caption("At least one column must remain.")
        if st.button("Drop selected columns", key=f"cl_drop_btn_{token}", disabled=not columns):
            common.try_add_step(df, {"op": "drop_columns", "columns": columns},
                                f"Dropped {len(columns)} column(s).")

    with right, st.expander("🧹 Drop constant columns", expanded=False):
        constants = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
        if constants:
            ui.chips(constants, tone="warn")
            st.caption("These columns have a single distinct value and add no information.")
        else:
            st.success("No constant columns found.")
        if st.button("Drop constant columns", key=f"cl_const_btn_{token}",
                     disabled=not constants or df.empty):
            common.try_add_step(df, {"op": "drop_constant_columns"},
                                "Dropped constant columns.")

    st.divider()
    st.subheader("🧾 Cleaning recipe")
    steps = list(st.session_state.get("steps", []))
    if not steps:
        st.info("No steps yet. Every action you apply is recorded here and can be undone.")
    else:
        for index, step in enumerate(steps):
            row = st.columns([0.88, 0.12])
            row[0].write(f"{index + 1}. {recipe.describe(step)}")
            if row[1].button("✕", key=f"cl_rm_{token}_{index}", help="Remove this step"):
                _remove_step(index)
                ui.flash("Removed the cleaning step.")
                st.rerun()
        actions = st.columns([1, 1, 2])
        actions[0].button("↩️ Undo last step", key=f"cl_undo_{token}",
                          on_click=_undo_last)
        actions[1].button("♻️ Reset all", key=f"cl_reset_{token}",
                          on_click=common.reset_cleaning)

    st.subheader("💾 Save & export")
    save = st.columns([1, 1, 1])
    save[0].download_button(
        "⬇️ Cleaned data (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="pybi_cleaned_data.csv",
        mime="text/csv",
        key=f"cl_dl_csv_{token}",
    )
    save[1].download_button(
        "⬇️ Cleaning recipe (JSON)",
        recipe.to_json(steps),
        file_name="pybi_recipe.json",
        mime="application/json",
        disabled=not steps,
        key=f"cl_dl_recipe_{token}",
    )
    with save[2]:
        uploaded = st.file_uploader("Load a recipe", type=["json"], key=f"cl_up_recipe_{token}")
        if uploaded is not None and st.button("Apply loaded recipe", key=f"cl_apply_recipe_{token}"):
            try:
                loaded = recipe.from_json(uploaded.getvalue().decode("utf-8"))
            except Exception as exc:
                st.error(f"Invalid recipe: {exc}")
            else:
                st.session_state["steps"] = loaded
                st.session_state.pop("ml_result", None)
                ui.flash(f"Loaded a recipe with {len(loaded)} step(s).")
                st.rerun()

    st.caption("Tip: recipes are portable. Save one, reset the data, then load it again to "
               "reproduce the same transformation on a fresh upload.")
