"""Helpers shared by the page views."""
from __future__ import annotations

import streamlit as st

from modules import recipe, ui


def reset_cleaning() -> None:
    st.session_state["steps"] = []
    st.session_state.pop("ml_result", None)


def add_step(step: dict, message: str) -> None:
    st.session_state["steps"] = list(st.session_state.get("steps", [])) + [step]
    ui.flash(message)
    st.rerun()


def try_add_step(df, step: dict, message: str) -> None:
    """Validate a step by running it once, then record it in the recipe."""
    try:
        preview = recipe.apply_step(df, step)
    except Exception as exc:
        st.error(str(exc))
        return
    rows, columns = preview.shape
    add_step(step, f"{message} The dataset now has {rows:,} rows and {columns} columns.")


def empty_dataset_guard(ctx: dict, key: str) -> bool:
    """Protect pages that cannot work on an empty table."""
    if not ctx["df"].empty:
        return True
    ui.empty_state(
        "🧹",
        "The working dataset has no rows",
        "Your cleaning recipe removed every row. Reset or undo the last steps to continue.",
    )
    st.button("Reset cleaning steps", key=key, on_click=reset_cleaning, type="primary")
    return False


def not_enough_rows(ctx: dict, minimum: int, key: str) -> bool:
    if len(ctx["df"]) >= minimum:
        return True
    ui.empty_state(
        "📉",
        "Not enough rows",
        f"This page needs at least {minimum} rows; the working dataset has {len(ctx['df'])}.",
    )
    st.button("Reset cleaning steps", key=key, on_click=reset_cleaning)
    return False
