"""PyBI Studio — a no-code workspace to explore, clean, visualise and predict."""
from __future__ import annotations

import hashlib
import html
import logging
from pathlib import Path

import streamlit as st

from modules import charts, filters, loader, quality, recipe, ui
from views import charts as charts_view
from views import cleaning as cleaning_view
from views import dashboard as dashboard_view
from views import data as data_view
from views import ml as ml_view
from views import overview as overview_view
from views import quality as quality_view

logger = logging.getLogger("pybi")

st.set_page_config(
    page_title="PyBI Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

PAGES = {
    "🏠 Overview": overview_view.render,
    "📂 Data": data_view.render,
    "🔍 Quality": quality_view.render,
    "🧹 Cleaning": cleaning_view.render,
    "📊 Charts": charts_view.render,
    "🧩 Dashboard": dashboard_view.render,
    "🤖 Machine Learning": ml_view.render,
}

FEATURED_SAMPLES = [
    "retail_sales.csv",
    "titanic.csv",
    "tips.csv",
    "penguins.csv",
    "students_dirty.csv",
    "gapminder.csv",
]

# Widget state that belongs to one dataset and must not leak into the next one.
DATASET_KEY_PREFIXES = (
    "flt_", "bc_", "ov_", "data_", "q_", "cl_", "charts_", "dash_", "ml_",
    "sugg_", "pred_", "_html_report", "_excel_report",
)


def _reset_dataset_state() -> None:
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(DATASET_KEY_PREFIXES):
            del st.session_state[key]
    st.session_state["steps"] = []
    st.session_state["specs"] = []
    st.session_state.pop("ml_result", None)


def _open_sample(name: str) -> None:
    st.session_state["source_mode"] = "Sample dataset"
    st.session_state["sample_choice"] = name


def _sample_label(samples: list[dict], name: str) -> str:
    for sample in samples:
        if sample["file"] == name:
            return sample["label"]
    return name


def _load_failed(exc: Exception, source: str) -> None:
    st.sidebar.error(f"Could not read {source}.")
    st.error(f"**Could not read {source}.**\n\n{exc}")
    with st.expander("Technical details"):
        st.exception(exc)


def _landing(samples: list[dict], notice: str | None = None) -> None:
    ui.hero(
        "Business intelligence, without code",
        "Turn a spreadsheet into decisions",
        "Import a dataset, audit its quality, clean it with reversible steps, "
        "build charts and a shareable dashboard, then train a baseline model.",
    )
    if notice:
        st.warning(notice)

    st.markdown("#### Start in one click")
    by_name = {sample["file"]: sample for sample in samples}
    cols = st.columns(3)
    for i, name in enumerate(FEATURED_SAMPLES):
        sample = by_name.get(name)
        if sample is None:
            continue
        try:
            rows, columns = loader.sample_shape(
                name, Path(sample["path"]).stat().st_mtime)
            shape = f"{rows:,} rows · {columns} columns"
        except Exception:  # a broken sample should not break the landing page
            shape = "Bundled dataset"
        with cols[i % 3].container(border=True):
            st.markdown(f"**{sample['label']}**")
            st.markdown(
                f'<p class="pybi-sample-desc">{html.escape(sample["description"])}</p>',
                unsafe_allow_html=True,
            )
            st.caption(f"🗂️ {shape}")
            st.button(
                "Open dataset",
                key=f"landing_open_{name}",
                on_click=_open_sample,
                args=(name,),
                width="stretch",
            )

    st.divider()
    steps = st.columns(4)
    for column, (icon, title, text) in zip(
        steps,
        [
            ("📥", "Import", "CSV, TSV, Excel, JSON or Parquet — from disk or the sample library."),
            ("🧹", "Prepare", "Fix missing values, duplicates, types and outliers with an undoable recipe."),
            ("📊", "Explore", "Suggested and custom charts with live filters, then pin the best ones."),
            ("🤖", "Predict", "Train a leakage-checked baseline model and read the result in plain language."),
        ],
    ):
        with column:
            ui.insight(icon, title, text)

    st.caption(
        f"Supported formats: {loader.FORMAT_HELP}. You can also pick any bundled "
        "dataset from the sidebar."
    )
    st.markdown(
        '<p class="pybi-foot">PyBI Studio · built with Streamlit, pandas, Plotly and scikit-learn</p>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- sidebar data
with st.sidebar:
    st.markdown(
        '<div class="pybi-brand"><div class="logo">📊</div><div>'
        '<div class="name">PyBI Studio</div>'
        '<div class="sub">Data intelligence, no code</div></div></div>',
        unsafe_allow_html=True,
    )
    nav_slot = st.container()
    st.markdown("#### 🗂️ Data source")
    samples = loader.list_samples()
    source_mode = st.radio(
        "Data source",
        ["Sample dataset", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
        key="source_mode",
    )

ctx = None
sig = None
display_name = "dataset"
source_label = "dataset"
source_short = "dataset"
load_callable = None
load_error = None

if source_mode == "Sample dataset":
    if not samples:
        st.sidebar.warning("No sample datasets found in the data folder.")
    else:
        sample_names = [sample["file"] for sample in samples]
        choice = st.sidebar.selectbox(
            "Sample dataset",
            [None] + sample_names,
            index=0,
            format_func=lambda name: ("Choose a sample…" if name is None
                                      else _sample_label(samples, name)),
            key="sample_choice",
        )
        if choice is not None:
            selected = next(s for s in samples if s["file"] == choice)
            if selected["description"]:
                st.sidebar.caption(selected["description"])
            path = Path(selected["path"])
            try:
                stat = path.stat()
                sig = f"sample|{choice}|{stat.st_size}|{stat.st_mtime_ns}"
            except OSError:
                sig = f"sample|{choice}"
            display_name = selected["label"]
            source_label = f"Sample library · {choice}"
            source_short = choice
            load_callable = lambda name=choice: loader.load_sample(name)  # noqa: E731
else:
    uploaded = st.sidebar.file_uploader(
        "Upload a dataset",
        type=loader.UPLOAD_TYPES,
        key="uploader",
        help=f"Supported formats: {loader.FORMAT_HELP}.",
    )
    if uploaded is not None:
        file_id = getattr(uploaded, "file_id", None) or f"{uploaded.name}-{uploaded.size}"
        suffix = Path(uploaded.name).suffix.lower()
        sheet = None
        if suffix in {".xlsx", ".xlsm"}:
            sheet_key = f"sheets_{file_id}"
            if sheet_key not in st.session_state:
                try:
                    st.session_state[sheet_key] = loader.excel_sheets(
                        uploaded.getvalue())
                except Exception as exc:
                    st.session_state[sheet_key] = []
                    load_error = exc
            sheets = st.session_state[sheet_key]
            if len(sheets) > 1:
                sheet = st.sidebar.selectbox(
                    "Worksheet", sheets, key=f"sheet_{file_id}")
            elif sheets:
                sheet = sheets[0]
        sig = f"upload|{file_id}|{sheet or ''}"
        display_name = Path(uploaded.name).stem.replace("_", " ").replace("-", " ").title()
        source_label = f"Upload · {uploaded.name}"
        source_short = uploaded.name
        raw = uploaded.getvalue()
        load_callable = lambda data=raw, name=uploaded.name, sheet=sheet: (  # noqa: E731
            loader.read_any(data, name, sheet)
        )

# ------------------------------------------------------------- dataset loading
if load_callable is None:
    if source_mode == "Upload file":
        st.sidebar.caption(f"Supported formats: {loader.FORMAT_HELP}.")
    _landing(
        samples,
        notice=(
            f"This file could not be opened: {load_error}"
            if load_error else None
        ),
    )
    st.stop()

if sig != st.session_state.get("dataset_sig"):
    if load_error is not None:
        _load_failed(load_error, source_short)
        st.stop()
    try:
        with st.spinner(f"Reading {source_short}…"):
            original = load_callable()
    except Exception as exc:
        logger.exception("Failed to load %s", source_short)
        _load_failed(exc, source_short)
        st.stop()
    _reset_dataset_state()
    st.session_state["dataset_sig"] = sig
    st.session_state["original"] = original
    st.session_state["display_name"] = display_name
    st.session_state["source_label"] = source_label
    st.session_state["source_short"] = source_short
    ui.flash(
        f"Loaded **{display_name}** — {original.shape[0]:,} rows × "
        f"{original.shape[1]:,} columns."
    )

original = st.session_state["original"]
display_name = st.session_state.get("display_name", display_name)
source_label = st.session_state.get("source_label", source_label)
source_short = st.session_state.get("source_short", source_short)

steps = st.session_state.setdefault("steps", [])
st.session_state.setdefault("specs", [])

df, recipe_errors = recipe.apply_recipe(original, steps)
types = quality.column_types(df)
summary = quality.summary(df, types)
token = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:10]

with nav_slot:
    st.markdown("#### 🧭 Workspace")
    page = st.radio(
        "Page",
        list(PAGES),
        label_visibility="collapsed",
        key="nav_page",
    )

st.sidebar.divider()
st.sidebar.markdown(f"**{display_name}**")
if source_mode == "Upload file":
    st.sidebar.caption(source_label)
st.sidebar.caption(
    f"🧮 {summary['rows']:,} rows · {summary['columns']} columns · "
    f"{ui.fmt_bytes(summary['memory_bytes'])} in memory"
)
if steps:
    st.sidebar.caption(f"🧾 {len(steps)} cleaning step(s) applied")

fdf, active_filters = filters.render(df, types, token)
if active_filters:
    st.sidebar.caption(f"Filtered view: {len(fdf):,} of {len(df):,} rows")

ctx = {
    "display_name": display_name,
    "source": source_label,
    "source_short": source_short,
    "original": original,
    "df": df,
    "fdf": fdf,
    "types": types,
    "summary": summary,
    "errors": recipe_errors,
    "token": token,
    "active_filters": active_filters,
    "memory_bytes": summary["memory_bytes"],
    "kpi_cols": charts.preferred_kpi_columns(df, types),
}

ui.show_flash()
if recipe_errors:
    st.warning(
        "Some cleaning steps could not be applied to this dataset: "
        + "; ".join(recipe_errors)
    )

try:
    PAGES[page](ctx)
except Exception as exc:  # keep the workspace usable if one page fails
    logger.exception("Page %s failed", page)
    st.error(
        "This page hit an unexpected problem. The rest of the workspace is "
        "still available — try another section or another cleaning step."
    )
    with st.expander("Technical details", expanded=True):
        st.exception(exc)
