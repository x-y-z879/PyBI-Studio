"""Shared presentation helpers: theme, cards, formatting and small widgets."""
from __future__ import annotations

import html
import math
from datetime import datetime

import streamlit as st

PRIMARY = "#4F46E5"
INK = "#0F172A"
MUTED = "#64748B"

_CSS = """
<style>
    .stApp { background: #F6F7FB; }
    .block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1450px; }

    /* ---------- hero / headers ---------- */
    .pybi-hero {
        background: radial-gradient(circle at 85% 15%, rgba(255,255,255,.18), transparent 45%),
                    linear-gradient(120deg, #4338CA 0%, #6D28D9 55%, #7C3AED 100%);
        color: #fff; padding: 30px 34px; border-radius: 20px;
        box-shadow: 0 18px 40px rgba(67, 56, 202, .28);
        margin-bottom: 22px;
    }
    .pybi-hero .eyebrow {
        text-transform: uppercase; letter-spacing: .14em; font-size: .72rem;
        font-weight: 700; opacity: .8; margin-bottom: 8px;
    }
    .pybi-hero h1 { margin: 0; font-size: 2.15rem; line-height: 1.15; color: #fff; }
    .pybi-hero p { margin: 10px 0 0; font-size: 1.02rem; opacity: .92; max-width: 880px; }

    .pybi-header { margin: 4px 0 16px; }
    .pybi-header .eyebrow {
        text-transform: uppercase; letter-spacing: .12em; color: #6366F1;
        font-size: .72rem; font-weight: 700; margin-bottom: 4px;
    }
    .pybi-header h2 { margin: 0; font-size: 1.72rem; color: #0F172A; }
    .pybi-header p { margin: 4px 0 0; color: #64748B; }

    /* ---------- cards ---------- */
    .pybi-insight {
        display: flex; gap: 14px; align-items: flex-start;
        background: #fff; border: 1px solid #E5E7EB; border-left: 4px solid #6366F1;
        border-radius: 14px; padding: 14px 16px; margin-bottom: 10px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, .05);
    }
    .pybi-insight .ic { font-size: 1.35rem; line-height: 1; margin-top: 2px; }
    .pybi-insight .t { font-weight: 650; color: #0F172A; font-size: .95rem; }
    .pybi-insight .d { color: #475569; font-size: .9rem; margin-top: 2px; }

    .pybi-sample-desc {
        color: #64748B; font-size: .875rem; line-height: 1.45;
        min-height: 2.55rem; margin: 2px 0 2px;
    }

    .pybi-empty {
        text-align: center; background: #fff; border: 1px dashed #CBD5E1;
        border-radius: 16px; padding: 44px 24px; color: #475569;
    }
    .pybi-empty .ic { font-size: 2.1rem; }
    .pybi-empty h3 { margin: 10px 0 4px; color: #0F172A; }
    .pybi-empty p { margin: 0; }

    .pybi-chip {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: #EEF2FF; color: #4338CA; font-size: .74rem; font-weight: 600;
        border: 1px solid #E0E7FF; margin: 0 6px 6px 0;
    }
    .pybi-chip.warn { background: #FFF7ED; color: #9A3412; border-color: #FFEDD5; }
    .pybi-chip.ok { background: #ECFDF5; color: #047857; border-color: #D1FAE5; }

    /* ---------- sidebar ---------- */
    .pybi-brand { display: flex; align-items: center; gap: 12px; padding: 8px 2px 4px; }
    .pybi-brand .logo {
        width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center;
        background: linear-gradient(135deg, #6366F1, #A855F7); font-size: 1.35rem;
        box-shadow: 0 8px 18px rgba(99, 102, 241, .35);
    }
    .pybi-brand .name { font-weight: 750; color: #fff; font-size: 1.05rem; line-height: 1.1; }
    .pybi-brand .sub { color: #C7D2FE; font-size: .72rem; }
    [data-testid="stSidebar"] .stRadio > label { color: #E0E7FF; }
    [data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: rgba(255,255,255,.04); border: 1px solid transparent;
        border-radius: 10px; padding: 7px 10px; margin: 2px 0; transition: background .15s;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(255,255,255,.10);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: rgba(129,140,248,.24); border-color: rgba(165,180,252,.55);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] p { font-size: .9rem; font-weight: 600; }

    /* ---------- metrics ---------- */
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 1px 3px rgba(15, 23, 42, .05);
        border-top: 3px solid #6366F1;
    }
    [data-testid="stMetricLabel"] p { color: #64748B; font-size: .8rem; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #0F172A; font-size: 1.5rem; font-weight: 700; }

    /* ---------- widgets ---------- */
    button[data-baseweb="tab"] { font-weight: 600; }
    div[data-testid="stExpander"] { border-radius: 12px; }
    .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 550; }
    div[data-testid="stDataFrame"] { border-radius: 10px; }
    .pybi-foot { color: #94A3B8; font-size: .75rem; text-align: center; margin-top: 28px; }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="pybi-hero"><div class="eyebrow">{html.escape(eyebrow)}</div>'
        f"<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "", eyebrow: str = "PyBI Studio") -> None:
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="pybi-header"><div class="eyebrow">{html.escape(eyebrow)}</div>'
        f"<h2>{html.escape(title)}</h2>{sub}</div>",
        unsafe_allow_html=True,
    )


def insight(icon: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="pybi-insight"><div class="ic">{icon}</div><div>'
        f'<div class="t">{html.escape(title)}</div>'
        f'<div class="d">{html.escape(text)}</div></div></div>',
        unsafe_allow_html=True,
    )


def empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="pybi-empty"><div class="ic">{icon}</div>'
        f"<h3>{html.escape(title)}</h3><p>{html.escape(text)}</p></div>",
        unsafe_allow_html=True,
    )


def chips(items, tone: str = "") -> None:
    css = f"pybi-chip {tone}".strip()
    st.markdown(
        "".join(f'<span class="{css}">{html.escape(str(i))}</span>' for i in items),
        unsafe_allow_html=True,
    )


def section(title: str, caption: str | None = None, icon: str = "") -> None:
    prefix = f"{icon} " if icon else ""
    st.markdown(f"#### {prefix}{title}")
    if caption:
        st.caption(caption)


def plot(fig, key: str | None = None, height: int | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=key,
        config={"displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]},
    )


def fmt_num(value, digits: int = 2) -> str:
    """Human readable number, robust to NaN and non-numerics."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return "—"
    absolute = abs(number)
    if absolute >= 1e9:
        return f"{number / 1e9:,.{digits}f}B"
    if absolute >= 1e6:
        return f"{number / 1e6:,.{digits}f}M"
    if absolute >= 1e4:
        return f"{number / 1e3:,.{digits}f}K"
    if float(number).is_integer() and absolute < 1e4:
        return f"{number:,.0f}"
    return f"{number:,.{digits}f}"


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def fmt_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} GB"


def truncate(text: str, limit: int = 46) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def flash(message: str, kind: str = "success") -> None:
    """Queue a message to show after the next rerun."""
    st.session_state["_flash"] = (kind, message)


def show_flash() -> None:
    payload = st.session_state.pop("_flash", None)
    if not payload:
        return
    kind, message = payload
    getattr(st, kind, st.info)(message)


def timestamp() -> str:
    return datetime.now().strftime("%d %b %Y, %H:%M")
