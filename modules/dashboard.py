"""Dashboard specifications, report exports and KPI helpers."""
from __future__ import annotations

import html
import io
import json

import pandas as pd

from modules import charts, quality
from modules.ui import fmt_num, timestamp

KPI_STATS = ("Mean", "Sum", "Median", "Min", "Max")

_SPEC_FIELDS = {
    "kind", "x", "y", "color", "agg", "title", "xlabel", "ylabel",
    "palette", "top_n", "sort_desc", "horizontal", "bins",
}


def make_spec(kind: str, x=None, y=None, color=None, agg: str = "mean",
              title: str | None = None, xlabel: str | None = None,
              ylabel: str | None = None, palette: str = "Indigo",
              top_n: int | None = None, sort_desc: bool = True,
              horizontal: bool = False, bins: int = 30) -> dict:
    """A dashboard item: plain JSON-safe data describing one chart."""
    return {
        "kind": kind, "x": x, "y": y, "color": color, "agg": agg,
        "title": title, "xlabel": xlabel, "ylabel": ylabel, "palette": palette,
        "top_n": top_n, "sort_desc": bool(sort_desc), "horizontal": bool(horizontal),
        "bins": int(bins),
    }


def clean_spec(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("Each dashboard item must be an object.")
    if spec.get("kind") not in charts.KINDS:
        raise ValueError(f"Unsupported chart type: {spec.get('kind')}")
    cleaned = {key: spec.get(key) for key in _SPEC_FIELDS}
    cleaned["kind"] = spec["kind"]
    cleaned["agg"] = spec.get("agg") if spec.get("agg") in charts.AGGREGATIONS else "mean"
    cleaned["palette"] = spec.get("palette") if spec.get("palette") in charts.PALETTES else "Indigo"
    cleaned["sort_desc"] = bool(spec.get("sort_desc", True))
    cleaned["horizontal"] = bool(spec.get("horizontal", False))
    try:
        cleaned["bins"] = int(spec.get("bins") or 30)
        cleaned["top_n"] = int(spec["top_n"]) if spec.get("top_n") not in (None, "") else None
    except (TypeError, ValueError):
        cleaned["bins"], cleaned["top_n"] = 30, None
    for key in ("x", "y", "color", "title", "xlabel", "ylabel"):
        value = cleaned.get(key)
        cleaned[key] = str(value) if value not in (None, "") else None
    return cleaned


def default_title(spec: dict) -> str:
    if spec.get("title"):
        return spec["title"]
    kind = spec.get("kind", "chart")
    y, x = spec.get("y"), spec.get("x")
    if kind == "heatmap":
        return "Correlation heatmap"
    if kind == "histogram":
        return f"Distribution of {x}"
    if kind == "pie":
        return f"Share by {x}"
    if y and x:
        return f"{y} by {x}"
    return str(kind).title()


def build_all(df: pd.DataFrame, specs: list[dict]) -> tuple[list[tuple[dict, object]], list[str]]:
    figures, errors = [], []
    for original in specs:
        try:
            spec = clean_spec(original)
            fig = charts.build_chart(
                df, spec["kind"], spec["x"], spec["y"], spec["color"], spec["agg"],
                title=default_title(spec), xlabel=spec["xlabel"], ylabel=spec["ylabel"],
                palette=spec["palette"], top_n=spec["top_n"],
                sort_desc=spec["sort_desc"], horizontal=spec["horizontal"],
                bins=spec["bins"],
            )
            figures.append((original, fig))
        except Exception as exc:
            errors.append(f"{original.get('title') or original.get('kind', 'chart')}: {exc}")
    return figures, errors


def kpi_config(columns: list[str] | None = None, stat: str = "Mean") -> dict:
    return {"columns": list(columns or []), "stat": stat if stat in KPI_STATS else "Mean"}


def kpi_values(df: pd.DataFrame, config: dict) -> list[tuple[str, float, str]]:
    stat = config.get("stat", "Mean")
    values = []
    for column in config.get("columns", []):
        if column in df.columns:
            values.append((column, charts.kpi_value(df, column, stat), stat))
    return values


def to_json(specs: list[dict]) -> str:
    return json.dumps([clean_spec(s) for s in specs], indent=2, ensure_ascii=False)


def from_json(text: str) -> list[dict]:
    try:
        specs = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(specs, list):
        raise ValueError("The dashboard file must contain a list of charts.")
    return [clean_spec(spec) for spec in specs]


# --------------------------------------------------------------------------- exports

def export_html(df: pd.DataFrame, specs: list[dict], config: dict | None = None,
                active_filters: list[str] | None = None,
                dataset_name: str = "Dataset", title: str = "PyBI Studio Report") -> str:
    """A self-contained HTML report (Plotly embedded, works offline)."""
    config = config or kpi_config()
    kpis = kpi_values(df, config)
    figures, errors = build_all(df, specs)

    filter_html = ""
    if active_filters:
        chips = "".join(f'<span class="chip">{html.escape(item)}</span>' for item in active_filters)
        filter_html = f'<div class="filters"><span class="muted">Filters:</span> {chips}</div>'

    kpi_html = ""
    if kpis:
        cards = "".join(
            f'<div class="kpi"><div class="kpi-label">{html.escape(column)} · {html.escape(stat)}</div>'
            f'<div class="kpi-value">{html.escape(fmt_num(value))}</div></div>'
            for column, value, stat in kpis)
        kpi_html = f'<section><h2>Key indicators</h2><div class="kpis">{cards}</div></section>'

    blocks = []
    for index, (spec, fig) in enumerate(figures):
        blocks.append(
            f'<div class="chart"><h3>{html.escape(default_title(spec))}</h3>'
            + fig.to_html(full_html=False, include_plotlyjs=True if index == 0 else False,
                          config={"displayModeBar": False, "responsive": True})
            + "</div>"
        )
    if not figures:
        blocks.append('<p class="muted">No charts were added to this report.</p>')
    for message in errors:
        blocks.append(f'<p class="error">Skipped: {html.escape(message)}</p>')

    css = """
    * { box-sizing: border-box; }
    body { margin: 0; background: #F1F5F9; color: #0F172A;
           font-family: Inter, -apple-system, 'Segoe UI', Roboto, sans-serif; }
    .page { max-width: 1240px; margin: 0 auto; padding: 28px 24px 60px; }
    header { background: linear-gradient(120deg, #4338CA, #7C3AED); color: #fff;
             border-radius: 18px; padding: 26px 30px; margin-bottom: 22px;
             box-shadow: 0 14px 30px rgba(67,56,202,.25); }
    header h1 { margin: 0 0 6px; font-size: 26px; }
    header .meta { opacity: .85; font-size: 13px; }
    h2 { font-size: 18px; margin: 26px 0 12px; }
    h3 { font-size: 15px; margin: 0 0 6px; color: #1E293B; }
    .kpis { display: flex; gap: 12px; flex-wrap: wrap; }
    .kpi { background: #fff; border: 1px solid #E2E8F0; border-top: 3px solid #6366F1;
           border-radius: 12px; padding: 14px 20px; min-width: 160px; }
    .kpi-label { color: #64748B; font-size: 12px; font-weight: 600; }
    .kpi-value { font-size: 24px; font-weight: 700; margin-top: 4px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
            gap: 16px; }
    .chart { background: #fff; border: 1px solid #E2E8F0; border-radius: 14px;
             padding: 14px 16px; box-shadow: 0 1px 4px rgba(15,23,42,.05);
             overflow: hidden; }
    .filters { margin-top: 14px; font-size: 12px; }
    .chip { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid
            rgba(255,255,255,.3); color: #fff; border-radius: 999px;
            padding: 3px 10px; margin: 4px 6px 0 0; }
    .muted { color: #64748B; }
    .error { color: #B91C1C; background: #FEF2F2; border-radius: 8px; padding: 8px 12px; }
    footer { margin-top: 32px; text-align: center; color: #94A3B8; font-size: 12px; }
    @media print { body { background: #fff; } .chart, .kpi { break-inside: avoid; } }
    """
    rows = f"{len(df):,} rows · {df.shape[1]} columns"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{css}</style></head>
<body><div class="page">
<header><h1>{html.escape(title)}</h1>
<div class="meta">{html.escape(dataset_name)} · {rows} · generated {timestamp()}</div>
{filter_html}</header>
{kpi_html}
<section><h2>Charts</h2><div class="grid">{''.join(blocks)}</div></section>
<footer>Generated by PyBI Studio — explore, clean, visualize and predict.</footer>
</div></body></html>"""


def _style_workbook(writer: pd.ExcelWriter) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    header_fill = PatternFill("solid", fgColor="4F46E5")
    header_font = Font(bold=True, color="FFFFFF")
    for worksheet in writer.book.worksheets:
        worksheet.freeze_panes = "A2"
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(vertical="center")
        for index in range(1, min(worksheet.max_column, 40) + 1):
            letter = get_column_letter(index)
            longest = max((len(str(c.value)) for c in worksheet[letter] if c.value is not None),
                          default=8)
            worksheet.column_dimensions[letter].width = min(max(10, longest + 2), 42)


def export_excel(df: pd.DataFrame, config: dict | None = None,
                 specs: list[dict] | None = None) -> bytes:
    """Workbook with the data, a column summary, KPIs and chart settings."""
    config = config or kpi_config()
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Data", index=False)

        profile = quality.profile(df)
        summary = profile[["column", "type", "non_null", "missing_%", "unique",
                           "mean", "median", "std", "min", "max", "top_value"]].copy()
        summary["missing_%"] = summary["missing_%"].round(2)
        summary.to_excel(writer, sheet_name="Column summary", index=False)

        kpis = kpi_values(df, config)
        kpi_frame = pd.DataFrame(
            [{"column": column, "statistic": stat, "value": value}
             for column, value, stat in kpis],
            columns=["column", "statistic", "value"],
        )
        kpi_frame.to_excel(writer, sheet_name="KPIs", index=False)

        if specs:
            chart_frame = pd.DataFrame([
                {"title": default_title(clean_spec(spec)),
                 "type": spec.get("kind"), "x": spec.get("x"), "y": spec.get("y"),
                 "color": spec.get("color"), "aggregation": spec.get("agg")}
                for spec in specs
            ])
            chart_frame.to_excel(writer, sheet_name="Dashboard charts", index=False)

        _style_workbook(writer)
    return buffer.getvalue()
