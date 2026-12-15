"""End-to-end checks for PyBI Studio.

Run from the project root:

    python tests/run_checks.py

The script exercises the data layer directly and drives the Streamlit app with
AppTest (headless browser simulation). It exits with a non-zero status on the
first failed group so it can be used in CI.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import pandas as pd
from streamlit.testing.v1 import AppTest

from modules import charts, dashboard, loader, ml, quality, recipe

APP = str(BASE / "app.py")


def check(condition, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def no_ui_errors(at: AppTest, context: str) -> None:
    exceptions = [str(item.value) for item in at.exception]
    errors = [item.value for item in at.error]
    check(not exceptions, f"{context}: uncaught exception(s): {exceptions}")
    check(not errors, f"{context}: error(s) shown: {errors}")


def new_app() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=180)
    app.run()
    return app


def open_retail(app: AppTest) -> AppTest:
    open_buttons = [button for button in app.button
                    if (button.key or "").startswith("landing_open_")]
    check(bool(open_buttons), "landing page should offer sample datasets")
    app.button(key="landing_open_retail_sales.csv").click().run()
    no_ui_errors(app, "open retail sample")
    return app


def find(app: AppTest, kind: str, prefix: str):
    elements = getattr(app, kind)
    return next((item for item in elements if (item.key or "").startswith(prefix)), None)


def button(app: AppTest, key: str):
    return next(item for item in app.button if item.key == key)


def nav(app: AppTest, page: str) -> None:
    app.radio(key="nav_page").set_value(page).run()


# --------------------------------------------------------------------------- data


def test_loader() -> None:
    samples = loader.list_samples()
    check(len(samples) >= 10, f"expected the bundled sample library, found {len(samples)}")
    for sample in samples:
        frame = loader.load_sample(sample["file"])
        check(len(frame) > 0 and frame.shape[1] > 0, f"{sample['file']} is empty")

    retail = loader.load_sample("retail_sales.csv")
    check(pd.api.types.is_datetime64_any_dtype(retail["order_date"]),
          "ISO date columns should be promoted to datetime")

    tip = loader.read_any((BASE / "data/test_tab.tsv").read_bytes(), "test_tab.tsv")
    check(tip.shape == (5, 4), f"tab-separated import returned {tip.shape}")

    comma = loader.read_any((BASE / "data/test_comma.csv").read_bytes(), "test_comma.csv")
    semicolon = loader.read_any(
        (BASE / "data/test_semicolon.csv").read_bytes(), "test_semicolon.csv")
    check(";" not in semicolon.columns, "semicolon separator was not detected")
    check(comma.shape[1] == semicolon.shape[1], "delimiter sniffing changed the column count")

    xlsx = loader.read_any((BASE / "data/test.xlsx").read_bytes(), "test.xlsx")
    check(xlsx.shape[0] >= 1, "Excel file could not be read")
    check(loader.excel_sheets((BASE / "data/test.xlsx").read_bytes()) == ["Sheet1"],
          "worksheet listing is wrong")

    json_data = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_json(orient="records")
    frame = loader.read_any(json_data.encode(), "data.json")
    check(frame.shape == (2, 2), "JSON import returned the wrong shape")

    try:
        frame.to_parquet()
    except Exception:
        pass
    else:
        parquet = loader.read_any(frame.to_parquet(), "data.parquet")
        check(parquet.shape == (2, 2), "Parquet import returned the wrong shape")

    check(loader.dataset_signature("a.csv", 10, "x") == "a.csv|10|x",
          "dataset signature changed unexpectedly")


def test_quality() -> None:
    frame = loader.load_sample("retail_sales.csv")
    types = quality.column_types(frame)
    check(types["order_date"] == "datetime", "order_date should be datetime")
    check(types["revenue"] == "numeric", "revenue should be numeric")

    summary = quality.summary(frame, types)
    check(summary["rows"] == 480 and summary["columns"] == 12, "summary shape is wrong")
    check(0 <= summary["quality_score"] <= 100, "quality score outside 0..100")
    check(0 < summary["total_missing"] < frame.size, "missing-cell count looks wrong")

    profile = quality.profile(frame, types)
    check(len(profile) == frame.shape[1], "profile should have one row per column")
    check(profile["min"].map(lambda value: isinstance(value, str)).all(),
          "profile min/max must stay Arrow-friendly strings")

    messy = loader.load_sample("students_dirty.csv")
    issues = quality.inconsistencies(messy)
    check(any(issue["action"] == "numeric" for issue in issues),
          "numbers stored as text were not detected")
    check(not quality.inconsistencies(loader.load_sample("tips.csv")),
          "clean dataset reported false inconsistencies")


def test_recipe() -> None:
    frame = loader.load_sample("students_dirty.csv")
    steps = [
        {"op": "drop_duplicates"},
        {"op": "fill_missing", "column": "study_hours", "method": "median"},
        {"op": "convert_type", "column": "grade", "target": "numeric"},
        {"op": "trim_whitespace", "columns": ["gender"]},
    ]
    cleaned, errors = recipe.apply_recipe(frame, steps)
    check(not errors, f"valid recipe reported errors: {errors}")
    check(len(cleaned) < len(frame), "duplicates were not dropped")
    check(cleaned["grade"].dtype.kind == "f", "grade was not converted to numeric")

    restored = recipe.from_json(recipe.to_json(steps))
    check(restored == steps, "recipe JSON round trip changed the steps")
    check(len(cleaned) == len(recipe.apply_recipe(frame, restored)[0]),
          "replaying the loaded recipe gives a different result")

    broken = steps + [{"op": "fill_missing", "column": "nope", "method": "mean"}]
    _, errors = recipe.apply_recipe(frame, broken)
    check(len(errors) == 1 and "nope" in errors[0], "invalid step was not reported")

    try:
        recipe.from_json('[{"op": "explode"}]')
    except ValueError:
        pass
    else:
        raise AssertionError("unknown recipe operation was accepted")


def test_charts() -> None:
    frame = loader.load_sample("retail_sales.csv")
    types = quality.column_types(frame)
    suggestions = charts.suggest_charts(frame, types)
    check(len(suggestions) >= 4, "too few chart suggestions")

    for kind in charts.KINDS:
        if kind in {"line", "area"}:
            fig = charts.build_chart(frame, kind, "order_date", "revenue")
        elif kind == "scatter":
            fig = charts.build_chart(frame, kind, "unit_price", "revenue")
        elif kind in {"box", "violin"}:
            fig = charts.build_chart(frame, kind, "region", "revenue")
        elif kind == "histogram":
            fig = charts.build_chart(frame, kind, "revenue")
        elif kind == "heatmap":
            fig = charts.build_chart(frame, kind)
        elif kind == "pie":
            fig = charts.build_chart(frame, kind, "region", "revenue")
        else:
            fig = charts.build_chart(frame, kind, "region", "revenue")
        check(len(fig.data) >= 1, f"{kind} produced an empty figure")

    for palette in charts.PALETTES:
        charts.build_chart(frame, "bar", "region", "revenue", palette=palette)

    kpis = charts.kpi_values(frame, "revenue")
    check(all(name in kpis for name in charts.KPIS), "KPI values are incomplete")
    check(charts.insights(frame, types), "no insights were generated")

    filtered = pd.DataFrame(columns=frame.columns)
    try:
        charts.build_chart(filtered, "bar", "region", "revenue")
    except ValueError:
        pass
    else:
        raise AssertionError("empty data should not produce a chart")


def test_dashboard() -> None:
    frame = loader.load_sample("retail_sales.csv")
    types = quality.column_types(frame)
    ideas = charts.suggest_charts(frame, types)
    specs = [dashboard.make_spec(idea["kind"], idea["x"], idea["y"], title=idea["title"])
             for idea in ideas[:3]]
    figures, errors = dashboard.build_all(frame, specs)
    check(not errors and len(figures) == 3, f"dashboard charts failed: {errors}")

    bad_specs = specs + [{"kind": "bar", "x": "missing", "y": "revenue"}]
    figures, errors = dashboard.build_all(frame, bad_specs)
    check(len(figures) == 3 and len(errors) == 1, "invalid spec was not skipped cleanly")

    config = dashboard.kpi_config(["revenue", "units"], "Sum")
    page = dashboard.export_html(frame, specs, config, ["region: North"],
                                 dataset_name="Retail Sales")
    check("<!DOCTYPE html>" in page and "Retail Sales" in page,
          "HTML export is missing its skeleton")
    check("plotly" in page.lower(), "HTML export does not embed Plotly")
    check("&lt;script&gt;" not in page, "HTML export did not escape content")

    workbook = dashboard.export_excel(frame, config, specs)
    check(workbook[:2] == b"PK" and len(workbook) > 5000, "Excel export is not a workbook")

    restored = dashboard.from_json(dashboard.to_json(specs))
    check(restored == specs, "dashboard JSON round trip changed the specs")

    try:
        dashboard.from_json("{}")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid dashboard config was accepted")


def test_ml() -> None:
    frame = loader.load_sample("retail_sales.csv")
    classification = ml.train(
        frame, "returned",
        ["region", "sales_channel", "category", "customer_type", "units", "unit_price"],
        "classification",
    )
    check(classification["task"] == "classification", "task detection failed")
    check(0 <= classification["accuracy"] <= 1, "accuracy outside 0..1")
    check("importance" in classification, "classification lacks importances")
    prediction = ml.predict_one(
        classification,
        {column: frame[column].dropna().iloc[0] for column in classification["features"]},
    )
    check(prediction is not None, "classification prediction is empty")

    regression = ml.train(
        frame, "revenue",
        ["region", "sales_channel", "category", "units", "unit_price"],
        "regression", "linear",
    )
    check(regression["task"] == "regression", "regression task detection failed")
    check(-5 <= regression["r2"] <= 1, "R² outside a plausible range")
    ml.predict_one(
        regression,
        {column: frame[column].dropna().iloc[0] for column in regression["features"]},
    )

    dates = ml.train(frame, "satisfaction",
                     ["order_date", "region", "units", "category"], "regression")
    check(dates["schema"]["order_date"] == "datetime",
          "datetime feature schema is missing")
    ml.predict_one(dates, {"order_date": pd.Timestamp("2025-05-01"), "region": "North",
                           "units": 2, "category": "Home"})

    duplicated = frame.copy()
    duplicated["revenue_copy"] = duplicated["revenue"]
    check("revenue_copy" in ml.leaky_features(
        duplicated, "revenue", ["units", "revenue_copy", "category"]),
        "duplicate-column leakage was not detected")
    check("order_id" in ml.identifier_columns(frame, ["order_id", "units"]),
          "identifier column was not detected")

    for bad in (("missing", ["units"]), ("returned", [])):
        try:
            ml.train(frame, bad[0], bad[1], "classification")
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid ML request {bad} was accepted")


# --------------------------------------------------------------------------- app ui


def test_app_landing_and_pages() -> None:
    app = new_app()
    no_ui_errors(app, "landing")
    check(len([b for b in app.button if (b.key or "").startswith("landing_open_")]) >= 5,
          "landing should show sample cards")
    open_retail(app)
    check(len(app.metric) >= 5, "overview metrics did not render")

    for page in ["📂 Data", "🔍 Quality", "🧹 Cleaning", "📊 Charts",
                 "🧩 Dashboard", "🤖 Machine Learning", "🏠 Overview"]:
        nav(app, page)
        no_ui_errors(app, f"page {page}")


def test_app_filters_and_cleaning() -> None:
    app = open_retail(new_app())
    nav(app, "📊 Charts")
    columns_filter = find(app, "multiselect", "flt_")
    check(columns_filter is not None, "filter picker missing")
    columns_filter.set_value(["region"]).run()
    region_filter = next((item for item in app.sidebar.multiselect
                          if "region_cat" in (item.key or "")), None)
    check(region_filter is not None, "category filter did not appear")
    region_filter.set_value(["North"]).run()
    check(any("Filtered view" in (c.value or "") for c in app.caption),
          "filtered view caption missing")
    reset = next(b for b in app.button
                 if (b.key or "").startswith("flt_") and (b.key or "").endswith("_reset"))
    reset.click().run()
    no_ui_errors(app, "filter reset")

    nav(app, "🧹 Cleaning")
    fill_column = find(app, "selectbox", "cl_fill_col_")
    fill_column.set_value("satisfaction").run()
    find(app, "selectbox", "cl_fill_method_").set_value("Mean").run()
    button(app, find(app, "button", "cl_fill_btn_").key).click().run()
    check(len(app.session_state["steps"]) == 1, "cleaning step was not recorded")
    missing_metric = next(m for m in app.metric if m.label == "Missing cells")
    check(missing_metric.value == "0", "fill-missing did not remove missing cells")
    button(app, find(app, "button", "cl_undo_").key).click().run()
    check(app.session_state["steps"] == [], "undo did not remove the step")
    no_ui_errors(app, "cleaning fill and undo")

    recipe_payload = (
        '[{"op": "fill_missing", "column": "satisfaction", "method": "median"}]'
    ).encode()
    uploader = find(app, "file_uploader", "cl_up_recipe_")
    uploader.set_value(("recipe.json", recipe_payload, "application/json")).run()
    button(app, find(app, "button", "cl_apply_recipe_").key).click().run()
    check(len(app.session_state["steps"]) == 1, "loaded recipe was not applied")
    no_ui_errors(app, "load recipe")


def test_app_charts_dashboard() -> None:
    app = open_retail(new_app())
    nav(app, "📊 Charts")
    kind = next(item for item in app.selectbox
                if (item.key or "").startswith("bc_") and (item.key or "").endswith("_kind"))
    for chart_name in kind.options:
        current = next(item for item in app.selectbox
                       if (item.key or "").startswith("bc_")
                       and (item.key or "").endswith("_kind"))
        current.set_value(chart_name).run()
        no_ui_errors(app, f"chart type {chart_name}")
        check(len(app.get("plotly_chart")) >= 1, f"{chart_name} did not render")

    pin = next(item for item in app.button
               if (item.key or "").endswith("_pin")
               and "sug_pin" not in (item.key or ""))
    pin.click().run()
    check(len(app.session_state["specs"]) == 1, "chart was not pinned")
    no_ui_errors(app, "pin chart")

    nav(app, "🧩 Dashboard")
    no_ui_errors(app, "dashboard")
    check(len(app.get("plotly_chart")) >= 1, "pinned chart missing from dashboard")
    button(app, find(app, "button", "dash_html_build_").key).click().run()
    no_ui_errors(app, "build HTML report")
    html_download = next((d for d in app.get("download_button")
                          if "HTML report" in d.label), None)
    check(html_download is not None, "HTML download button missing")
    button(app, find(app, "button", "dash_xlsx_build_").key).click().run()
    no_ui_errors(app, "build Excel report")
    excel_download = next((d for d in app.get("download_button")
                           if "Excel workbook" in d.label), None)
    check(excel_download is not None, "Excel download button missing")


def test_app_ml() -> None:
    app = open_retail(new_app())
    nav(app, "🤖 Machine Learning")
    target = next(item for item in app.selectbox if item.label.startswith("Target"))
    check(target.value == "returned", "suggested ML target is not 'returned'")
    train = next(item for item in app.button if (item.key or "").endswith("_train"))
    train.click().run()
    no_ui_errors(app, "train classification")
    check(any("model predicts" in (s.value or "").lower() for s in app.success),
          "model explanation is missing")
    check(len([m for m in app.metric if "Accuracy" in m.label]) == 1,
          "accuracy metric is missing")

    submit = next((item for item in app.button if item.label == "Predict"), None)
    check(submit is not None, "prediction form is missing")
    submit.click().run()
    no_ui_errors(app, "prediction submit")
    check(any("Predicted" in m.label for m in app.metric), "prediction was not shown")


def test_app_uploads_and_empty_state() -> None:
    csv_bytes = pd.DataFrame({
        "city": ["A", "B", "C", "D"],
        "value": [1.5, 2.5, 3.5, 4.5],
        "note": [" w ", "x", "y", "z"],
    }).to_csv(index=False).encode()
    app = new_app()
    app.radio(key="source_mode").set_value("Upload file").run()
    app.file_uploader(key="uploader").set_value(("cities.csv", csv_bytes, "text/csv")).run()
    no_ui_errors(app, "upload CSV")
    rows = next(m for m in app.metric if m.label == "Rows")
    check(rows.value == "4", f"uploaded CSV rows wrong: {rows.value}")

    excel_bytes = (BASE / "data/test.xlsx").read_bytes()
    app.file_uploader(key="uploader").set_value((
        "test.xlsx",
        excel_bytes,
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )).run()
    no_ui_errors(app, "upload Excel")
    check(len(app.metric) >= 5, "Excel upload did not load")

    raw = b"a,b\n1,\n,x\n,\n"
    empty_app = new_app()
    empty_app.radio(key="source_mode").set_value("Upload file").run()
    empty_app.file_uploader(key="uploader").set_value(("tiny.csv", raw, "text/csv")).run()
    nav(empty_app, "🧹 Cleaning")
    button(empty_app, find(empty_app, "button", "cl_dropna_btn_").key).click().run()
    check(any("Every row has been removed" in (e.value or "") for e in empty_app.error),
          "empty dataset did not raise the cleaning message")
    for page in ["🏠 Overview", "📂 Data", "🔍 Quality", "📊 Charts",
                 "🧩 Dashboard", "🤖 Machine Learning"]:
        nav(empty_app, page)
        check(not empty_app.exception, f"{page} crashed on an empty dataset")
    nav(empty_app, "🧹 Cleaning")
    next(b for b in empty_app.button if b.label == "Reset cleaning steps").click().run()
    check(empty_app.session_state["steps"] == [], "empty-state reset did not clear the recipe")


def test_app_dataset_switch() -> None:
    app = open_retail(new_app())
    nav(app, "🧹 Cleaning")
    dropna = next((b for b in app.button if (b.key or "").startswith("cl_dropna_btn_")), None)
    dropna.click().run()
    nav(app, "📊 Charts")
    pin = next(item for item in app.button
               if (item.key or "").endswith("_pin") and "sug_pin" not in (item.key or ""))
    pin.click().run()
    check(app.session_state["specs"], "setup pin failed")

    app.sidebar.selectbox(key="sample_choice").set_value("titanic.csv").run()
    no_ui_errors(app, "switch dataset")
    check(app.session_state["steps"] == [], "cleaning steps leaked to the new dataset")
    check(app.session_state["specs"] == [], "pinned charts leaked to the new dataset")
    nav(app, "🏠 Overview")
    rows = next(m for m in app.metric if m.label == "Rows")
    check(rows.value == "891", f"wrong dataset after switch: {rows.value}")


def main() -> int:
    groups = [
        ("loader", test_loader),
        ("quality", test_quality),
        ("recipe & cleaning", test_recipe),
        ("charts", test_charts),
        ("dashboard & exports", test_dashboard),
        ("machine learning", test_ml),
        ("app landing & navigation", test_app_landing_and_pages),
        ("app filters & cleaning", test_app_filters_and_cleaning),
        ("app charts & dashboard", test_app_charts_dashboard),
        ("app machine learning", test_app_ml),
        ("app uploads & empty state", test_app_uploads_and_empty_state),
        ("app dataset switch", test_app_dataset_switch),
    ]
    failures = 0
    for name, test in groups:
        try:
            test()
        except Exception:
            failures += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
        else:
            print(f"PASS  {name}")
    print()
    if failures:
        print(f"{failures} group(s) failed.")
        return 1
    print(f"All {len(groups)} groups passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
