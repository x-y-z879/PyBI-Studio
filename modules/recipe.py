"""Cleaning recipes: an auditable, replayable list of cleaning steps."""
from __future__ import annotations

import json

import pandas as pd

from modules import cleaning

OPS = {
    "drop_duplicates",
    "drop_missing_rows",
    "fill_missing",
    "convert_type",
    "drop_columns",
    "rename_column",
    "trim_whitespace",
    "replace_values",
    "handle_outliers",
    "drop_constant_columns",
}


def apply_step(df: pd.DataFrame, step: dict) -> pd.DataFrame:
    op = step["op"]
    if op == "drop_duplicates":
        return cleaning.drop_duplicates(df, step.get("subset"), step.get("keep", "first"))
    if op == "drop_missing_rows":
        return cleaning.drop_missing_rows(df, step.get("columns"), step.get("how", "any"))
    if op == "fill_missing":
        return cleaning.fill_missing(df, step["column"], step["method"], step.get("value"))
    if op == "convert_type":
        return cleaning.convert_type(df, step["column"], step["target"])
    if op == "drop_columns":
        return cleaning.drop_columns(df, step["columns"])
    if op == "rename_column":
        return cleaning.rename_column(df, step["column"], step["new_name"])
    if op == "trim_whitespace":
        return cleaning.trim_whitespace(df, step.get("columns"))
    if op == "replace_values":
        return cleaning.replace_values(df, step["column"], step["old"], step.get("new"))
    if op == "handle_outliers":
        return cleaning.handle_outliers(df, step["columns"], step.get("method", "cap"),
                                        float(step.get("factor", 1.5)))
    if op == "drop_constant_columns":
        return cleaning.drop_constant_columns(df)
    raise ValueError(f"Unknown step: {op}")


def apply_recipe(df: pd.DataFrame, steps: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """Replay all steps; a failing step is skipped and reported."""
    errors: list[str] = []
    out = df.copy()
    for index, step in enumerate(steps, start=1):
        try:
            out = apply_step(out, step)
        except Exception as exc:
            errors.append(f"Step {index} ({describe(step)}): {exc}")
    return out, errors


def describe(step: dict) -> str:
    op = step.get("op")
    if op == "drop_duplicates":
        subset = step.get("subset")
        where = f" using {', '.join(subset)}" if subset else " across all columns"
        return f"Remove duplicate rows{where}"
    if op == "drop_missing_rows":
        columns = step.get("columns")
        where = f" in {', '.join(columns)}" if columns else " in any column"
        return f"Drop rows with missing values{where}"
    if op == "fill_missing":
        extra = f" with '{step.get('value')}'" if step.get("method") == "value" else ""
        return f"Fill missing values in '{step.get('column')}' using {step.get('method')}{extra}"
    if op == "convert_type":
        return f"Convert '{step.get('column')}' to {step.get('target')}"
    if op == "drop_columns":
        return f"Drop columns: {', '.join(step.get('columns', []))}"
    if op == "rename_column":
        return f"Rename '{step.get('column')}' to '{step.get('new_name')}'"
    if op == "trim_whitespace":
        columns = step.get("columns")
        return f"Trim whitespace in {', '.join(columns)}" if columns else "Trim whitespace in text columns"
    if op == "replace_values":
        target = "missing" if step.get("new") is None else f"'{step.get('new')}'"
        return f"Replace '{step.get('old')}' with {target} in '{step.get('column')}'"
    if op == "handle_outliers":
        return (f"{step.get('method', 'cap').title()} outliers in "
                f"{', '.join(step.get('columns', []))}")
    if op == "drop_constant_columns":
        return "Drop constant columns"
    return str(op)


def to_json(steps: list[dict]) -> str:
    return json.dumps(steps, indent=2, ensure_ascii=False)


def from_json(text: str) -> list[dict]:
    try:
        steps = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(steps, list):
        raise ValueError("A recipe must be a JSON list of steps.")
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict) or step.get("op") not in OPS:
            raise ValueError(f"Step {index} is invalid or uses an unknown operation.")
    return steps
