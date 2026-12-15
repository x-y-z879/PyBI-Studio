"""Dataset profiling: column types, missing values, duplicates, outliers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules import parsing

TIME_NAMES = ("year", "date", "time", "month", "day", "week", "quarter")


def column_types(df: pd.DataFrame) -> dict[str, str]:
    """Classify every column as numeric, boolean, datetime or categorical."""
    types: dict[str, str] = {}
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_bool_dtype(series):
            types[column] = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(series):
            types[column] = "datetime"
        elif pd.api.types.is_numeric_dtype(series):
            types[column] = "numeric"
        else:
            types[column] = "categorical"
    return types


def is_id_like(df: pd.DataFrame, column: str) -> bool:
    """A column that identifies a row rather than describing it."""
    if len(df) < 20:
        return False
    values = df[column].dropna()
    if values.empty:
        return False
    unique = values.nunique()
    name = str(column).lower()
    name_is_id = name in {"id", "index", "row", "row_id"} or name.endswith(("_id", " id"))
    if name_is_id and unique >= 0.9 * len(values):
        return True
    return unique == len(df) and unique >= 20


def id_like_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_id_like(df, c)]


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.select_dtypes(include="number").columns
            if not pd.api.types.is_bool_dtype(df[c])]


def missing_report(df: pd.DataFrame, types: dict[str, str] | None = None) -> pd.DataFrame:
    types = types or column_types(df)
    report = pd.DataFrame({
        "column": list(df.columns),
        "type": [types[c] for c in df.columns],
        "non_null": [int(df[c].notna().sum()) for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "missing_%": [round(float(df[c].isna().mean() * 100), 2) if len(df) else 0.0
                      for c in df.columns],
    })
    return report.sort_values(["missing", "column"], ascending=[False, True]).reset_index(drop=True)


def duplicate_count(df: pd.DataFrame, subset: list[str] | None = None) -> int:
    try:
        return int(df.duplicated(subset=subset).sum())
    except (KeyError, TypeError):
        return 0


def outlier_report(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """IQR outlier counts per numeric column.

    Discrete columns (10 distinct values or fewer) are skipped because their
    quartiles collapse and ordinary values would be flagged.
    """
    columns = ["column", "outliers", "outliers_%", "lower", "upper", "non_null"]
    records = []
    for column in numeric_columns(df):
        series = df[column].dropna()
        if series.empty or series.nunique() <= 10:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - factor * iqr, q3 + factor * iqr
        count = int(((series < low) | (series > high)).sum())
        records.append({
            "column": column,
            "outliers": count,
            "outliers_%": round(count / len(series) * 100, 2),
            "lower": float(low),
            "upper": float(high),
            "non_null": int(len(series)),
        })
    return pd.DataFrame(records, columns=columns)


def quality_score(df: pd.DataFrame, outliers: pd.DataFrame | None = None) -> float:
    """A 0-100 health score blending missing data, duplicates and outliers."""
    rows, columns = df.shape
    total_cells = rows * columns
    if total_cells == 0:
        return 0.0
    missing_ratio = float(df.isna().sum().sum()) / total_cells
    duplicate_ratio = duplicate_count(df) / rows if rows else 0.0
    if outliers is None:
        outliers = outlier_report(df)
    numeric_cells = int(df[numeric_columns(df)].notna().sum().sum()) if columns else 0
    outlier_ratio = (float(outliers["outliers"].sum()) / numeric_cells) if numeric_cells else 0.0
    score = 100 * (1 - 0.60 * missing_ratio - 0.20 * duplicate_ratio - 0.20 * outlier_ratio)
    return float(np.clip(score, 0, 100))


def summary(df: pd.DataFrame, types: dict[str, str] | None = None) -> dict:
    types = types or column_types(df)
    outliers = outlier_report(df)
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicates": duplicate_count(df),
        "total_missing": int(df.isna().sum().sum()),
        "missing_pct": round(float(df.isna().mean().mean() * 100), 2) if df.size else 0.0,
        "outliers": int(outliers["outliers"].sum()) if not outliers.empty else 0,
        "numeric": sum(1 for t in types.values() if t == "numeric"),
        "categorical": sum(1 for t in types.values() if t == "categorical"),
        "datetime": sum(1 for t in types.values() if t == "datetime"),
        "boolean": sum(1 for t in types.values() if t == "boolean"),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "quality_score": quality_score(df, outliers),
    }


def inconsistencies(df: pd.DataFrame, types: dict[str, str] | None = None) -> list[dict]:
    """Structural problems that the cleaning page can fix in one click."""
    types = types or column_types(df)
    found: list[dict] = []
    for column in df.columns:
        kind = types[column]
        series = df[column]
        non_null = series.dropna()
        if non_null.empty:
            continue

        if kind == "categorical":
            text = non_null.astype("string")
            stripped = text.str.strip()
            dirty = int((text != stripped).sum())
            if dirty:
                examples = text[text != stripped].head(3).tolist()
                found.append({
                    "column": column,
                    "issue": "Whitespace around values",
                    "detail": f"{dirty} value(s) start or end with spaces, e.g. {examples}",
                    "action": "trim",
                })
            if non_null.nunique() <= 1 and len(df) > 1:
                found.append({
                    "column": column,
                    "issue": "Constant column",
                    "detail": f"Only one distinct value ('{non_null.iloc[0]}'); it carries no information",
                    "action": "drop",
                })
                continue
            if non_null.nunique() > 1:
                numeric_rate = parsing.numeric_parse_rate(series)
                if numeric_rate >= 0.8:
                    examples = non_null.astype("string").str.strip().head(3).tolist()
                    found.append({
                        "column": column,
                        "issue": "Numbers stored as text",
                        "detail": f"{numeric_rate:.0%} of values look numeric, e.g. {examples}",
                        "action": "numeric",
                    })
                    continue
                date_rate = parsing.datetime_parse_rate(series)
                if date_rate >= 0.8:
                    examples = non_null.astype("string").str.strip().head(3).tolist()
                    found.append({
                        "column": column,
                        "issue": "Dates stored as text",
                        "detail": f"{date_rate:.0%} of values look like dates, e.g. {examples}",
                        "action": "datetime",
                    })
    return found


def profile(df: pd.DataFrame, types: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per column: the table used on the Data and Quality pages."""
    types = types or column_types(df)
    records = []
    for column in df.columns:
        series = df[column]
        non_null = series.dropna()
        kind = types[column]
        top, top_freq = "—", 0
        if not non_null.empty:
            counts = non_null.astype("string").value_counts()
            if not counts.empty:
                top, top_freq = str(counts.index[0]), int(counts.iloc[0])
        record = {
            "column": column,
            "type": kind,
            "non_null": int(len(non_null)),
            "missing_%": round(float(series.isna().mean() * 100), 2) if len(df) else 0.0,
            "unique": int(non_null.nunique()),
            "top_value": top,
            "top_freq": top_freq,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": "—",
            "max": "—",
        }
        if kind == "numeric" and not non_null.empty:
            record.update({
                "mean": non_null.mean(),
                "median": non_null.median(),
                "std": non_null.std(),
                "min": f"{non_null.min():,.4g}",
                "max": f"{non_null.max():,.4g}",
            })
        elif kind == "datetime" and not non_null.empty:
            record["min"] = str(non_null.min().date())
            record["max"] = str(non_null.max().date())
        records.append(record)
    return pd.DataFrame(records)


def numeric_describe(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df[numeric_columns(df)]
    if numeric.empty or numeric.shape[1] == 0:
        return pd.DataFrame()
    described = numeric.describe().T.reset_index().rename(columns={"index": "column"})
    return described.round(3)


def categorical_summary(df: pd.DataFrame, types: dict[str, str] | None = None, top: int = 5) -> pd.DataFrame:
    types = types or column_types(df)
    records = []
    for column, kind in types.items():
        if kind not in {"categorical", "boolean"}:
            continue
        counts = df[column].dropna().astype("string").value_counts().head(top)
        for value, count in counts.items():
            records.append({
                "column": column,
                "value": str(value),
                "count": int(count),
                "share_%": round(count / max(len(df), 1) * 100, 2),
            })
    return pd.DataFrame(records, columns=["column", "value", "count", "share_%"])


def parse_action_label(action: str) -> str:
    return {
        "numeric": "Convert to number",
        "datetime": "Convert to date",
        "trim": "Trim whitespace",
        "drop": "Drop constant column",
    }.get(action, action)
