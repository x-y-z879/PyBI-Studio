"""Small, dependency-free coercion helpers shared by quality and cleaning."""
from __future__ import annotations

import pandas as pd

CURRENCY = r"[€$£]"


def coerce_numeric(series: pd.Series) -> pd.Series:
    """Convert messy text numbers to floats.

    Handles currency symbols, spaces used as thousands separators,
    parentheses for negatives, percentages, "1,234.56" and decimal commas
    such as "15,5". Values that cannot be parsed become NaN.
    """
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype("float64")

    text = series.astype("string").str.strip()
    text = text.str.replace("\u00a0", "", regex=False)
    text = text.str.replace(r"\s+", "", regex=True)
    text = text.str.replace(rf"^{CURRENCY}", "", regex=True)
    text = text.str.replace(rf"{CURRENCY}", "", regex=True)
    text = text.str.replace("%", "", regex=False)
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    text = text.str.replace(r"^\+", "", regex=True)

    # "1,234" / "1,234,567.89" use commas as thousands separators.
    thousands = text.str.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$", na=False)
    text = text.where(~thousands, text.str.replace(",", "", regex=False))
    # Any remaining comma is a decimal comma.
    text = text.str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def numeric_parse_rate(series: pd.Series, sample: int = 5000) -> float:
    values = series.dropna()
    if values.empty:
        return 0.0
    if pd.api.types.is_numeric_dtype(values):
        return 1.0
    values = values.head(sample)
    return float(coerce_numeric(values).notna().mean())


def coerce_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        return pd.to_datetime(series, errors="coerce")


def datetime_parse_rate(series: pd.Series, sample: int = 5000) -> float:
    values = series.dropna()
    if values.empty or pd.api.types.is_numeric_dtype(values):
        return 0.0
    values = values.head(sample).astype("string").str.strip()
    # Require a recognisable date pattern; plain numbers such as "1952" are not dates.
    if not values.str.contains(r"[-/.:]|[A-Za-z]{3}", regex=True, na=False).any():
        return 0.0
    return float(coerce_datetime(values).notna().mean())
