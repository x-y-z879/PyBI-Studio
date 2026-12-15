"""Pure DataFrame cleaning operations. Every function returns a new DataFrame."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules import parsing


def _require(df: pd.DataFrame, columns: list[str] | str) -> None:
    columns = [columns] if isinstance(columns, str) else columns
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Column not found: {', '.join(map(str, missing))}")


def drop_duplicates(df: pd.DataFrame, subset: list[str] | None = None, keep: str = "first") -> pd.DataFrame:
    if subset:
        _require(df, subset)
    return df.drop_duplicates(subset=subset or None, keep=keep).reset_index(drop=True)


def drop_missing_rows(df: pd.DataFrame, columns: list[str] | None = None, how: str = "any") -> pd.DataFrame:
    if columns:
        _require(df, columns)
        return df.dropna(subset=columns, how=how).reset_index(drop=True)
    return df.dropna(how=how).reset_index(drop=True)


def fill_missing(df: pd.DataFrame, column: str, method: str, value=None) -> pd.DataFrame:
    """Fill missing values with a statistic or a custom value."""
    _require(df, column)
    out = df.copy()
    if method in {"mean", "median"} and not pd.api.types.is_numeric_dtype(out[column]):
        raise ValueError(f"'{column}' is not numeric; use mode or a custom value.")
    if method == "mean":
        fill = out[column].mean()
    elif method == "median":
        fill = out[column].median()
    elif method == "mode":
        modes = out[column].mode(dropna=True)
        if modes.empty:
            raise ValueError(f"'{column}' has no non-missing value to use as a mode.")
        fill = modes.iloc[0]
    elif method == "value":
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError("Enter a value to fill with.")
        if pd.api.types.is_numeric_dtype(out[column]):
            fill = parsing.coerce_numeric(pd.Series([value])).iloc[0]
            if pd.isna(fill):
                raise ValueError(f"'{value}' is not a valid number.")
        else:
            fill = value
    else:
        raise ValueError(f"Unknown fill method: {method}")
    if pd.isna(fill):
        raise ValueError(f"'{column}' has no usable value to fill with.")
    out[column] = out[column].fillna(fill)
    return out


def _to_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    if pd.api.types.is_numeric_dtype(series):
        return series.map(lambda v: pd.NA if pd.isna(v) else bool(v)).astype("boolean")
    text = series.astype("string").str.strip().str.lower()
    mapping = {"true": True, "t": True, "yes": True, "y": True, "1": True,
               "false": False, "f": False, "no": False, "n": False, "0": False}
    return text.map(mapping).astype("boolean")


def convert_type(df: pd.DataFrame, column: str, target: str) -> pd.DataFrame:
    """Convert a column to numeric, datetime, boolean or text."""
    _require(df, column)
    out = df.copy()
    if target == "numeric":
        out[column] = parsing.coerce_numeric(out[column])
    elif target == "datetime":
        out[column] = parsing.coerce_datetime(out[column])
    elif target == "boolean":
        out[column] = _to_boolean(out[column])
    elif target == "text":
        out[column] = out[column].astype("string")
    else:
        raise ValueError(f"Unknown target type: {target}")
    return out


def drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        raise ValueError("Select at least one column to drop.")
    _require(df, columns)
    if set(columns) >= set(df.columns):
        raise ValueError("At least one column must remain.")
    return df.drop(columns=columns)


def rename_column(df: pd.DataFrame, column: str, new_name: str) -> pd.DataFrame:
    _require(df, column)
    new_name = str(new_name).strip()
    if not new_name:
        raise ValueError("The new column name cannot be empty.")
    if new_name != column and new_name in df.columns:
        raise ValueError(f"A column named '{new_name}' already exists.")
    return df.rename(columns={column: new_name})


def trim_whitespace(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    targets = columns or [c for c in out.columns if pd.api.types.is_string_dtype(out[c])
                          or pd.api.types.is_object_dtype(out[c])]
    _require(out, targets)
    for column in targets:
        out[column] = out[column].astype("string").str.strip()
    return out


def replace_values(df: pd.DataFrame, column: str, old, new) -> pd.DataFrame:
    """Replace exact values. ``new=None`` turns matching cells into missing values."""
    _require(df, column)
    out = df.copy()
    series = out[column]
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        old_number = parsing.coerce_numeric(pd.Series([old])).iloc[0]
        if pd.isna(old_number):
            raise ValueError(f"'{old}' is not a valid number for this column.")
        mask = series == old_number
    else:
        mask = series.astype("string").str.strip() == str(old).strip()

    if not mask.any():
        raise ValueError(f"No cell in '{column}' equals '{old}'.")

    if new is None:
        out[column] = series.mask(mask, np.nan)
    elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        new_number = parsing.coerce_numeric(pd.Series([new])).iloc[0]
        if pd.isna(new_number):
            raise ValueError(f"'{new}' is not a valid number for this column.")
        out[column] = series.mask(mask, new_number)
    else:
        out[column] = series.astype("string").mask(mask, str(new))
    return out


def handle_outliers(df: pd.DataFrame, columns: list[str], method: str = "cap",
                    factor: float = 1.5) -> pd.DataFrame:
    """Remove or winsorise outliers using the IQR rule on the chosen columns."""
    if not columns:
        raise ValueError("Select at least one numeric column.")
    _require(df, columns)
    out = df.copy()
    mask = pd.Series(False, index=out.index)
    eligible = 0
    for column in columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            raise ValueError(f"'{column}' is not numeric.")
        series = out[column].dropna()
        if series.nunique() <= 10:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - factor * iqr, q3 + factor * iqr
        eligible += 1
        if method == "cap":
            out[column] = out[column].clip(lower=low, upper=high)
        elif method == "remove":
            mask |= (out[column] < low) | (out[column] > high)
        else:
            raise ValueError(f"Unknown outlier method: {method}")
    if eligible == 0:
        raise ValueError("The selected columns are too discrete for the IQR rule.")
    if method == "remove":
        out = out.loc[~mask].reset_index(drop=True)
    return out


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if not constant:
        return df.copy()
    if len(constant) == len(df.columns):
        raise ValueError("Every column is constant; nothing would remain.")
    return df.drop(columns=constant)
