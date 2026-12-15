"""Reading datasets from uploads or the bundled sample library."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from modules import parsing

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UPLOAD_TYPES = ["csv", "tsv", "txt", "xlsx", "xlsm", "json", "parquet"]
FORMAT_HELP = "CSV, TSV, Excel (.xlsx), JSON or Parquet"
DATE_NAME_HINTS = ("date", "time", "timestamp", "created", "updated")
DATE_PATTERN = r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"

# (label, short description) shown in the sample picker and landing page.
SAMPLE_META = {
    "retail_sales.csv": ("Retail Sales", "Monthly orders, regions, revenue and returns — ideal for BI dashboards"),
    "titanic.csv": ("Titanic Passengers", "Classic classification dataset: who survived?"),
    "tips.csv": ("Restaurant Tips", "Bills, tips and customer attributes"),
    "penguins.csv": ("Palmer Penguins", "Measurements of three penguin species"),
    "gapminder.csv": ("Gapminder", "Life expectancy, population and GDP by country and year"),
    "mpg.csv": ("Auto MPG", "Fuel economy of cars from the 1970s"),
    "healthexp.csv": ("Health Spending", "Health spending vs life expectancy by country"),
    "students_dirty.csv": ("Students (messy)", "Deliberately dirty data — perfect for the cleaning workflow"),
    "test_comma.csv": ("Demo — comma decimals", "Small file with a dot decimal separator"),
    "test_semicolon.csv": ("Demo — semicolons", "Small file with ';' separator and decimal commas"),
    "test.xlsx": ("Demo — Excel workbook", "Small workbook used to test Excel import"),
    "test_tab.tsv": ("Demo — tabs", "Small file with tab separators"),
}


def list_samples() -> list[dict]:
    """Bundled datasets available without uploading anything."""
    samples = []
    for path in sorted(DATA_DIR.glob("*")):
        if path.suffix.lower() not in {".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".json", ".parquet"}:
            continue
        label, description = SAMPLE_META.get(path.name, (path.stem.replace("_", " ").title(), ""))
        samples.append({"file": path.name, "label": label, "description": description, "path": str(path)})
    return samples


def sample_path(name: str) -> Path:
    path = (DATA_DIR / name).resolve()
    if DATA_DIR.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(f"Unknown sample dataset: {name}")
    return path


@st.cache_data(show_spinner=False)
def _read_sample(path_str: str, mtime: float) -> pd.DataFrame:
    return read_path(path_str)


@st.cache_data(show_spinner=False)
def sample_shape(name: str, mtime: float) -> tuple[int, int]:
    path = sample_path(name)
    return _read_sample(str(path), mtime).shape


def load_sample(name: str) -> pd.DataFrame:
    path = sample_path(name)
    return _read_sample(str(path), path.stat().st_mtime)


def read_path(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    return read_any(path.read_bytes(), path.name)


def read_any(data: bytes, filename: str, sheet_name: str | int | None = None) -> pd.DataFrame:
    """Read an in-memory file based on its extension and normalise it."""
    suffix = Path(filename).suffix.lower()
    if not data:
        raise ValueError("The file is empty.")
    try:
        if suffix in {".csv", ".txt"}:
            df = _read_delimited(data, preferred=",")
        elif suffix == ".tsv":
            df = _read_delimited(data, preferred="\t")
        elif suffix in {".xlsx", ".xlsm"}:
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet_name if sheet_name is not None else 0)
        elif suffix == ".xls":
            raise ValueError("Legacy .xls files are not supported. Please save the workbook as .xlsx.")
        elif suffix == ".json":
            df = _read_json(data)
        elif suffix == ".parquet":
            df = pd.read_parquet(io.BytesIO(data))
        else:
            raise ValueError(f"Unsupported file type '{suffix or 'unknown'}'. Use {FORMAT_HELP}.")
    except ValueError:
        raise
    except Exception as exc:  # pandas raises many user-facing errors
        raise ValueError(f"Could not read '{filename}': {exc}") from exc

    if not isinstance(df, pd.DataFrame):
        raise ValueError("The file does not contain a tabular dataset.")
    df = _normalise(df)
    if df.shape[1] == 0:
        raise ValueError("No usable columns were found in the file.")
    if len(df) == 0:
        raise ValueError("The dataset has no rows.")
    return df


def excel_sheets(data: bytes) -> list[str]:
    """Sheet names of an in-memory Excel workbook."""
    try:
        with pd.ExcelFile(io.BytesIO(data)) as book:
            return list(book.sheet_names)
    except Exception:
        return []


def _read_delimited(data: bytes, preferred: str) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

        # 1) let pandas sniff the separator; 2) fall back to the extension default.
        for read_kwargs in (
            {"sep": None, "engine": "python"},
            {"sep": preferred, "engine": "python"},
        ):
            try:
                df = pd.read_csv(io.StringIO(text), **read_kwargs)
                if df.shape[1] >= 1 and len(df) >= 0:
                    return df
            except Exception as exc:
                last_error = exc
                continue
        break
    raise ValueError(f"Could not parse the delimited file ({last_error}).")


def _read_json(data: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Unknown text encoding in the JSON file.")

    try:
        return pd.read_json(io.StringIO(text))
    except Exception:
        pass
    try:
        return pd.read_json(io.StringIO(text), lines=True)
    except Exception:
        pass
    payload = json.loads(text)
    if isinstance(payload, list):
        return pd.json_normalize(payload)
    if isinstance(payload, dict):
        for key in ("data", "records", "rows"):
            if key in payload and isinstance(payload[key], list):
                return pd.json_normalize(payload[key])
        return pd.json_normalize(payload)
    raise ValueError("JSON must contain a list of records or an object of columns.")


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Clean structural issues that every page would otherwise have to handle."""
    df = df.copy()
    df = df.dropna(axis=1, how="all")
    df = df.loc[:, [c for c in df.columns if str(c).strip() != ""]]

    # "Unnamed: 3" columns are an artefact of trailing separators.
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed:") and df[c].isna().all()]
    if unnamed:
        df = df.drop(columns=unnamed)

    seen: dict[str, int] = {}
    columns = []
    for index, column in enumerate(df.columns):
        name = str(column).strip()
        if not name or name.startswith("Unnamed:"):
            name = f"column_{index + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        columns.append(name)
    df.columns = columns
    return _infer_datetimes(df.reset_index(drop=True))


def _infer_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Promote clearly date-like text columns (e.g. order_date) to real dates."""
    for column in df.columns:
        name = str(column).lower()
        if not any(hint in name for hint in DATE_NAME_HINTS):
            continue
        series = df[column]
        if (pd.api.types.is_numeric_dtype(series)
                or pd.api.types.is_bool_dtype(series)
                or pd.api.types.is_datetime64_any_dtype(series)):
            continue
        values = series.dropna().astype("string").str.strip()
        if values.empty:
            continue
        rate = float(values.str.match(DATE_PATTERN, na=False).mean())
        if rate < 0.9:
            continue
        parsed = parsing.coerce_datetime(series)
        if parsed.notna().sum() >= int(0.9 * len(values)):
            df[column] = parsed
    return df


def dataset_signature(filename: str, size: int, file_id: str | None = None) -> str:
    return f"{filename}|{size}|{file_id or ''}"
