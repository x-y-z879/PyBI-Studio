# PyBI Studio

PyBI Studio is a no-code Business Intelligence workspace built with Streamlit. It takes a
spreadsheet from raw file to a shareable report: audit data quality, clean it with reversible
steps, build and pin charts, configure a dashboard with KPIs, export HTML/Excel reports, and
train a baseline supervised model with leakage checks.

The project was originally a single-file prototype. It is now split into a thin application
shell (`app.py`), pure data modules (`modules/`) and page views (`views/`), while preserving
its identity: sample datasets, the cleaning recipe, chart suggestions and pinning.

## Quick start

Requirements: Python 3.10+ (tested with Python 3.12).

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>. No dataset is required to start — the landing page
offers bundled samples or a file upload.

## What you can do

### 1. Import

- CSV, TSV/TXT, Excel (`.xlsx`/`.xlsm`), JSON and Parquet.
- Automatic delimiter and encoding fallback, JSON records/columns detection, and worksheet
  selection for multi-sheet workbooks.
- Bundled sample library, including a deliberately messy dataset for the cleaning workflow.
- ISO-style date columns are promoted to datetime automatically; the original file is never
  modified.
- Structure clean-up: unnamed/empty columns are removed and duplicate headers are made unique.

### 2. Understand

- Overview page with row/column counts, missing cells, duplicates, quality score, KPIs and
  rule-based observations (trends, correlations, missing-data and category findings).
- Data explorer with a searchable table, statistics, categorical summaries and a per-column
  profile.
- Quality page with an IQR outlier report, missing-value chart, duplicate preview, quality gauge
  and actionable suggestions (convert text numbers/dates, trim whitespace, drop unusable columns).

### 3. Clean

Every action is stored as a step in a **recipe** and replayed on top of the untouched original:

- drop duplicate rows (optionally by subset)
- fill missing values (mean, median, mode, custom value) or drop affected rows
- cap or remove IQR outliers
- convert column types (numeric, date, boolean, text)
- replace values, trim whitespace, rename/drop columns, drop constant columns

Steps can be removed individually, undone, reset, exported/imported as JSON and replayed on new
data. A CSV of the cleaned table is available for download. Invalid steps are reported instead of
crashing the app.

### 4. Visualize

- Chart studio with live preview: bar, line, area, scatter, histogram, box, violin, donut and
  correlation heatmap.
- Dynamic column pickers that only offer valid combinations, aggregation choice, top-N,
  horizontal bars, bin count, palette, custom titles and axis labels.
- Rule-based chart suggestions; any chart can be pinned in one click.
- Sidebar filters (numeric ranges, dates, categories) apply to Overview, Charts and Dashboard,
  while Data, Quality and Cleaning always show the complete cleaned table.

### 5. Dashboard and reports

- Up to four KPI cards with a selectable statistic.
- Pinned charts in a responsive grid; individual removal and clear-all.
- Self-contained HTML report (Plotly embedded, works offline, respects filters) with KPI cards
  and chart titles.
- Excel workbook with the data, column profile, KPIs and chart specifications; dashboard
  configuration can be saved/loaded as JSON.

### 6. Machine learning

- Target selection with automatic classification/regression detection, model choice
  (random forest, gradient boosting or linear/logistic regression), feature selection and a
  schema-aware prediction form.
- Leakage guardrails: duplicate columns, near-perfect correlations, identifier columns and
  category-dominance heuristics are flagged and excluded from the default features.
- Preprocessing pipeline handles missing values, scaling and one-hot encoding; training uses an
  80/20 hold-out plus cross-validation.
- Metrics: R²/MAE/RMSE against a naive baseline for regression; accuracy, macro F1, per-class
  report and confusion matrix for classification. Results include a plain-language explanation
  and a limitations note. Models are educational baselines, not production systems.

## Project structure

```text
pybi_studio/
├── app.py                  # shell: data source, navigation, session state, error boundary
├── modules/                # framework-agnostic logic
│   ├── loader.py           # CSV/Excel/JSON/Parquet reading, samples, date inference
│   ├── parsing.py          # numeric/date coercion helpers
│   ├── quality.py          # types, missing/duplicates/outliers, scoring, profiling
│   ├── cleaning.py         # pure cleaning operations
│   ├── recipe.py           # replayable cleaning steps (JSON-safe)
│   ├── filters.py          # sidebar filter widgets -> filtered DataFrame
│   ├── charts.py           # chart builder, suggestions, KPIs, insights
│   ├── dashboard.py        # dashboard specs, HTML/Excel exports
│   ├── ml.py               # training, evaluation, leakage checks, prediction
│   └── ui.py               # theme, cards, formatting, flash messages
├── views/                  # one module per page
│   ├── overview.py  data.py  quality.py  cleaning.py
│   ├── charts.py  dashboard.py  ml.py  common.py
├── data/                   # bundled sample datasets
├── tests/run_checks.py     # module + headless AppTest checks
├── .streamlit/config.toml  # theme and upload limit
└── requirements.txt
```

Data modules do not render UI (except the filter widget module), so they can be tested and reused
directly. Page views receive a shared context (`df`, filtered `fdf`, types, summary, token, …) from
the application shell. Widget keys are namespaced by a dataset token, and dataset-specific state is
cleared when a different file is loaded.

## Testing

Run the checks from the project root:

```bash
python tests/run_checks.py
```

The script covers:

- loading every bundled sample and every supported upload format
- quality metrics, profile output and inconsistency detection
- cleaning operations and recipe JSON/error handling
- all nine chart types, suggestions, KPIs and insights
- dashboard chart building and HTML/Excel/JSON exports
- classification, regression, date features, leakage/identifier detection and prediction
- headless Streamlit workflows: landing page, navigation, filters, cleaning/undo, recipe import,
  chart builder, pinning, dashboard exports, model training/prediction, CSV/Excel uploads,
  empty-dataset guards and dataset switching

At the time of writing, all checks pass with Streamlit 1.67.0, pandas 3.1.1, NumPy 2.5.5,
Plotly 7.1.0, scikit-learn 1.9.1, openpyxl 3.1.5 and pyarrow 26.0.1. The Streamlit server was
also started headless and returned HTTP 200 on `/` and `ok` on `/_stcore/health`.

The automated checks simulate interactions; the visual layout and responsiveness were designed
for desktop and narrow screens but should still be spot-checked in a real browser after changes.

## Limitations / known issues

- `.xls` (legacy binary Excel) is not supported; save as `.xlsx` first. The app shows a clear
  message rather than failing silently.
- Automatic date promotion only applies to columns whose names look like dates and whose values
  use numeric date patterns; other date text can be converted on the Cleaning page.
- Leakage detection is heuristic (identical columns, correlation ≥ 0.999, category dominance).
  It cannot know when a feature was recorded after the target outcome.
- Models use a single 80/20 split plus cross-validation; there is no hyper-parameter tuning,
  automated feature engineering or time-series validation.
- Large files are processed in memory; Streamlit's upload limit is configured to 200 MB.
- Outlier handling is univariate (IQR); multivariate anomalies are out of scope.
- Reports reflect the current filters at build time. Rebuild after changing filters or charts.

## Dependency notes

`requirements.txt` lists only the libraries the app uses directly. Exact tested versions are
recorded above; ranges allow compatible updates within the next major version. PyArrow is required
for Parquet support and is also used by Streamlit's dataframe serialization.
