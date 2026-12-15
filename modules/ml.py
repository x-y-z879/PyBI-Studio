"""Introductory supervised learning: preprocessing, training, evaluation, explanation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PRIMARY = "#4F46E5"
GRID = "#EEF2F7"
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"
MAX_CLASSES = 30

MODELS = {
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "linear": "Logistic / Linear Regression",
}


def detect_task(df: pd.DataFrame, target: str) -> str:
    """Numeric targets with many distinct values are treated as regression."""
    series = df[target].dropna()
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return "regression" if series.nunique() > 10 else "classification"
    return "classification"


def identifier_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [c for c in columns if len(df) > 20 and df[c].dropna().nunique() == len(df)]


def leaky_features(df: pd.DataFrame, target: str, features: list[str],
                   threshold: float = 0.97) -> list[str]:
    """Features that almost perfectly determine the target.

    Checks exact duplicates, near-perfect numeric correlation (regression) and
    category dominance (classification). High-cardinality identifiers are skipped.
    """
    data = df.dropna(subset=[target])
    if data.empty:
        return []
    if len(data) > 8000:
        data = data.sample(8000, random_state=0)
    target_is_numeric = pd.api.types.is_numeric_dtype(data[target])
    leaky: list[str] = []
    for feature in features:
        if feature not in data.columns:
            continue
        if data[feature].astype("string").fillna("\0").equals(
                data[target].astype("string").fillna("\0")):
            leaky.append(feature)
            continue
        unique = data[feature].nunique(dropna=True)
        if unique == 0 or unique > len(data) / 2:
            continue
        if target_is_numeric and pd.api.types.is_numeric_dtype(data[feature]):
            pair = data[[feature, target]].dropna()
            if len(pair) >= 10:
                corr = pair[feature].corr(pair[target])
                if corr is not None and not np.isnan(corr) and abs(corr) >= 0.999:
                    leaky.append(feature)
                    continue
        if data[target].nunique() <= MAX_CLASSES:
            coverage = (data.groupby([feature, target], dropna=False).size()
                        .groupby(level=0).max().sum() / len(data))
            if coverage >= threshold:
                leaky.append(feature)
    return leaky


def feature_schema(df: pd.DataFrame, features: list[str]) -> dict[str, str]:
    """Remember how each feature was typed at training time."""
    schema = {}
    for feature in features:
        series = df[feature]
        if pd.api.types.is_datetime64_any_dtype(series):
            schema[feature] = "datetime"
        elif pd.api.types.is_bool_dtype(series):
            schema[feature] = "boolean"
        elif pd.api.types.is_numeric_dtype(series):
            schema[feature] = "numeric"
        else:
            schema[feature] = "categorical"
    return schema


def _prepare_features(frame: pd.DataFrame, features: list[str],
                      schema: dict[str, str] | None = None) -> pd.DataFrame:
    """Turn datetimes into ordinals, booleans into 0/1 and normalise dtypes."""
    schema = schema or {}
    prepared = pd.DataFrame(index=frame.index)
    for feature in features:
        series = frame[feature]
        kind = schema.get(feature, "infer")
        if kind == "infer":
            if pd.api.types.is_datetime64_any_dtype(series):
                kind = "datetime"
            elif pd.api.types.is_bool_dtype(series):
                kind = "boolean"
            elif pd.api.types.is_numeric_dtype(series):
                kind = "numeric"
            else:
                kind = "categorical"

        if kind == "datetime":
            dates = pd.to_datetime(series, errors="coerce")
            prepared[feature] = dates.map(lambda value: value.toordinal() if pd.notna(value) else np.nan)
        elif kind == "boolean":
            prepared[feature] = series.map(lambda value: np.nan if pd.isna(value) else float(bool(value)))
        elif kind == "numeric":
            prepared[feature] = pd.to_numeric(series, errors="coerce").astype("float64")
        else:
            prepared[feature] = series.astype("string")
    return prepared.replace([np.inf, -np.inf], np.nan)


def _build_pipeline(features: pd.DataFrame, task: str, model_name: str, random_state: int) -> Pipeline:
    numeric = [c for c in features.columns
               if pd.api.types.is_numeric_dtype(features[c]) and not pd.api.types.is_bool_dtype(features[c])]
    categorical = [c for c in features.columns if c not in numeric]

    transformers = []
    if numeric:
        transformers.append((
            "num",
            Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
            categorical,
        ))
    if not transformers:
        raise ValueError("The selected features cannot be used by the model.")

    if model_name == "random_forest":
        model = (RandomForestRegressor(n_estimators=150, random_state=random_state)
                 if task == "regression"
                 else RandomForestClassifier(n_estimators=150, random_state=random_state))
    elif model_name == "gradient_boosting":
        model = (GradientBoostingRegressor(random_state=random_state)
                 if task == "regression"
                 else GradientBoostingClassifier(random_state=random_state))
    elif model_name == "linear":
        model = (LinearRegression()
                 if task == "regression"
                 else LogisticRegression(max_iter=2000, random_state=random_state))
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("prep", ColumnTransformer(transformers)), ("model", model)])


def train(df: pd.DataFrame, target: str, features: list[str], task: str,
          model_name: str = "random_forest", test_size: float = 0.2,
          cv_folds: int = 5, random_state: int = 42) -> dict:
    """Train, cross-validate and evaluate a single model on a held-out split."""
    if target not in df.columns:
        raise ValueError(f"Target '{target}' was not found.")
    if not features:
        raise ValueError("Select at least one feature.")
    if target in features:
        raise ValueError("The target cannot also be a feature.")
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Feature not found: {', '.join(missing)}")
    if task not in {"classification", "regression"}:
        raise ValueError(f"Unknown task: {task}")
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    data = df.dropna(subset=[target]).copy()
    if len(data) < 30:
        raise ValueError(f"Only {len(data)} rows have a target value; at least 30 are needed.")

    for feature in features:
        if data[feature].dropna().empty:
            raise ValueError(f"Feature '{feature}' has no usable values.")

    if task == "regression":
        if not pd.api.types.is_numeric_dtype(data[target]):
            raise ValueError(f"Regression needs a numeric target; '{target}' is not numeric.")
        finite = np.isfinite(pd.to_numeric(data[target], errors="coerce"))
        data = data.loc[finite]
        if len(data) < 30:
            raise ValueError("Too few finite target values to train.")
        y = pd.to_numeric(data[target], errors="coerce").astype(float)
        if y.nunique() < 2:
            raise ValueError(f"'{target}' has only one distinct value; there is nothing to learn.")
    else:
        y = data[target].astype("string")
        classes = y.nunique()
        if classes > MAX_CLASSES:
            raise ValueError(f"'{target}' has {classes} classes; the limit is {MAX_CLASSES}.")
        if classes < 2:
            raise ValueError(f"'{target}' has only one class; there is nothing to learn.")
        if classes == len(data):
            raise ValueError(f"'{target}' looks like an identifier (every row is unique).")
        smallest = int(y.value_counts().min())
        if smallest < 2:
            raise ValueError("Every class needs at least 2 rows to allow training/testing.")

    schema = feature_schema(data, features)
    X = _prepare_features(data, features, schema)
    if X.shape[1] == 0:
        raise ValueError("No usable features were selected.")

    split_kwargs = {"test_size": test_size, "random_state": random_state}
    if task == "classification":
        split_kwargs["stratify"] = y
    X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)

    pipeline = _build_pipeline(X, task, model_name, random_state)
    with np.errstate(all="ignore"):
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

    result = {
        "pipeline": pipeline,
        "task": task,
        "model": model_name,
        "model_label": MODELS[model_name],
        "features": list(features),
        "target": target,
        "schema": schema,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "y_test": y_test.reset_index(drop=True),
        "pred": pd.Series(predictions).reset_index(drop=True),
        "importance": feature_importance(pipeline, features),
    }

    # ---------------- cross-validation ----------------
    cv_folds = int(max(2, min(cv_folds, 5)))
    if task == "classification":
        cv_folds = min(cv_folds, int(y_train.value_counts().min()))
    if task == "regression":
        cv_folds = min(cv_folds, len(X_train) // 10)
    if cv_folds >= 2:
        scoring = "f1_macro" if task == "classification" else "r2"
        try:
            scores = cross_val_score(pipeline, X_train, y_train, cv=cv_folds,
                                     scoring=scoring, error_score="raise")
            result.update({"cv_score": float(np.mean(scores)), "cv_std": float(np.std(scores)),
                           "cv_folds": int(cv_folds), "cv_metric": scoring})
        except Exception:
            pass

    # ---------------- test metrics ----------------
    if task == "regression":
        result.update({
            "r2": float(r2_score(y_test, predictions)),
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(root_mean_squared_error(y_test, predictions)),
            "baseline_mae": float(mean_absolute_error(y_test, [y_train.mean()] * len(y_test))),
        })
    else:
        labels = sorted(y.unique())
        result["classes"] = labels
        result.update({
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            "baseline_acc": float(y_train.value_counts(normalize=True).max()),
            "confusion": pd.DataFrame(
                confusion_matrix(y_test, predictions, labels=labels),
                index=[f"true {c}" for c in labels],
                columns=[f"pred {c}" for c in labels],
            ),
            "report": pd.DataFrame(
                classification_report(y_test, predictions, output_dict=True, zero_division=0)
            ).T.reset_index().rename(columns={"index": "class"}).round(3),
        })
    return result


def feature_importance(pipeline: Pipeline, features: list[str]) -> pd.DataFrame:
    """Importance per original column, summing one-hot categories back together."""
    preprocessor = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        return pd.DataFrame({"feature": features, "importance": [np.nan] * len(features)})

    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_, dtype=float)
        if coefficients.ndim > 1:
            raw = np.abs(coefficients).mean(axis=0)
        else:
            raw = np.abs(coefficients)
    else:
        raw = np.full(len(names), np.nan)

    totals = {feature: 0.0 for feature in features}
    for name, value in zip(names, raw):
        cleaned = name.split("__", 1)[-1].replace("onehot__", "", 1)
        match = ""
        for feature in features:
            if cleaned == feature or cleaned.startswith(feature + "_"):
                if len(feature) > len(match):
                    match = feature
        if match:
            totals[match] += float(value)

    frame = pd.DataFrame({"feature": list(totals), "importance": list(totals.values())})
    frame["share"] = frame["importance"] / frame["importance"].sum() if frame["importance"].sum() else np.nan
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def predict_one(result: dict, values: dict) -> object:
    row = pd.DataFrame([{feature: values.get(feature) for feature in result["features"]}])
    prepared = _prepare_features(row, result["features"], result.get("schema"))
    prediction = result["pipeline"].predict(prepared)[0]
    if result["task"] == "regression":
        return float(prediction)
    return str(prediction)


def explain(result: dict) -> str:
    """Plain-language interpretation for non-programmers."""
    n_test = result["n_test"]
    if result["task"] == "regression":
        r2 = result["r2"]
        if r2 <= 0:
            headline = (f"The model is no better than always predicting the average of "
                        f"'{result['target']}'.")
            advice = " Try different features or another target."
        else:
            quality = ("excellent" if r2 > 0.8 else "good" if r2 > 0.6
                       else "moderate" if r2 > 0.3 else "weak")
            headline = (f"The model explains about {r2:.0%} of the variation in "
                        f"'{result['target']}' ({quality}).")
            advice = " "
        text = (f"{headline} Predictions are off by {result['mae']:,.2f} on average, "
                f"versus {result['baseline_mae']:,.2f} for a naive guess (the training average). "
                f"{advice}")
        if "cv_score" in result:
            text += (f" Cross-validation R² was {result['cv_score']:.2f} ± {result['cv_std']:.2f} "
                     f"across {result['cv_folds']} folds.")
            if result["cv_score"] > -0.1 and r2 - result["cv_score"] > 0.2:
                text += (" The held-out score is much higher than cross-validation, so this split "
                         "may be optimistic.")
        text += f" Evaluated on {n_test:,} unseen rows."
        return text

    accuracy, baseline = result["accuracy"], result["baseline_acc"]
    verdict = "clearly better than" if accuracy > baseline + 0.05 else \
              "better than" if accuracy > baseline + 0.02 else "about the same as"
    text = (f"The model predicts the correct class for {accuracy:.0%} of unseen rows "
            f"(macro F1 {result['macro_f1']:.2f}). Always guessing the most common class "
            f"would score {baseline:.0%}, so it is {verdict} that baseline.")
    if "cv_score" in result:
        text += (f" Cross-validation macro F1 was {result['cv_score']:.2f} ± {result['cv_std']:.2f} "
                 f"across {result['cv_folds']} folds.")
    if n_test < 30:
        text += (f" Only {n_test} rows were held out, so the result has wide uncertainty.")
    else:
        text += f" Evaluated on {n_test:,} unseen rows."
    return text


# --------------------------------------------------------------------------- charts

def importance_chart(importance: pd.DataFrame) -> object:
    data = importance.dropna(subset=["importance"]).sort_values("importance")
    fig = px.bar(data, x="importance", y="feature", orientation="h",
                 color_discrete_sequence=[PRIMARY],
                 labels={"importance": "Importance", "feature": ""},
                 title="What the model relies on")
    fig.update_layout(template="plotly_white", height=340,
                      margin=dict(l=8, r=16, t=52, b=8),
                      font=dict(family=FONT), paper_bgcolor="white", plot_bgcolor="white",
                      xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID))
    return fig


def actual_vs_pred_chart(result: dict) -> object:
    frame = pd.DataFrame({"actual": result["y_test"].astype(float),
                          "predicted": pd.to_numeric(result["pred"], errors="coerce")})
    fig = px.scatter(frame, x="actual", y="predicted", opacity=0.7,
                     color_discrete_sequence=[PRIMARY],
                     title="Actual vs predicted (test set)")
    low, high = float(frame.min().min()), float(frame.max().max())
    fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high,
                  line=dict(dash="dash", color="#94A3B8"))
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="white")))
    fig.update_layout(template="plotly_white", height=380, font=dict(family=FONT),
                      margin=dict(l=8, r=12, t=52, b=8), paper_bgcolor="white",
                      plot_bgcolor="white", xaxis=dict(gridcolor=GRID),
                      yaxis=dict(gridcolor=GRID))
    return fig


def residual_chart(result: dict) -> object:
    residual = result["y_test"].astype(float) - pd.to_numeric(result["pred"], errors="coerce")
    frame = pd.DataFrame({"predicted": pd.to_numeric(result["pred"], errors="coerce"),
                          "residual": residual})
    fig = px.scatter(frame, x="predicted", y="residual", opacity=0.7,
                     color_discrete_sequence=["#0EA5E9"],
                     title="Residuals (errors) on the test set")
    fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="white")))
    fig.update_layout(template="plotly_white", height=380, font=dict(family=FONT),
                      margin=dict(l=8, r=12, t=52, b=8), paper_bgcolor="white",
                      plot_bgcolor="white", xaxis=dict(gridcolor=GRID),
                      yaxis=dict(gridcolor=GRID))
    return fig


def confusion_chart(result: dict) -> object:
    fig = px.imshow(result["confusion"], text_auto=True, aspect="auto",
                    title="Confusion matrix (test set)",
                    color_continuous_scale="Purples")
    fig.update_layout(height=380, font=dict(family=FONT),
                      margin=dict(l=8, r=12, t=52, b=8), paper_bgcolor="white")
    return fig
