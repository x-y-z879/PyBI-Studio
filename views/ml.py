"""Machine learning page: guided training, evaluation and prediction."""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from modules import ml, quality, ui

from . import common

TASK_LABELS = {"Auto (recommended)": "auto", "Classification": "classification",
               "Regression": "regression"}


def _default_target(df: pd.DataFrame, types: dict[str, str]) -> str:
    hints = {"survived", "returned", "species", "passed", "alive", "outcome", "churn",
             "default", "target", "label", "class", "result"}
    for column in df.columns:
        if str(column).lower() in hints:
            return column
    categorical = [c for c, kind in types.items()
                   if kind in {"categorical", "boolean"} and 2 <= df[c].nunique(dropna=True) <= 10]
    if categorical:
        return categorical[0]
    return str(df.columns[-1])


def _prediction_form(res: dict, df: pd.DataFrame, prefix: str) -> None:
    st.markdown("#### 🔮 Try the model")
    st.caption("Change the inputs and ask the trained model for a prediction.")
    with st.form(key=prefix + "pred_form"):
        values = {}
        columns = st.columns(3)
        for index, feature in enumerate(res["features"]):
            kind = res["schema"].get(feature, "categorical")
            widget_key = prefix + "pred_" + str(feature)
            with columns[index % 3]:
                if kind == "numeric":
                    series = pd.to_numeric(df[feature], errors="coerce").dropna()
                    median = float(series.median()) if not series.empty else 0.0
                    step = 1.0 if not series.empty and (series % 1 == 0).all() else 0.1
                    values[feature] = st.number_input(feature, value=median, step=step,
                                                      key=widget_key)
                elif kind == "datetime":
                    series = pd.to_datetime(df[feature], errors="coerce").dropna()
                    default = series.median().date() if not series.empty else date.today()
                    values[feature] = st.date_input(feature, value=default, key=widget_key)
                elif kind == "boolean":
                    values[feature] = st.selectbox(feature, [True, False],
                                                   format_func=lambda v: "Yes" if v else "No",
                                                   key=widget_key)
                else:
                    options = sorted(df[feature].dropna().astype(str).unique().tolist())[:200]
                    if options:
                        values[feature] = st.selectbox(feature, options, key=widget_key)
                    else:
                        values[feature] = st.text_input(feature, key=widget_key)
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        try:
            prediction = ml.predict_one(res, values)
        except Exception as exc:
            st.error(f"Could not predict: {exc}")
        else:
            if res["task"] == "regression":
                st.metric(f"Predicted {res['target']}", ui.fmt_num(prediction))
            else:
                st.metric(f"Predicted {res['target']}", str(prediction))
            st.caption("Predictions are only as reliable as the training data and "
                       "the selected features.")


def render(ctx: dict) -> None:
    if not common.empty_dataset_guard(ctx, "ml_reset"):
        return

    df, types, token = ctx["df"], ctx["types"], ctx["token"]
    prefix = f"ml_{token}_"
    ui.page_header("Machine learning", "Train a simple model, read honest metrics and make "
                                       "a prediction — with leakage checks built in.")

    if len(df) < 30:
        st.warning(f"Only {len(df)} rows are available; at least 30 are needed to train.")
    else:
        st.caption(f"Training uses the full cleaned dataset ({len(df):,} rows). "
                   "Sidebar filters do not affect the model.")

    setup = st.container(border=True)
    with setup:
        st.markdown("##### 1 · Choose the prediction problem")
        row = st.columns([1.4, 1.2, 1.2])
        default_target = _default_target(df, types)
        target = row[0].selectbox("Target (what to predict)", list(df.columns),
                                  index=list(df.columns).index(default_target),
                                  key=prefix + "target")
        auto_task = ml.detect_task(df, target)
        task_label = row[1].selectbox("Task", list(TASK_LABELS), key=prefix + "task")
        task = auto_task if TASK_LABELS[task_label] == "auto" else TASK_LABELS[task_label]
        model_label = row[2].selectbox("Model", list(ml.MODELS.values()), key=prefix + "model")
        model = [key for key, value in ml.MODELS.items() if value == model_label][0]
        st.caption(f"Detected task: **{auto_task}** · using **{task}** · model **{model_label}**.")

        if df[target].nunique(dropna=True) == len(df):
            st.warning(f"'{target}' is unique for every row (an identifier). "
                       "Predicting it is not meaningful.")

        other = [c for c in df.columns if c != target]
        numeric_columns = set(quality.numeric_columns(df))
        high_card = [c for c in other if c not in numeric_columns
                     and df[c].nunique(dropna=True) > 60]
        options = [c for c in other
                   if c not in high_card and df[c].nunique(dropna=True) > 1
                   and df[c].notna().any()]
        if high_card:
            st.caption("Excluded high-cardinality text columns (too many categories): "
                       + ", ".join(map(str, high_card[:8])))

        leaky = ml.leaky_features(df, target, options) if options else []
        identifiers = ml.identifier_columns(df, options)
        defaults = [c for c in options if c not in leaky and c not in identifiers]
        if leaky:
            st.warning("Left out by default because they already determine the target "
                       f"(data leakage): {', '.join(map(str, leaky))}.")
        if identifiers:
            st.caption("Excluded identifier-like columns from the defaults: "
                       + ", ".join(map(str, identifiers)))

        st.markdown("##### 2 · Choose the inputs")
        features = st.multiselect(
            "Features used by the model", options, default=defaults,
            key=prefix + f"feats_{target}",
            help="Only these columns are given to the model. Add columns to test whether "
                 "they improve the score.",
        )
        if len(features) > 20:
            st.caption("Many features increase the risk of overfitting and make the model "
                       "harder to explain.")

        can_train = len(df) >= 30 and bool(features)
        if not features:
            st.caption("Select at least one feature to enable training.")
        if st.button("🚀 Train model", key=prefix + "train", type="primary",
                     disabled=not can_train):
            try:
                with st.spinner("Training and cross-validating…"):
                    result = ml.train(df, target, features, task, model)
            except Exception as exc:
                st.session_state.pop("ml_result", None)
                st.error(f"Could not train: {exc}")
            else:
                st.session_state["ml_result"] = result

    res = st.session_state.get("ml_result")
    same_config = (
        res is not None
        and res["target"] == target
        and res["model"] == model
        and res["task"] == task
        and set(res["features"]) == set(features)
    )

    if res is not None and not same_config:
        st.info("The settings changed since the last training run. Train again to refresh "
                "the metrics below.")

    if res is None or not same_config:
        return

    st.divider()
    st.markdown("#### 3 · Results")
    st.success(ml.explain(res))
    if "cv_score" in res:
        metric = "R²" if res["cv_metric"] == "r2" else "macro F1"
        st.caption(f"Cross-validation {metric}: {res['cv_score']:.3f} ± {res['cv_std']:.3f} "
                   f"({res['cv_folds']} folds, training portion only). Trained on "
                   f"{res['n_train']:,} rows and tested on {res['n_test']:,} unseen rows.")

    if res["task"] == "regression":
        metrics = st.columns(4)
        metrics[0].metric("R² (higher is better)", f"{res['r2']:.3f}")
        metrics[1].metric("MAE (average error)", ui.fmt_num(res["mae"]))
        metrics[2].metric("RMSE", ui.fmt_num(res["rmse"]))
        metrics[3].metric("Naive MAE", ui.fmt_num(res["baseline_mae"]))
        plots = st.columns(2)
        with plots[0]:
            ui.plot(ml.actual_vs_pred_chart(res), key=prefix + "avp")
        with plots[1]:
            ui.plot(ml.residual_chart(res), key=prefix + "resid")
        st.caption("Points close to the dashed line are accurate. Residuals should look "
                   "randomly scattered around zero.")
    else:
        metrics = st.columns(4)
        metrics[0].metric("Accuracy", f"{res['accuracy']:.1%}")
        metrics[1].metric("Macro F1", f"{res['macro_f1']:.3f}")
        metrics[2].metric("Naive accuracy", f"{res['baseline_acc']:.1%}")
        metrics[3].metric("Test rows", ui.fmt_int(res["n_test"]))
        plots = st.columns([1.1, 1])
        with plots[0]:
            ui.plot(ml.confusion_chart(res), key=prefix + "cm")
        with plots[1]:
            st.markdown("##### Per-class report")
            st.dataframe(res["report"], width="stretch", hide_index=True)
        st.caption("Accuracy alone can hide weak classes: check precision, recall and F1 "
                   "for each class, especially with imbalanced targets.")

    importance = res["importance"]
    if importance["importance"].notna().any():
        ui.plot(ml.importance_chart(importance), key=prefix + "importance")
        st.caption("Model-based importance shows which original columns the model relies on. "
                   "Correlated features share credit and importance is not causation.")
    else:
        st.info("This model does not expose feature importances.")

    _prediction_form(res, df, prefix)

    with st.expander("ℹ️ How to read these results (and limitations)", expanded=False):
        st.markdown(
            "- The model is trained on a random 80% split and evaluated on the remaining 20%.\n"
            "- Cross-validation repeats training on several folds; it is a more stable estimate "
            "than a single split.\n"
            "- A score close to the *naive baseline* means the inputs add little information.\n"
            "- Leakage detection is heuristic: check that no feature is recorded *after* the "
            "target outcome.\n"
            "- Models are not hyper-parameter tuned, and only one train/test split is shown; "
            "small datasets produce uncertain results.\n"
            "- This module is for learning and exploration, not production decisions."
        )
