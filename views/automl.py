import io

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ml
from views.common import PALETTE, dataset_picker, explain, header

df, name, suggested = dataset_picker()

header("🤖 AutoML Studio",
       "Pick a target, and the studio cleans the data, trains several models, compares them with "
       "cross-validation, tunes the best one, explains it and lets you make predictions.",
       ["Preprocessing pipeline", "Cross-validation", "Classification", "Regression",
        "Hyperparameter tuning", "Permutation importance", "Learning curve", "Model export"])

# ---------------------------------------------------------------- setup
c1, c2, c3 = st.columns([2, 1, 1])
target = c1.selectbox("Target column (what to predict)", df.columns,
                      index=df.columns.tolist().index(suggested) if suggested in df.columns else len(df.columns) - 1)
test_size = c2.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
folds = c3.slider("Cross-validation folds", 3, 10, 5)

try:
    prep = ml.prepare(df, target, test_size=test_size)
except ValueError as err:
    st.error(f"Can't use this target: {err}")
    st.stop()

zoo = ml.CLASSIFIERS if prep.task == "classification" else ml.REGRESSORS
st.info(f"**Task detected: {prep.task}.** "
        f"{len(prep.X_train)} training rows, {len(prep.X_test)} test rows. "
        f"Using {len(prep.numeric)} numeric and {len(prep.categorical)} categorical features."
        + (f" Dropped {', '.join(prep.dropped)} (IDs, free text or mostly empty)." if prep.dropped else ""))

with st.expander("🧹 What the preprocessing pipeline does"):
    st.markdown(
        "- **Numeric columns:** fill missing values with the median, then standardise (mean 0, standard deviation 1).\n"
        "- **Categorical columns:** fill missing values with the most common value, then one-hot encode.\n"
        "- **Dropped:** ID columns, free text and columns more than 60% empty.\n\n"
        "The steps live inside a scikit-learn `Pipeline`, so they're learned from the training data only "
        "and applied the same way at prediction time. This prevents **data leakage**.")

default_models = list(zoo)[:5]
chosen = st.multiselect("Models to compare", list(zoo), default=default_models)
key = f"automl::{name}::{target}::{test_size}::{folds}"

if st.button("🚀 Train and compare", type="primary", disabled=not chosen):
    with st.spinner(f"Training {len(chosen)} models with {folds}-fold cross-validation..."):
        st.session_state[key] = {"prep": prep, "results": ml.train_models(prep, chosen, folds=folds)}
        st.session_state.pop(key + "::tuned", None)

state = st.session_state.get(key)
if not state:
    st.stop()

prep, results = state["prep"], state["results"]
main_metric = "F1" if prep.task == "classification" else "R²"

# ---------------------------------------------------------------- leaderboard
st.subheader("🏆 Leaderboard")
board = pd.DataFrame([{"Model": r.name, **r.metrics, f"CV {main_metric} (mean)": r.cv_mean,
                       "CV std": r.cv_std, "Train time (s)": r.fit_seconds} for r in results])
lower_better = {"MAE", "RMSE", "CV std", "Train time (s)"}
styled = board.style.format(precision=3)
for col in board.columns[1:]:
    styled = styled.highlight_min(subset=[col], color="#bbf7d0") if col in lower_better else \
        styled.highlight_max(subset=[col], color="#bbf7d0")
st.dataframe(styled, width="stretch", hide_index=True)

fig = go.Figure()
fig.add_bar(x=board["Model"], y=board[f"CV {main_metric} (mean)"], error_y=dict(type="data", array=board["CV std"]),
            name="Cross-validation", marker_color=PALETTE[0])
fig.add_bar(x=board["Model"], y=board[main_metric], name="Test set", marker_color=PALETTE[2])
fig.update_layout(barmode="group", height=380, yaxis_title=main_metric, legend=dict(orientation="h", y=1.1))
st.plotly_chart(fig, width="stretch")
explain("Why cross-validation?",
        f"A single train/test split can be lucky or unlucky. **{folds}-fold cross-validation** splits the training "
        f"data into {folds} parts, trains on {folds - 1} and tests on the remaining one, {folds} times, then averages. "
        "The error bar shows how much the score varies between folds. A model whose test score is far above its "
        "cross-validation score may just have had an easy test set.")

# ---------------------------------------------------------------- model details
st.subheader("🔍 Inspect a model")
tuned = st.session_state.get(key + "::tuned")
options = [r.name for r in results] + ([tuned.name] if tuned else [])
pick = st.selectbox("Model", options, index=len(options) - 1 if tuned else 0)
model = tuned if tuned and pick == tuned.name else next(r for r in results if r.name == pick)

cols = st.columns(len(model.metrics))
for c, (k, v) in zip(cols, model.metrics.items()):
    c.metric(k, f"{v:.3f}")

t_eval, t_explain, t_curve, t_tune, t_predict = st.tabs(
    ["Evaluation", "Explainability", "Learning curve", "Tune hyperparameters", "Predict & export"])

with t_eval:
    if prep.task == "classification":
        left, right = st.columns(2)
        cm = model.extras["confusion"]
        left.plotly_chart(px.imshow(cm, x=prep.classes, y=prep.classes, text_auto=True, color_continuous_scale="Blues",
                                    labels=dict(x="Predicted", y="Actual", color="Count"), title="Confusion matrix"),
                          width="stretch")
        if "roc" in model.extras:
            fpr, tpr = model.extras["roc"]
            roc = go.Figure()
            roc.add_scatter(x=fpr, y=tpr, mode="lines", name=f"AUC = {model.metrics['ROC AUC']:.3f}",
                            line=dict(color=PALETTE[0], width=3), fill="tozeroy")
            roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(dash="dash", color="grey"))
            roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate",
                              legend=dict(x=0.5, y=0.1))
            right.plotly_chart(roc, width="stretch")
        explain("Reading these charts",
                "- **Confusion matrix:** rows are the true class, columns the predicted class. The diagonal is correct.\n"
                "- **Precision:** of the cases the model flagged as positive, how many really were.\n"
                "- **Recall:** of the real positive cases, how many the model caught. In diagnosis, missing a sick "
                "patient is usually worse than a false alarm, so recall matters a lot.\n"
                "- **ROC curve:** the trade-off between catching positives and raising false alarms at every threshold. "
                "AUC is 1.0 for a perfect model and 0.5 for random guessing.")
    else:
        pred = model.extras["pred"]
        left, right = st.columns(2)
        sc = px.scatter(x=prep.y_test, y=pred, labels={"x": "Actual", "y": "Predicted"}, opacity=0.7,
                        title="Predicted vs actual", color_discrete_sequence=[PALETTE[0]])
        lo, hi = float(min(prep.y_test.min(), pred.min())), float(max(prep.y_test.max(), pred.max()))
        sc.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="grey"), name="Perfect")
        left.plotly_chart(sc, width="stretch")
        right.plotly_chart(px.histogram(x=prep.y_test - pred, nbins=30, title="Residuals (actual − predicted)",
                                        color_discrete_sequence=[PALETTE[3]]), width="stretch")
        explain("Reading these charts",
                "- **R²:** the share of variation in the target the model explains (1.0 is perfect, 0 is no better than the average).\n"
                "- **MAE:** the average size of an error, in the target's units. **RMSE** punishes big errors more.\n"
                "- Points close to the dashed line are good predictions. Residuals should be centred on 0.")

with t_explain:
    if st.button("Compute feature importance", key="imp_btn"):
        with st.spinner("Shuffling each feature and measuring the drop in score..."):
            st.session_state[key + "::imp::" + model.name] = ml.feature_importance(model, prep)
    imp = st.session_state.get(key + "::imp::" + model.name)
    if imp is not None:
        top = imp.head(15).iloc[::-1]
        st.plotly_chart(px.bar(top, x="importance", y="feature", error_x="std", orientation="h",
                               color_discrete_sequence=[PALETTE[4]]).update_layout(height=480), width="stretch")
        st.caption(f"Top driver: **{imp.iloc[0]['feature']}**.")
    explain("Permutation importance",
            "Shuffle one column so it no longer matches its rows, and measure how much the test score drops. "
            "A big drop means the model relies on that feature. It works for **any** model, including "
            "random forests and neural networks, which is why it's used to explain black-box models.")

with t_curve:
    if st.button("Plot learning curve", key="lc_btn"):
        with st.spinner("Retraining on growing amounts of data..."):
            st.session_state[key + "::lc::" + model.name] = ml.learning_curve_points(model, prep)
    lc = st.session_state.get(key + "::lc::" + model.name)
    if lc is not None:
        st.plotly_chart(px.line(lc, x="training rows", y=["train score", "test score"], markers=True,
                                color_discrete_sequence=[PALETTE[0], PALETTE[1]]), width="stretch")
        gap = lc["train score"].iloc[-1] - lc["test score"].iloc[-1]
        st.caption("Large gap between the lines: **overfitting** (the model memorises training data)."
                   if gap > 0.1 else "Lines close together: the model generalises well.")
    explain("Bias, variance and overfitting",
            "If the training score is much higher than the test score, the model is **overfitting**: it has learned "
            "noise in the training data. If both are low, it's **underfitting**: too simple for the problem. "
            "If the test score is still rising at the right of the chart, more data would probably help.")

with t_tune:
    base = model.name.replace(" (tuned)", "")
    grid = ml.PARAM_GRIDS.get(base)
    if not grid:
        st.info(f"No tuning grid for {base}. Pick another model.")
    else:
        st.write(f"Grid search over **{np.prod([len(v) for v in grid.values()])} combinations** "
                 f"× {folds} folds for **{base}**:")
        st.json(grid)
        if st.button(f"Tune {base}", type="primary"):
            with st.spinner("Searching hyperparameters..."):
                best, table = ml.tune(prep, base, folds=folds)
                st.session_state[key + "::tuned"] = best
                st.session_state[key + "::tunetable"] = table
            st.rerun()
        if tuned and tuned.name.startswith(base):
            before = next(r for r in results if r.name == base).metrics[main_metric] if base in [r.name for r in results] else None
            st.success(f"Best parameters: {tuned.extras['best_params']}. Test {main_metric}: "
                       f"{tuned.metrics[main_metric]:.3f}" + (f" (was {before:.3f})" if before is not None else ""))
            st.dataframe(st.session_state[key + "::tunetable"], width="stretch", hide_index=True)
    explain("Hyperparameters",
            "Hyperparameters are settings chosen before training, like the number of trees in a forest or "
            "*k* in K-nearest neighbours. **Grid search** tries every combination with cross-validation and keeps the best.")

with t_predict:
    st.write("Enter a patient's values to get a prediction. The defaults are a real row from the test set.")
    sample = prep.X_test.iloc[0]
    values = {}
    cols = st.columns(3)
    for i, f in enumerate(prep.features):
        with cols[i % 3]:
            if f in prep.numeric:
                s = prep.X_train[f]
                default = float(sample[f]) if pd.notna(sample[f]) else float(s.median())
                values[f] = st.number_input(f, value=default, key=f"in_{f}")
            else:
                opts = sorted(prep.X_train[f].dropna().astype(str).unique())
                cur = str(sample[f]) if pd.notna(sample[f]) else opts[0]
                values[f] = st.selectbox(f, opts, index=opts.index(cur) if cur in opts else 0, key=f"in_{f}")
    if st.button("Predict", type="primary"):
        for f in prep.categorical:  # restore the original dtype of numeric-looking categories
            if pd.api.types.is_numeric_dtype(prep.X_train[f]):
                values[f] = pd.to_numeric(values[f])
        label, proba = ml.predict_one(model, prep, values)
        if prep.task == "classification":
            st.success(f"Prediction: **{label}**")
            if proba:
                st.plotly_chart(px.bar(x=list(proba.keys()), y=list(proba.values()), labels={"x": "", "y": "probability"},
                                       color_discrete_sequence=[PALETTE[0]]).update_layout(height=280), width="stretch")
        else:
            st.success(f"Prediction: **{label:,.2f}**")
    buf = io.BytesIO()
    joblib.dump({"pipeline": model.pipeline, "features": prep.features, "classes": prep.classes}, buf)
    st.download_button("⬇️ Download trained model (.joblib)", buf.getvalue(),
                       file_name=f"{model.name.lower().replace(' ', '_')}.joblib")
    st.caption("The file contains the full pipeline (cleaning + model). Load it with `joblib.load` and call "
               "`['pipeline'].predict(df)`.")
