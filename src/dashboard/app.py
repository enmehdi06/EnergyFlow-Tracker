"""
EnergyFlow-Tracker interactive dashboard.

Run with: streamlit run src/dashboard/app.py

This file focuses on layout and rendering; all data loading and
computation logic lives in data_loader.py so it can be unit-tested
independently of Streamlit.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import (  # noqa: E402
    TARGET_COL,
    compute_live_benchmark,
    compute_shap_importance_live,
    filter_date_range,
    list_available_models,
    load_anomalies,
    load_features,
    load_model,
    load_quantile_model,
    load_recommendations,
    predict_quantile_bounds,
    predict_with_model,
    resample_daily_history,
    summarize_anomalies,
)
from evaluate import chronological_train_test_split  # noqa: E402
from feature_config import get_feature_columns  # noqa: E402

st.set_page_config(page_title="EnergyFlow-Tracker", layout="wide")

st.title("⚡ EnergyFlow-Tracker")
st.caption(
    "Forecasting, anomaly detection, and actionable savings recommendations "
    "for household electricity consumption."
)


@st.cache_data
def _load_all():
    features_df = load_features()
    anomalies_df = load_anomalies()
    recommendations_df = load_recommendations()
    return features_df, anomalies_df, recommendations_df


try:
    features_df, anomalies_df, recommendations_df = _load_all()
except FileNotFoundError as e:
    st.error(
        f"Missing data: {e}\n\n"
        "Run the pipeline first: make_dataset.py -> fetch_weather.py -> "
        "preprocess.py -> merge.py -> build_features.py -> train_xgboost.py -> "
        "anomaly.py -> recommend.py"
    )
    st.stop()

feature_cols = get_feature_columns(features_df)
_, test_df = chronological_train_test_split(features_df, test_size=0.2)

# ---- Full historical overview (entire dataset span, e.g. 2006-2010) ----
st.subheader("Historical Consumption Overview (Full Dataset)")

daily_history = resample_daily_history(features_df)

hist_fig = make_subplots(specs=[[{"secondary_y": True}]])
hist_fig.add_trace(
    go.Scatter(
        x=daily_history.index,
        y=daily_history[TARGET_COL],
        name="Daily Avg Consumption (kW)",
        line=dict(color="#1f77b4"),
    ),
    secondary_y=False,
)
if "temperature_c" in daily_history.columns:
    hist_fig.add_trace(
        go.Scatter(
            x=daily_history.index,
            y=daily_history["temperature_c"],
            name="Daily Avg Temperature (°C)",
            line=dict(color="#d62728", width=1),
            opacity=0.5,
        ),
        secondary_y=True,
    )
hist_fig.update_layout(height=350, hovermode="x unified")
hist_fig.update_yaxes(title_text="kW", secondary_y=False)
hist_fig.update_yaxes(title_text="°C", secondary_y=True)
st.plotly_chart(hist_fig, width='stretch')
st.caption(
    f"Full dataset span: {daily_history.index.min().date()} to "
    f"{daily_history.index.max().date()} ({len(daily_history)} days, daily averages)."
)

st.divider()

# ---- Sidebar: date range + model selector ----
min_date = anomalies_df.index.min().date()
max_date = anomalies_df.index.max().date()

st.sidebar.header("Filters")
st.sidebar.caption(
    "This range covers the held-out TEST period only "
    "(the most recent ~20% of the dataset, chronologically)."
)
date_range = st.sidebar.date_input(
    "Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

start_ts = pd.Timestamp(start_date)
end_ts = pd.Timestamp(end_date) + pd.Timedelta(hours=23)

st.sidebar.header("Model")
available_models = list_available_models()
if not available_models:
    st.sidebar.error("No trained models found. Run a train_*.py script first.")
    st.stop()
selected_model_name = st.sidebar.selectbox(
    "Point-estimate model", available_models,
    help="Choose which trained model's predictions to show in the chart below. "
         "Anomaly flags and recommendations are always based on XGBoost's residuals, "
         "regardless of this selection (see src/models/anomaly.py).",
)

show_uncertainty = st.sidebar.checkbox(
    "Show uncertainty band (90% interval)", value=True,
    help="Prediction interval from the separately-trained XGBoost quantile model "
         "(src/models/train_quantile.py) — independent of the point-estimate model selected above.",
)

# ---- Live model benchmark ----
st.subheader("Model Benchmark (Live, Test Period)")
st.caption(
    "Computed live via inference on already-trained, saved models — never retrained on "
    "page load, so this stays fast, and can never silently drift from what the saved models actually do."
)
benchmark_df = compute_live_benchmark(features_df)
st.dataframe(
    benchmark_df.style.format({"mae": "{:.4f}", "rmse": "{:.4f}", "mape": "{:.2f}%"}),
    width='stretch',
    hide_index=True,
)

# ---- Selected model's predictions on the test set ----
selected_model = load_model(selected_model_name)
selected_preds = predict_with_model(selected_model, test_df, feature_cols)
chart_df = pd.DataFrame(
    {"actual": test_df[TARGET_COL], "predicted": selected_preds}, index=test_df.index
)

# Anomaly flags always come from the precomputed XGBoost-based anomalies_df
# (see anomaly.py) -- reindex onto the current chart to line up regardless
# of which model is selected for the predicted line.
chart_df["is_anomaly"] = anomalies_df["is_anomaly"].reindex(chart_df.index, fill_value=False)

filtered_chart = filter_date_range(chart_df, start_ts, end_ts)

# ---- Forecast vs actual chart, with anomalies + optional uncertainty band ----
st.subheader(f"Consumption: Actual vs Predicted — {selected_model_name} (Test Period)")

fig = go.Figure()

if show_uncertainty:
    quantile_model = load_quantile_model()
    if quantile_model is not None:
        bounds = predict_quantile_bounds(quantile_model, test_df, feature_cols)
        filtered_bounds = filter_date_range(bounds, start_ts, end_ts)
        fig.add_trace(
            go.Scatter(
                x=filtered_bounds.index, y=filtered_bounds["upper"],
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=filtered_bounds.index, y=filtered_bounds["lower"],
                fill="tonexty", fillcolor="rgba(31,119,180,0.15)",
                line=dict(width=0), name="90% Prediction Interval (XGBoost quantile)",
            )
        )
    else:
        st.info("No quantile model found — run src/models/train_quantile.py to enable the uncertainty band.")

fig.add_trace(
    go.Scatter(x=filtered_chart.index, y=filtered_chart["actual"], name="Actual", line=dict(color="#1f77b4"))
)
fig.add_trace(
    go.Scatter(
        x=filtered_chart.index, y=filtered_chart["predicted"],
        name=f"Predicted ({selected_model_name})", line=dict(color="#ff7f0e", dash="dot"),
    )
)
anomaly_points = filtered_chart[filtered_chart["is_anomaly"]]
fig.add_trace(
    go.Scatter(
        x=anomaly_points.index, y=anomaly_points["actual"], name="Anomaly (XGBoost-based)",
        mode="markers", marker=dict(color="red", size=8, symbol="x"),
    )
)
fig.update_layout(xaxis_title="Time", yaxis_title="Global Active Power (kW)", hovermode="x unified", height=450)
st.plotly_chart(fig, width='stretch')

summary = summarize_anomalies(filtered_chart)
st.caption(
    f"{summary['n_anomalies']} anomalies detected out of {summary['total_points']} "
    f"points in the selected range ({summary['pct_anomalies']:.2f}%)."
)

st.divider()

# ---- SHAP feature importance for the selected model ----
st.subheader(f"Feature Importance (SHAP) — {selected_model_name}")
st.caption(
    "Computed live on a random sample of the test set for responsiveness. "
    "TreeExplainer works generically across all tree-based models here."
)
with st.spinner("Computing SHAP values..."):
    importance_df = compute_shap_importance_live(selected_model, test_df, feature_cols)

shap_fig = go.Figure(
    go.Bar(
        x=importance_df["mean_abs_shap"][::-1],
        y=importance_df["feature"][::-1],
        orientation="h",
    )
)
shap_fig.update_layout(
    xaxis_title="Mean |SHAP value|", height=max(350, 20 * len(importance_df)), margin=dict(l=200),
)
st.plotly_chart(shap_fig, width='stretch')

st.divider()

# ---- Recommendations ----
st.subheader("Recommendations")

if recommendations_df.empty:
    st.info("No recommendations generated — no unexpectedly high usage detected during peak hours.")
else:
    rec_df = recommendations_df.copy()
    rec_df["timestamp"] = pd.to_datetime(rec_df["timestamp"])
    filtered_recs = rec_df[(rec_df["timestamp"] >= start_ts) & (rec_df["timestamp"] <= end_ts)]

    if filtered_recs.empty:
        st.info("No recommendations in the selected date range.")
    else:
        for _, rec in filtered_recs.sort_values("timestamp", ascending=False).iterrows():
            with st.expander(f"{rec['timestamp']} — {rec['excess_kw']:.2f} kW above typical"):
                st.write(rec["message"])
