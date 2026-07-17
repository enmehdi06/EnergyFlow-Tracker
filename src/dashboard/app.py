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
    compute_baseline_metrics,
    compute_xgboost_metrics,
    filter_date_range,
    load_anomalies,
    load_features,
    load_recommendations,
    resample_daily_history,
    summarize_anomalies,
)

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

# ---- Full historical overview (entire dataset span, e.g. 2006-2010) ----
# Shown separately from the forecast/anomaly view below, since predictions
# and anomalies only exist for the held-out test period -- this section
# gives context on the household's full multi-year consumption pattern.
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
st.plotly_chart(hist_fig, use_container_width=True)
st.caption(
    f"Full dataset span: {daily_history.index.min().date()} to "
    f"{daily_history.index.max().date()} ({len(daily_history)} days, daily averages). "
    "The seasonal dip/rise in temperature and its relationship to consumption "
    "is visible here across the full multi-year history."
)

st.divider()

# ---- Sidebar: date range filter (scoped to the test period, since that's
# what anomalies_df / the model evaluation covers) ----
min_date = anomalies_df.index.min().date()
max_date = anomalies_df.index.max().date()

st.sidebar.header("Filters")
st.sidebar.caption(
    "This range covers the held-out TEST period only "
    "(the most recent ~20% of the dataset, chronologically) -- "
    "the window where forecasts and anomalies were evaluated."
)
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

start_ts = pd.Timestamp(start_date)
end_ts = pd.Timestamp(end_date) + pd.Timedelta(hours=23)

filtered_anomalies = filter_date_range(anomalies_df, start_ts, end_ts)

# ---- Model comparison metrics ----
st.subheader("Model Comparison (Test Period)")
col1, col2, col3 = st.columns(3)

baseline_metrics = compute_baseline_metrics(features_df)
xgboost_metrics = compute_xgboost_metrics(anomalies_df)

with col1:
    st.metric("Seasonal Naive MAE", f"{baseline_metrics.mae:.3f} kW")
    st.metric("XGBoost MAE", f"{xgboost_metrics.mae:.3f} kW")
with col2:
    st.metric("Seasonal Naive RMSE", f"{baseline_metrics.rmse:.3f} kW")
    st.metric("XGBoost RMSE", f"{xgboost_metrics.rmse:.3f} kW")
with col3:
    improvement = (baseline_metrics.mae - xgboost_metrics.mae) / baseline_metrics.mae * 100
    st.metric("MAE Improvement", f"{improvement:.1f}%")

# ---- Forecast vs actual chart, with anomalies highlighted ----
st.subheader("Consumption: Actual vs Predicted (Test Period)")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=filtered_anomalies.index,
        y=filtered_anomalies["actual"],
        name="Actual",
        line=dict(color="#1f77b4"),
    )
)
fig.add_trace(
    go.Scatter(
        x=filtered_anomalies.index,
        y=filtered_anomalies["predicted"],
        name="Predicted (XGBoost)",
        line=dict(color="#ff7f0e", dash="dot"),
    )
)

anomaly_points = filtered_anomalies[filtered_anomalies["is_anomaly"]]
fig.add_trace(
    go.Scatter(
        x=anomaly_points.index,
        y=anomaly_points["actual"],
        name="Anomaly",
        mode="markers",
        marker=dict(color="red", size=8, symbol="x"),
    )
)

fig.update_layout(
    xaxis_title="Time",
    yaxis_title="Global Active Power (kW)",
    hovermode="x unified",
    height=450,
)
st.plotly_chart(fig, use_container_width=True)

# ---- Anomaly summary ----
summary = summarize_anomalies(filtered_anomalies)
st.caption(
    f"{summary['n_anomalies']} anomalies detected out of {summary['total_points']} "
    f"points in the selected range ({summary['pct_anomalies']:.2f}%)."
)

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
