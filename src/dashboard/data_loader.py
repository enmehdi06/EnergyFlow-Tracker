"""
Data loading and preparation logic for the dashboard, kept separate from
the Streamlit UI code (app.py) so it can be unit-tested without needing
Streamlit installed or a running app.
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Allow importing sibling modules from src/models/ (baseline.py, evaluate.py)
# without turning this project into an installed package -- consistent with
# how every other script in src/ resolves its local imports.
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

TARGET_COL = "Global_active_power"


def load_features() -> pd.DataFrame:
    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/features/build_features.py first.")
    return pd.read_parquet(path)


def load_anomalies() -> pd.DataFrame:
    """Contains actual/predicted/residual/is_anomaly for the XGBoost test set
    (produced by src/models/anomaly.py). Reused here so the dashboard doesn't
    need to reload the XGBoost model just to show forecast-vs-actual charts.
    """
    path = PROCESSED_DIR / "anomalies.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/models/anomaly.py first.")
    return pd.read_parquet(path)


def load_recommendations() -> pd.DataFrame:
    """Returns an empty DataFrame (not an error) if no recommendations were
    generated -- an empty result is a valid state, not a broken pipeline.
    """
    path = PROCESSED_DIR / "recommendations.parquet"
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "timestamp",
                "hour",
                "actual_kw",
                "typical_kw",
                "excess_kw",
                "suggested_offpeak_hour",
                "message",
            ]
        )
    return pd.read_parquet(path)


def filter_date_range(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Filter a timestamp-indexed DataFrame to [start, end] inclusive."""
    return df.loc[start:end]


def resample_daily_history(features_df: pd.DataFrame) -> pd.DataFrame:
    """Downsample the full hourly feature set (which spans the ENTIRE
    2006-2010 dataset, not just the test period) to daily means, for a
    lightweight full-history overview chart -- roughly 1,400 daily points
    instead of ~35,000 hourly ones, keeping the chart fast while still
    showing the complete historical span rather than only the test window
    that anomalies_df is limited to.
    """
    cols = [c for c in [TARGET_COL, "temperature_c"] if c in features_df.columns]
    return features_df[cols].resample("1D").mean()


def compute_baseline_metrics(features_df: pd.DataFrame):
    """Reuses the exact same baseline evaluation logic as src/models/baseline.py,
    so the dashboard's numbers can never silently drift from the documented
    model-comparison results.
    """
    from baseline import evaluate_baseline

    return evaluate_baseline(features_df)


def compute_xgboost_metrics(anomalies_df: pd.DataFrame):
    """XGBoost predictions are already stored in anomalies_df (computed once
    during src/models/anomaly.py), so metrics are recomputed from that saved
    output rather than needing to reload the model itself.
    """
    from evaluate import compute_metrics

    return compute_metrics(anomalies_df["actual"], anomalies_df["predicted"])


def summarize_anomalies(anomalies_df: pd.DataFrame) -> dict:
    total = len(anomalies_df)
    n_anomalies = int(anomalies_df["is_anomaly"].sum())
    pct = (n_anomalies / total * 100) if total else 0.0
    return {
        "total_points": total,
        "n_anomalies": n_anomalies,
        "pct_anomalies": pct,
    }
