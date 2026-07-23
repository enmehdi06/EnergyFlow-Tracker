"""
Data loading and preparation logic for the dashboard, kept separate from
the Streamlit UI code (app.py) so it can be unit-tested without needing
Streamlit installed or a running app.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Allow importing sibling modules from src/models/ (baseline.py, evaluate.py,
# feature_config.py, explain.py) without turning this project into an
# installed package -- consistent with how every other script in src/
# resolves its local imports.
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

TARGET_COL = "Global_active_power"

# Maps the display name shown in the dashboard's model selector to the
# .joblib filename each train_*.py script saves. Kept here (not imported
# from each training script) so the dashboard has zero dependency on
# xgboost/lightgbm/catboost/sklearn being importable just to know WHICH
# files to look for -- only needed once a specific model is actually loaded.
MODEL_FILES = {
    "XGBoost": "xgboost_model.joblib",
    "LightGBM": "lightgbm_model.joblib",
    "CatBoost": "catboost_model.joblib",
    "Random Forest": "random_forest_model.joblib",
}

# Cap on rows sent through SHAP's TreeExplainer for the live in-dashboard
# view. TreeExplainer is fast, but computing it on the full ~6-7k row test
# set on every dashboard interaction would make the UI sluggish; a random
# sample of this size gives a stable importance ranking without the wait.
SHAP_SAMPLE_SIZE = 500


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


def list_available_models() -> list[str]:
    """Which of the trained point-estimate models actually have a saved
    .joblib file on disk. Not every model in MODEL_FILES is guaranteed to
    exist -- the user may have only run train_xgboost.py, for instance --
    so the dashboard's model selector must only offer what's really there.
    """
    return [name for name, filename in MODEL_FILES.items() if (MODELS_DIR / filename).exists()]


def load_model(name: str):
    filename = MODEL_FILES[name]
    path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the corresponding train_*.py script first.")
    return joblib.load(path)


def predict_with_model(model, test_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    return model.predict(test_df[feature_cols])


def compute_live_benchmark(features_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute MAE/RMSE/MAPE for the seasonal-naive baseline plus every
    trained model that's actually present on disk, via live inference only
    (never retraining) -- this is fast enough to run on every dashboard
    load and guarantees the table shown can never silently drift from
    what the saved models actually do.
    """
    from evaluate import chronological_train_test_split, compute_metrics
    from feature_config import get_feature_columns

    _, test_df = chronological_train_test_split(features_df, test_size=0.2)
    feature_cols = get_feature_columns(features_df)

    rows = []
    baseline_metrics = compute_baseline_metrics(features_df)
    rows.append({"model": "Seasonal Naive (baseline)", "mae": baseline_metrics.mae,
                 "rmse": baseline_metrics.rmse, "mape": baseline_metrics.mape})

    for name in list_available_models():
        model = load_model(name)
        preds = predict_with_model(model, test_df, feature_cols)
        metrics = compute_metrics(test_df[TARGET_COL], preds)
        rows.append({"model": name, "mae": metrics.mae, "rmse": metrics.rmse, "mape": metrics.mape})

    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def load_quantile_model():
    """Returns None (not an error) if no quantile model was trained --
    the uncertainty band is an optional overlay, not a required element."""
    path = MODELS_DIR / "quantile_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def predict_quantile_bounds(
    quantile_model, test_df: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Returns a DataFrame (indexed like test_df) with lower/median/upper
    columns. Quantile crossing is corrected the same way as in
    train_quantile.py -- this must stay consistent with that script since
    both are presenting the same underlying model's output.
    """
    preds = quantile_model.predict(test_df[feature_cols])
    lower, median, upper = preds[:, 0], preds[:, 1], preds[:, 2]
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
    return pd.DataFrame({"lower": lower, "median": median, "upper": upper}, index=test_df.index)


def compute_shap_importance_live(
    model, test_df: pd.DataFrame, feature_cols: list[str], sample_size: int = SHAP_SAMPLE_SIZE
) -> pd.DataFrame:
    """Compute SHAP feature importance for whichever model is currently
    selected in the dashboard. shap.TreeExplainer works generically across
    all four tree-based models here (XGBoost, LightGBM, CatBoost, Random
    Forest), so this isn't XGBoost-specific despite explain.py originally
    being written just for XGBoost.

    A random sample (not the full test set) is used for speed -- see
    SHAP_SAMPLE_SIZE. random_state is fixed so repeated dashboard loads
    with the same model give the same importance ranking, rather than
    jittering between reruns.
    """
    import shap

    from explain import global_feature_importance

    sample_df = test_df.sample(n=min(sample_size, len(test_df)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(sample_df[feature_cols])
    return global_feature_importance(shap_values, feature_cols)
