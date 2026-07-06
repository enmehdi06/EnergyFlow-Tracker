"""
Feature engineering for the energy consumption forecasting model.

Three families of features are built:
1. Calendar features    -- hour of day, day of week, month, weekend flag
   (capture daily/weekly seasonality without needing a specialized model)
2. Lag features          -- consumption at t-1h, t-24h, t-168h (1 week ago)
   (the single strongest predictors for household energy: "what did this
   household use at this same hour yesterday / last week")
3. Rolling features      -- rolling mean/std over the last 24h
   (capture recent trend, e.g. "has this household been using more than usual")

Weather features (temperature_c, humidity_pct) are expected to already be
present in the input from src/data/merge.py and are passed through unchanged.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_COL = "Global_active_power"

LAG_HOURS = [1, 24, 168]  # 1 hour, 1 day, 1 week
ROLLING_WINDOW_HOURS = 24


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek  # 0 = Monday
    df["month"] = df.index.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def add_lag_features(
    df: pd.DataFrame, target_col: str = TARGET_COL, lags: list[int] = LAG_HOURS
) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}h"] = df[target_col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    window: int = ROLLING_WINDOW_HOURS,
) -> pd.DataFrame:
    df = df.copy()
    # shift(1) first so the rolling window only uses past data, never the
    # current row's own target value (avoids leaking the label into features)
    shifted = df[target_col].shift(1)
    df[f"{target_col}_rolling_mean_{window}h"] = shifted.rolling(window).mean()
    df[f"{target_col}_rolling_std_{window}h"] = shifted.rolling(window).std()
    return df


def build_feature_set(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """Apply all feature engineering steps in sequence."""
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    if drop_na:
        # Rows at the start of the series won't have full lag/rolling history
        # (e.g. the first 168 hours can't have a lag_168h value). These rows
        # are dropped rather than filled, since fabricating a week of fake
        # history would bias early training data.
        before = len(df)
        df = df.dropna()
        print(f"Dropped {before - len(df)} rows without full lag/rolling history.")

    return df


def run_pipeline(save: bool = True) -> pd.DataFrame:
    merged_path = PROCESSED_DIR / "merged.parquet"
    if not merged_path.exists():
        raise FileNotFoundError(
            f"{merged_path} not found. Run src/data/merge.py first."
        )

    df = pd.read_parquet(merged_path)
    features_df = build_feature_set(df)

    if save:
        out_path = PROCESSED_DIR / "features.parquet"
        features_df.to_parquet(out_path)
        print(f"Saved feature set to {out_path} ({len(features_df)} rows, {len(features_df.columns)} columns)")

    return features_df


if __name__ == "__main__":
    run_pipeline()
