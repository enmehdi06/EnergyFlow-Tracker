"""
Feature engineering for the energy consumption forecasting model.

Families of features built:
1. Calendar features    -- hour of day, day of week, month, weekend flag
2. Cyclical encoding     -- sin/cos of hour and month (see add_cyclical_features)
3. Holiday indicator     -- French public holidays (see add_holiday_feature)
4. Degree-day features   -- HDD/CDD derived from temperature (see add_degree_day_features)
5. Lag features          -- consumption at t-1h, t-24h, t-168h (1 week ago)
6. Rolling features      -- rolling mean/std over the last 24h

Weather features (temperature_c, humidity_pct) are expected to already be
present in the input from src/data/merge.py and are passed through unchanged.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_COL = "Global_active_power"

LAG_HOURS = [1, 24, 168]  # 1 hour, 1 day, 1 week
ROLLING_WINDOW_HOURS = 24

# Base temperature for degree-day calculations. 18°C (65°F) is the
# conventional reference used by utilities and energy analysts: below it,
# heating is typically needed (HDD); above it, cooling is typically needed
# (CDD). It's a standard, not something tuned to this specific household.
DEGREE_DAY_BASE_TEMP_C = 18.0

# The household is in Sceaux, France (see src/data/fetch_weather.py), so
# French national holidays are the relevant calendar.
HOLIDAY_COUNTRY = "FR"


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sin/cos encode hour and month.

    Raw integer hour/month (e.g. 23 vs 0) implies hour 23 is "far" from
    hour 0 numerically, when they're actually adjacent on the clock. Tree
    models like XGBoost can partially work around this by splitting on
    both ends, but the encoding removes the discontinuity outright and
    matters a lot if this feature set is ever reused for a linear model
    or a neural network later. Must run AFTER add_calendar_features
    (needs the 'hour' and 'month' columns).
    """
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_holiday_feature(df: pd.DataFrame, country: str = HOLIDAY_COUNTRY) -> pd.DataFrame:
    """Flag French public holidays (the household is in Sceaux, France).

    Holidays matter for consumption because they break the normal
    weekday/weekend routine the model otherwise relies on (e.g. a
    Wednesday that's actually a holiday behaves more like a weekend).
    """
    import holidays as holidays_lib

    df = df.copy()
    years = range(int(df.index.year.min()), int(df.index.year.max()) + 1)
    country_holidays = holidays_lib.country_holidays(country, years=list(years))
    holiday_dates = set(country_holidays.keys())

    dates = pd.Series(df.index.date, index=df.index)
    df["is_holiday"] = dates.isin(holiday_dates).astype(int)
    return df


def add_degree_day_features(
    df: pd.DataFrame, base_temp: float = DEGREE_DAY_BASE_TEMP_C
) -> pd.DataFrame:
    """Heating/Cooling Degree Days, derived from temperature relative to a
    base comfort temperature (18°C).

    HDD = how much heating is needed (temperature below base)
    CDD = how much cooling is needed (temperature above base)

    These are more directly meaningful to an energy model than raw
    temperature: a household's heating load scales with HOW FAR BELOW
    the comfort threshold the temperature is, not with the raw
    temperature value itself (e.g. going from 10°C to 5°C matters a lot
    more for heating than going from 25°C to 20°C, even though both are
    5-degree drops).
    """
    if "temperature_c" not in df.columns:
        raise KeyError(
            "temperature_c column required for degree-day features. "
            "Run src/data/merge.py first."
        )
    df = df.copy()
    df["hdd"] = (base_temp - df["temperature_c"]).clip(lower=0)
    df["cdd"] = (df["temperature_c"] - base_temp).clip(lower=0)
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
    shifted = df[target_col].shift(1)
    df[f"{target_col}_rolling_mean_{window}h"] = shifted.rolling(window).mean()
    df[f"{target_col}_rolling_std_{window}h"] = shifted.rolling(window).std()
    return df


def build_feature_set(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    df = add_calendar_features(df)
    df = add_cyclical_features(df)  # needs hour/month from add_calendar_features
    df = add_holiday_feature(df)
    df = add_degree_day_features(df)  # needs temperature_c from merge.py
    df = add_lag_features(df)
    df = add_rolling_features(df)

    if drop_na:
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
