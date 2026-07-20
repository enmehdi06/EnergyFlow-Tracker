"""
Shared feature configuration used by every model-training script
(train_xgboost.py, train_random_forest.py, train_lightgbm.py,
train_catboost.py) and by anomaly.py.

Centralizing this in one place matters because ALL models must be
trained/evaluated on the EXACT same feature columns for a benchmark
comparison to be meaningful -- if one script quietly used a different
set of leaky/excluded columns than another, the model comparison table
would be comparing apples to oranges.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COL = "Global_active_power"

# Columns that must NOT be used as features: the target itself, and other
# raw sub-metering columns that are effectively other views of the same
# target reading (including them would leak near-perfect information about
# Global_active_power, since it's roughly their sum).
LEAKY_COLS = [
    TARGET_COL,
    "Global_reactive_power",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in LEAKY_COLS]


def load_features() -> pd.DataFrame:
    features_path = PROCESSED_DIR / "features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(
            f"{features_path} not found. Run src/features/build_features.py first."
        )
    return pd.read_parquet(features_path)
