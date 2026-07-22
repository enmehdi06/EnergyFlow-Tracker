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

# Columns that must NOT be used as features: the target itself, other raw
# sub-metering columns that are effectively other views of the same target
# reading (their sum is roughly Global_active_power), AND Voltage.
#
# Voltage is excluded for a DIFFERENT reason than the sub-metering columns:
# it's not definitionally close to the target, but it's measured
# CONTEMPORANEOUSLY with it. Household voltage sags slightly under higher
# instantaneous load (P ~ V x I, with wiring resistance), so Voltage at
# time t is partly a reflection of this household's OWN consumption at
# that same moment -- information that isn't actually available before a
# real forecast for time t is made. This was caught via SHAP: Voltage
# ranked #2 in feature importance on the real project data, which was the
# signal something was off (raw Voltage has no plausible forward-looking
# causal reason to matter that much for forecasting -- it only "worked"
# because it was leaking same-instant information about the target).
#
# temperature_c and humidity_pct are NOT excluded despite also being
# contemporaneous readings in this dataset, because in a real deployment
# they'd be replaced by a WEATHER FORECAST (a real, established service)
# rather than an observed same-instant reading -- a standard simplifying
# assumption in energy forecasting. No equivalent "voltage forecast"
# service exists, so that justification doesn't extend to Voltage.
LEAKY_COLS = [
    TARGET_COL,
    "Global_reactive_power",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Voltage",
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
