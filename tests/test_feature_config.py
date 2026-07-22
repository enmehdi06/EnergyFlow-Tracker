"""Unit tests for src/models/feature_config.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from feature_config import LEAKY_COLS, TARGET_COL, get_feature_columns  # noqa: E402


def test_get_feature_columns_excludes_all_leaky_columns():
    df = pd.DataFrame(columns=[
        "Global_active_power", "Voltage", "temperature_c", "hour",
        "Global_active_power_lag_1h", "Sub_metering_1", "Sub_metering_2",
        "Sub_metering_3", "Global_reactive_power", "Global_intensity",
        "hdd", "cdd", "is_holiday", "hour_sin",
    ])
    cols = get_feature_columns(df)
    for leaky_col in LEAKY_COLS:
        assert leaky_col not in cols
    # Voltage is deliberately excluded too (contemporaneous with the target,
    # unlike temperature_c/humidity_pct which stand in for a weather forecast)
    assert "Voltage" not in cols
    for expected in ["temperature_c", "hour", "Global_active_power_lag_1h",
                      "hdd", "cdd", "is_holiday", "hour_sin"]:
        assert expected in cols


def test_target_col_is_first_leaky_col():
    assert LEAKY_COLS[0] == TARGET_COL
