"""Unit tests for src/models/pdp_ice.py (logic only -- plotting itself
is exercised in a real run, not repeated here to keep tests fast)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

import pdp_ice  # noqa: E402


def test_run_pdp_ice_raises_if_pdp_feature_missing(monkeypatch, tmp_path):
    """If a feature in PDP_FEATURES isn't in the current feature set
    (e.g. after a feature-engineering change), this should fail loudly
    with a clear error rather than crashing deep inside sklearn."""
    fake_df = pd.DataFrame({
        "Global_active_power": [1.0, 2.0, 3.0],
        "temperature_c": [10.0, 11.0, 12.0],
        # deliberately missing 'hour' and 'day_of_week' from PDP_FEATURES
    }, index=pd.date_range("2020-01-01", periods=3, freq="1h"))

    monkeypatch.setattr(pdp_ice, "load_features", lambda: fake_df)

    with pytest.raises(KeyError):
        pdp_ice.run_pdp_ice()


def test_int_columns_get_cast_to_float_before_pdp(monkeypatch):
    """Regression guard for the sklearn FutureWarning/future-ValueError
    on integer-dtype PDP feature columns."""
    idx = pd.date_range("2020-01-01", periods=50, freq="1h")
    X = pd.DataFrame({
        "hour": (idx.hour).astype("int64"),
        "temperature_c": [10.0] * 50,
        "day_of_week": (idx.dayofweek).astype("int64"),
    }, index=idx)

    captured = {}

    class _FakeDisplay:
        @staticmethod
        def from_estimator(model, X_sample, **kwargs):
            captured["dtypes"] = X_sample.dtypes.to_dict()
            captured["features"] = kwargs.get("features")
            return None

    monkeypatch.setattr("sklearn.inspection.PartialDependenceDisplay", _FakeDisplay)

    class _FakeModel:
        def predict(self, X):
            return [0.0] * len(X)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "savefig", lambda *a, **k: None)

    pdp_ice.save_pdp_ice_plots(_FakeModel(), X, sample_size=10)

    for col in ["hour", "day_of_week"]:
        assert str(captured["dtypes"][col]) == "float64"
