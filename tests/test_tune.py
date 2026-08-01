"""Unit tests for src/models/tune.py"""

import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from tune import (  # noqa: E402
    MODEL_BUILDERS,
    SEARCH_SPACES,
    make_objective,
)

optuna.logging.set_verbosity(optuna.logging.ERROR)


@pytest.mark.parametrize("model_name", list(SEARCH_SPACES.keys()))
def test_search_space_produces_valid_params(model_name):
    """Each search space function must run against a real Optuna trial
    (not a hand-built dict) so we catch typos in suggest_* calls."""
    study = optuna.create_study()
    trial = study.ask()
    params = SEARCH_SPACES[model_name](trial)
    assert isinstance(params, dict)
    assert len(params) > 0


@pytest.mark.parametrize("model_name", list(MODEL_BUILDERS.keys()))
def test_model_builder_constructs_a_fittable_model(model_name):
    study = optuna.create_study()
    trial = study.ask()
    params = SEARCH_SPACES[model_name](trial)
    model = MODEL_BUILDERS[model_name](params)
    assert hasattr(model, "fit")
    assert hasattr(model, "predict")


def test_make_objective_runs_a_small_real_study():
    """End-to-end smoke test: a tiny real Optuna study (2 trials, 2 folds)
    on synthetic data, using the Random Forest builder (fastest of the 4)
    to keep this test quick while still exercising the full walk-forward
    + pruning-report code path for real.
    """
    idx = pd.date_range("2020-01-01", periods=24 * 30, freq="1h")
    n = len(idx)
    rng = np.random.default_rng(0)
    values = 2 + np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, 0.1, n)
    train_df = pd.DataFrame(
        {"Global_active_power": values, "hour": idx.hour, "feat2": rng.normal(0, 1, n)},
        index=idx,
    )
    feature_cols = ["hour", "feat2"]

    study = optuna.create_study(direction="minimize")
    objective = make_objective("random_forest", train_df, feature_cols, n_splits=2)
    study.optimize(objective, n_trials=2)

    assert len(study.trials) == 2
    assert study.best_value is not None
    assert set(study.best_params.keys()) == set(SEARCH_SPACES["random_forest"](study.ask()).keys())
