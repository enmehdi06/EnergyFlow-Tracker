"""
Diebold-Mariano test: is the accuracy difference between two forecasting
models statistically significant, or could it plausibly be noise?

Why this matters: the benchmark showed LightGBM (MAE 0.331) barely ahead
of XGBoost (0.333) and CatBoost (0.333) -- gaps of a few thousandths of a
kW. Reporting "LightGBM wins" from a gap that small, without checking
whether it's distinguishable from noise, risks presenting noise as a
finding. The DM test answers the actual question: given the two models'
error series on the SAME test points, is the observed difference larger
than what random noise alone would produce?

Reference: Diebold, F.X. and Mariano, R.S. (1995), "Comparing Predictive
Accuracy," Journal of Business & Economic Statistics.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class DMTestResult:
    statistic: float
    p_value: float
    mean_loss_differential: float  # mean(loss_1 - loss_2); negative means model 1 had lower average loss
    n_observations: int

    def is_significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha

    def interpretation(self, alpha: float = 0.05, model1_name: str = "Model 1", model2_name: str = "Model 2") -> str:
        if not self.is_significant(alpha):
            return (
                f"No statistically significant difference between {model1_name} and {model2_name} "
                f"(p={self.p_value:.3f} >= alpha={alpha}). The observed gap in accuracy is "
                f"consistent with noise, not a genuine difference in forecasting skill."
            )
        better = model1_name if self.mean_loss_differential < 0 else model2_name
        return (
            f"{better} is statistically significantly more accurate "
            f"(p={self.p_value:.3f} < alpha={alpha})."
        )

    def __str__(self) -> str:
        return (
            f"DM statistic={self.statistic:.4f}  p-value={self.p_value:.4f}  "
            f"mean loss diff={self.mean_loss_differential:.6f}  n={self.n_observations}"
        )


def _loss(errors: np.ndarray, loss: str) -> np.ndarray:
    if loss == "squared":
        return errors**2
    if loss == "absolute":
        return np.abs(errors)
    raise ValueError(f"Unsupported loss: {loss!r}. Use 'squared' or 'absolute'.")


def _newey_west_variance(d: np.ndarray, max_lag: int) -> float:
    """Heteroskedasticity-and-autocorrelation-consistent (HAC) variance
    estimate of the mean of d, using a Bartlett kernel (standard Newey-West).

    For h=1 (this project's one-hour-ahead forecasts), max_lag=0 and this
    reduces to the plain population variance -- no autocorrelation
    adjustment needed for a genuinely 1-step-ahead forecast. It's written
    as the general HAC estimator anyway (rather than a special-cased
    if/else for h==1) so this function stays correct if reused for a
    multi-step-ahead forecast in the future, where h>1 and ignoring
    autocorrelation in the loss differential would understate uncertainty.
    """
    n = len(d)
    d_centered = d - d.mean()
    gamma_0 = np.sum(d_centered**2) / n

    variance = gamma_0
    for lag in range(1, max_lag + 1):
        gamma_lag = np.sum(d_centered[lag:] * d_centered[:-lag]) / n
        weight = 1 - lag / (max_lag + 1)  # Bartlett kernel
        variance += 2 * weight * gamma_lag

    return variance


def diebold_mariano_test(
    y_true: pd.Series,
    pred1: np.ndarray,
    pred2: np.ndarray,
    h: int = 1,
    loss: str = "squared",
) -> DMTestResult:
    """Test whether model 1 and model 2 have significantly different
    predictive accuracy on the same test set.

    h: forecast horizon in steps (1 for this project's 1-hour-ahead
       forecasts). Controls the number of autocorrelation lags used in
       the HAC variance estimate (h - 1 lags is the standard DM choice).
    loss: 'squared' (matches RMSE/MSE-style comparison) or 'absolute'
       (matches MAE-style comparison). Use whichever loss the accuracy
       claim being tested is actually based on.

    Null hypothesis: the two models have equal predictive accuracy.
    A small p-value (e.g. < 0.05) means the observed difference is
    unlikely to be due to chance alone.
    """
    y_true = np.asarray(y_true, dtype=float)
    pred1 = np.asarray(pred1, dtype=float)
    pred2 = np.asarray(pred2, dtype=float)

    if not (len(y_true) == len(pred1) == len(pred2)):
        raise ValueError("y_true, pred1, and pred2 must be the same length.")

    errors1 = y_true - pred1
    errors2 = y_true - pred2
    loss1 = _loss(errors1, loss)
    loss2 = _loss(errors2, loss)
    d = loss1 - loss2

    n = len(d)
    mean_d = float(d.mean())

    max_lag = max(h - 1, 0)
    var_d = _newey_west_variance(d, max_lag=max_lag)

    if var_d <= 0:
        # Both models produced identical errors on every point (or a
        # degenerate all-zero loss differential) -- there's no evidence
        # of ANY difference, let alone a significant one. Without this
        # guard, the DM statistic below would divide by zero.
        return DMTestResult(statistic=0.0, p_value=1.0, mean_loss_differential=mean_d, n_observations=n)

    dm_stat = mean_d / np.sqrt(var_d / n)
    p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))

    return DMTestResult(statistic=dm_stat, p_value=p_value, mean_loss_differential=mean_d, n_observations=n)


def run_significance_tests(save: bool = True) -> pd.DataFrame:
    """Compare every pair of the 4 benchmarked models (that have a saved
    .joblib) via the DM test on the shared test set.
    """
    from itertools import combinations

    import joblib

    from evaluate import chronological_train_test_split
    from feature_config import MODELS_DIR, PROCESSED_DIR, TARGET_COL, get_feature_columns, load_features

    model_files = {
        "XGBoost": "xgboost_model.joblib",
        "LightGBM": "lightgbm_model.joblib",
        "CatBoost": "catboost_model.joblib",
        "Random Forest": "random_forest_model.joblib",
    }
    available = {name: f for name, f in model_files.items() if (MODELS_DIR / f).exists()}
    if len(available) < 2:
        raise FileNotFoundError(
            f"Need at least 2 trained models to compare; found {list(available)}. "
            "Run src/models/benchmark.py first."
        )

    df = load_features()
    _, test_df = chronological_train_test_split(df, test_size=0.2)
    feature_cols = get_feature_columns(df)

    predictions = {}
    for name, filename in available.items():
        model = joblib.load(MODELS_DIR / filename)
        predictions[name] = model.predict(test_df[feature_cols])

    rows = []
    names = list(predictions.keys())
    print("Pairwise Diebold-Mariano tests (loss='squared', alpha=0.05):\n")
    for name1, name2 in combinations(names, 2):
        result = diebold_mariano_test(test_df[TARGET_COL], predictions[name1], predictions[name2])
        sig = "SIGNIFICANT" if result.is_significant() else "not significant"
        print(f"{name1} vs {name2}: {result}  [{sig}]")
        print(f"  {result.interpretation(model1_name=name1, model2_name=name2)}\n")
        rows.append({
            "model_1": name1, "model_2": name2, "dm_statistic": result.statistic,
            "p_value": result.p_value, "significant_at_5pct": result.is_significant(),
        })

    results_df = pd.DataFrame(rows)
    if save:
        out_path = PROCESSED_DIR / "significance_tests.csv"
        results_df.to_csv(out_path, index=False)
        print(f"Saved significance test results to {out_path}")

    return results_df


if __name__ == "__main__":
    run_significance_tests()
