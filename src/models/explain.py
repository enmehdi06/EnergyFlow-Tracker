"""
SHAP-based explainability for the XGBoost forecasting model.

Why this matters: the benchmark and feature engineering work established
THAT the model performs well, but not WHY -- which specific features are
actually driving predictions. This closes that gap, and also lets us
finally answer, with evidence rather than guesswork, the earlier open
question of why the extended features (HDD/CDD, holiday, cyclical
encoding) didn't move the accuracy numbers much: SHAP shows whether
those features have real (if small) influence, or essentially none.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from evaluate import chronological_train_test_split
from feature_config import MODELS_DIR, PROCESSED_DIR, get_feature_columns, load_features


def compute_shap_values(model, X: pd.DataFrame):
    """TreeExplainer is used (not the generic/kernel explainer) because
    it's exact and fast for tree ensembles like XGBoost -- no sampling
    approximation needed, unlike model-agnostic SHAP methods.
    """
    explainer = shap.TreeExplainer(model)
    return explainer(X)


def global_feature_importance(shap_values, feature_names: list[str]) -> pd.DataFrame:
    """Rank features by mean ABSOLUTE SHAP value across all test points.

    Mean absolute value (not mean signed value) is used because a feature
    that pushes predictions up for some rows and down for others by equal
    amounts would average to ~0 signed importance despite being highly
    influential -- absolute value captures "how much this feature moves
    the prediction," regardless of direction.
    """
    values = shap_values.values if hasattr(shap_values, "values") else shap_values
    mean_abs_shap = np.abs(values).mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance_df["rank"] = range(1, len(importance_df) + 1)
    return importance_df[["rank", "feature", "mean_abs_shap"]]


def run_explain(save: bool = True) -> pd.DataFrame:
    df = load_features()
    model_path = MODELS_DIR / "xgboost_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run src/models/train_xgboost.py first.")

    model = joblib.load(model_path)
    feature_cols = get_feature_columns(df)
    _, test_df = chronological_train_test_split(df, test_size=0.2)

    print(f"Computing SHAP values on {len(test_df)} test points, {len(feature_cols)} features...")
    shap_values = compute_shap_values(model, test_df[feature_cols])

    importance_df = global_feature_importance(shap_values, feature_cols)
    print("\n=== Feature Importance (mean |SHAP value|) ===")
    print(importance_df.to_string(index=False))

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DIR / "shap_importance.csv"
        importance_df.to_csv(out_path, index=False)
        print(f"\nSaved feature importance to {out_path}")

        _save_summary_plot(shap_values, test_df[feature_cols])

    return importance_df


def _save_summary_plot(shap_values, X: pd.DataFrame) -> None:
    """Save a SHAP summary (beeswarm) plot as a static image for the
    README/docs -- kept as a best-effort side step: if matplotlib isn't
    available or plotting fails for any reason, the numeric importance
    table above is still the primary, more important output.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless backend, no display needed
        import matplotlib.pyplot as plt

        docs_assets = Path(__file__).resolve().parents[2] / "docs" / "assets"
        docs_assets.mkdir(parents=True, exist_ok=True)

        shap.summary_plot(shap_values, X, show=False)
        plt.tight_layout()
        plt.savefig(docs_assets / "shap_summary.png", dpi=150)
        plt.close()
        print(f"Saved SHAP summary plot to {docs_assets / 'shap_summary.png'}")
    except Exception as e:  # pragma: no cover -- plotting is best-effort
        print(f"Could not save SHAP summary plot ({e}); numeric importance table above still holds.")


if __name__ == "__main__":
    run_explain()
