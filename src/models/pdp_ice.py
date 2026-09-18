"""
Partial Dependence (PDP), Individual Conditional Expectation (ICE), and
2D interaction plots -- explainability BEYOND SHAP, as requested by
external review.

Why these are different from, and complementary to, SHAP:
- SHAP (src/models/explain.py) explains each individual prediction's
  breakdown -- "for THIS row, feature X contributed +0.3 kW."
- PDP shows the model's AVERAGE predicted response as ONE feature varies
  across its range, holding everything else at its observed values --
  "on average, how does predicted consumption change as temperature
  goes from -5C to 30C?" This is a marginal, model-level view SHAP's
  per-row values don't directly give you.
- ICE shows the same thing but as one line PER INSTANCE instead of an
  average -- reveals whether the feature's effect is consistent across
  the dataset or varies a lot depending on the other feature values
  (heterogeneous effects that a single PDP average line would hide).
- The 2D interaction plot shows how two features JOINTLY affect the
  prediction -- e.g. does the hour-of-day effect on consumption change
  depending on temperature? (colder evenings behaving differently from
  warmer evenings, beyond what each feature's individual effect predicts).
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_config import MODELS_DIR, get_feature_columns, load_features
from evaluate import chronological_train_test_split

# Features to plot PDP/ICE for -- the top features by SHAP importance
# (excluding the lag features, since PDP/ICE for "consumption 1 hour
# ago" is a near-tautological, uninteresting curve -- the interesting
# question is how EXTERNAL/CONTEXT features like time and temperature
# shape predictions, which is exactly what was missing beyond SHAP).
PDP_FEATURES = ["hour", "temperature_c", "day_of_week"]

# Feature pair to check for a joint/interaction effect.
INTERACTION_PAIR = ("hour", "temperature_c")


def save_pdp_ice_plots(model, X: pd.DataFrame, sample_size: int = 500, random_state: int = 42) -> None:
    from sklearn.inspection import PartialDependenceDisplay
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    docs_assets = Path(__file__).resolve().parents[2] / "docs" / "assets"
    docs_assets.mkdir(parents=True, exist_ok=True)

    # ICE lines for every test row would be an unreadable, slow-to-render
    # tangle -- a random sample is the standard practice, large enough to
    # show the spread of individual curves without drowning the plot.
    X_sample = X.sample(n=min(sample_size, len(X)), random_state=random_state).copy()

    # PartialDependenceDisplay warns (and will raise in a future sklearn
    # version) on integer-dtype columns -- several of our calendar
    # features (hour, day_of_week) are ints. Cast up front rather than
    # waiting for that FutureWarning to become a hard error later.
    int_cols = X_sample.select_dtypes(include="integer").columns
    if len(int_cols) > 0:
        X_sample[int_cols] = X_sample[int_cols].astype("float64")

    fig, axes = plt.subplots(1, len(PDP_FEATURES), figsize=(6 * len(PDP_FEATURES), 5))
    if len(PDP_FEATURES) == 1:
        axes = [axes]

    PartialDependenceDisplay.from_estimator(
        model, X_sample, features=PDP_FEATURES, kind="both",  # "both" = PDP average line + ICE individual lines
        ax=axes, n_jobs=-1, ice_lines_kw={"alpha": 0.1, "color": "#4C72B0"},
        pd_line_kw={"color": "#C44E52", "linewidth": 2.5},
    )
    fig.suptitle("Partial Dependence (red) and ICE curves (blue, sampled)", y=1.02)
    plt.tight_layout()
    plt.savefig(docs_assets / "pdp_ice.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved PDP/ICE plot to {docs_assets / 'pdp_ice.png'}")

    # --- 2D interaction PDP ---
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    PartialDependenceDisplay.from_estimator(
        model, X_sample, features=[INTERACTION_PAIR], kind="average", ax=ax2,
    )
    ax2.set_title(f"Interaction: {INTERACTION_PAIR[0]} \u00d7 {INTERACTION_PAIR[1]}")
    plt.tight_layout()
    plt.savefig(docs_assets / "pdp_interaction.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved interaction plot to {docs_assets / 'pdp_interaction.png'}")


def run_pdp_ice(sample_size: int = 500) -> None:
    df = load_features()
    model_path = MODELS_DIR / "xgboost_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run src/models/train_xgboost.py first.")

    model = joblib.load(model_path)
    feature_cols = get_feature_columns(df)
    _, test_df = chronological_train_test_split(df, test_size=0.2)

    missing = [f for f in PDP_FEATURES if f not in feature_cols]
    if missing:
        raise KeyError(f"PDP_FEATURES not in current feature set: {missing}")

    save_pdp_ice_plots(model, test_df[feature_cols], sample_size=sample_size)


if __name__ == "__main__":
    run_pdp_ice()
