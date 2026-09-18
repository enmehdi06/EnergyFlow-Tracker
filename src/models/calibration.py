"""
Calibration analysis for the quantile (uncertainty) model: does the
model's stated confidence match its actual, empirical reliability?

The existing quantile model (train_quantile.py) reports a single number:
"91.4% coverage against a 90% target" for one interval. That's useful
but limited -- it doesn't show whether calibration holds uniformly, or
whether (for example) the model is well-calibrated at 90% but poorly
calibrated at 50%. A reliability diagram fixes this by checking coverage
at SEVERAL nominal confidence levels at once and plotting nominal vs.
empirical -- a perfectly calibrated model traces the diagonal.

This module trains its OWN multi-level quantile model (more quantile
levels than the production one) purely for this analysis -- it does not
change or replace src/models/train_quantile.py's production 90% interval
model.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import chronological_train_test_split
from feature_config import PROCESSED_DIR, TARGET_COL, get_feature_columns, load_features

# Symmetric quantile pairs around the median, used to build several
# nominal confidence levels (e.g. 0.05/0.95 -> 90%, 0.25/0.75 -> 50%)
# in a single multi-output XGBoost quantile model.
QUANTILE_LEVELS = [0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95]

CONFIDENCE_PAIRS = [
    (0.05, 0.95, "90%"),
    (0.1, 0.9, "80%"),
    (0.25, 0.75, "50%"),
]


def train_multilevel_quantile_model(train_df, feature_cols):
    from xgboost import XGBRegressor

    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=QUANTILE_LEVELS,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[feature_cols], train_df[TARGET_COL])
    return model


def compute_reliability_table(test_df: pd.DataFrame, preds: np.ndarray) -> pd.DataFrame:
    """preds has one column per QUANTILE_LEVELS entry, in that order.
    Returns nominal vs. empirical coverage for each confidence pair.
    """
    actual = test_df[TARGET_COL].values
    rows = []
    for lower_q, upper_q, label in CONFIDENCE_PAIRS:
        lower_idx = QUANTILE_LEVELS.index(lower_q)
        upper_idx = QUANTILE_LEVELS.index(upper_q)
        lower, upper = preds[:, lower_idx], preds[:, upper_idx]
        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)  # correct any crossing

        nominal_coverage = upper_q - lower_q
        empirical_coverage = float(np.mean((actual >= lower) & (actual <= upper)))
        rows.append({
            "confidence_level": label,
            "nominal_coverage": nominal_coverage,
            "empirical_coverage": empirical_coverage,
            "gap": empirical_coverage - nominal_coverage,
        })
    return pd.DataFrame(rows)


def save_calibration_plots(reliability_df: pd.DataFrame, preds: np.ndarray) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        docs_assets = Path(__file__).resolve().parents[2] / "docs" / "assets"
        docs_assets.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # --- Reliability diagram: nominal vs empirical coverage ---
        nominal = reliability_df["nominal_coverage"].values
        empirical = reliability_df["empirical_coverage"].values
        axes[0].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        axes[0].plot(nominal, empirical, "o-", color="#C44E52", markersize=8, label="This model")
        for _, row in reliability_df.iterrows():
            axes[0].annotate(row["confidence_level"], (row["nominal_coverage"], row["empirical_coverage"]),
                              textcoords="offset points", xytext=(8, -4), fontsize=9)
        axes[0].set_xlabel("Nominal coverage")
        axes[0].set_ylabel("Empirical coverage")
        axes[0].set_title("Reliability Diagram")
        axes[0].set_xlim(0, 1)
        axes[0].set_ylim(0, 1)
        axes[0].legend()

        # --- Prediction interval width histogram (90% interval) ---
        lower_idx, upper_idx = QUANTILE_LEVELS.index(0.05), QUANTILE_LEVELS.index(0.95)
        widths = preds[:, upper_idx] - preds[:, lower_idx]
        axes[1].hist(widths, bins=40, color="#4C72B0", edgecolor="white")
        axes[1].axvline(np.mean(widths), color="red", linestyle="--", label=f"Mean width ({np.mean(widths):.3f})")
        axes[1].set_xlabel("90% Prediction Interval Width (kW)")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Prediction Interval Width Distribution")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(docs_assets / "calibration.png", dpi=150)
        plt.close()
        print(f"Saved calibration plots to {docs_assets / 'calibration.png'}")
    except Exception as e:  # pragma: no cover -- plotting is best-effort
        print(f"Could not save calibration plots ({e}); numeric table above still holds.")


def run_calibration_analysis(save: bool = True) -> pd.DataFrame:
    df = load_features()
    train_df, test_df = chronological_train_test_split(df, test_size=0.2)
    feature_cols = get_feature_columns(df)

    print(f"Training multi-level quantile model ({len(QUANTILE_LEVELS)} levels) for calibration analysis...")
    model = train_multilevel_quantile_model(train_df, feature_cols)
    preds = model.predict(test_df[feature_cols])

    reliability_df = compute_reliability_table(test_df, preds)
    print("\n=== Reliability Table (nominal vs empirical coverage) ===")
    print(reliability_df.to_string(index=False))

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DIR / "calibration_reliability.csv"
        reliability_df.to_csv(out_path, index=False)
        print(f"\nSaved reliability table to {out_path}")
        save_calibration_plots(reliability_df, preds)

    return reliability_df


if __name__ == "__main__":
    run_calibration_analysis()
