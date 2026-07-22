# Model Comparison & Decisions

This document explains *why* each modeling choice was made, not just *what* was used.

> **⚠️ Note on numbers below**: all benchmark/coverage numbers in this document (Model Benchmark table, Uncertainty coverage) were computed with `Voltage` still included as a (leaky) feature — see "Real finding: SHAP caught a leakage bug" further down for why it was removed. Every model needs to be retrained and re-evaluated after that fix; the numbers here are kept as a historical record of what was measured before the fix, not current results.

## Explainability (SHAP)

`src/models/explain.py` computes SHAP (SHapley Additive exPlanations) values for the trained XGBoost model, answering "which features actually drive the predictions?" — closing the loop on the earlier open question of why the extended features (HDD/CDD, holiday, cyclical encoding) barely moved the accuracy numbers.

- **Method**: `shap.TreeExplainer`, which computes exact SHAP values for tree ensembles (no sampling approximation needed, unlike model-agnostic SHAP methods) — fast and exact for XGBoost specifically.
- **Global importance metric**: mean **absolute** SHAP value per feature (not mean signed value). A feature that pushes predictions up for some rows and down for others by equal amounts would average to ~0 signed importance despite being highly influential — absolute value captures "how much this feature moves the prediction," regardless of direction.
- **Validation on synthetic data**: before trusting this on the real project data, `global_feature_importance` was validated against a synthetic dataset where the data-generating process's dependencies were known in advance (heavily driven by `lag_1h` and temperature/`hdd`, with no dependence on `cdd` or `is_holiday`). SHAP correctly ranked `lag_1h` and `temperature_c`/`hdd` as top features and correctly assigned `cdd`/`is_holiday` a mean |SHAP| of ~0 — confirming the method recovers ground truth before being applied to real data where ground truth isn't known.

### Real finding: SHAP caught a leakage bug (`Voltage`)

Running `explain.py` on the actual project data ranked **`Voltage` as the #2 most important feature** — well above `temperature_c`, calendar features, and even most of the lag features. This was a red flag, not a good sign: raw grid voltage has no plausible *forward-looking* reason to matter that much for forecasting consumption.

**Root cause**: `Voltage` is measured at the same instant as the target (`Global_active_power`), not before it. Household voltage sags slightly under higher instantaneous load (P ≈ V×I, with wiring resistance), so `Voltage` at time *t* was partly acting as a proxy for the household's own consumption at that same moment *t* — information that would not actually be available at the moment a real forecast is made.

This is a different kind of leakage than the `Sub_metering_*`/`Global_intensity` exclusions (which are leaky because they're *definitionally* close to the target): `Voltage` is leaky because it's *contemporaneous* with the target, not because of what it measures.

**Why `temperature_c`/`humidity_pct` are NOT treated the same way**, despite also being contemporaneous readings in this dataset: in a real deployment they'd be replaced by a **weather forecast** (an established real-world service), a standard simplifying assumption in energy forecasting. No equivalent "voltage forecast" service exists, so the same justification doesn't extend to `Voltage`.

**Fix**: `Voltage` was added to `LEAKY_COLS` in `feature_config.py` and excluded from every model's feature set. All models need to be retrained after this change — see `README.md` for the updated pipeline order.

This is a good example of why explainability tools matter beyond just "which feature is biggest": SHAP surfaced a genuine correctness bug (a feature that inflates test-set accuracy in a way that would not hold up in real deployment) that the accuracy metrics alone did not reveal.
- Output: a ranked feature-importance table (`data/processed/shap_importance.csv`) and a summary beeswarm plot (`docs/assets/shap_summary.png`, generated when you run the script — not committed as a placeholder here since it must reflect your own trained model, not a synthetic stand-in).

Implementation tested in `tests/test_explain.py`. Run `python src/models/explain.py` to reproduce on your own trained model (requires `models/xgboost_model.joblib` from `train_xgboost.py` to already exist).

*(Fill in the actual top-features ranking here once run on the real project model.)*

## Uncertainty Quantification

Every model above outputs a single point prediction (e.g. "2.31 kW") with no indication of how much to trust it. `src/models/train_quantile.py` addresses this with a 90% prediction interval, using a single XGBoost model trained with the `reg:quantileerror` objective and three simultaneous quantile targets (0.05, 0.5, 0.95) — XGBoost ≥ 2.0 supports this as one multi-output model rather than requiring three separately-trained models.

**Two metrics are reported, not one, because they trade off against each other**:
- **Coverage**: the fraction of true test values that actually fall inside `[lower, upper]`. Should be close to the nominal 90%.
- **Mean interval width**: the average size of the interval. A trivially wide interval could hit 100% coverage while being useless for decision-making — width measures whether the interval is actually informative.

**Honest finding from initial testing**: on a synthetic dataset with similar structure to the real data, the model showed **73.7% coverage against a 90% target** — the intervals were somewhat overconfident (too narrow). This is a common and expected finding with quantile regression, not a bug: each quantile is fit independently, and without explicit calibration there's no guarantee the resulting interval hits its nominal coverage on held-out data. **Action if this recurs on the real project data**: check coverage on the actual test set before trusting the interval, and if it's significantly under target, either (a) widen the trained quantiles (e.g. use 0.025/0.975 instead of 0.05/0.95) or (b) apply post-hoc conformal calibration (shifting the interval bounds by a correction factor computed on a held-out calibration set) rather than assuming the raw quantile model output is already well-calibrated.

Quantile crossing (the lower-bound prediction coming out higher than the upper-bound prediction for a given row, which can happen since quantiles are modeled somewhat independently) is detected and corrected before reporting results — see `run_training()` in `train_quantile.py`.

Implementation: `src/models/train_quantile.py`, interval metrics in `src/models/evaluate.py` (`compute_interval_metrics`), tested in `tests/test_evaluate.py`.

## Model Benchmark (Extended)

Beyond XGBoost, three additional models are benchmarked on the exact same feature set and chronological train/test split (via `src/models/benchmark.py`, which is the single source of truth for this comparison — it runs every model in one place so results can never be assembled from separately-run, potentially inconsistent scripts):

- **Random Forest**: a non-boosted tree ensemble, included as a sanity check — if XGBoost only marginally beats it, that tells us the gain is coming from "tree ensembles generally work well here," not specifically from gradient boosting.
- **LightGBM**: the other dominant gradient-boosting library, often faster and sometimes more accurate on tabular data with many integer/categorical-like features (hour, day_of_week here).
- **CatBoost**: designed to handle categorical-like features natively with less tuning; included to check whether its different internal handling of calendar features changes the result.
- **LSTM was deliberately NOT benchmarked.** With ~4 years of single-household hourly data, the tabular/lag-based feature approach already captures most of the exploitable temporal structure (via the 1h/24h/168h lags and rolling stats), and LSTM would require a substantially different pipeline (windowing, different normalization, a deep learning framework) for an improvement that was assessed as unlikely given the data scale. This is a documented, deliberate scope decision, not an oversight.

Run `python src/models/benchmark.py` to reproduce. Results are saved to `data/processed/benchmark_results.csv`.

*(Fill in actual project-data benchmark numbers here once run — see the console output format from benchmark.py.)*

## Forecasting Models

*(Results below are from the ORIGINAL feature set — calendar + lag + rolling + raw temperature/humidity only. They predate the additional features described in "Feature Engineering (Extended)" below and will be superseded once the models are retrained on the extended feature set. Kept here as a historical baseline for comparison.)*

| Model | MAE (kW) | RMSE (kW) | MAPE |
|---|---|---|---|
| Seasonal Naive (baseline) | 0.5681 | 0.8196 | 75.94% |
| XGBoost | 0.3275 | 0.4742 | 39.54% |

**XGBoost reduces MAE by ~42% and RMSE by ~42% relative to the seasonal naive baseline.** This is a meaningful, non-trivial improvement — the model is learning real structure beyond "repeat last week," most likely from the temperature feature and the shorter-horizon lags (1h, 24h) that the seasonal-naive baseline doesn't use at all.

**Why MAPE looks high for both models (~40-76%)**: MAPE is a percentage of the true value, so it's dominated by the many overnight/idle hours where true consumption is very small (e.g. 0.1-0.3 kW). A small absolute error at those hours becomes a huge percentage error. This is a known weakness of MAPE on series with values near zero, not a sign the model is failing — MAE and RMSE (in kW, an interpretable physical unit) are more trustworthy here, and both show a clear, consistent improvement.

| Model | Pros | Cons | When to use |
|---|---|---|---|
| Naive / Seasonal Naive (baseline) | Trivial to implement, strong baseline for highly seasonal data | Captures no trend or external effects | Sanity-check lower bound for all other models |
| ARIMA / SARIMA | Interpretable, well-understood theory, good for short univariate series | Struggles with multiple seasonalities (daily + weekly), doesn't use exogenous features easily | When interpretability matters more than raw accuracy |
| Prophet | Handles multiple seasonalities and holidays out of the box, robust to missing data | Less accurate than gradient boosting on this type of data in practice, slower to tune | Quick, decent baseline with minimal feature engineering |
| XGBoost (with lag/rolling/calendar/weather features) | Handles nonlinear relationships and exogenous features (temperature) well, typically most accurate | Requires careful feature engineering, less interpretable, no native uncertainty estimates | Final production model, once features are ready |

## Feature Engineering (Extended)

Added on top of the original calendar/lag/rolling/raw-weather features, based on feedback from engineers consulted on the project:

- **Cyclical hour/month encoding (`hour_sin/cos`, `month_sin/cos`)**: raw integer hour/month implies hour 23 is numerically "far" from hour 0, when they're actually adjacent on the clock. Sin/cos encoding removes this discontinuity. Tree models like XGBoost can partly work around the raw-integer issue by splitting on both ends of the range, so the practical impact on THIS model is likely small — but it's cheap to add and matters a lot more if the feature set is ever reused for a linear model or neural network.
- **Holiday indicator (`is_holiday`)**: flags French public holidays (the household is in Sceaux, France), using the `holidays` library. Holidays break the normal weekday/weekend routine the model otherwise relies on — a Wednesday that's actually a public holiday tends to behave more like a weekend.
- **Degree-day features (`hdd`, `cdd`)**: Heating/Cooling Degree Days, computed relative to an 18°C base comfort temperature. These are more directly meaningful to an energy model than raw temperature, since heating/cooling load scales with how far the temperature is from the comfort threshold, not with the raw temperature value (a drop from 10°C to 5°C matters far more for heating than a drop from 25°C to 20°C, despite being the same 5-degree change).
- `is_weekend` (already present) and raw `humidity_pct` (already merged in from the weather API and passed through as a feature) were **already part of the feature set** — not new additions, despite initially looking like gaps.
- Not added: wind speed and sunrise/sunset. Both were considered but deprioritized — their expected impact on a single household's indoor electricity consumption is smaller and more indirect than temperature/holidays, so the effort wasn't prioritized ahead of uncertainty quantification and SHAP explainability, which have clearer payoff.

Implementation: `src/features/build_features.py` (`add_cyclical_features`, `add_holiday_feature`, `add_degree_day_features`), tested in `tests/test_build_features.py`.

## Anomaly Detection Approach

- **Method**: residual-based — compute `actual - predicted` from the XGBoost forecasting model, then flag points where the residual falls outside `mean ± 3·std` of the residual distribution.
- **Why residual-based, not raw-value-based**: raw thresholds (e.g. "consumption > X kW") don't account for expected variation by time of day / season. A residual from a model that already knows "this is a cold Tuesday evening" is a much more meaningful signal of *unexpected* behavior.
- **Why the threshold is fit on training residuals only**: fitting `mean`/`std` on the same test points being flagged would be circular — the threshold needs to represent "what a normal prediction error looks like" independent of the specific points under judgment.
- **Sign convention matters**: a large *positive* residual (actual > predicted) suggests unexpected extra load. A large *negative* residual (actual < predicted) suggests the household used far less than expected.
- Implementation: `src/models/anomaly.py`, tested in `tests/test_anomaly.py`.

**Actual results on the project data**: threshold fit on training residuals gave `mean=0.0003, std=0.4101`, bounds `[-1.230, 1.231]` kW. This flagged 181 of 6,689 test points (2.71%) as anomalies. For reference, a perfectly normal distribution would flag ~0.3% at 3σ — the higher observed rate reflects that real consumption residuals have fatter tails than a normal distribution, which is expected and not a sign the threshold is mis-tuned.

## Recommendation Engine

- **Approach**: rule-based, not a black-box optimizer — recommendations are auditable and explainable.
- **How it works** (`src/models/recommend.py`):
  1. Build the household's typical hourly consumption profile from **training data only**.
  2. Rank hours by that profile to identify the top-N peak hours and bottom-N off-peak hours.
  3. For each detected anomaly that is both (a) a *positive* residual and (b) occurring during a peak hour, generate a recommendation to shift flexible load to the nearest off-peak hour.
  4. Negative anomalies and anomalies outside peak hours produce no recommendation.
- **Actual results**: peak hours identified as [20, 21, 19] (evening), off-peak as [5, 4, 3] (pre-dawn) — consistent with typical household routines (evening cooking/lighting vs overnight idle). Generated 22 recommendations from 181 total anomalies.
