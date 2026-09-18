# Model Comparison & Decisions

This document explains *why* each modeling choice was made, not just *what* was used.

> **Update**: the numbers below reflect the corrected feature set (`Voltage` excluded — see "Real finding: SHAP caught a leakage bug"). After the fix, MAE rose only slightly (~0.32 → ~0.33 kW across all models), confirming `Voltage` was providing a modest illegitimate boost, not carrying the model's real predictive power — the bulk of the accuracy came from legitimate features (lags, temperature, calendar) all along.

## Rigor & Methodology (External Review Round)

After external review from engineers and an electrical engineering professor, three methodological gaps were addressed. This section documents them together since they're implemented as one coherent design, not three unrelated add-ons.

## Model Calibration

The quantile model reports a single coverage number (91.4% against a 90% target). That's useful but limited -- it doesn't show whether calibration holds *uniformly*, or whether the model happens to be well-calibrated at 90% while being off at other confidence levels. `src/models/calibration.py` trains a multi-level quantile model (9 quantile levels, purely for this analysis -- it does not replace the production 90% interval model) and checks empirical vs. nominal coverage at several confidence levels at once.

**Real results on the project data**:

| Confidence level | Nominal coverage | Empirical coverage | Gap |
|---|---|---|---|
| 90% | 0.900 | 0.917 | +0.017 |
| 80% | 0.800 | 0.808 | +0.008 |
| 50% | 0.500 | 0.503 | +0.003 |

![Calibration plots](assets/calibration.png)

**Interpretation**: the model is well-calibrated across all three levels, with every gap under 2 percentage points. All gaps are *positive*, meaning the intervals are very slightly **conservative** (a touch wider than strictly necessary) rather than overconfident -- the preferable direction to err in for a system whose output might inform real decisions: an interval that occasionally over-promises reliability is more dangerous than one that slightly under-promises it. The gap shrinks as the confidence level drops (from +0.017 at 90% to +0.003 at 50%), which is the expected pattern -- extreme quantiles are estimated from fewer effective data points and are therefore the hardest to calibrate precisely.

The second panel (prediction interval width distribution) shows the intervals aren't a fixed width: the model widens them for harder-to-predict points and narrows them for easier ones, which is what a genuinely useful uncertainty estimate should do (a constant-width interval would carry no per-point information at all).

## Explainability Beyond SHAP: PDP, ICE, and Interactions

SHAP explains each *individual prediction's* breakdown. It doesn't directly answer model-level marginal questions like "as temperature rises across its whole range, what happens to predicted consumption on average?" `src/models/pdp_ice.py` adds three complementary views:

- **PDP (Partial Dependence Plot)**: the model's average predicted response as one feature varies across its range, everything else held at observed values.
- **ICE (Individual Conditional Expectation)**: the same curve drawn per-instance rather than averaged -- reveals whether a feature's effect is consistent across the dataset or varies substantially depending on the other feature values. A PDP average line can hide strongly heterogeneous effects that ICE exposes immediately.
- **2D interaction plot**: how two features jointly shape predictions (here: `hour` x `temperature_c`), capturing effects neither feature's individual curve would show.

![PDP and ICE curves](assets/pdp_ice.png)

![Feature interaction](assets/pdp_interaction.png)

Lag features are deliberately excluded from these plots: a PDP for "consumption one hour ago" is a near-tautological upward line that teaches nothing. The interesting question -- and the one SHAP alone didn't answer -- is how *contextual* features (time of day, temperature, day of week) shape the model's behavior.

**Implementation note**: `PartialDependenceDisplay` emits a `FutureWarning` on integer-dtype columns (several calendar features are ints) and will raise a hard error in scikit-learn 1.9. The integer columns are cast to float up front rather than waiting for that to break.

### Hyperparameter Optimization (`src/models/tune.py`)

Previously, every model (XGBoost, LightGBM, CatBoost, Random Forest) used hardcoded, reasonable-but-unjustified hyperparameters. `tune.py` adds real optimization via Optuna, for any of the 4 model types:

- **Search spaces** are defined per model type (learning rate, depth, regularization, etc. — see `SEARCH_SPACES` in the module).
- **The tuning objective is walk-forward validation on the TRAINING portion only** — the held-out test set is never touched during tuning. Only after the best hyperparameters are selected is a final model retrained on the full training set and evaluated ONCE on the untouched test set. Tuning against the test set (even indirectly) would leak test-set information into model selection and invalidate the final reported number.
- **Real pruning**: each trial reports its running mean MAE after every walk-forward fold, and Optuna's `MedianPruner` stops clearly unpromising trials early — this measurably saves compute. **Real results (50 trials each)**: XGBoost 17/50 pruned, LightGBM 8/50, CatBoost 8/50, Random Forest 4/50 — pruning is doing real work, not sitting unused in the config.
- **Hyperparameter importance** is computed via `optuna.importance.get_param_importances` and reported alongside the best parameters, showing which hyperparameters actually mattered for tuning outcomes (vs. which had negligible effect and could have been left at defaults).

Run via `python src/models/tune.py <model_name> <n_trials>`, e.g. `python src/models/tune.py xgboost 50`.

**Real results on the project data** (50 trials each, final test MAE = evaluated once on the untouched test set after tuning):

| Model | Test MAE (tuned, **now production default**) | Test MAE (original hand-picked defaults) | Trials pruned |
|---|---|---|---|
| XGBoost | **0.3310** | 0.3330 (~-0.6%) | 17/50 |
| LightGBM | 0.3317 | 0.3318 (~flat) | 8/50 |
| CatBoost | 0.3324 | 0.3332 (~-0.2%) | 8/50 |
| Random Forest | 0.3326 | 0.3354 (~-0.8%) | 4/50 |

Tuning **narrowed the gap between models rather than crowning a clear winner**: pre-tuning, the spread between best and worst model was ~1.5%; post-tuning it's ~0.5%. XGBoost edged ahead of LightGBM after tuning (reversing their pre-tuning order) — but see the significance testing below for why this reversal shouldn't be read as a real finding.

### Walk-Forward (Rolling-Origin) Validation (`src/models/walk_forward.py`)

A single chronological 80/20 split (used everywhere else in this project) shows performance on ONE specific hold-out window. It doesn't reveal whether that performance is stable across different time periods, or whether the reported number was a lucky/unlucky draw of which period ended up as the test set.

`walk_forward_splits()` yields several sequential (train, validation) folds using an **expanding window** (each fold's training set includes everything before it — more history is always better here, so there's no reason to discard older data as the window advances). `evaluate_walk_forward()` returns per-fold metrics (not pre-aggregated), and `summarize_fold_metrics()` reports **both mean and standard deviation** across folds — the std is the actual answer to "is this performance stable over time?", which a single split can never show.

This module is reused as the objective function for hyperparameter tuning above, so both concerns are addressed with one piece of infrastructure rather than two separate, potentially inconsistent implementations.

### Statistical Significance Testing (`src/models/significance.py`)

The benchmark showed LightGBM (MAE 0.331) barely ahead of XGBoost (0.333) and CatBoost (0.333) — differences of a few thousandths of a kW. Reporting "LightGBM wins" from a gap that small, without checking whether it's distinguishable from noise, risks presenting noise as a finding.

The **Diebold-Mariano test** compares two models' per-timestamp forecast errors directly: if model A is genuinely more accurate, its error should be consistently lower across time, not just lower on average by chance. `diebold_mariano_test()` implements this from scratch (loss differential → DM statistic → p-value via the normal distribution), supporting both squared and absolute loss, with the correct h=1 (one-step-ahead) variance calculation for this project's hourly forecasts (a Newey-West long-run variance for h>1 is included for correctness if this function is ever reused on a multi-step-ahead forecast, though not exercised here).

**A real finding worth noting from initial testing** (on synthetic data, illustrative of the kind of result to expect — rerun on the actual project data to get the real numbers): pairwise DM tests did NOT always agree with what the raw MAE ranking would suggest. Some pairs with a similar-looking MAE gap turned out significant while others didn't — confirming that ranking models purely by point-estimate MAE, without a significance test, can overstate how confident we should be that one model is "really" better than another this close in performance.

Run via `python src/models/significance.py` (requires at least 2 trained models saved from `benchmark.py`).

**Real results on the project data** (tuned models, pairwise DM tests, α=0.05):

| Pair | p-value | Significant? |
|---|---|---|
| XGBoost vs LightGBM | 0.839 | No |
| XGBoost vs CatBoost | 0.420 | No |
| LightGBM vs CatBoost | 0.458 | No |
| XGBoost vs Random Forest | 0.002 | **Yes** (XGBoost better) |
| LightGBM vs Random Forest | 0.001 | **Yes** (LightGBM better) |
| CatBoost vs Random Forest | 0.0001 | **Yes** (CatBoost better) |

**This confirms the finding from the tuning table above with a rigorous test, not just eyeballing MAE**: XGBoost, LightGBM, and CatBoost are statistically indistinguishable from each other (all three pairwise comparisons: not significant) — even after each was independently tuned. Random Forest, despite improving with tuning, remains significantly behind all three gradient-boosting models. **The honest conclusion**: this project has reached an accuracy ceiling set by the feature set and data, not by the specific choice of boosting algorithm.

**Decision: tuned hyperparameters were adopted into production for all 4 models.** Each `train_*.py` script's `TUNED_PARAMS` constant now holds the Optuna-found values (see the tuning table above) rather than the original hand-picked defaults — this was a deliberate step (not automatic), reviewed once the tuning results were in, so that the hyperparameter search work actually improves the pipeline rather than remaining a side analysis. `src/models/tune.py` continues to exist as the tool for re-tuning in the future (e.g. after adding more data or features) — its `*_tuned_model.joblib` outputs are for inspection during a tuning run, and adopting new results into production always means manually updating the `TUNED_PARAMS` constant in the relevant `train_*.py`, not an automatic overwrite.

## Interactive Dashboard (Extended)

The Streamlit dashboard (`src/dashboard/app.py`, logic in `src/dashboard/data_loader.py`) was extended to surface everything above interactively, not just as static docs:

- **Model selector**: switch between any trained model (XGBoost, LightGBM, CatBoost, Random Forest) for the actual-vs-predicted chart. Only models with an actual saved `.joblib` file on disk are offered (`list_available_models`) — the dashboard never assumes a model exists just because its training script exists.
- **Live benchmark table**: MAE/RMSE/MAPE recomputed via inference on whichever saved models are present — never retrained on page load, so it stays fast, but also can never silently drift from what the saved models on disk actually do (as opposed to reading a possibly-stale CSV from a previous `benchmark.py` run).
- **Uncertainty band overlay**: the 90% prediction interval from the quantile model, shown as a shaded band around the actual/predicted lines, toggleable. Independent of which point-estimate model is selected — the interval always comes from the dedicated quantile model, not from the selected model's own output (none of the point-estimate models produce an interval on their own).
- **Live SHAP**: feature importance recomputed for whichever model is currently selected, on a random 500-row sample of the test set (not the full ~6-7k rows) for responsiveness — `shap.TreeExplainer` works generically across all four tree-based models here, so this isn't XGBoost-specific despite `explain.py` originally being written just for XGBoost.
- **Anomaly flags and recommendations intentionally stay tied to XGBoost specifically**, regardless of which model is selected for the chart — switching the point-estimate model changes what's *shown*, not what's flagged as anomalous, since the anomaly threshold and recommendation engine were fit against XGBoost's specific residual distribution. This is called out directly in the UI (selector help text and chart legend) so it's never ambiguous which model produced which piece of the view.

Verified with Streamlit's official `AppTest` harness (`streamlit.testing.v1.AppTest`) — the full script executes without exceptions, the model selector and uncertainty toggle were both exercised programmatically, and switching models correctly updates every dependent section (chart title, live benchmark, SHAP ranking).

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

**Results after the fix** (18 features, `Voltage` excluded):

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | `Global_active_power_lag_1h` | 0.399 |
| 2 | `hour` | 0.090 |
| 3 | `Global_active_power_lag_168h` | 0.060 |
| 4 | `hour_sin` | 0.054 |
| 5 | `hour_cos` | 0.040 |
| 6 | `Global_active_power_lag_24h` | 0.031 |
| 7 | `day_of_week` | 0.031 |
| 8 | `temperature_c` | 0.023 |
| ... | (rolling stats, humidity, month encoding, `hdd`) | small |
| 17 | `cdd` | 0.002 |
| 18 | `is_holiday` | 0.002 |

This ranking is far more physically plausible than the pre-fix version: `hour` — a direct proxy for daily routine (cooking, lighting, appliance use) — is now the #2 driver, exactly where domain knowledge would expect it, instead of a leaked electrical measurement. The extended features from the earlier phase (`hdd`, `cdd`, `is_holiday`, cyclical encoding) do have small but genuine contributions rather than dominant ones — consistent with the earlier hypothesis that XGBoost's tree splits were already capturing most of that signal implicitly through temperature and calendar integers alone.

## Uncertainty Quantification

Every model above outputs a single point prediction (e.g. "2.31 kW") with no indication of how much to trust it. `src/models/train_quantile.py` addresses this with a 90% prediction interval, using a single XGBoost model trained with the `reg:quantileerror` objective and three simultaneous quantile targets (0.05, 0.5, 0.95) — XGBoost ≥ 2.0 supports this as one multi-output model rather than requiring three separately-trained models.

**Two metrics are reported, not one, because they trade off against each other**:
- **Coverage**: the fraction of true test values that actually fall inside `[lower, upper]`. Should be close to the nominal 90%.
- **Mean interval width**: the average size of the interval. A trivially wide interval could hit 100% coverage while being useless for decision-making — width measures whether the interval is actually informative.

**Initial finding (on synthetic test data, before real-data validation)**: coverage came out at 73.7% against a 90% target — the intervals were somewhat overconfident (too narrow). This is a common finding with quantile regression, since each quantile is fit somewhat independently and there's no automatic guarantee of calibration.

**Result on the real project data (after the `Voltage` leakage fix)**: **coverage = 91.4%** against the 90% target, with mean interval width 1.44 kW — essentially perfectly calibrated, and no manual correction was needed. The synthetic-data test served its purpose: it surfaced that calibration issues are possible and shouldn't be assumed away, so coverage was checked rather than assumed on the real data — where it turned out fine. If a future retrain (different features, different data volume) shows a similar undercoverage gap, the same fixes apply: widen the trained quantiles (e.g. 0.025/0.975) or apply post-hoc conformal calibration.

Quantile crossing (the lower-bound prediction coming out higher than the upper-bound prediction for a given row, which can happen since quantiles are modeled somewhat independently) is detected and corrected before reporting results — see `run_training()` in `train_quantile.py`.

Implementation: `src/models/train_quantile.py`, interval metrics in `src/models/evaluate.py` (`compute_interval_metrics`), tested in `tests/test_evaluate.py`.

## Model Benchmark (Extended)

Beyond XGBoost, three additional models are benchmarked on the exact same feature set and chronological train/test split (via `src/models/benchmark.py`, which is the single source of truth for this comparison — it runs every model in one place so results can never be assembled from separately-run, potentially inconsistent scripts):

- **Random Forest**: a non-boosted tree ensemble, included as a sanity check — if XGBoost only marginally beats it, that tells us the gain is coming from "tree ensembles generally work well here," not specifically from gradient boosting.
- **LightGBM**: the other dominant gradient-boosting library, often faster and sometimes more accurate on tabular data with many integer/categorical-like features (hour, day_of_week here).
- **CatBoost**: designed to handle categorical-like features natively with less tuning; included to check whether its different internal handling of calendar features changes the result.
- **LSTM was deliberately NOT benchmarked.** With ~4 years of single-household hourly data, the tabular/lag-based feature approach already captures most of the exploitable temporal structure (via the 1h/24h/168h lags and rolling stats), and LSTM would require a substantially different pipeline (windowing, different normalization, a deep learning framework) for an improvement that was assessed as unlikely given the data scale. This is a documented, deliberate scope decision, not an oversight.

Run `python src/models/benchmark.py` to reproduce. Results are saved to `data/processed/benchmark_results.csv`.

**Final results on the real project data** (18 features, `Voltage` excluded, chronological 20% test split):

| Rank | Model | MAE (kW) | RMSE (kW) | MAPE |
|---|---|---|---|---|
| 1 | LightGBM | 0.3314 | 0.4775 | 42.41% |
| 2 | XGBoost | 0.3325 | 0.4788 | 42.68% |
| 3 | CatBoost | 0.3337 | 0.4781 | 43.03% |
| 4 | Random Forest | 0.3357 | 0.4844 | 43.41% |
| 5 | Seasonal Naive (baseline) | 0.5681 | 0.8196 | 75.94% |

All four ML models land within ~1.3% of each other in MAE — well inside the range that would be considered "noise" from random seed / minor hyperparameter choices. This is a meaningful finding in itself: with solid feature engineering, the specific choice of gradient-boosting/ensemble library matters far less than getting the features and leakage-checking right. XGBoost was kept as the "production" model throughout the rest of this project (dashboard, anomaly detection, recommendations) not because it's meaningfully more accurate, but because it was the first one integrated — LightGBM's tiny edge here doesn't justify a rewrite of the downstream pipeline.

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
- **Wind speed (`wind_speed_kmh`) and daylight indicator (`is_daylight`, derived from daily sunrise/sunset)**: initially deprioritized (see below), later added in Phase 5 once the higher-payoff items (uncertainty, SHAP) were done. **SHAP confirms the original deprioritization call was correct**: on real project data, `wind_speed_kmh` and `is_daylight` both land in the bottom half of feature importance, well below temperature/`hdd`/lag features — their impact on a single household's indoor electricity consumption is real but small, exactly as predicted before they were added. This is a useful data point in itself: it validates that the earlier prioritization decision (uncertainty and SHAP before these two features) was the right call, not just a guess that happened to not matter.
- Original reasoning for the initial deprioritization (kept for the record): wind speed and sunrise/sunset were considered but deprioritized at first — their expected impact on a single household's indoor electricity consumption seemed smaller and more indirect than temperature/holidays, so the effort wasn't prioritized ahead of uncertainty quantification and SHAP explainability, which had clearer expected payoff.
- Fetched via Open-Meteo alongside temperature/humidity (`src/data/fetch_weather.py`); `is_daylight` is derived from daily sunrise/sunset times matched to each hourly timestamp (`_compute_is_daylight`, tested in `tests/test_fetch_weather.py`). Binary columns like `is_daylight` are filled with nearest-neighbor (ffill/bfill) rather than time-interpolation during the merge step (`src/data/merge.py`) — interpolating a 0/1 flag would produce meaningless fractional values like 0.4 in any small gap.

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

## Architecture Diagram

![Architecture diagram](assets/architecture.png)

*(Generated by `scripts/generate_architecture_diagram.py` -- a reproducible script, not a one-off manually-drawn image, so it can be regenerated if the pipeline's structure changes.)*

The pipeline in one picture: raw data (UCI household consumption + Open-Meteo weather) flows through preprocessing and feature engineering into forecasting (4 models, Optuna-tuned, walk-forward validated) and uncertainty quantification. The forecast's residual drives anomaly detection, which feeds the rule-based recommendation engine. SHAP, feature ablation, error analysis, and statistical significance testing all validate the forecasting model independently. Everything converges into the interactive Streamlit dashboard.

## Recommendation Engine: Quantitative Evaluation

Earlier phases described the recommendation engine's logic and gave example messages, but never quantified its actual potential impact. `src/models/recommend_eval.py` closes that gap.

**Important honesty note**: this is a *simulation* of "what would happen if every recommendation were followed exactly," computed from historical data. It is an upper-bound / best-case estimate, not a validated real-world outcome -- there's no behavioral data on whether a real household would actually shift the flagged load, or whether shifting it wouldn't just add to the off-peak hour's own consumption rather than replacing it. Reporting it as a guarantee would be dishonest; reporting it as "the theoretical ceiling if every suggestion were followed" is accurate and still meaningful.

**Real results on the project data** (full test period: 279 days, 6,858.8 kWh total consumption):

| Metric | Value |
|---|---|
| Recommendations generated | 11 |
| Potential savings if all followed | 21.60 kWh (0.31% of total consumption) |
| Average potential savings | 0.077 kWh/day |
| Peak-hour consumption (baseline) | 1,316.4 kWh |
| Potential peak-hour reduction | 1.64% |

**Honest interpretation**: the potential impact is real but modest -- about a third of a percent of total consumption, or roughly a 1.6% reduction in peak-hour load, over a 9-month test period. This is consistent with the engine's intentionally narrow, conservative scope (only flagging genuine 3-sigma anomalies during peak hours with positive excess over the typical baseline -- see `docs/model-comparison.md` -> "Recommendation Engine"). A more aggressive engine (e.g. flagging smaller deviations, or expanding beyond peak hours) would generate more recommendations and a larger simulated savings number, but at the cost of more false positives and less trustworthy, less actionable suggestions -- the current design deliberately trades recall for precision.

### Bug found and fixed during evaluation

Building `recommend_eval.py` surfaced a real correctness bug in `generate_recommendations` (`src/models/recommend.py`): the function filtered on the anomaly's **residual** (`actual - predicted`) being positive, but computed `excess_kw` against a **different** baseline (`actual - typical`, the hour's historical average). These are not the same condition -- a point can have `actual > predicted` (positive residual) while still being `actual < typical` (negative excess), e.g. when the model correctly anticipated an unusually quiet period and actual usage came in slightly above that low forecast but still below the hour's normal average. The old logic would generate a nonsensical recommendation ("reduce your usage") for usage that was never actually above normal.

**Fix**: removed the residual-based filter entirely; `excess_kw > 0` (computed against the typical baseline) is now the sole condition for generating a recommendation, checked immediately after `typical_kw` and `excess_kw` are computed. Regression tests (`tests/test_recommend.py` -> `test_generate_recommendations_excludes_below_typical_despite_positive_residual`) lock this in.

**On the real project data, this bug happened not to change the final numbers** (11 recommendations both before and after the fix, since none of the real anomalies happened to trigger the specific residual-vs-typical mismatch) -- but this was fortunate, not guaranteed, and the fix was necessary regardless: correctness of a user-facing recommendation message shouldn't depend on which specific dataset happens not to trigger a latent bug.

