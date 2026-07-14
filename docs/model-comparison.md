# Model Comparison & Decisions

This document explains *why* each modeling choice was made, not just *what* was used.
It will be filled in progressively as the project develops.

## Forecasting Models

| Model | Pros | Cons | When to use |
|---|---|---|---|
| Naive / Seasonal Naive (baseline) | Trivial to implement, strong baseline for highly seasonal data | Captures no trend or external effects | Sanity-check lower bound for all other models |
| ARIMA / SARIMA | Interpretable, well-understood theory, good for short univariate series | Struggles with multiple seasonalities (daily + weekly), doesn't use exogenous features easily | When interpretability matters more than raw accuracy |
| Prophet | Handles multiple seasonalities and holidays out of the box, robust to missing data | Less accurate than gradient boosting on this type of data in practice, slower to tune | Quick, decent baseline with minimal feature engineering |
| XGBoost (with lag/rolling/calendar/weather features) | Handles nonlinear relationships and exogenous features (temperature) well, typically most accurate | Requires careful feature engineering, less interpretable, no native uncertainty estimates | Final production model, once features are ready |

*(Results below are from the actual project data: UCI household, Sceaux France, hourly resampled, 20% chronological test split.)*

| Model | MAE (kW) | RMSE (kW) | MAPE |
|---|---|---|---|
| Seasonal Naive (baseline) | 0.5681 | 0.8196 | 75.94% |
| XGBoost | 0.3275 | 0.4742 | 39.54% |

**XGBoost reduces MAE by ~42% and RMSE by ~42% relative to the seasonal naive baseline.** This is a meaningful, non-trivial improvement — the model is learning real structure beyond "repeat last week," most likely from the temperature feature and the shorter-horizon lags (1h, 24h) that the seasonal-naive baseline doesn't use at all.

**Why MAPE looks high for both models (~40-76%)**: MAPE is a percentage of the true value, so it's dominated by the many overnight/idle hours where true consumption is very small (e.g. 0.1-0.3 kW). A small absolute error at those hours becomes a huge percentage error. This is a known weakness of MAPE on series with values near zero, not a sign the model is failing — MAE and RMSE (in kW, an interpretable physical unit) are more trustworthy here, and both show a clear, consistent improvement. This is also a good example to bring up in an interview: knowing *when a metric is misleading* is as important as reporting it.

## Anomaly Detection Approach

- **Method**: residual-based — compute `actual - predicted` from the XGBoost forecasting model, then flag points where the residual falls outside `mean ± 3·std` of the residual distribution.
- **Why residual-based, not raw-value-based**: raw thresholds (e.g. "consumption > X kW") don't account for expected variation by time of day / season. A residual from a model that already knows "this is a cold Tuesday evening" is a much more meaningful signal of *unexpected* behavior.
- **Why the threshold is fit on training residuals only**: fitting `mean`/`std` on the same test points being flagged would be circular — the threshold needs to represent "what a normal prediction error looks like" independent of the specific points under judgment. This mirrors the same train/test discipline used for the forecasting model itself.
- **Sign convention matters**: a large *positive* residual (actual > predicted) suggests unexpected extra load — e.g. a malfunctioning appliance. A large *negative* residual (actual < predicted) suggests the household used far less than expected — e.g. away from home during a period the model expected normal usage. Both directions are flagged, but they imply different real-world causes worth distinguishing in the dashboard later.
- Implementation: `src/models/anomaly.py`, tested in `tests/test_anomaly.py`.

**Actual results on the project data**: threshold fit on training residuals gave `mean=0.0003, std=0.4101`, bounds `[-1.230, 1.231]` kW. This flagged 181 of 6,689 test points (2.71%) as anomalies. For reference, a perfectly normal distribution would flag ~0.3% at 3σ — the higher observed rate reflects that real consumption residuals have fatter tails than a normal distribution (occasional genuinely large deviations), which is expected and not a sign the threshold is mis-tuned.

## Recommendation Engine

- **Approach**: rule-based initially (e.g. "if predicted evening peak > household's typical peak by X%, suggest shifting flexible loads to off-peak hours identified from the tariff/usage pattern").
- **Why not a black-box optimizer initially**: rule-based recommendations are auditable and explainable, which matters for a system meant to influence real household behavior. A more sophisticated optimization approach can be layered on later once the rule-based version is validated.
- **How it works** (`src/models/recommend.py`):
  1. Build the household's typical hourly consumption profile from **training data only** (average kW per hour-of-day 0-23).
  2. Rank hours by that profile to identify the top-N peak hours and bottom-N off-peak hours.
  3. For each detected anomaly (from `anomaly.py`) that is both (a) a *positive* residual — actual usage higher than the model expected — and (b) occurring during a peak hour, generate a recommendation to shift flexible load to the nearest (by time-of-day distance) off-peak hour.
  4. Negative anomalies (usage lower than expected) and anomalies outside peak hours produce no recommendation — there's nothing actionable to suggest shifting in those cases.
- **Why only positive anomalies during peak hours**: this keeps the engine's scope honest. It doesn't try to explain every anomaly, only the specific, actionable subset where "use less electricity at this expensive hour" is a coherent suggestion.
