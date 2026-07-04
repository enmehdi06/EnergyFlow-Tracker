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

*(Results table with MAE/RMSE per model will be added once experiments are run.)*

## Anomaly Detection Approach

- **Method**: residual-based — compute `actual - predicted` from the forecasting model, then flag points where the residual exceeds a threshold (e.g. based on rolling standard deviation, or an Isolation Forest on residuals + features).
- **Why residual-based, not raw-value-based**: raw thresholds (e.g. "consumption > X kW") don't account for expected variation by time of day / season. A residual from a model that already knows "this is a cold Tuesday evening" is a much more meaningful signal of *unexpected* behavior.

## Recommendation Engine

- **Approach**: rule-based initially (e.g. "if predicted evening peak > household's typical peak by X%, suggest shifting flexible loads to off-peak hours identified from the tariff/usage pattern").
- **Why not a black-box optimizer initially**: rule-based recommendations are auditable and explainable, which matters for a system meant to influence real household behavior. A more sophisticated optimization approach can be layered on later once the rule-based version is validated.
