# ⚡ EnergyFlow-Tracker

> Forecasting, anomaly detection, and actionable savings recommendations for household electricity consumption.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-in%20development-yellow.svg)]()
![Architecture](docs/assets/architecture.png)

## Overview

EnergyFlow-Tracker is an end-to-end analytics system for household energy consumption. It goes beyond simple forecasting by combining three components into a single decision-support pipeline:

1. **Forecasting** — predicts short-term household power consumption using time series and ML models.
2. **Anomaly Detection** — flags unusual consumption patterns (e.g. a malfunctioning appliance, a spike in usage) based on deviations from the forecast.
3. **Recommendation Engine** — translates forecasts and detected patterns into concrete, actionable suggestions (e.g. shifting usage to off-peak hours).

The project also incorporates external weather data, since temperature is one of the strongest drivers of household energy demand (heating/cooling load).

## Why this project

Most public "energy consumption" projects on GitHub stop at forecasting a single series. This project is intentionally built as a small **product**, not just a model: it produces something a household could actually act on, and documents the reasoning behind every modeling decision (see [docs/model-comparison.md](docs/model-comparison.md)).

## Data Sources

| Source | Description | Link |
|---|---|---|
| UCI Individual Household Electric Power Consumption | Minute-level power consumption for a single household in Sceaux, France (2006–2010) | [UCI ML Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |
| Open-Meteo Historical Weather API | Free historical weather data (temperature, humidity, wind speed, sunrise/sunset) for the same location | [Open-Meteo](https://open-meteo.com/) |

## Results

Four gradient-boosting/ensemble models (LightGBM, XGBoost, CatBoost, Random Forest) all reduce forecasting error by **~40%+** compared to a seasonal-naive baseline, and land within ~1.3% of each other — feature engineering mattered far more than the choice of algorithm:

| Model | MAE (kW) | RMSE (kW) |
|---|---|---|
| Seasonal Naive | 0.568 | 0.820 | 
| LightGBM | 0.331 | 0.478 |
| XGBoost | 0.333 | 0.479 |
| CatBoost | 0.334 | 0.478 |
| Random Forest | 0.336 | 0.484 |

See [docs/model-comparison.md](docs/model-comparison.md) for the full comparison, including why each model was chosen, a SHAP-driven data leakage catch (`Voltage`), and a discussion of metric limitations.

## Dashboard

The Streamlit dashboard (`src/dashboard/app.py`) brings the whole pipeline together in one interactive view:
- A full historical overview (the entire 2006-2010 dataset span, daily-resampled) with temperature overlaid, for context on the household's long-term consumption pattern
- **A model selector** — switch between XGBoost, LightGBM, CatBoost, and Random Forest for the actual-vs-predicted chart (only models actually trained and saved to disk are offered)
- **A live benchmark table** — MAE/RMSE/MAPE recomputed via inference on whichever saved models are present, never retrained on page load, never able to silently drift from a stale CSV
- **A toggleable 90% uncertainty band** — the prediction interval from the dedicated quantile model, shown as a shaded region, independent of which point-estimate model is selected
- **Live SHAP feature importance** for whichever model is currently selected (computed on a fast random sample, not the full test set)
- An actual-vs-predicted consumption chart (test period) with anomalies marked — anomaly flags and recommendations always come from XGBoost's residuals specifically, regardless of which model is selected for display (called out directly in the UI)
- A filterable, date-ranged list of generated recommendations

Note: the actual-vs-predicted chart, live benchmark, SHAP, and anomaly list are scoped to the held-out **test period** (the most recent ~20% of the dataset), since predictions and anomaly detection only exist there by design — the historical overview chart is the only section showing the full multi-year span.

Data loading and computation logic lives in `src/dashboard/data_loader.py`, kept separate from the Streamlit UI code so it's unit-testable without Streamlit installed. The full app was also verified end-to-end with Streamlit's official `AppTest` harness (no manual browser testing required) — see `docs/model-comparison.md` → "Interactive Dashboard (Extended)".

## Project Structure

```
EnergyFlow-Tracker/
├── data/
│   ├── raw/            # Original, immutable data
│   ├── processed/      # Cleaned, merged, feature-engineered data
│   └── external/       # Weather data pulled from external API
├── src/
│   ├── data/            # Data loading & preprocessing scripts
│   ├── features/        # Feature engineering (lag, rolling, calendar features)
│   ├── models/           # Model training, evaluation, anomaly detection, recommendations
│   └── dashboard/        # Streamlit dashboard app
├── notebooks/            # Exploratory analysis (EDA, prototyping)
├── tests/                 # Unit tests
├── docs/                  # Extended documentation (model comparison, architecture)
└── requirements.txt
```

## Roadmap

- [x] Project scaffolding
- [x] Data ingestion & preprocessing pipeline
- [x] Weather data integration
- [x] Feature engineering (lag/rolling/calendar features)
- [x] Baseline forecasting model (seasonal naive)
- [x] Advanced forecasting model (XGBoost)
- [x] Model comparison report filled in with real results
- [x] Anomaly detection layer
- [x] Recommendation engine
- [x] Interactive Streamlit dashboard
- [ ] Deployment (Streamlit Community Cloud)

## Advanced Enhancements (Phase 2)

Based on feedback from engineers consulted on the project, a second phase extends the project beyond the initial working pipeline:

- [x] Extended feature engineering: cyclical hour/month encoding, French holiday indicator, HDD/CDD degree-day features
- [x] Benchmark additional models (Random Forest, LightGBM, CatBoost)
- [x] Uncertainty quantification (prediction intervals / quantile regression)
- [x] SHAP explainability
- [x] Additional data + richer Streamlit displays

See [docs/model-comparison.md](docs/model-comparison.md) for the rationale behind each addition.

> **Resolved**: SHAP analysis caught a subtle data leakage bug — `Voltage` was contemporaneous with the target and has since been excluded (see `docs/model-comparison.md` → "Real finding: SHAP caught a leakage bug"). All models were retrained; MAE rose only slightly (~0.32 → ~0.33 kW), confirming the bulk of the accuracy was legitimate all along. Current numbers throughout this README reflect the corrected feature set.

## Advanced Enhancements (Phase 3 — External Review Round)

After sharing the project with three external reviewers (two engineers and an electrical engineering professor), several methodological and analytical gaps were identified and are being addressed in priority order:

- [x] Hyperparameter optimization (Optuna, walk-forward objective, real pruning, hyperparameter importance)
- [x] Walk-forward (rolling-origin) validation
- [x] Statistical significance testing (Diebold-Mariano test) between model pairs
- [x] Error analysis by season/time-of-day/weekend/holiday/consumption level, plus a "when does the model fail" write-up
- [x] Feature ablation study
- [x] Architecture diagram + recommendation engine savings evaluation
- [X] Calibration/reliability plot + PDP/ICE/interaction plots

See [docs/model-comparison.md](docs/model-comparison.md) → "Rigor & Methodology (External Review Round)" for full rationale and results.

## Getting Started

```bash
# Clone the repository
git clone https://github.com/<your-username>/EnergyFlow-Tracker.git
cd EnergyFlow-Tracker

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download and preprocess the data
python src/data/make_dataset.py
python src/data/fetch_weather.py
python src/data/preprocess.py
python src/data/merge.py
python src/features/build_features.py

# Train and evaluate models
python src/models/baseline.py
python src/models/train_xgboost.py
python src/models/anomaly.py
python src/models/recommend.py
python scripts/generate_architecture_diagram.py
python src/models/recommend_eval.py

# Benchmark additional models (Random Forest, LightGBM, CatBoost, XGBoost)
cd src/models && python benchmark.py && cd ../..

# Train a prediction-interval (uncertainty) model
python src/models/train_quantile.py

# Explain the model with SHAP
python src/models/explain.py

# Hyperparameter tuning (walk-forward objective; repeat per model name)
python src/models/tune.py xgboost 50
python src/models/tune.py lightgbm 50
python src/models/tune.py catboost 50
python src/models/tune.py random_forest 50

# Statistical significance test between all trained model pairs
python src/models/significance.

# calibration
python src/models/calibration.py
python src/models/pdp_ice.py

# Launch the interactive dashboard
streamlit run src/dashboard/app.py
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
