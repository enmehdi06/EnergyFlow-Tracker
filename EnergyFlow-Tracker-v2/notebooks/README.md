# Notebooks

This folder holds exploratory work — not production code.

Convention:
- `01_eda.ipynb` — exploratory data analysis on the raw dataset
- `02_weather_merge_exploration.ipynb` — checking the merge between power and weather data
- `03_feature_experiments.ipynb` — trying out candidate features before moving them to `src/features/`
- `04_model_experiments.ipynb` — comparing forecasting models before finalizing in `src/models/`

Anything proven useful here should be refactored into a proper module under `src/`, not left living only in a notebook.
