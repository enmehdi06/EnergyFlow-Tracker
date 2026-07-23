"""
Fetch historical hourly weather data for Sceaux, France (location of the
UCI household power dataset) using the free Open-Meteo Historical Weather API.

No API key required. Docs: https://open-meteo.com/en/docs/historical-weather-api

Fetches:
- Hourly: temperature, relative humidity, wind speed
- Daily: sunrise/sunset times, used to derive an hourly is_daylight flag
"""

from pathlib import Path

import pandas as pd
import requests

LATITUDE = 48.7784
LONGITUDE = 2.2903

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"

API_URL = "https://archive-api.open-meteo.com/v1/archive"


def _compute_is_daylight(
    hourly_index: pd.DatetimeIndex,
    daily_dates,
    sunrise_times,
    sunset_times,
) -> pd.Series:
    """Derive an hourly is_daylight (0/1) flag from daily sunrise/sunset times.

    Kept as a standalone, pure function (no API call inside it) so the
    date-matching logic can be unit-tested without hitting the network --
    the actual API response format is easy to get subtly wrong (timezone
    handling, date-vs-timestamp matching), so this is worth testing in
    isolation from fetch_weather() itself.
    """
    daily_lookup = pd.DataFrame(
        {
            "sunrise": pd.to_datetime(sunrise_times),
            "sunset": pd.to_datetime(sunset_times),
        },
        index=pd.to_datetime(daily_dates).date,
    )

    hourly_dates = pd.Series(hourly_index.date, index=hourly_index)
    sunrise_lookup = hourly_dates.map(daily_lookup["sunrise"])
    sunset_lookup = hourly_dates.map(daily_lookup["sunset"])

    timestamps = pd.Series(hourly_index, index=hourly_index)
    is_daylight = ((timestamps >= sunrise_lookup) & (timestamps <= sunset_lookup)).astype(int)
    return is_daylight


def fetch_weather(
    start_date: str,
    end_date: str,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
) -> pd.DataFrame:
    """Fetch hourly temperature, humidity, wind speed, and a derived
    is_daylight flag (from daily sunrise/sunset) for a date range.

    start_date / end_date format: 'YYYY-MM-DD'
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "daily": "sunrise,sunset",
        "timezone": "Europe/Paris",
    }
    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").rename(
        columns={
            "temperature_2m": "temperature_c",
            "relative_humidity_2m": "humidity_pct",
            "wind_speed_10m": "wind_speed_kmh",
        }
    )

    daily = data["daily"]
    df["is_daylight"] = _compute_is_daylight(
        df.index, daily["time"], daily["sunrise"], daily["sunset"]
    )

    return df


def fetch_and_save(start_date: str, end_date: str) -> Path:
    df = fetch_weather(start_date, end_date)
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EXTERNAL_DIR / f"weather_{start_date}_to_{end_date}.parquet"
    df.to_parquet(out_path)
    print(f"Saved weather data to {out_path}")
    return out_path


if __name__ == "__main__":
    fetch_and_save("2006-12-01", "2010-11-30")
