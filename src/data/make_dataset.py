"""
Download and load the UCI Individual Household Electric Power Consumption dataset.

Dataset source:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

The raw file uses ';' as a separator and '?' to mark missing values.
It contains minute-level measurements from Dec 2006 to Nov 2010 for a
single household in Sceaux, France.
"""

import zipfile
from pathlib import Path

import pandas as pd
import requests

RAW_DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def download_raw_data(dest_dir: Path = RAW_DIR, url: str = RAW_DATA_URL) -> Path:
    """Download and extract the UCI zip archive into data/raw/.

    Returns the path to the extracted .txt file.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "household_power_consumption.zip"

    if not zip_path.exists():
        print(f"Downloading dataset from {url} ...")
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
        print(f"Saved archive to {zip_path}")
    else:
        print(f"Archive already exists at {zip_path}, skipping download.")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)

    extracted_txt = dest_dir / "household_power_consumption.txt"
    if not extracted_txt.exists():
        raise FileNotFoundError(
            f"Expected extracted file not found at {extracted_txt}. "
            "Check the archive contents."
        )
    return extracted_txt


def load_raw_data(txt_path: Path = RAW_DIR / "household_power_consumption.txt") -> pd.DataFrame:
    """Load the raw UCI text file into a pandas DataFrame with a proper datetime index.

    Handles:
    - ';' separator
    - '?' as missing value marker
    - Combining Date + Time columns into a single datetime index
    """
    df = pd.read_csv(
        txt_path,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )

    #date and time to datetime
    df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='mixed', dayfirst=True)

    #removing extra columns
    df = df.drop(['Date','Time'], axis=1)
    

    df = df.set_index("datetime").sort_index()

    numeric_cols = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


if __name__ == "__main__":
    txt_file = download_raw_data()
    data = load_raw_data(txt_file)
    print(data.info())
    print(data.head())
