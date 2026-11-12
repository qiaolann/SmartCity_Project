"""Build the cleaned hourly panel: one row per station-hour."""
from __future__ import annotations

import pandas as pd

from .config import DATA_PROCESSED, DATA_RAW

RENAME = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "SO2": "so2",
    "NO2": "no2",
    "CO": "co",
    "O3": "o3",
    "TEMP": "temp",
    "PRES": "pres",
    "DEWP": "dewp",
    "RAIN": "rain",
    "WSPM": "wspm",
}

KEEP = [
    "station",
    "datetime",
    "pm25",
    "pm10",
    "so2",
    "no2",
    "co",
    "o3",
    "temp",
    "pres",
    "dewp",
    "rain",
    "wd",
    "wspm",
]


def load_raw() -> pd.DataFrame:
    files = sorted(DATA_RAW.glob("PRSA_Data_*.csv"))
    if not files:
        raise FileNotFoundError("no raw csv found; run `python -m src.download` first")

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["source_file"] = path.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_panel() -> pd.DataFrame:
    raw = load_raw().rename(columns=RENAME)
    raw["datetime"] = pd.to_datetime(raw[["year", "month", "day", "hour"]], errors="coerce")
    raw = raw.dropna(subset=["datetime"])
    raw = raw.drop_duplicates(["station", "datetime"])
    raw = raw.sort_values(["station", "datetime"])

    panel = raw[KEEP].reset_index(drop=True)
    out = DATA_PROCESSED / "panel.parquet"
    panel.to_parquet(out, index=False)

    print(f"[panel] {len(panel):,} rows x {panel.shape[1]} cols -> {out}")
    print(f"[panel] stations: {panel['station'].nunique()}, range: {panel['datetime'].min()} .. {panel['datetime'].max()}")
    print(panel.groupby("station")["pm25"].agg(["count", "mean"]).round(1).to_string())
    return panel


if __name__ == "__main__":
    build_panel()
