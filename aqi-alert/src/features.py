"""Feature engineering: hourly panel -> daily station table -> next-day forecast dataset."""
from __future__ import annotations

import pandas as pd

from .config import DATA_PROCESSED

BASE_FEATURES = [
    "lag1",
    "lag2",
    "lag7",
    "roll3",
    "roll7",
    "pm25_max",
    "pm25_min",
    "temp",
    "pres",
    "dewp",
    "rain",
    "wspm",
    "month",
    "dow",
    "doy",
    "is_weekend",
    "city_mean",
    "city_mean_lag1",
]


def load_panel() -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / "panel.parquet")


def daily_by_station(panel: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly records to station-day.

    A day is kept only if at least 18 of 24 hourly PM2.5 values are present,
    so a daily mean is not dominated by a couple of observations.
    """
    panel = panel.set_index("datetime")
    daily = (
        panel.groupby(["station", pd.Grouper(freq="D")])
        .agg(
            pm25=("pm25", "mean"),
            pm25_max=("pm25", "max"),
            pm25_min=("pm25", "min"),
            temp=("temp", "mean"),
            pres=("pres", "mean"),
            dewp=("dewp", "mean"),
            rain=("rain", "sum"),
            wspm=("wspm", "mean"),
            n_obs=("pm25", "count"),
        )
        .reset_index()
        .rename(columns={"datetime": "date"})
    )
    daily = daily[daily["n_obs"] >= 18].copy()
    return daily.sort_values(["station", "date"]).reset_index(drop=True)


def add_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, lag/rolling, spatial and next-day target columns."""
    df = daily.sort_values(["station", "date"]).copy()
    by_station = df.groupby("station")["pm25"]

    # Lags are shifted by one day, so today's value is never used to predict today.
    df["lag1"] = by_station.shift(1)
    df["lag2"] = by_station.shift(2)
    df["lag7"] = by_station.shift(7)
    df["roll3"] = df.groupby("station")["pm25"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).mean()
    )
    df["roll7"] = df.groupby("station")["pm25"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=4).mean()
    )

    # City-wide level on the same day (12 stations), a cheap spatial signal.
    city_mean = df.groupby("date")["pm25"].mean().rename("city_mean")
    df = df.merge(city_mean, on="date", how="left")
    df["city_mean_lag1"] = df.groupby("station")["city_mean"].shift(1)

    df["month"] = df["date"].dt.month
    df["dow"] = df["date"].dt.dayofweek
    df["doy"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    # Target: next day's station mean PM2.5.
    df["target"] = df.groupby("station")["pm25"].shift(-1)

    df = df.dropna(subset=["target", "lag1", "lag7", "roll7"]).reset_index(drop=True)
    return df


def build_dataset() -> pd.DataFrame:
    panel = load_panel()
    daily = daily_by_station(panel)
    return add_features(daily)


if __name__ == "__main__":
    data = build_dataset()
    print(f"[features] {len(data):,} rows, {data['date'].min().date()} .. {data['date'].max().date()}")
    print(data[["station", "date", "pm25", "target", "lag1", "lag7"]].head().to_string(index=False))
