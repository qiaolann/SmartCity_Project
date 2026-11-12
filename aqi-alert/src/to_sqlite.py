"""Export the daily dataset to SQLite so the analysis can be done in SQL.

Run: python -m src.to_sqlite
Then: sqlite3 data/processed/aqi.db < sql/analysis.sql
"""
from __future__ import annotations

import sqlite3

import pandas as pd

from .config import DATA_PROCESSED, REPORTS
from .features import build_dataset


def main() -> None:
    df = build_dataset()
    db_path = DATA_PROCESSED / "aqi.db"
    with sqlite3.connect(db_path) as con:
        df.to_sql("daily", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS idx_daily_station_date ON daily(station, date)")

        pred_path = REPORTS / "predictions.csv"
        if pred_path.exists():
            pd.read_csv(pred_path).to_sql("predictions", con, if_exists="replace", index=False)
            print("[sqlite] table: predictions (test-window forecasts)")
        con.commit()
    print(f"[sqlite] {len(df):,} daily rows -> {db_path}")
    print("[sqlite] table: daily (station, date, pm25, target, lag1, lag7, temp, pres, dewp, rain, wspm, ...)")


if __name__ == "__main__":
    main()
