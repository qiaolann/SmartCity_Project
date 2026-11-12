"""Project-wide paths and constants."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_REFERENCE = ROOT / "data" / "reference"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_REFERENCE, MODELS, REPORTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/sid321axn/beijing-multisite-airquality-data-set"
UCI_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"

TARGET = "pm25"

# Time-based split. Never use random splits for lagged time-series features.
TRAIN_END = "2016-09-30"
VAL_START = "2016-10-01"
VAL_END = "2016-12-31"
TEST_START = "2017-01-01"
TEST_END = "2017-02-28"

# China HJ 633-2012, 24-hour PM2.5 breakpoints (ug/m3).
PM25_LEVELS = [
    (0.0, 35.0, "优"),
    (35.0, 75.0, "良"),
    (75.0, 115.0, "轻度污染"),
    (115.0, 150.0, "中度污染"),
    (150.0, 250.0, "重度污染"),
    (250.0, float("inf"), "严重污染"),
]

# Alert threshold used for the binary alert metrics (light pollution and above).
ALERT_THRESHOLD = 75.0
