"""AQI / PM2.5 level mapping and alert metrics."""
from __future__ import annotations

import numpy as np

from .config import ALERT_THRESHOLD, PM25_LEVELS


def pm25_level(value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "未知"
    for low, high, label in PM25_LEVELS:
        if low <= value < high:
            return label
    return "严重污染"


def level_index(value: float) -> int:
    for idx, (low, high, _) in enumerate(PM25_LEVELS):
        if low <= value < high:
            return idx
    return len(PM25_LEVELS) - 1


def alert_metrics(y_true, y_pred, threshold: float = ALERT_THRESHOLD) -> dict:
    """Binary alert metrics: is tomorrow's PM2.5 above the threshold?"""
    yt = np.asarray(y_true, dtype=float) >= threshold
    yp = np.asarray(y_pred, dtype=float) >= threshold

    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    tn = int(np.sum(~yt & ~yp))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "threshold": threshold,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
