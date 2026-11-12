"""Smoke tests for the pure functions (no data download required)."""
import numpy as np

from src.alert import alert_metrics, level_index, pm25_level


def test_pm25_level_boundaries():
    assert pm25_level(0) == "优"
    assert pm25_level(34.9) == "优"
    assert pm25_level(35) == "良"
    assert pm25_level(75) == "轻度污染"
    assert pm25_level(115) == "中度污染"
    assert pm25_level(150) == "重度污染"
    assert pm25_level(250) == "严重污染"
    assert pm25_level(float("nan")) == "未知"


def test_level_index():
    assert level_index(10) == 0
    assert level_index(80) == 2
    assert level_index(300) == 5


def test_alert_metrics():
    y_true = [20, 90, 100, 40]
    y_pred = [30, 80, 60, 50]
    m = alert_metrics(y_true, y_pred, threshold=75)
    assert m["tp"] == 1
    assert m["fn"] == 1
    assert m["fp"] == 0
    assert m["tn"] == 2
    assert np.isclose(m["precision"], 1.0)
    assert np.isclose(m["recall"], 0.5)
