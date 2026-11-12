"""Train baselines + gradient boosting, evaluate on a time-based split."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .alert import alert_metrics, pm25_level
from .config import ALERT_THRESHOLD, MODELS, REPORTS, TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START
from .features import BASE_FEATURES, build_dataset


def _metrics(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "n": int(len(y_true)),
    }


def _split(data: pd.DataFrame):
    train = data[data["date"] <= pd.Timestamp(TRAIN_END)]
    val = data[(data["date"] >= pd.Timestamp(VAL_START)) & (data["date"] <= pd.Timestamp(VAL_END))]
    test = data[(data["date"] >= pd.Timestamp(TEST_START)) & (data["date"] <= pd.Timestamp(TEST_END))]
    return train, val, test


def main() -> None:
    data = build_dataset()

    # One-hot encode station: station fixed effects matter a lot in Beijing.
    # Keep a readable copy for the prediction output.
    data["station_name"] = data["station"]
    data = pd.get_dummies(data, columns=["station"], prefix="st")
    station_cols = sorted([c for c in data.columns if c.startswith("st_")])
    features = BASE_FEATURES + station_cols

    train, val, test = _split(data)
    if min(len(train), len(val), len(test)) == 0:
        raise RuntimeError(f"empty split: train={len(train)}, val={len(val)}, test={len(test)}")

    X_train = train[features].astype("float32")
    y_train = train["target"].astype("float32")
    X_val = val[features].astype("float32")
    y_val = val["target"].astype("float32")
    X_test = test[features].astype("float32")
    y_test = test["target"].astype("float32")

    model = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=42,
    )
    model.fit(X_train, y_train)

    rows = []
    alert_rows = []
    for split_name, y_true, preds in (
        ("val", y_val, {"persistence": X_val["lag1"], "seasonal_naive_7d": X_val["lag7"], "gbdt": model.predict(X_val)}),
        ("test", y_test, {"persistence": X_test["lag1"], "seasonal_naive_7d": X_test["lag7"], "gbdt": model.predict(X_test)}),
    ):
        for model_name, pred in preds.items():
            m = _metrics(y_true, pred)
            rows.append({"split": split_name, "model": model_name, **m})
            a = alert_metrics(y_true, pred, ALERT_THRESHOLD)
            alert_rows.append({"split": split_name, "model": model_name, **a})

    metrics_df = pd.DataFrame(rows)
    alert_df = pd.DataFrame(alert_rows)
    metrics_df.to_csv(REPORTS / "metrics.csv", index=False)
    alert_df.to_csv(REPORTS / "alert_metrics.csv", index=False)

    pred_df = test[["date", "station_name", "pm25", "target"]].copy()
    pred_df = pred_df.rename(columns={"station_name": "station"})
    pred_df["pred_gbdt"] = model.predict(X_test)
    pred_df["pred_persistence"] = X_test["lag1"].to_numpy()
    pred_df["level_true"] = pred_df["target"].map(pm25_level)
    pred_df["level_pred"] = pred_df["pred_gbdt"].map(pm25_level)
    pred_df["alert_true"] = (pred_df["target"] >= ALERT_THRESHOLD).astype(int)
    pred_df["alert_pred"] = (pred_df["pred_gbdt"] >= ALERT_THRESHOLD).astype(int)
    pred_df.to_csv(REPORTS / "predictions.csv", index=False)

    joblib.dump(model, MODELS / "gbdt.joblib")
    (MODELS / "feature_columns.json").write_text(json.dumps(features, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[metrics]")
    print(metrics_df.to_string(index=False))
    print("\n[alert metrics @ PM2.5 >= 75]")
    print(alert_df.to_string(index=False))
    print(f"\n[artifacts] model -> {MODELS / 'gbdt.joblib'}")
    print(f"[artifacts] predictions -> {REPORTS / 'predictions.csv'}")


if __name__ == "__main__":
    main()
