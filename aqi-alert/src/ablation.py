"""Weather / spatial feature ablation.

Trains the same GBDT with different feature groups on the same time-based split.
Outputs reports/ablation.csv and reports/figures/06_ablation.png.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .alert import alert_metrics
from .config import FIGURES, REPORTS, TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START
from .features import BASE_FEATURES, build_dataset

WEATHER = ["temp", "pres", "dewp", "rain", "wspm"]
SPATIAL = ["city_mean", "city_mean_lag1"]
LAGS = ["lag1", "lag2", "lag7", "roll3", "roll7"]

VARIANTS = {
    "full": BASE_FEATURES,
    "no_weather": [f for f in BASE_FEATURES if f not in WEATHER],
    "no_spatial": [f for f in BASE_FEATURES if f not in SPATIAL],
    "no_weather_no_spatial": [f for f in BASE_FEATURES if f not in WEATHER + SPATIAL],
    "lags_only": LAGS,
}


def _split(data: pd.DataFrame):
    train = data[data["date"] <= pd.Timestamp(TRAIN_END)]
    val = data[(data["date"] >= pd.Timestamp(VAL_START)) & (data["date"] <= pd.Timestamp(VAL_END))]
    test = data[(data["date"] >= pd.Timestamp(TEST_START)) & (data["date"] <= pd.Timestamp(TEST_END))]
    return train, val, test


def _model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=42,
    )


def _metrics(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "recall": alert_metrics(y_true, y_pred)["recall"],
        "n": int(len(y_true)),
    }


def main() -> None:
    data = build_dataset()
    data["station_name"] = data["station"]
    data = pd.get_dummies(data, columns=["station"], prefix="st")
    station_cols = sorted([c for c in data.columns if c.startswith("st_")])

    train, val, test = _split(data)
    rows = []
    for name, cols in VARIANTS.items():
        features = cols + station_cols
        model = _model()
        model.fit(train[features].astype("float32"), train["target"].astype("float32"))

        for split_name, split_df in (("val", val), ("test", test)):
            pred = model.predict(split_df[features].astype("float32"))
            rows.append({"variant": name, "split": split_name, **_metrics(split_df["target"], pred)})
        print(f"[ablation] {name}: {len(features)} features done")

    result = pd.DataFrame(rows)
    result.to_csv(REPORTS / "ablation.csv", index=False)

    test_df = result[result["split"] == "test"].sort_values("mae")
    full_mae = float(test_df.loc[test_df["variant"] == "full", "mae"].iloc[0])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    colors = ["#2b6cb0" if v == "full" else "#a0aec0" for v in test_df["variant"]]
    ax.barh(test_df["variant"], test_df["mae"], color=colors)
    for y, (v, m) in enumerate(zip(test_df["variant"], test_df["mae"])):
        delta = (m - full_mae) / full_mae * 100
        ax.text(m + 0.4, y, f"{m:.2f} ({delta:+.1f}%)", va="center", fontsize=8)
    ax.set_xlabel("test MAE (ug/m3)")
    ax.set_title("Feature ablation: test MAE by feature set")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_ablation.png", dpi=150)
    plt.close(fig)

    print("\n[ablation] test split")
    print(test_df[["variant", "mae", "rmse", "recall"]].to_string(index=False))
    print(f"\n[ablation] -> {REPORTS / 'ablation.csv'} and {FIGURES / '06_ablation.png'}")


if __name__ == "__main__":
    main()
