"""Quantile (P50 / P90) next-day PM2.5 forecasts + conformal calibration.

The point forecast from `src.train` regresses to the mean and badly under-predicts heavy
pollution days. A P90 model gives an upper bound; a split-conformal correction on the
validation window (`p90_cqr`) pushes coverage closer to the nominal 90%.

Outputs:
  reports/quantile_metrics.csv
  reports/quantile_predictions.csv
  reports/quantile_by_level.csv
  reports/figures/09_quantile_coverage.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .alert import alert_metrics, pm25_level
from .config import FIGURES, REPORTS, TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START
from .features import BASE_FEATURES, build_dataset

BINS = [0, 35, 75, 115, 150, 250, float("inf")]
LABELS = ["<35", "35-75", "75-115", "115-150", "150-250", "250+"]
QUANTILE = 0.9


def _split(data: pd.DataFrame):
    train = data[data["date"] <= pd.Timestamp(TRAIN_END)]
    val = data[(data["date"] >= pd.Timestamp(VAL_START)) & (data["date"] <= pd.Timestamp(VAL_END))]
    test = data[(data["date"] >= pd.Timestamp(TEST_START)) & (data["date"] <= pd.Timestamp(TEST_END))]
    return train, val, test


def _model(loss: str, quantile: float | None = None) -> HistGradientBoostingRegressor:
    kwargs = dict(
        loss=loss,
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=42,
    )
    if quantile is not None:
        kwargs["quantile"] = quantile
    return HistGradientBoostingRegressor(**kwargs)


def _pinball(y_true, y_pred, q: float) -> float:
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def _row(name: str, split: str, y_true, pred) -> dict:
    alert = alert_metrics(y_true, pred)
    return {
        "model": name,
        "split": split,
        "mae": round(float(mean_absolute_error(y_true, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, pred))), 3),
        "coverage": round(float(np.mean(np.asarray(y_true) <= np.asarray(pred))), 3)
        if name.startswith("p90")
        else np.nan,
        "pinball": round(_pinball(y_true, pred, QUANTILE), 3) if name.startswith("p90") else np.nan,
        "alert_precision": alert["precision"],
        "alert_recall": alert["recall"],
    }


def main() -> None:
    data = build_dataset()
    data["station_name"] = data["station"]
    data = pd.get_dummies(data, columns=["station"], prefix="st")
    station_cols = sorted([c for c in data.columns if c.startswith("st_")])
    features = BASE_FEATURES + station_cols

    train, val, test = _split(data)
    X_train = train[features].astype("float32")
    y_train = train["target"].astype("float32")

    models = {
        "mean": _model("squared_error"),
        "p50": _model("quantile", 0.5),
        "p90": _model("quantile", QUANTILE),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"[quantile] fitted {name}")

    rows = []
    for split_name, split_df in (("val", val), ("test", test)):
        y_true = split_df["target"].to_numpy()
        X = split_df[features].astype("float32")
        for name, model in models.items():
            rows.append(_row(name, split_name, y_true, model.predict(X)))

    # Split-conformal correction: use the validation residual quantile, apply to test.
    y_val = val["target"].to_numpy()
    p90_val = models["p90"].predict(val[features].astype("float32"))
    qhat = float(np.quantile(y_val - p90_val, QUANTILE))

    X_test = test[features].astype("float32")
    y_test = test["target"].to_numpy()
    pred_mean = models["mean"].predict(X_test)
    pred_p50 = models["p50"].predict(X_test)
    pred_p90 = models["p90"].predict(X_test)
    pred_p90_cqr = pred_p90 + qhat

    rows.append(_row("p90_cqr", "test", y_test, pred_p90_cqr))
    result = pd.DataFrame(rows)
    result.to_csv(REPORTS / "quantile_metrics.csv", index=False)

    out = test[["date", "station_name", "target"]].rename(columns={"station_name": "station"}).copy()
    out["pred_mean"] = pred_mean
    out["pred_p50"] = pred_p50
    out["pred_p90"] = pred_p90
    out["pred_p90_cqr"] = pred_p90_cqr
    out["level_true"] = out["target"].map(pm25_level)
    out["alert_p90"] = (out["pred_p90"] >= 75).astype(int)
    out["alert_p90_cqr"] = (out["pred_p90_cqr"] >= 75).astype(int)
    out.to_csv(REPORTS / "quantile_predictions.csv", index=False)

    out["level"] = pd.cut(out["target"], bins=BINS, labels=LABELS, right=False)
    out["covered"] = (out["target"] <= out["pred_p90"]).astype(int)
    out["covered_cqr"] = (out["target"] <= out["pred_p90_cqr"]).astype(int)
    by_level = (
        out.groupby("level", observed=True)
        .agg(
            n=("covered", "size"),
            coverage=("covered", "mean"),
            coverage_cqr=("covered_cqr", "mean"),
            actual_mean=("target", "mean"),
            p90_mean=("pred_p90", "mean"),
            p90_cqr_mean=("pred_p90_cqr", "mean"),
            mean_pred=("pred_mean", "mean"),
        )
        .reset_index()
    )
    num_cols = ["coverage", "coverage_cqr", "actual_mean", "p90_mean", "p90_cqr_mean", "mean_pred"]
    by_level[num_cols] = by_level[num_cols].round(2)
    by_level.to_csv(REPORTS / "quantile_by_level.csv", index=False)

    # Figure: coverage by level (P90 vs P90+CQR) and actual vs P90+CQR.
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    x = np.arange(len(by_level))
    width = 0.38
    axes[0].bar(x - width / 2, by_level["coverage"], width, label="P90", color="#4a90d9")
    axes[0].bar(x + width / 2, by_level["coverage_cqr"], width, label="P90 + CQR", color="#f6ad55")
    axes[0].axhline(QUANTILE, color="#e53e3e", ls="--", lw=1, label="target 0.90")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(by_level["level"].astype(str), fontsize=7)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_xlabel("actual level")
    axes[0].set_ylabel("coverage")
    axes[0].set_title("P90 coverage by actual level")
    axes[0].legend(frameon=False, fontsize=7)

    width = 0.27
    axes[1].bar(x - width, by_level["actual_mean"], width, label="actual", color="#2b6cb0")
    axes[1].bar(x, by_level["p90_mean"], width, label="P90", color="#a0aec0")
    axes[1].bar(x + width, by_level["p90_cqr_mean"], width, label="P90+CQR", color="#f6ad55")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(by_level["level"].astype(str), fontsize=7)
    axes[1].set_xlabel("actual level")
    axes[1].set_ylabel("PM2.5 (ug/m3)")
    axes[1].set_title("Actual vs predicted upper bound")
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "09_quantile_coverage.png", dpi=150)
    plt.close(fig)

    heavy = out[out["target"] >= 150]
    print("\n[quantile] metrics")
    print(result.to_string(index=False))
    print("\n[quantile] by level")
    print(by_level.to_string(index=False))
    print(f"\n[quantile] qhat={qhat:.1f}")
    print(
        f"[quantile] heavy days: n={len(heavy)}, coverage={heavy['covered'].mean():.3f}, "
        f"coverage_cqr={heavy['covered_cqr'].mean():.3f}, actual_mean={heavy['target'].mean():.1f}, "
        f"mean_pred={heavy['pred_mean'].mean():.1f}, p90_cqr_mean={heavy['pred_p90_cqr'].mean():.1f}"
    )


if __name__ == "__main__":
    main()
