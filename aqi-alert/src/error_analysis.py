"""Error analysis on the test-window predictions.

Outputs:
  reports/error_by_level.csv
  reports/error_by_station.csv
  reports/figures/07_error_by_level.png
  reports/figures/08_calibration.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES, REPORTS

BINS = [0, 35, 75, 115, 150, 250, float("inf")]
LABELS = ["<35", "35-75", "75-115", "115-150", "150-250", "250+"]


def _agg(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    out = (
        frame.groupby(by, observed=True)[["target", "pred_gbdt"]]
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "mae": float(np.mean(np.abs(g["pred_gbdt"] - g["target"]))),
                    "rmse": float(np.sqrt(np.mean((g["pred_gbdt"] - g["target"]) ** 2))),
                    "bias": float(np.mean(g["pred_gbdt"] - g["target"])),
                    "under_rate": float(np.mean(g["pred_gbdt"] < g["target"])),
                    "actual_mean": float(g["target"].mean()),
                    "pred_mean": float(g["pred_gbdt"].mean()),
                }
            )
        )
        .reset_index()
    )
    for c in ["mae", "rmse", "bias", "under_rate", "actual_mean", "pred_mean"]:
        out[c] = out[c].round(2)
    return out


def main() -> None:
    pred = pd.read_csv(REPORTS / "predictions.csv", parse_dates=["date"])
    pred["level"] = pd.cut(pred["target"], bins=BINS, labels=LABELS, right=False)

    by_level = _agg(pred, "level")
    by_station = _agg(pred, "station").sort_values("mae", ascending=False)
    by_level.to_csv(REPORTS / "error_by_level.csv", index=False)
    by_station.to_csv(REPORTS / "error_by_station.csv", index=False)

    # Figure: MAE by actual pollution level.
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(by_level["level"].astype(str), by_level["mae"], color="#4a90d9")
    for x, row in by_level.iterrows():
        ax.text(
            x,
            row["mae"] + 1.5,
            f"n={int(row['n'])}\nbias={row['bias']:+.0f}",
            ha="center",
            fontsize=7,
        )
    ax.set_xlabel("actual next-day PM2.5 (ug/m3)")
    ax.set_ylabel("MAE (ug/m3)")
    ax.set_title("Error grows on polluted days (positive bias = overprediction)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "07_error_by_level.png", dpi=150)
    plt.close(fig)

    # Figure: calibration by predicted decile.
    pred["pred_bin"] = pd.qcut(pred["pred_gbdt"], 10, duplicates="drop")
    cal = (
        pred.groupby("pred_bin", observed=True)
        .agg(pred_mean=("pred_gbdt", "mean"), actual_mean=("target", "mean"), n=("target", "size"))
        .reset_index(drop=True)
    )
    lim = float(max(cal["pred_mean"].max(), cal["actual_mean"].max())) * 1.05
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot(cal["actual_mean"], cal["pred_mean"], marker="o", color="#2b6cb0")
    ax.plot([0, lim], [0, lim], ls="--", lw=1, color="#e53e3e")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("mean actual PM2.5 (bin)")
    ax.set_ylabel("mean predicted PM2.5 (bin)")
    ax.set_title("Calibration (below line = underprediction)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "08_calibration.png", dpi=150)
    plt.close(fig)

    high = pred[pred["target"] >= 150]
    print("[error] by actual level")
    print(by_level.to_string(index=False))
    print("\n[error] worst stations by MAE")
    print(by_station.head(5).to_string(index=False))
    print(
        f"\n[error] heavy days (actual >=150): n={len(high)}, "
        f"actual_mean={high['target'].mean():.1f}, pred_mean={high['pred_gbdt'].mean():.1f}, "
        f"bias={high['pred_gbdt'].mean() - high['target'].mean():+.1f}"
    )


if __name__ == "__main__":
    main()
