"""Generate the five figures used in the report / README."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES, REPORTS, TEST_END, TEST_START
from .features import daily_by_station, load_panel


def fig_city_timeseries(panel: pd.DataFrame) -> None:
    daily = panel.groupby(panel["datetime"].dt.date)["pm25"].mean()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(pd.to_datetime(daily.index), daily.values, lw=0.9, color="#2b6cb0")
    ax.axvspan(pd.Timestamp(TEST_START), pd.Timestamp(TEST_END), color="#f6ad55", alpha=0.25, label="test window")
    ax.set_title("City-mean daily PM2.5, Beijing 2013-2017")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_city_timeseries.png", dpi=150)
    plt.close(fig)


def fig_monthly_box(panel: pd.DataFrame) -> None:
    daily = daily_by_station(panel)
    daily["month"] = daily["date"].dt.month
    groups = [daily.loc[daily["month"] == m, "pm25"].dropna().values for m in range(1, 13)]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.boxplot(groups, labels=[str(m) for m in range(1, 13)], showfliers=False)
    ax.set_title("Daily PM2.5 by month")
    ax.set_xlabel("month")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_monthly_box.png", dpi=150)
    plt.close(fig)


def fig_hourly_profile(panel: pd.DataFrame) -> None:
    df = panel.copy()
    df["hour"] = df["datetime"].dt.hour
    df["is_weekend"] = df["datetime"].dt.dayofweek >= 5
    profile = df.groupby(["hour", "is_weekend"])["pm25"].mean().unstack()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(profile.index, profile[False], marker="o", ms=3, label="weekday")
    ax.plot(profile.index, profile[True], marker="o", ms=3, label="weekend")
    ax.set_title("Average PM2.5 by hour of day")
    ax.set_xlabel("hour")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_hourly_profile.png", dpi=150)
    plt.close(fig)


def fig_model_comparison() -> None:
    metrics = pd.read_csv(REPORTS / "metrics.csv")
    test = metrics[metrics["split"] == "test"].sort_values("mae")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(test["model"], test["mae"], color="#4a90d9")
    for y, v in zip(test["model"], test["mae"]):
        ax.text(v + 0.3, y, f"{v:.2f}", va="center", fontsize=9)
    ax.set_title("Test MAE by model (lower is better)")
    ax.set_xlabel("MAE (ug/m3)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_model_comparison.png", dpi=150)
    plt.close(fig)


def fig_pred_vs_actual() -> None:
    pred = pd.read_csv(REPORTS / "predictions.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(pred["target"], pred["pred_gbdt"], s=4, alpha=0.25, color="#2b6cb0", edgecolors="none")
    lim = float(np.nanmax([pred["target"].max(), pred["pred_gbdt"].max()])) * 1.02
    ax.plot([0, lim], [0, lim], color="#e53e3e", lw=1, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("actual next-day PM2.5")
    ax.set_ylabel("predicted")
    ax.set_title("Test set: predicted vs actual")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "05_pred_vs_actual.png", dpi=150)
    plt.close(fig)


def main() -> None:
    panel = load_panel()
    fig_city_timeseries(panel)
    fig_monthly_box(panel)
    fig_hourly_profile(panel)
    fig_model_comparison()
    fig_pred_vs_actual()
    print(f"[figures] 5 figures -> {FIGURES}")


if __name__ == "__main__":
    main()
