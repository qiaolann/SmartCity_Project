"""Thin FastAPI layer over the artifacts produced by `python -m src.train`.

Run: uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "reports" / "predictions.csv"
QPRED = ROOT / "reports" / "quantile_predictions.csv"
METRICS = ROOT / "reports" / "metrics.csv"
QCOV = ROOT / "reports" / "quantile_metrics.csv"

app = FastAPI(
    title="Beijing AQI Alert API",
    version="0.1.0",
    description="Next-day PM2.5 forecasts and alert levels for 12 Beijing stations (demo).",
)


@lru_cache(maxsize=1)
def _predictions() -> pd.DataFrame:
    if not PRED.exists():
        raise HTTPException(status_code=503, detail="predictions not found; run `python -m src.train`")
    return pd.read_csv(PRED, parse_dates=["date"])


@lru_cache(maxsize=1)
def _metrics() -> pd.DataFrame:
    if not METRICS.exists():
        raise HTTPException(status_code=503, detail="metrics not found; run `python -m src.train`")
    return pd.read_csv(METRICS)


@lru_cache(maxsize=1)
def _quantile_predictions() -> pd.DataFrame:
    if not QPRED.exists():
        raise HTTPException(status_code=503, detail="quantile predictions not found; run `python -m src.quantile`")
    return pd.read_csv(QPRED, parse_dates=["date"])


@lru_cache(maxsize=1)
def _quantile_metrics() -> pd.DataFrame:
    if not QCOV.exists():
        raise HTTPException(status_code=503, detail="quantile metrics not found; run `python -m src.quantile`")
    return pd.read_csv(QCOV)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "predictions": PRED.exists(),
        "metrics": METRICS.exists(),
        "quantile": QPRED.exists(),
    }


@app.get("/stations")
def stations() -> list[str]:
    return sorted(_predictions()["station"].unique().tolist())


@app.get("/metrics")
def metrics() -> list[dict]:
    return _metrics().to_dict(orient="records")


@app.get("/quantile_metrics")
def quantile_metrics() -> list[dict]:
    return _quantile_metrics().to_dict(orient="records")


@app.get("/forecast/{station}")
def forecast(
    station: str,
    limit: int = Query(30, ge=1, le=200, description="number of most recent test-window days"),
) -> list[dict]:
    df = _predictions()
    subset = df[df["station"].str.lower() == station.lower()].sort_values("date").tail(limit).copy()
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"unknown station: {station}")

    cols = ["date", "station", "target", "pred_gbdt", "level_true", "level_pred", "alert_true", "alert_pred"]
    if QPRED.exists():
        q = _quantile_predictions()
        q = q.loc[q["station"].str.lower() == station.lower(), ["date", "pred_p90", "pred_p90_cqr"]]
        subset = subset.merge(q, on="date", how="left")
        cols.insert(4, "pred_p90")
        cols.insert(5, "pred_p90_cqr")

    out = subset[cols].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.to_dict(orient="records")
