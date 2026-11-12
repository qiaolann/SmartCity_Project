# Beijing AQI Alert

An end-to-end **next-day PM2.5 forecasting and alerting service** for 12 Beijing monitoring stations.
Built as a course project that is also meant to be a portfolio piece: reproducible pipeline, time-based
evaluation, a dashboard, an API, tests and Docker.

> Status: working. Pipeline, baselines, GBDT, feature ablation, error analysis, P90 quantile +
> conformal calibration, 9 figures, Streamlit dashboard, FastAPI, tests and Docker files are in place.

---

## Results (test window: 2017-01-01 .. 2017-02-28, 679 station-days)

| Model | MAE (µg/m³) | RMSE (µg/m³) |
|---|---:|---:|
| Persistence (tomorrow = today) | 76.36 | 104.11 |
| Seasonal naive (tomorrow = same weekday last week) | 105.91 | 146.69 |
| **Gradient boosting (ours)** | **52.16** | **74.39** |

- GBDT reduces MAE by **31.7%** vs persistence on the held-out winter window.
- Validation window (2016-10 .. 2016-12): GBDT MAE 43.79 vs persistence 92.09.

Binary alert metrics at PM2.5 ≥ 75 µg/m³ (light pollution or worse):

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Persistence | 0.510 | 0.551 | 0.530 |
| Seasonal naive | 0.309 | 0.353 | 0.329 |
| **GBDT** | **0.601** | **0.735** | **0.661** |

![model comparison](reports/figures/04_model_comparison.png)

### Feature ablation

Same model, same time split, different feature groups (`python -m src.ablation`):

| Feature set | Features | Test MAE | Δ vs full | RMSE | Alert recall |
|---|---:|---:|---:|---:|---:|
| full | 30 | 52.16 | — | 74.39 | 0.735 |
| no_weather | 25 | 56.98 | +9.2% | 79.94 | 0.695 |
| no_spatial | 28 | 51.16 | −1.9% | 76.92 | 0.739 |
| no_weather_no_spatial | 23 | 55.33 | +6.1% | 82.38 | 0.688 |
| lags_only | 17 | 73.67 | +41.2% | 98.15 | 0.607 |

- Weather features are worth ~4.8 MAE (9.2%): removing them hurts.
- `city_mean` is close to redundant with station dummies: removing it slightly improves MAE
  (−1.9%) but worsens RMSE, so the trade-off is reported rather than hidden.
- Lags only (73.67) is barely better than persistence (76.36), so calendar/weather carry real signal.

![ablation](reports/figures/06_ablation.png)

### Error analysis

`python -m src.error_analysis` groups test errors by the actual pollution level:

| Actual next-day PM2.5 | n | MAE | Bias (pred − actual) |
|---|---:|---:|---:|
| < 35 | 266 | 36.8 | +36.0 |
| 35–75 | 141 | 39.6 | +23.8 |
| 75–115 | 103 | 40.3 | −8.1 |
| 115–150 | 25 | 44.2 | −2.6 |
| 150–250 | 108 | 66.9 | −53.1 |
| 250+ | 36 | 210.2 | −210.2 |

- On clean days the model overpredicts (+36); on severe days it underpredicts heavily (−210).
  This is regression to the mean, visible in the calibration curve.
- Heavy days (actual ≥ 150, n=144): actual 228.8 vs predicted 136.5, bias −92.4.
- Implication for the report: a quantile or log-target model, or a two-stage "alert vs amount"
  design, is the right next step; a point forecast should not be used as the only alert signal.

![error by level](reports/figures/07_error_by_level.png)
![calibration](reports/figures/08_calibration.png)

### P90 quantile + conformal calibration

`python -m src.quantile` trains mean / P50 / P90 models and applies split-conformal calibration
on the validation window (`qhat = 30.7` µg/m³, applied to the test predictions).

| Model | Test MAE | Test RMSE | P90 coverage | Alert precision | Alert recall |
|---|---:|---:|---:|---:|---:|
| mean (point) | 52.16 | 74.39 | — | 0.601 | 0.735 |
| P50 | 54.17 | 81.23 | — | 0.575 | 0.673 |
| P90 | 66.49 | 86.98 | 0.758 | 0.479 | 0.912 |
| **P90 + CQR** | 86.32 | 104.71 | **0.881** | 0.440 | **0.978** |

- P90 lifts alert recall from 0.74 to 0.91; conformal calibration lifts it to 0.98 and brings
  overall coverage from 0.76 to 0.88, at the cost of precision (more false alarms).
- Coverage is still poor on the extreme tail: 250+ is 0.11, while clean days are over-covered (1.00).
  A global residual shift is too blunt; conditional/local conformal or a two-stage alert model is next.
- MAE/RMSE of an upper bound are **not comparable** to the point forecast; report them only for context.

![quantile coverage](reports/figures/09_quantile_coverage.png)

---

## Architecture

```
Kaggle / UCI zip
      │  src/download.py
      ▼
data/raw/PRSA_Data_<station>_*.csv   (12 files)
      │  src/build_panel.py
      ▼
data/processed/panel.parquet         (420,768 station-hours × 14 cols)
      │  src/features.py
      ▼
daily table                          (17,068 station-days, next-day target)
      │  src/train.py
      ▼
models/gbdt.joblib + reports/metrics.csv + reports/predictions.csv
      │  src/ablation.py / src/error_analysis.py / src/quantile.py
      ▼
ablation.csv, error_by_level.csv, quantile_metrics.csv
      │  src/figures.py
      ▼
reports/figures/*.png
      │
      ├── dashboard/app.py   (Streamlit: KPIs, station ranking, hourly pattern, map, forecasts)
      └── api/main.py        (FastAPI: /health, /stations, /metrics, /forecast/{station})
```

---

## Quickstart

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt

python -m src.download      # 12 CSVs, ~32 MB, Kaggle first then UCI fallback
python -m src.build_panel   # hourly panel -> data/processed/panel.parquet
python -m src.train         # baselines + GBDT + metrics + predictions
python -m src.ablation      # weather / spatial feature ablation
python -m src.error_analysis
python -m src.quantile      # P50/P90 + conformal calibration
python -m src.figures       # 9 report figures

python -m pytest -q         # 3 smoke tests
streamlit run dashboard/app.py
# in another terminal
uvicorn api.main:app --reload
```

With `make`: `make all` then `make test`, `make dashboard`, `make api`.

---

## Docker (optional)

Docker Desktop must be running first (`docker info` should print a `ServerVersion`).

This machine has Docker 29.x and the standalone Compose v5 (`docker-compose`), but not the
`docker compose` plugin — use the hyphenated command:

```bash
docker-compose up --build
# dashboard: http://localhost:8501
# api docs:  http://localhost:8000/docs
docker-compose down
```

What happens:

- `docker/Dockerfile` builds a Python 3.11 image and installs `requirements.txt`.
- `docker-compose.yml` starts two containers: dashboard (8501) and api (8000).
- `data/`, `models/` and `reports/` are mounted from the host, so the image stays small.
  Run `python -m src.train` on the host first, otherwise the dashboard has no data.
- `.dockerignore` keeps `.venv`, `.uv-cache`, data and models out of the build context.

After changing code, rebuild with `docker-compose up --build`; stop with `docker-compose down`.

If your local Streamlit is still running on 8501, stop it first (Ctrl+C) or change the host port to
`8502:8501`. If Docker Hub or PyPI is slow, override the build args:

```bat
set PYTHON_IMAGE=docker.m.daocloud.io/library/python:3.11-slim
set PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
docker-compose up --build
```

---

## Project layout

```
aqi-alert/
├── src/
│   ├── config.py          # paths, split dates, AQI thresholds
│   ├── download.py        # Kaggle -> UCI fallback
│   ├── build_panel.py     # raw CSV -> hourly panel
│   ├── features.py        # daily aggregation + lag/rolling/spatial features
│   ├── alert.py           # PM2.5 levels + alert precision/recall
│   ├── train.py           # time split, baselines, GBDT, artifacts
│   ├── ablation.py        # weather/spatial feature ablation
│   ├── error_analysis.py  # error by pollution level + calibration
│   ├── quantile.py        # P50/P90 + split-conformal calibration
│   ├── figures.py         # 5 base report figures
│   └── to_sqlite.py       # export daily + predictions to SQLite
├── dashboard/app.py       # Streamlit
├── api/main.py            # FastAPI
├── sql/analysis.sql       # station ranking, seasonality, wind, confusion matrix
├── tests/test_core.py     # threshold + metric tests
├── docker/Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
└── reports/               # metrics.csv, alert_metrics.csv, predictions.csv, figures/
```

## Data

- Source: UCI *Beijing Multi-Site Air Quality Data Set* (PRSA), mirrored on Kaggle.
- Coverage: 2013-03-01 .. 2017-02-28, hourly, 12 stations, 420,768 station-hours.
- Fields: PM2.5, PM10, SO2, NO2, CO, O3, temperature, pressure, dew point, rain, wind direction,
  wind speed, station.
- Station coordinates in `data/reference/stations.csv` are **approximate**, for mapping only.
- License: follow the UCI / Kaggle dataset page. Cite the source in the report.

## SQL

```bash
python -m src.to_sqlite
sqlite3 data/processed/aqi.db < sql/analysis.sql
```

`sql/analysis.sql` contains station ranking, monthly seasonality, polluted-day share, wind-speed
buckets and the alert confusion matrix.

## Roadmap

- [x] download + panel + daily features
- [x] persistence / seasonal baselines
- [x] GBDT + time-based evaluation + alert metrics
- [x] feature ablation (weather / spatial / lags-only)
- [x] error analysis by pollution level + calibration
- [x] 9 figures, SQLite export, dashboard, API, tests, CI, Docker files
- [ ] replace same-day weather with forecast (NWP) weather
- [ ] hourly 24h-ahead model (multi-output or recursive)
- [x] quantile forecasts (P50/P90) + split-conformal calibration
- [ ] conditional/local conformal or two-stage alert model
- [ ] threshold optimisation (cost-sensitive alerts)
- [ ] permutation feature importance / SHAP for the report
- [ ] deploy a public demo (Streamlit Community Cloud / Render)

## Limitations (write these in the report)

1. **Weather timing.** Features use *today's* weather to predict tomorrow. In a real service you would
   use tomorrow's weather forecast; otherwise this is a strong nowcast, not an operational forecast.
2. **Winter test window.** The test set is Jan–Feb 2017, the most polluted season; MAE is higher than
   the validation window. Report both.
3. **Averaging bias.** The model overpredicts clean days (+36) and underpredicts severe days (−210);
   see `07_error_by_level.png` and `08_calibration.png`. A quantile or heavy-tail model would help.
4. **Daily granularity.** The product forecasts next-day mean PM2.5, not hourly peaks.
5. **Station coordinates are approximate**, and missing hours are dropped by the 18/24 rule.

## Resume bullets (replace numbers if you re-run)

- Built an end-to-end urban air-quality alerting service on 420k hourly records from 12 Beijing
  monitoring stations; FastAPI + Streamlit + Docker, tested with pytest and GitHub Actions.
- Engineered calendar, lag/rolling and cross-station features; 24h-ahead PM2.5 MAE 52.2 vs 76.4 for
  persistence (−31.7%) on a held-out winter window.
- Designed a PM2.5 alert policy and evaluated it as a detection problem (precision 0.60, recall 0.74),
  exposing the precision–recall trade-off for public-health alerts.
- Ran feature ablation and error analysis: weather features are worth 9.2% MAE; the model overpredicts
  clean days (+36 µg/m³) and underpredicts severe days (−92 µg/m³ on average), motivating a
  quantile/two-stage design.
- Added P90 quantile + split-conformal calibration: alert recall 0.98 with 0.88 overall coverage;
  documented that the 250+ tail remains under-covered (0.11), so conditional conformal is the next step.
