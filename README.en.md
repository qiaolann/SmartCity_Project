# SmartCity_Project

## Beijing Air Pollution Forecasting

[中文](README.md) | [English](README.en.md)

Next-day PM2.5 forecasting and alerting for 12 Beijing monitoring stations, using hourly air-quality
and meteorological records from 2013–2017. The repository contains a reproducible data pipeline,
baselines, gradient boosting, P90 quantile forecasts with split-conformal calibration, feature
ablation, error analysis, a Streamlit dashboard, a FastAPI service and Docker files.

> Course project (DSC6004) · team of 3 · report ≤10 pages
> Data: UCI / Kaggle *Beijing Multi-Site Air Quality*, 420,768 station-hours, 32 MB.

---

## Results at a glance

Test window: 2017-01-01 .. 2017-02-28 (679 station-days, winter pollution season).

| Model | MAE (µg/m³) | RMSE (µg/m³) |
|---|---:|---:|
| Persistence (tomorrow = today) | 76.36 | 104.11 |
| Seasonal naive (same weekday last week) | 105.91 | 146.69 |
| **Gradient boosting (main model)** | **52.16** | **74.39** |

- GBDT reduces MAE by **31.7%** vs persistence.
- Alert at PM2.5 ≥ 75: precision **0.601**, recall **0.735**.
- Removing weather features raises MAE by **9.2%**, so meteorology carries real signal.
- Error analysis: clean days are over-predicted (+36 µg/m³); severe days are badly under-predicted
  (−210 µg/m³ bias at 250+).
- P90 + split-conformal calibration: overall coverage **0.881**, alert recall **0.978**, but 250+
  coverage is still only 0.11 — the extreme tail remains unsolved.

![model comparison](aqi-alert/reports/figures/04_model_comparison.png)

---

## Repository layout

```
SmartCity_Project/
├── README.md                  # Chinese
├── README.en.md               # English (this file)
├── docs/                      # private notes and topic exploration (git-ignored)
└── aqi-alert/                 # runnable project
    ├── src/                   # pipeline, features, models, ablation, error analysis, P90
    ├── dashboard/app.py       # Streamlit dashboard
    ├── api/main.py            # FastAPI
    ├── sql/analysis.sql       # station ranking, seasonality, wind, confusion matrix
    ├── tests/                 # unit tests for pure functions
    ├── data/                  # raw / processed / reference (raw + processed are git-ignored)
    ├── reports/               # metric CSVs and 9 figures
    ├── models/                # gbdt.joblib (git-ignored)
    ├── docker/Dockerfile
    ├── docker-compose.yml
    ├── .github/workflows/ci.yml
    ├── Makefile
    └── requirements.txt
```

Data flow:

```
12 raw CSVs
  → panel.parquet (420,768 station-hours)
  → daily table (17,068 station-days, target = next-day mean PM2.5)
  → time split (train ≤2016-09 / val 2016-10..12 / test 2017-01..02)
  → baselines, GBDT, P90/CQR
  → metrics, figures, dashboard, API, SQLite
```

---

## Reproduction requirements

| Item | Requirement |
|---|---|
| Python | 3.10+ (developed on 3.10 / 3.11) |
| RAM | 8 GB minimum, 16 GB comfortable |
| Disk | about 2 GB (32 MB raw data, <700 MB extracted) |
| GPU | **not required**; everything runs on CPU |
| OS | Windows / macOS / Linux |
| Network | one-time 32 MB download (Kaggle, falls back to UCI) |
| Dependencies | see `aqi-alert/requirements.txt` |

Main packages: pandas, numpy, scikit-learn, matplotlib, pyarrow, requests, joblib, fastapi,
uvicorn, streamlit, pytest.

---

## Reproduction steps

```bash
git clone <your-repo-url>
cd SmartCity_Project/aqi-alert
```

### 1. Create an isolated environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python -m src.download        # 12 CSVs, ~32 MB
python -m src.build_panel     # hourly panel -> data/processed/panel.parquet
python -m src.train           # baselines + GBDT + metrics + predictions
python -m src.ablation        # weather / spatial / lags-only ablation
python -m src.error_analysis  # error by pollution level + calibration
python -m src.quantile        # P50/P90 + split-conformal calibration
python -m src.figures         # 5 base figures (01-05)
python -m pytest -q           # 3 tests
```

Or use `make all`, or `make data panel train ablation errors quantile figures`.

### 3. Dashboard and API

```bash
streamlit run dashboard/app.py          # http://localhost:8501
uvicorn api.main:app --reload           # http://127.0.0.1:8000/docs
```

### 4. Artifacts

| File | Content |
|---|---|
| `reports/metrics.csv` | baseline vs GBDT MAE/RMSE |
| `reports/alert_metrics.csv` | alert precision/recall/F1 |
| `reports/ablation.csv` | feature ablation |
| `reports/error_by_level.csv` | error and bias by pollution level |
| `reports/quantile_metrics.csv` | P50/P90/CQR coverage and alert metrics |
| `reports/figures/*.png` | 9 report figures |
| `data/processed/aqi.db` | SQLite for SQL analysis |

The full run takes about 2–5 minutes (mostly download and parsing); training and plotting are seconds.

---

## Docker

Docker Desktop is required (WSL2 backend recommended on Windows). Make sure port 8501 is free.

```bash
cd SmartCity_Project/aqi-alert
docker-compose up --build -d
# dashboard: http://localhost:8501
# api docs:  http://localhost:8000/docs
docker-compose ps
docker-compose down
```

The image contains code and dependencies only; `data/`, `models/` and `reports/` are mounted as
volumes, so run `python -m src.train` and `python -m src.quantile` on the host first. If Docker Hub
or PyPI is slow:

```bat
set PYTHON_IMAGE=docker.m.daocloud.io/library/python:3.11-slim
set PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
docker-compose up --build -d
```

---

## Data

- Source: UCI *Beijing Multi-Site Air Quality Data Set* (PRSA); a Kaggle mirror is also available.
- Coverage: 2013-03-01 .. 2017-02-28, hourly, 12 stations, 420,768 station-hours.
- Fields: PM2.5, PM10, SO2, NO2, CO, O3, temperature, pressure, dew point, rain, wind direction,
  wind speed, station.
- Station coordinates in `aqi-alert/data/reference/stations.csv` are approximate, for mapping only.
- Cite the original data source and follow its license.

---

## Limitations

1. **Weather timing.** Features use *today's* weather to predict tomorrow; a real service should use
   tomorrow's forecast weather.
2. **Winter test window.** Jan–Feb 2017 is the polluted season, so MAE is higher than on validation.
3. **Regression to the mean.** Clean days are over-predicted and severe days under-predicted; P90/CQR
   improves recall but still misses the 250+ tail.
4. **Daily granularity.** The target is next-day mean PM2.5, not hourly peaks.
5. **Approximate station coordinates**; days with fewer than 18 of 24 hourly observations are dropped.

---

## Documentation

- Detailed technical notes: [`aqi-alert/README.md`](aqi-alert/README.md).
- `docs/` holds topic exploration and personal study notes; it is git-ignored.

## License

Code is for coursework and research. Data rights belong to the original publishers.
