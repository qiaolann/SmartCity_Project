# SmartCity_Project

## 北京空气污染预测 · Beijing Air Pollution Forecasting

[中文](README.md) | [English](README.en.md)

基于北京 12 个监测站 2013–2017 年的小时级空气质量与气象数据，预测**次日 PM2.5 均值**并生成分级预警。项目包含可复现的数据管道、基线/GBDT/P90 分位数模型、特征消融、误差分析、Streamlit 看板、FastAPI 与 Docker。

> 课程项目（DSC6004）· 3 人小组 · 报告 ≤10 页
> 数据：UCI / Kaggle *Beijing Multi-Site Air Quality*，420,768 条站点-小时记录，32 MB。

---

## 结果速览

测试集为 2017-01-01 至 2017-02-28（679 个站点-日，冬季重污染窗口）。

| 模型 | MAE (µg/m³) | RMSE (µg/m³) |
|---|---:|---:|
| Persistence（明天 = 今天） | 76.36 | 104.11 |
| Seasonal naive（上周同一天） | 105.91 | 146.69 |
| **GBDT（主模型）** | **52.16** | **74.39** |

- GBDT 的 MAE 比 persistence 低 **31.7%**。
- 预警（PM2.5 ≥ 75）：precision **0.601**，recall **0.735**。
- 天气特征消融：去掉温度/气压/露点/降水/风速后 MAE 上升 **9.2%**，说明气象信息有实际贡献。
- 误差分析：清洁日高估（+36 µg/m³），重污染日严重低估（250+ 等级偏差 −210 µg/m³）。
- P90 + split-conformal 校准：整体覆盖率 **0.881**，预警 recall **0.978**，但 250+ 等级覆盖率仍只有 0.11——极端污染仍是未解问题。

![model comparison](aqi-alert/reports/figures/04_model_comparison.png)

---

## 项目结构

```
SmartCity_Project/
├── README.md                  # 中文说明（本文件）
├── README.en.md               # English version
├── docs/                      # 个人笔记与选题过程（不纳入版本库）
└── aqi-alert/                 # 可运行的项目代码
    ├── src/                   # 数据管道、特征、模型、消融、误差分析、P90
    ├── dashboard/app.py       # Streamlit 看板
    ├── api/main.py            # FastAPI
    ├── sql/analysis.sql       # 站点排名、季节、风速、混淆矩阵
    ├── tests/                 # 纯函数单元测试
    ├── data/                  # raw / processed / reference（raw 与 processed 不入库）
    ├── reports/               # 指标 CSV 与 9 张图
    ├── models/                # gbdt.joblib（不入库）
    ├── docker/Dockerfile
    ├── docker-compose.yml
    ├── .github/workflows/ci.yml
    ├── Makefile
    └── requirements.txt
```

数据流：

```
12 个原始 CSV
  → panel.parquet（420,768 站点-小时）
  → daily table（17,068 站点-日，target = 次日 PM2.5 均值）
  → 时间切分（训练 ≤2016-09 / 验证 2016-10~12 / 测试 2017-01~02）
  → 基线、GBDT、P90/CQR
  → 指标、图表、看板、API、SQLite
```

---

## 复现要求

| 项 | 要求 |
|---|---|
| Python | 3.10 及以上（开发环境 3.10 / 3.11） |
| 内存 | 8 GB 起，16 GB 更稳 |
| 磁盘 | 约 2 GB（原始数据 32 MB，解压后约 700 MB 以内） |
| GPU | **不需要**，全部 CPU 可跑 |
| 系统 | Windows / macOS / Linux |
| 网络 | 首次下载 32 MB 数据（Kaggle，失败自动切 UCI） |
| 依赖 | 见 `aqi-alert/requirements.txt` |

主要依赖：pandas、numpy、scikit-learn、matplotlib、pyarrow、requests、joblib、fastapi、uvicorn、streamlit、pytest。

---

## 复现步骤

```bash
git clone <your-repo-url>
cd SmartCity_Project/aqi-alert
```

### 1. 创建虚拟环境（推荐，隔离依赖）

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 跑完整管道

```bash
python -m src.download        # 12 个 CSV，约 32 MB
python -m src.build_panel     # 小时面板 -> data/processed/panel.parquet
python -m src.train           # 基线 + GBDT + 指标 + 预测
python -m src.ablation        # 天气/空间/滞后特征消融
python -m src.error_analysis  # 分污染等级误差 + 校准图
python -m src.quantile        # P50/P90 + split-conformal 校准
python -m src.figures         # 5 张基础图（01–05）
python -m pytest -q           # 3 个测试
```

也可以用 `make all`，或 `make data panel train ablation errors quantile figures`。

### 3. 看板与 API

```bash
streamlit run dashboard/app.py          # http://localhost:8501
uvicorn api.main:app --reload           # http://127.0.0.1:8000/docs
```

### 4. 产物

| 文件 | 内容 |
|---|---|
| `reports/metrics.csv` | 基线 vs GBDT 的 MAE/RMSE |
| `reports/alert_metrics.csv` | 预警 precision/recall/F1 |
| `reports/ablation.csv` | 特征消融结果 |
| `reports/error_by_level.csv` | 分污染等级误差与偏差 |
| `reports/quantile_metrics.csv` | P50/P90/CQR 覆盖率与预警指标 |
| `reports/figures/*.png` | 9 张报告图 |
| `data/processed/aqi.db` | SQLite，供 SQL 分析 |

首次全流程约 2–5 分钟（主要是下载与数据解析），模型训练与图表都在秒级。

---

## Docker

需要 Docker Desktop（Windows 建议 WSL2 后端）。先确保本地 8501 没有被别的 Streamlit 占用。

```bash
cd SmartCity_Project/aqi-alert
docker-compose up --build -d
# dashboard: http://localhost:8501
# api docs:  http://localhost:8000/docs
docker-compose ps
docker-compose down
```

说明：镜像只装代码与依赖；`data/`、`models/`、`reports/` 通过 volume 挂载，所以先在宿主机跑一次 `python -m src.train` 和 `python -m src.quantile`。国内网络可用镜像加速：

```bat
set PYTHON_IMAGE=docker.m.daocloud.io/library/python:3.11-slim
set PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
docker-compose up --build -d
```

---

## 数据

- 来源：UCI *Beijing Multi-Site Air Quality Data Set*（PRSA），Kaggle 有同款镜像。
- 覆盖：2013-03-01 至 2017-02-28，小时级，12 个站点，420,768 条站点-小时。
- 字段：PM2.5、PM10、SO2、NO2、CO、O3、温度、气压、露点、降水、风向、风速、站点。
- 站点经纬度在 `aqi-alert/data/reference/stations.csv`，为近似坐标，仅用于地图展示。
- 使用时请引用原始数据来源，并遵守 UCI / Kaggle 页面上的许可。

---

## 已知限制

1. **天气时序**：特征使用“今天的天气”预测明天，严格说是强 nowcast；真实服务应使用明天的天气预报。
2. **测试窗口偏冬季**：2017-01~02 是重污染季，MAE 高于验证集，报告需同时给出两者。
3. **向均值回归**：清洁日高估、重污染日低估；P90/CQR 能提高召回，但 250+ 等级仍未覆盖。
4. **日粒度**：预测次日均值，不覆盖小时级峰值。
5. **站点坐标近似**；按 18/24 小时规则丢弃缺测过多的天。

---

## 文档

- 详细技术说明：见 [`aqi-alert/README.md`](aqi-alert/README.md)。
- `docs/` 目录是选题过程与个人复习笔记，已在 `.gitignore` 中排除，不纳入版本库。

## 许可

代码仅用于课程学习与研究；数据版权归原始发布方所有。
