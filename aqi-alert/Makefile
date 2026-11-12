PY ?= python

.PHONY: all data panel train ablation errors quantile figures dashboard api test clean

all: data panel train ablation errors quantile figures

data:
	$(PY) -m src.download

panel:
	$(PY) -m src.build_panel

train:
	$(PY) -m src.train

ablation:
	$(PY) -m src.ablation

errors:
	$(PY) -m src.error_analysis

quantile:
	$(PY) -m src.quantile

figures:
	$(PY) -m src.figures

dashboard:
	streamlit run dashboard/app.py

api:
	uvicorn api.main:app --reload

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/raw/* data/processed/* models/* reports/*.csv reports/figures/*
