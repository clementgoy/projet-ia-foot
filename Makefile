PY=python

.PHONY: help
help:
	@echo "Targets: setup, lint, test, data, features, train, predict, notebook"

setup:
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -e .[dev]
	pre-commit install

lint:
	ruff check --fix .
	isort . && black .

test:
	pytest -q

data:
	$(PY) -m src.projet_ia.data.make_dataset

features:
	$(PY) -m src.projet_ia.features.build_features

train:
	$(PY) -m src.projet_ia.models.train

predict:
	$(PY) -m src.projet_ia.models.predict

notebook:
	jupyter lab
