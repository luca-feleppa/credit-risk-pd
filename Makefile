.PHONY: all data eda features train evaluate freeze final report test lint

all: data eda features train evaluate report

data:
	uv run python -m pd_model.data

eda:
	uv run python -m pd_model.eda

features:
	uv run python -m pd_model.features

train:
	uv run python -m pd_model.benchmark
	uv run python -m pd_model.scorecard
	uv run python -m pd_model.gbm
	uv run python -m pd_model.sensitivity

evaluate:
	uv run python -m pd_model.evaluate

# Before milestone 5: SHA-256 of models and features (written once).
freeze:
	uv run python -m pd_model.freeze

# Test set: run once, at milestone 5 only (refuses to run twice or on changed models).
final:
	uv run python -m pd_model.evaluate --final
	uv run python -m pd_model.report

report:
	uv run python -m pd_model.explain
	uv run python -m pd_model.report

test:
	uv run pytest

lint:
	uv run ruff check .
