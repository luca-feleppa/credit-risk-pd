.PHONY: all data eda features train evaluate freeze final report test lint macro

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
	$(MAKE) report

# Figures and tables. After `make final` they cover the test set (m5_*, m6_* files);
# SHAP runs on test loans only once the single test evaluation has been done.
FINAL_DONE := $(wildcard data/models/final_evaluation_done.json)
report:
	uv run python -m pd_model.report
	uv run python -m pd_model.explain $(if $(FINAL_DONE),--final,)

# Part 2: real-time macro data (needs FRED_API_KEY in the environment; cached in data/external).
macro:
	uv run python -m pd_model.macro

test:
	uv run pytest

lint:
	uv run ruff check .
