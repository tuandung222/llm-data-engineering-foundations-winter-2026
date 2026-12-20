.PHONY: setup generate-data capstone labs lint test render clean

PYTHON := uv run python

setup:
	uv sync

generate-data:
	$(PYTHON) -m course_pipeline.sample_data

capstone:
	$(PYTHON) -m course_pipeline.capstone \
		--run-date 2026-12-19 \
		--output-dir artifacts/capstone \
		--report-md reports/latest-quality-report.qmd \
		--force

labs:
	$(PYTHON) labs/lab01_formats_benchmark.py
	$(PYTHON) labs/lab02_duckdb_llm_logs.py
	$(PYTHON) labs/lab04_curation_pipeline.py
	$(PYTHON) labs/lab07_rag_incremental_sync.py

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	MPLBACKEND=Agg uv run pytest -v

render:
	QUARTO_PYTHON=.venv/bin/python quarto render

clean:
	rm -rf artifacts _site .quarto .pytest_cache .ruff_cache
