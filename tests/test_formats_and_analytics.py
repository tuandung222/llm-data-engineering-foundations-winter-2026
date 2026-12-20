"""Tests for Modules 1, 2, and 3: formats, DuckDB analytics, and Polars Lazy transforms."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from course_pipeline.analytics import (
    compute_session_metrics,
    summarize_by_model,
    write_partitioned_logs,
)
from course_pipeline.formats import (
    benchmark_formats,
    convert_jsonl_to_formats,
    stream_jsonl_in_batches,
)
from course_pipeline.sample_data import get_sample_data_dir
from course_pipeline.transform import build_text_cleaning_plan, run_polars_pipeline


def test_convert_and_benchmark_formats(tmp_path: Path) -> None:
    raw_path = get_sample_data_dir() / "raw_corpus.jsonl"
    outputs = convert_jsonl_to_formats(raw_path, tmp_path / "conv")
    assert set(outputs.keys()) == {"jsonl", "csv", "parquet", "arrow"}
    for path in outputs.values():
        assert path.is_file() and path.stat().st_size > 0

    bench = benchmark_formats(raw_path, tmp_path / "bench")
    formats = [row["format"] for row in bench]
    assert formats == ["jsonl", "csv", "parquet_zstd", "arrow_ipc"]
    row_counts = {row["rows"] for row in bench}
    assert len(row_counts) == 1
    assert bench[0]["ratio_vs_jsonl"] == 1.0


def test_stream_jsonl_in_batches() -> None:
    raw_path = get_sample_data_dir() / "raw_corpus.jsonl"
    batches = list(stream_jsonl_in_batches(raw_path, batch_size=25))
    assert len(batches) > 1
    assert all(1 <= len(b) <= 25 for b in batches)
    assert sum(len(b) for b in batches) >= 100

    with pytest.raises(ValueError, match="positive"):
        list(stream_jsonl_in_batches(raw_path, batch_size=0))


def test_duckdb_model_summary_and_session_metrics() -> None:
    logs_path = get_sample_data_dir() / "llm_logs.jsonl"
    summary = summarize_by_model(logs_path)
    assert len(summary) == 3
    assert sum(r["requests"] for r in summary) == 150
    for row in summary:
        assert 0.0 <= row["error_rate_pct"] <= 100.0
        assert row["p95_latency_ms"] >= row["avg_latency_ms"] or row["requests"] < 5
        assert row["total_cost_usd"] > 0

    sessions = compute_session_metrics(logs_path, top_n=7)
    assert len(sessions) == 7
    token_totals = [s["session_tokens"] for s in sessions]
    assert token_totals == sorted(token_totals, reverse=True)
    for sess in sessions:
        assert sess["avg_gap_seconds"] < 3600.0


def test_write_partitioned_logs_hive(tmp_path: Path) -> None:
    logs_path = get_sample_data_dir() / "llm_logs.jsonl"
    part_dir = write_partitioned_logs(logs_path, tmp_path / "logs_part")
    partitions = sorted(p.name for p in part_dir.iterdir() if p.is_dir())
    assert len(partitions) == 7
    assert all(name.startswith("event_date=") for name in partitions)


def test_polars_lazy_pipeline(tmp_path: Path) -> None:
    raw_path = get_sample_data_dir() / "raw_corpus.jsonl"
    lf = build_text_cleaning_plan(raw_path)
    assert isinstance(lf, pl.LazyFrame)

    out_parquet = tmp_path / "cleaned.parquet"
    stats = run_polars_pipeline(raw_path, out_parquet)
    assert out_parquet.is_file()
    assert stats["rows"] >= 100
    assert set(stats["language_counts"].keys()) == {"vi", "en"}
    assert stats["total_tokens"] > 0


def test_session_avg_gap_preserves_same_second_turns(tmp_path: Path) -> None:
    import json

    logs_path = tmp_path / "same_sec.jsonl"
    rows = [
        {
            "event_id": "e1",
            "session_id": "s1",
            "user_id": "u1",
            "timestamp": "2026-12-19T10:00:00Z",
            "model": "gpt-4o-mini",
            "status": "ok",
            "latency_ms": 100.0,
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "cost_usd": 0.001,
        },
        {
            "event_id": "e2",
            "session_id": "s1",
            "user_id": "u1",
            "timestamp": "2026-12-19T10:00:00Z",
            "model": "gpt-4o-mini",
            "status": "ok",
            "latency_ms": 100.0,
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "cost_usd": 0.001,
        },
        {
            "event_id": "e3",
            "session_id": "s1",
            "user_id": "u1",
            "timestamp": "2026-12-19T10:00:10Z",
            "model": "gpt-4o-mini",
            "status": "ok",
            "latency_ms": 100.0,
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "cost_usd": 0.001,
        },
    ]
    logs_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    sessions = compute_session_metrics(logs_path, top_n=1)
    # Turn 1 NULL (ignored), Turn 2 gap=0.0s, Turn 3 gap=10.0s => AVG = 5.0s
    assert sessions[0]["avg_gap_seconds"] == 5.0
