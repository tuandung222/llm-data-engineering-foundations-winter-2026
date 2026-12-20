"""Tests for Modules 5 and 6: Pydantic schemas, manifests, DAG orchestration, atomic writes."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from course_pipeline.orchestrator import (
    PipelineRunner,
    TaskSpec,
    atomic_write_parquet,
    atomic_write_text,
)
from course_pipeline.schemas import (
    DatasetManifest,
    compute_file_sha256,
    validate_sft_records,
    write_manifest,
)


def test_validate_sft_records_and_manifest(tmp_path: Path) -> None:
    candidates = [
        {
            "id": "ok_1",
            "source": "docs_en",
            "language": "en",
            "messages": [
                {"role": "user", "content": "Explain Parquet."},
                {"role": "assistant", "content": "Columnar storage format."},
            ],
            "token_estimate": 15,
        },
        {
            "id": "bad_whitespace",
            "source": "web",
            "language": "vi",
            "messages": [
                {"role": "user", "content": "   "},
                {"role": "assistant", "content": "Answer"},
            ],
            "token_estimate": 5,
        },
        {
            "id": "bad_missing_assistant",
            "source": "web",
            "language": "en",
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "user", "content": "Q2"},
            ],
            "token_estimate": 5,
        },
    ]
    valid, rejected = validate_sft_records(candidates)
    assert [v.id for v in valid] == ["ok_1"]
    assert {r["id"] for r in rejected} == {"bad_whitespace", "bad_missing_assistant"}

    data_file = tmp_path / "data.bin"
    data_file.write_bytes(b"hello-world")
    sha = compute_file_sha256(data_file)
    assert len(sha) == 64

    manifest = DatasetManifest(
        dataset_name="unit_test_sft",
        version="v1",
        run_date="2026-12-19",
        created_at="2026-12-19T00:00:00Z",
        row_count=1,
        content_sha256=sha,
        parent_sources=["raw.jsonl"],
    )
    out = write_manifest(manifest, tmp_path / "manifest.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["content_sha256"] == sha


def test_atomic_writes(tmp_path: Path) -> None:
    text_dest = tmp_path / "nested" / "out.txt"
    atomic_write_text("first version", text_dest)
    atomic_write_text("second version", text_dest)
    assert text_dest.read_text(encoding="utf-8") == "second version"
    assert not list(text_dest.parent.glob("*.tmp"))

    pq_dest = tmp_path / "nested" / "out.parquet"
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    atomic_write_parquet(df, pq_dest)
    assert pl.read_parquet(pq_dest).height == 3
    assert not list(pq_dest.parent.glob("*.tmp"))


def test_pipeline_runner_cycle_and_missing_dep(tmp_path: Path) -> None:
    runner = PipelineRunner(tmp_path / "state")
    cycle_tasks = [
        TaskSpec(name="a", fn=lambda _ctx: {}, deps=("b",)),
        TaskSpec(name="b", fn=lambda _ctx: {}, deps=("a",)),
    ]
    with pytest.raises(ValueError, match="Cycle detected"):
        runner.run(cycle_tasks, run_id="cycle")

    missing_dep_tasks = [
        TaskSpec(name="a", fn=lambda _ctx: {}, deps=("ghost",)),
    ]
    with pytest.raises(ValueError, match="unknown task"):
        runner.run(missing_dep_tasks, run_id="missing")


def test_pipeline_runner_retry_and_checkpoint_resume(tmp_path: Path) -> None:
    calls = {"extract": 0, "transform": 0}

    def extract(ctx: dict) -> dict:
        calls["extract"] += 1
        ctx["n"] = 10
        return {"n": 10}

    def transform(ctx: dict) -> dict:
        calls["transform"] += 1
        if calls["transform"] == 1:
            raise RuntimeError("transient error")
        return {"doubled": ctx.get("n", 0) * 2}

    tasks = [
        TaskSpec(name="extract", fn=extract, retries=0),
        TaskSpec(name="transform", fn=transform, deps=("extract",), retries=1),
    ]
    runner = PipelineRunner(tmp_path / "state")

    first = runner.run(tasks, run_id="run-1")
    assert first["extract"]["status"] == "completed"
    assert first["transform"]["attempts"] == 2
    assert first["transform"]["skipped"] is False

    # Re-run with same run_id should skip both completed tasks
    second = runner.run(tasks, run_id="run-1")
    assert second["extract"]["skipped"] is True
    assert second["transform"]["skipped"] is True
    assert calls == {"extract": 1, "transform": 2}
