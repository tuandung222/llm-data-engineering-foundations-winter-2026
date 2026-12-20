"""End-to-end tests for Module 8 Capstone pipeline and idempotent re-execution."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import yaml

from course_pipeline.capstone import run_capstone_pipeline
from course_pipeline.sample_data import get_sample_data_dir
from course_pipeline.schemas import compute_file_sha256


def test_capstone_end_to_end_and_idempotent_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "capstone"
    report_path = tmp_path / "reports" / "latest-quality-report.qmd"

    res1 = run_capstone_pipeline(
        run_date="2026-12-19",
        data_dir=get_sample_data_dir(),
        output_dir=out_dir,
        report_md=report_path,
        force=True,
    )

    sft_path = Path(res1["sft_parquet"])
    manifest_path = Path(res1["manifest_json"])
    rag_db = Path(res1["rag_db"])
    assert sft_path.is_file()
    assert manifest_path.is_file()
    assert rag_db.is_file()
    assert report_path.is_file()

    df = pl.read_parquet(sft_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["row_count"] == df.height
    assert manifest["content_sha256"] == compute_file_sha256(sft_path)

    # Validate YAML frontmatter of generated Quarto report
    report_text = report_path.read_text(encoding="utf-8")
    assert report_text.startswith("---\n")
    parts = report_text.split("---", 2)
    frontmatter = yaml.safe_load(parts[1])
    assert "title" in frontmatter

    # Second run with same run_date and force=False skips all completed tasks
    res2 = run_capstone_pipeline(
        run_date="2026-12-19",
        data_dir=get_sample_data_dir(),
        output_dir=out_dir,
        report_md=report_path,
        force=False,
    )
    assert all(task_info["skipped"] is True for task_info in res2["tasks"].values())
