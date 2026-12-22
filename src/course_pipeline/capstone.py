"""Module 8: End-to-end Capstone pipeline and automated Vietnamese Data Quality Report."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from course_pipeline.analytics import summarize_by_model, write_partitioned_logs
from course_pipeline.curation import curate_corpus
from course_pipeline.orchestrator import (
    PipelineRunner,
    TaskSpec,
    atomic_write_parquet,
    atomic_write_text,
)
from course_pipeline.rag_ingest import DuckDBVectorStore, HashingEmbedder
from course_pipeline.sample_data import get_project_root, get_sample_data_dir
from course_pipeline.schemas import (
    DatasetManifest,
    compute_file_sha256,
    validate_sft_records,
    write_manifest,
)
from course_pipeline.transform import _VI_DIACRITICS_REGEX

_VI_CHAR_RE = re.compile(_VI_DIACRITICS_REGEX)


def _detect_language(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text)
    return "vi" if _VI_CHAR_RE.search(nfc) else "en"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _render_report_qmd(
    *,
    run_id: str,
    run_date: str,
    curation_stats: dict[str, Any],
    sft_info: dict[str, Any],
    model_summary: list[dict[str, Any]],
    rag_stats: dict[str, Any],
) -> str:
    """Render a Vietnamese Quarto-ready Data Quality Report."""
    reason_rows = "\n".join(
        f"| `{reason}` | {count} |"
        for reason, count in sorted(curation_stats.get("quality_reject_reasons", {}).items())
    )
    if not reason_rows:
        reason_rows = "| *(không có)* | 0 |"

    pii_rows = "\n".join(
        f"| `{pii_type}` | {count} |"
        for pii_type, count in sorted(curation_stats.get("pii_replacements_by_type", {}).items())
    )
    if not pii_rows:
        pii_rows = "| *(không phát hiện)* | 0 |"

    model_rows = "\n".join(
        f"| `{m['model']}` | {m['requests']} | {m['error_rate_pct']}% | "
        f"{m['avg_latency_ms']} ms | {m['p95_latency_ms']} ms | "
        f"{m['total_tokens']:,} | `${m['total_cost_usd']:.4f}` |"
        for m in model_summary
    )

    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    cs = curation_stats
    after_contam = cs["after_contamination_count"]

    return f"""---
title: "Data Quality Report - Capstone Pipeline"
subtitle: "Báo cáo tự động sinh cho lần chạy {run_date}"
---

::: {{.callout-note}}
**Run ID:** `{run_id}` · **Ngày dữ liệu:** `{run_date}` · **Thời điểm sinh:** `{generated_at}`

Báo cáo này được sinh tự động bởi `python -m course_pipeline.capstone`
và xuất bản lên GitHub Pages qua GitHub Actions.
:::

## 1. Phễu làm sạch dữ liệu LLM (Curation Funnel)

| Bước xử lý | Số bản ghi bị loại | Số bản ghi còn lại |
| --- | ---: | ---: |
| Dữ liệu đầu vào (`raw_corpus.jsonl`) | - | {cs["input_count"]} |
| Heuristic Quality Filter | {cs["quality_removed"]} | {cs["after_quality_count"]} |
| Exact Deduplication (SHA-256) | {cs["exact_dup_removed"]} | {cs["after_exact_dedup_count"]} |
| Near-Deduplication (MinHash LSH) | {cs["near_dup_removed"]} | {cs["after_near_dedup_count"]} |
| Contamination Check (`eval_benchmark`) | {cs["contamination_removed"]} | {after_contam} |
| **Đầu ra cuối (SFT-ready)** | - | **{cs["output_count"]} ({cs["retention_rate_pct"]}%)** |

### Chi tiết lý do loại ở Heuristic Filter

| Lý do (`reason`) | Số lượng |
| --- | ---: |
{reason_rows}

### Tổng hợp che giấu PII

Số bản ghi chứa PII đã được che: **{curation_stats["records_with_pii_redacted"]}**

| Loại PII | Số vị trí đã thay thế |
| --- | ---: |
{pii_rows}

## 2. Xác thực Schema & Dấu vân tay Dataset (Manifest)

| Thuộc tính | Giá trị |
| --- | --- |
| Số bản ghi SFT hợp lệ (Pydantic v2) | **{sft_info["valid_count"]}** |
| Số bản ghi bị từ chối | {sft_info["rejected_count"]} |
| Tệp đầu ra | `{sft_info["sft_parquet"]}` |
| Content SHA-256 | `{sft_info["content_sha256"]}` |

## 3. Phân tích LLM Telemetry Logs (DuckDB)

| Model | Requests | Tỷ lệ lỗi | Latency TB | Latency P95 | Tổng tokens | Chi phí (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{model_rows}

## 4. Đồng bộ RAG Knowledge Base (Incremental Sync)

| Chỉ số | Giá trị |
| --- | ---: |
| Tài liệu thêm mới (`added_docs`) | {rag_stats["added_docs"]} |
| Tài liệu cập nhật (`modified_docs`) | {rag_stats["modified_docs"]} |
| Tài liệu đã xóa (`deleted_docs`) | {rag_stats["deleted_docs"]} |
| Tài liệu giữ nguyên (`unchanged_docs`) | {rag_stats["unchanged_docs"]} |
| Chunk mới đã embed (`embedded_chunks`) | {rag_stats["embedded_chunks"]} |
| Tổng số chunk trong index (`total_chunks`) | **{rag_stats["total_chunks"]}** |
"""


def run_capstone_pipeline(
    *,
    run_date: str = "2026-12-19",
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    report_md: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute the full end-to-end capstone DAG and return artifacts metadata."""
    resolved_data = data_dir if data_dir is not None else get_sample_data_dir()
    resolved_out = (
        output_dir if output_dir is not None else get_project_root() / "artifacts" / "capstone"
    )
    resolved_out.mkdir(parents=True, exist_ok=True)
    resolved_report = (
        report_md if report_md is not None else resolved_out / "latest-quality-report.qmd"
    )

    run_id = f"capstone-{run_date}"
    sft_parquet = resolved_out / "sft_dataset.parquet"
    manifest_path = resolved_out / "manifest.json"
    partitioned_logs_dir = resolved_out / "logs_partitioned"
    rag_db_path = resolved_out / "rag_index.duckdb"
    state_dir = resolved_out / ".pipeline_state"

    def task_ingest(ctx: dict[str, Any]) -> dict[str, Any]:
        raw_path = resolved_data / "raw_corpus.jsonl"
        eval_path = resolved_data / "eval_benchmark.jsonl"
        logs_path = resolved_data / "llm_logs.jsonl"
        rag_docs_dir = resolved_data / "rag_docs"
        raw_records = _read_jsonl(raw_path)
        eval_records = _read_jsonl(eval_path)
        eval_texts = [f"{r['question']} {r['answer']}" for r in eval_records]
        ctx["raw_records"] = raw_records
        ctx["eval_texts"] = eval_texts
        ctx["logs_path"] = logs_path
        ctx["rag_docs_dir"] = rag_docs_dir
        return {
            "raw_count": len(raw_records),
            "eval_count": len(eval_records),
            "logs_file": str(logs_path),
            "rag_docs_dir": str(rag_docs_dir),
        }

    def task_curate(ctx: dict[str, Any]) -> dict[str, Any]:
        raw_records = ctx.get("raw_records")
        eval_texts = ctx.get("eval_texts")
        if raw_records is None or eval_texts is None:
            raw_records = _read_jsonl(resolved_data / "raw_corpus.jsonl")
            eval_texts = [
                f"{r['question']} {r['answer']}"
                for r in _read_jsonl(resolved_data / "eval_benchmark.jsonl")
            ]
        curated, stats = curate_corpus(raw_records, eval_texts)
        ctx["curated_records"] = curated
        ctx["curation_stats"] = stats
        atomic_write_text(
            json.dumps(curated, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "curated_intermediate.json",
        )
        atomic_write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "curation_stats.json",
        )
        return {
            "output_count": stats["output_count"],
            "retention_rate_pct": stats["retention_rate_pct"],
        }

    def task_validate_export(ctx: dict[str, Any]) -> dict[str, Any]:
        curated = ctx.get("curated_records")
        stats = ctx.get("curation_stats")
        if curated is None:
            curated = json.loads(
                (resolved_out / "curated_intermediate.json").read_text(encoding="utf-8")
            )
        if stats is None:
            stats = json.loads((resolved_out / "curation_stats.json").read_text(encoding="utf-8"))

        candidates = []
        for rec in curated:
            prompt = str(rec.get("prompt", "")).strip()
            response = str(rec.get("response", "")).strip()
            full_text = f"{prompt}\n{response}".strip()
            lang = _detect_language(full_text)
            token_est = max(1, math.ceil(len(full_text.split()) * 1.35))
            candidates.append(
                {
                    "id": rec["id"],
                    "source": rec.get("source", "unknown"),
                    "language": lang,
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": response},
                    ],
                    "token_estimate": token_est,
                }
            )

        valid_examples, rejected = validate_sft_records(candidates)
        rows = [
            {
                "id": ex.id,
                "source": ex.source,
                "language": ex.language,
                "messages_json": json.dumps(
                    [m.model_dump() for m in ex.messages], ensure_ascii=False
                ),
                "token_estimate": ex.token_estimate,
            }
            for ex in valid_examples
        ]
        df = pl.DataFrame(
            rows,
            schema={
                "id": pl.String,
                "source": pl.String,
                "language": pl.String,
                "messages_json": pl.String,
                "token_estimate": pl.Int64,
            },
        )
        atomic_write_parquet(df, sft_parquet)
        sha256 = compute_file_sha256(sft_parquet)
        manifest = DatasetManifest(
            dataset_name="llm_de_foundations_sft_sample",
            version=f"v{run_date.replace('-', '')}",
            run_date=run_date,
            created_at=datetime.now(UTC).isoformat(),
            row_count=df.height,
            content_sha256=sha256,
            parent_sources=["raw_corpus.jsonl", "eval_benchmark.jsonl"],
            stats=stats,
        )
        write_manifest(manifest, manifest_path)
        sft_info = {
            "valid_count": len(valid_examples),
            "rejected_count": len(rejected),
            "sft_parquet": sft_parquet.name,
            "content_sha256": sha256,
        }
        ctx["sft_info"] = sft_info
        atomic_write_text(
            json.dumps(sft_info, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "sft_info.json",
        )
        return sft_info

    def task_analyze_logs(ctx: dict[str, Any]) -> dict[str, Any]:
        logs_path = ctx.get("logs_path", resolved_data / "llm_logs.jsonl")
        summary = summarize_by_model(logs_path)
        write_partitioned_logs(logs_path, partitioned_logs_dir)
        ctx["model_summary"] = summary
        atomic_write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "model_summary.json",
        )
        return {"models_analyzed": len(summary)}

    def task_sync_rag(ctx: dict[str, Any]) -> dict[str, Any]:
        store = DuckDBVectorStore(rag_db_path)
        embedder = HashingEmbedder(dim=64)
        rag_docs_dir = ctx.get("rag_docs_dir", resolved_data / "rag_docs")
        rag_stats_obj = store.sync_directory(rag_docs_dir, embedder)
        rag_stats = {
            "added_docs": rag_stats_obj.added_docs,
            "modified_docs": rag_stats_obj.modified_docs,
            "deleted_docs": rag_stats_obj.deleted_docs,
            "unchanged_docs": rag_stats_obj.unchanged_docs,
            "embedded_chunks": rag_stats_obj.embedded_chunks,
            "deleted_chunks": rag_stats_obj.deleted_chunks,
            "total_chunks": rag_stats_obj.total_chunks,
        }
        ctx["rag_stats"] = rag_stats
        atomic_write_text(
            json.dumps(rag_stats, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "rag_stats.json",
        )
        return rag_stats

    def task_generate_report(ctx: dict[str, Any]) -> dict[str, Any]:
        curation_stats = ctx.get("curation_stats") or json.loads(
            (resolved_out / "curation_stats.json").read_text(encoding="utf-8")
        )
        sft_info = ctx.get("sft_info") or json.loads(
            (resolved_out / "sft_info.json").read_text(encoding="utf-8")
        )
        model_summary = ctx.get("model_summary") or json.loads(
            (resolved_out / "model_summary.json").read_text(encoding="utf-8")
        )
        rag_stats = ctx.get("rag_stats") or json.loads(
            (resolved_out / "rag_stats.json").read_text(encoding="utf-8")
        )
        qmd_content = _render_report_qmd(
            run_id=run_id,
            run_date=run_date,
            curation_stats=curation_stats,
            sft_info=sft_info,
            model_summary=model_summary,
            rag_stats=rag_stats,
        )
        atomic_write_text(qmd_content, resolved_report)
        return {"report_path": str(resolved_report)}

    tasks = [
        TaskSpec(name="ingest", fn=task_ingest, retries=1),
        TaskSpec(name="curate", fn=task_curate, deps=("ingest",), retries=1),
        TaskSpec(
            name="validate_and_export_sft", fn=task_validate_export, deps=("curate",), retries=1
        ),
        TaskSpec(name="analyze_logs", fn=task_analyze_logs, deps=("ingest",), retries=1),
        TaskSpec(name="sync_rag", fn=task_sync_rag, deps=("ingest",), retries=1),
        TaskSpec(
            name="generate_report",
            fn=task_generate_report,
            deps=("validate_and_export_sft", "analyze_logs", "sync_rag"),
            retries=1,
        ),
    ]

    runner = PipelineRunner(state_dir=state_dir)
    task_results = runner.run(tasks, run_id=run_id, force=force)
    return {
        "run_id": run_id,
        "output_dir": str(resolved_out),
        "sft_parquet": str(sft_parquet),
        "manifest_json": str(manifest_path),
        "rag_db": str(rag_db_path),
        "report_md": str(resolved_report),
        "tasks": task_results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end DE for NLP/LLM Capstone pipeline.")
    parser.add_argument("--run-date", default="2026-12-19", help="Logical run date (YYYY-MM-DD).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_project_root() / "artifacts" / "capstone",
        help="Directory for pipeline outputs and checkpoints.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=get_project_root() / "reports" / "latest-quality-report.qmd",
        help="Output path for the generated Quarto/Markdown report.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run all tasks even if completed checkpoints already exist.",
    )
    args = parser.parse_args(argv)
    result = run_capstone_pipeline(
        run_date=args.run_date,
        output_dir=args.output_dir,
        report_md=args.report_md,
        force=args.force,
    )
    print(f"[capstone] Completed {result['run_id']}")
    print(f"  SFT Parquet : {result['sft_parquet']}")
    print(f"  Manifest    : {result['manifest_json']}")
    print(f"  RAG DuckDB  : {result['rag_db']}")
    print(f"  Report QMD  : {result['report_md']}")


if __name__ == "__main__":
    main()
