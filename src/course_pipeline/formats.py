"""Module 1: Storage formats benchmark (CSV, JSONL, Parquet, Arrow IPC) and streaming."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.ipc as pa_ipc
import pyarrow.json as pa_json
import pyarrow.parquet as pa_parquet


def convert_jsonl_to_formats(jsonl_path: Path, out_dir: Path) -> dict[str, Path]:
    """Convert a JSONL dataset into CSV, JSONL copy, Parquet (Zstd), and Arrow IPC."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa_json.read_json(jsonl_path)

    jsonl_out = out_dir / "dataset.jsonl"
    jsonl_out.write_bytes(jsonl_path.read_bytes())

    csv_out = out_dir / "dataset.csv"
    pa_csv.write_csv(table, csv_out)

    parquet_out = out_dir / "dataset.parquet"
    pa_parquet.write_table(table, parquet_out, compression="zstd")

    arrow_out = out_dir / "dataset.arrow"
    with pa_ipc.new_file(arrow_out, table.schema) as writer:
        writer.write_table(table)

    return {
        "jsonl": jsonl_out,
        "csv": csv_out,
        "parquet": parquet_out,
        "arrow": arrow_out,
    }


def benchmark_formats(jsonl_path: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Measure file size, write latency, read latency, and ratio vs JSONL for 4 formats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa_json.read_json(jsonl_path)

    def _write_jsonl(path: Path) -> None:
        lines = [json.dumps(row, ensure_ascii=False) for row in table.to_pylist()]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _read_jsonl(path: Path) -> pa.Table:
        return pa_json.read_json(path)

    def _write_csv(path: Path) -> None:
        pa_csv.write_csv(table, path)

    def _read_csv(path: Path) -> pa.Table:
        return pa_csv.read_csv(path)

    def _write_parquet(path: Path) -> None:
        pa_parquet.write_table(table, path, compression="zstd")

    def _read_parquet(path: Path) -> pa.Table:
        return pa_parquet.read_table(path)

    def _write_arrow(path: Path) -> None:
        with pa_ipc.new_file(path, table.schema) as writer:
            writer.write_table(table)

    def _read_arrow(path: Path) -> pa.Table:
        with pa.memory_map(str(path), "r") as source, pa_ipc.open_file(source) as reader:
            return reader.read_all()

    specs = [
        ("jsonl", out_dir / "bench.jsonl", _write_jsonl, _read_jsonl),
        ("csv", out_dir / "bench.csv", _write_csv, _read_csv),
        ("parquet_zstd", out_dir / "bench.parquet", _write_parquet, _read_parquet),
        ("arrow_ipc", out_dir / "bench.arrow", _write_arrow, _read_arrow),
    ]

    results: list[dict[str, Any]] = []
    jsonl_size_bytes = 0
    repeats = 5

    for fmt_name, path, write_fn, read_fn in specs:
        # Warmup iteration before measuring median latency across repeats
        write_fn(path)
        _ = read_fn(path)

        write_samples: list[float] = []
        read_samples: list[float] = []
        loaded: pa.Table | None = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            write_fn(path)
            write_samples.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            loaded = read_fn(path)
            read_samples.append((time.perf_counter() - t1) * 1000.0)

        size_bytes = path.stat().st_size
        if fmt_name == "jsonl":
            jsonl_size_bytes = size_bytes

        ratio = round(size_bytes / jsonl_size_bytes, 3) if jsonl_size_bytes else 1.0
        results.append(
            {
                "format": fmt_name,
                "rows": loaded.num_rows if loaded is not None else 0,
                "size_kb": round(size_bytes / 1024.0, 2),
                "ratio_vs_jsonl": ratio,
                "write_ms": round(statistics.median(write_samples), 2),
                "read_ms": round(statistics.median(read_samples), 2),
            }
        )

    return results


def stream_jsonl_in_batches(
    jsonl_path: Path, batch_size: int = 32
) -> Iterator[list[dict[str, Any]]]:
    """Yield fixed-size JSONL batches so peak RAM stays proportional to ``batch_size``."""
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    batch: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            batch.append(json.loads(stripped))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch
