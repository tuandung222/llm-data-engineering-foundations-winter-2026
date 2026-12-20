"""Lab 01: Benchmark CSV vs JSONL vs Parquet (Zstd) vs Arrow IPC and streaming reads."""

from __future__ import annotations

import tempfile
from pathlib import Path

from course_pipeline.formats import benchmark_formats, stream_jsonl_in_batches
from course_pipeline.sample_data import get_sample_data_dir


def main() -> None:
    sample_file = get_sample_data_dir() / "raw_corpus.jsonl"
    print(f"Benchmarking storage formats on: {sample_file.name}\n")

    with tempfile.TemporaryDirectory() as tmp:
        rows = benchmark_formats(sample_file, Path(tmp))

    header = (
        f"{'Format':<14} {'Rows':>6} {'Size (KB)':>10} {'Ratio':>8} {'Write ms':>10} {'Read ms':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['format']:<14} {row['rows']:>6} {row['size_kb']:>10.2f} "
            f"{row['ratio_vs_jsonl']:>8.3f} {row['write_ms']:>10.2f} {row['read_ms']:>9.2f}"
        )

    batch_sizes = [len(batch) for batch in stream_jsonl_in_batches(sample_file, batch_size=32)]
    print(f"\nStreaming batches (batch_size=32): {batch_sizes} (total={sum(batch_sizes)} rows)")


if __name__ == "__main__":
    main()
