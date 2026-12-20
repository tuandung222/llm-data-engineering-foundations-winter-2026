"""Lab 02: DuckDB SQL analytics & session window functions on LLM telemetry logs."""

from __future__ import annotations

import tempfile
from pathlib import Path

from course_pipeline.analytics import (
    compute_session_metrics,
    summarize_by_model,
    write_partitioned_logs,
)
from course_pipeline.sample_data import get_sample_data_dir


def main() -> None:
    logs_path = get_sample_data_dir() / "llm_logs.jsonl"
    print("=== Model Summary (DuckDB) ===")
    for row in summarize_by_model(logs_path):
        print(
            f"- {row['model']:<18} reqs={row['requests']:>3} "
            f"err={row['error_rate_pct']:>5.2f}% "
            f"avg={row['avg_latency_ms']:>6.1f}ms p95={row['p95_latency_ms']:>6.1f}ms "
            f"tokens={row['total_tokens']:>6} cost=${row['total_cost_usd']:.4f}"
        )

    print("\n=== Top 5 Sessions by Cumulative Tokens (Window Functions) ===")
    for sess in compute_session_metrics(logs_path, top_n=5):
        print(
            f"- {sess['session_id']} ({sess['user_id']}) "
            f"turns={sess['turns']} tokens={sess['session_tokens']} "
            f"avg_gap={sess['avg_gap_seconds']}s cost=${sess['session_cost_usd']:.5f}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        part_dir = write_partitioned_logs(logs_path, Path(tmp) / "logs_parquet")
        partitions = sorted(p.name for p in part_dir.iterdir() if p.is_dir())
        print(f"\nHive partitions created ({len(partitions)}): {partitions}")


if __name__ == "__main__":
    main()
