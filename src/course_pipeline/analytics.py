"""Module 2: DuckDB SQL analytics over LLM telemetry logs and Hive partitioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb


def _read_expr(logs_path: Path) -> str:
    """Return the appropriate DuckDB table reader expression for JSONL or Parquet."""
    escaped = str(logs_path).replace("'", "''")
    if logs_path.suffix.lower() == ".parquet":
        return f"read_parquet('{escaped}')"
    return f"read_json_auto('{escaped}')"


def summarize_by_model(logs_path: Path) -> list[dict[str, Any]]:
    """Aggregate request count, error rate, avg/p95 latency, tokens, and cost per model."""
    source_expr = _read_expr(logs_path)
    query = f"""
        SELECT
            model,
            COUNT(*) AS requests,
            ROUND(100.0 * SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) / COUNT(*), 2)
                AS error_rate_pct,
            ROUND(AVG(latency_ms), 1) AS avg_latency_ms,
            ROUND(quantile_cont(latency_ms, 0.95), 1) AS p95_latency_ms,
            SUM(prompt_tokens + completion_tokens) AS total_tokens,
            ROUND(SUM(cost_usd), 4) AS total_cost_usd
        FROM {source_expr}
        GROUP BY model
        ORDER BY total_cost_usd DESC, requests DESC
    """
    with duckdb.connect(database=":memory:") as conn:
        rel = conn.execute(query)
        cols = [desc[0] for desc in rel.description]
        return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]


def compute_session_metrics(logs_path: Path, top_n: int = 10) -> list[dict[str, Any]]:
    """Compute per-session turn order, cumulative tokens, and turn gaps via window functions."""
    source_expr = _read_expr(logs_path)
    query = f"""
        WITH ordered_turns AS (
            SELECT
                session_id,
                user_id,
                CAST(timestamp AS TIMESTAMPTZ) AS ts,
                prompt_tokens + completion_tokens AS total_tokens,
                cost_usd,
                ROW_NUMBER() OVER (
                    PARTITION BY session_id
                    ORDER BY CAST(timestamp AS TIMESTAMPTZ), event_id
                ) AS turn_number,
                SUM(prompt_tokens + completion_tokens) OVER (
                    PARTITION BY session_id
                    ORDER BY CAST(timestamp AS TIMESTAMPTZ), event_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS cumulative_tokens,
                LAG(CAST(timestamp AS TIMESTAMPTZ)) OVER (
                    PARTITION BY session_id
                    ORDER BY CAST(timestamp AS TIMESTAMPTZ), event_id
                ) AS prev_ts
            FROM {source_expr}
        ),
        turn_gaps AS (
            SELECT
                *,
                COALESCE(EPOCH(ts - prev_ts), 0.0) AS gap_seconds
            FROM ordered_turns
        )
        SELECT
            session_id,
            ANY_VALUE(user_id) AS user_id,
            COUNT(*) AS turns,
            MAX(cumulative_tokens) AS session_tokens,
            ROUND(AVG(NULLIF(gap_seconds, 0.0)), 1) AS avg_gap_seconds,
            ROUND(SUM(cost_usd), 5) AS session_cost_usd
        FROM turn_gaps
        GROUP BY session_id
        ORDER BY session_tokens DESC, turns DESC
        LIMIT {int(top_n)}
    """
    with duckdb.connect(database=":memory:") as conn:
        rel = conn.execute(query)
        cols = [desc[0] for desc in rel.description]
        return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]


def write_partitioned_logs(logs_path: Path, output_dir: Path) -> Path:
    """Export LLM logs to Hive-partitioned Parquet directory keyed by ``event_date``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    source_expr = _read_expr(logs_path)
    escaped_out = str(output_dir).replace("'", "''")
    query = f"""
        COPY (
            SELECT * FROM {source_expr}
        ) TO '{escaped_out}'
        (FORMAT PARQUET, PARTITION_BY (event_date), OVERWRITE_OR_IGNORE 1)
    """
    with duckdb.connect(database=":memory:") as conn:
        conn.execute(query)
    return output_dir
