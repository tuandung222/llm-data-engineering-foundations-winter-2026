"""Module 3: Polars Lazy API text preprocessing beyond single-threaded Pandas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

_VI_DIACRITICS_REGEX = (
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
    r"ùúụủũưừứựửữỳýỵỷỹđÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨ"
    r"ÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)


def build_text_cleaning_plan(jsonl_path: Path) -> pl.LazyFrame:
    """Build a lazy Polars plan that normalizes text and computes NLP stats."""
    return (
        pl.scan_ndjson(jsonl_path)
        .with_columns(
            pl.col("text")
            .fill_null("")
            .str.normalize("NFC")
            .str.replace_all(r"\s+", " ")
            .str.strip_chars()
            .alias("text")
        )
        .filter(pl.col("text").str.len_chars() > 0)
        .with_columns(
            pl.col("text").str.len_chars().alias("char_len"),
            pl.col("text").str.split(" ").list.len().alias("word_count"),
        )
        .with_columns(
            (pl.col("word_count") * 1.35).ceil().cast(pl.Int64).alias("token_estimate"),
            pl.when(pl.col("text").str.contains(_VI_DIACRITICS_REGEX))
            .then(pl.lit("vi"))
            .otherwise(pl.lit("en"))
            .alias("language_hint"),
        )
    )


def run_polars_pipeline(jsonl_path: Path, out_parquet: Path) -> dict[str, Any]:
    """Execute the Polars lazy plan, write Parquet output, and return summary statistics."""
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    lf = build_text_cleaning_plan(jsonl_path)
    df = lf.collect()
    df.write_parquet(out_parquet)

    lang_rows = (
        df.group_by("language_hint").agg(pl.len().alias("count")).sort("language_hint").to_dicts()
    )
    return {
        "rows": df.height,
        "avg_char_len": round(float(df["char_len"].mean() or 0.0), 1),
        "avg_tokens": round(float(df["token_estimate"].mean() or 0.0), 1),
        "total_tokens": int(df["token_estimate"].sum()),
        "language_counts": {row["language_hint"]: int(row["count"]) for row in lang_rows},
        "output_parquet": str(out_parquet),
    }
