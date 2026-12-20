"""Tests for Module 4: quality filtering, dedup, PII redaction, and contamination check."""

from __future__ import annotations

import json

from course_pipeline.curation import (
    QualityConfig,
    check_quality,
    curate_corpus,
    exact_deduplicate,
    filter_contaminated,
    near_deduplicate_minhash,
    redact_pii,
)
from course_pipeline.sample_data import get_sample_data_dir


def test_check_quality_reasons() -> None:
    cfg = QualityConfig()
    assert check_quality("ok", cfg) == (False, "too_short")
    assert check_quality("a b c d e", cfg)[0] is False
    assert check_quality("!!! @@@ ### $$$ %%% ^^^ &&& *** ((()))", cfg) == (
        False,
        "high_symbol_ratio",
    )
    spam = "buy now please\nbuy now please\nbuy now please\nbuy now please"
    assert check_quality(spam, cfg) == (False, "repetitive_lines")
    valid = "Đây là một câu hỏi mẫu đủ dài và rõ ràng cho bài thực hành xử lý dữ liệu LLM."
    assert check_quality(valid, cfg) == (True, "ok")


def test_redact_pii_all_types() -> None:
    text = (
        "Email user42@example.com, phone 0912345678, "
        "key sk-demo1234567890abcdef, CCCD 079123456789."
    )
    redacted, counts = redact_pii(text)
    assert "user42@example.com" not in redacted
    assert "0912345678" not in redacted
    assert "sk-demo1234567890abcdef" not in redacted
    assert "079123456789" not in redacted
    assert "[EMAIL]" in redacted
    assert "[PHONE]" in redacted
    assert "[API_KEY]" in redacted
    assert "[ID_NUMBER]" in redacted
    assert counts == {"email": 1, "api_key": 1, "id_number": 1, "phone": 1}


def test_exact_and_near_dedup() -> None:
    records = [
        {
            "id": "1",
            "text": (
                "Parquet columnar compression reduces disk footprint dramatically "
                "for LLM training logs."
            ),
        },
        {
            "id": "2",
            "text": (
                "  parquet columnar compression reduces disk footprint dramatically "
                "for llm training logs. "
            ),
        },
        {
            "id": "3",
            "text": (
                "Parquet columnar compression reduces disk footprint dramatically "
                "for LLM training datasets."
            ),
        },
        {
            "id": "4",
            "text": (
                "DuckDB executes analytical SQL window functions directly over local Parquet files."
            ),
        },
    ]
    after_exact, exact_removed = exact_deduplicate(records)
    assert exact_removed == 1
    assert len(after_exact) == 3

    after_near, near_removed = near_deduplicate_minhash(after_exact, threshold=0.6, num_perm=64)
    assert near_removed == 1
    assert len(after_near) == 2


def test_filter_contaminated() -> None:
    eval_texts = ["What is the primary benefit of Apache Parquet columnar compression?"]
    records = [
        {"id": "clean", "text": "DuckDB supports fast local aggregations and window functions."},
        {
            "id": "leaked",
            "text": (
                "Blog note: What is the primary benefit of Apache Parquet columnar compression?"
            ),
        },
    ]
    clean, removed = filter_contaminated(records, eval_texts, ngram_size=5)
    assert removed == 1
    assert [r["id"] for r in clean] == ["clean"]


def test_full_curation_funnel_invariants() -> None:
    data_dir = get_sample_data_dir()
    raw = [
        json.loads(line)
        for line in (data_dir / "raw_corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_rows = [
        json.loads(line)
        for line in (data_dir / "eval_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_texts = [f"{r['question']} {r['answer']}" for r in eval_rows]

    cleaned, stats = curate_corpus(raw, eval_texts)
    assert stats["input_count"] == len(raw)
    assert stats["output_count"] == len(cleaned)
    assert stats["quality_removed"] >= 10
    assert stats["exact_dup_removed"] >= 8
    assert stats["near_dup_removed"] >= 5
    assert stats["contamination_removed"] >= 5
    assert stats["records_with_pii_redacted"] >= 6
    assert stats["output_count"] < stats["input_count"]
    for rec in cleaned:
        assert "user42@example.com" not in rec["text"]
        assert "sk-demo1234567890abcdef" not in rec["text"]


def test_vietnamese_nfd_handled_cleanly() -> None:
    import unicodedata

    nfc_text = "Hệ thống xử lý tiếng Việt rất hiệu quả nhờ chuẩn hóa dữ liệu và kiểm thử tự động!"
    nfd_text = unicodedata.normalize("NFD", nfc_text)
    assert nfd_text != nfc_text

    assert check_quality(nfd_text) == (True, "ok")
    unique, exact_removed = exact_deduplicate([{"text": nfc_text}, {"text": nfd_text}])
    assert exact_removed == 1 and len(unique) == 1

    clean, contam_removed = filter_contaminated([{"text": nfd_text}], [nfc_text], ngram_size=5)
    assert contam_removed == 1 and clean == []
