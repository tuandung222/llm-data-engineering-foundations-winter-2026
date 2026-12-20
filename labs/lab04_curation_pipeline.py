"""Lab 04: End-to-end LLM data curation funnel (quality, dedup, contamination, PII)."""

from __future__ import annotations

import json

from course_pipeline.curation import curate_corpus
from course_pipeline.sample_data import get_sample_data_dir


def _load_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    data_dir = get_sample_data_dir()
    raw_records = _load_jsonl(data_dir / "raw_corpus.jsonl")
    eval_records = _load_jsonl(data_dir / "eval_benchmark.jsonl")
    eval_texts = [f"{r['question']} {r['answer']}" for r in eval_records]

    cleaned, stats = curate_corpus(raw_records, eval_texts)
    print("=== LLM Curation Funnel ===")
    print(f"Input records          : {stats['input_count']}")
    print(f"Quality removed        : {stats['quality_removed']} {stats['quality_reject_reasons']}")
    print(f"Exact dedup removed    : {stats['exact_dup_removed']}")
    print(f"Near dedup removed     : {stats['near_dup_removed']}")
    print(f"Contamination removed  : {stats['contamination_removed']}")
    pii_count = stats["records_with_pii_redacted"]
    pii_types = stats["pii_replacements_by_type"]
    print(f"Records w/ PII masked  : {pii_count} {pii_types}")
    print(f"Output clean records   : {stats['output_count']} ({stats['retention_rate_pct']}%)")

    pii_samples = [r for r in cleaned if r.get("meta_tag") == "pii"]
    if pii_samples:
        print("\n=== Sample PII Redaction Output ===")
        print("BEFORE:", next(r["text"] for r in raw_records if r["id"] == pii_samples[0]["id"]))
        print("AFTER :", pii_samples[0]["text"])


if __name__ == "__main__":
    main()
