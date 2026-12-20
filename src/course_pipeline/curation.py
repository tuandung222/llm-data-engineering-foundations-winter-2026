"""Module 4: LLM data curation (quality filters, dedup, PII redaction, contamination check)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

from datasketch import MinHash, MinHashLSH

_WHITESPACE_RE = re.compile(r"\s+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_ID_NUMBER_RE = re.compile(r"\b\d{12}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)(?:3|5|7|8|9)\d{8}(?!\d)")


@dataclass(frozen=True)
class QualityConfig:
    """Heuristic quality thresholds for corpus filtering."""

    min_chars: int = 30
    max_chars: int = 4000
    min_words: int = 6
    max_symbol_ratio: float = 0.35
    max_duplicate_line_ratio: float = 0.4


def _normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", nfc.strip().lower())


def check_quality(text: str, config: QualityConfig | None = None) -> tuple[bool, str]:
    """Apply heuristic quality rules and return ``(passed, reason)``."""
    cfg = config if config is not None else QualityConfig()
    stripped = unicodedata.normalize("NFC", text).strip()
    if len(stripped) < cfg.min_chars:
        return False, "too_short"
    if len(stripped) > cfg.max_chars:
        return False, "too_long"

    words = stripped.split()
    if len(words) < cfg.min_words:
        return False, "too_few_words"

    non_ws = [ch for ch in stripped if not ch.isspace()]
    if non_ws:
        symbol_count = sum(1 for ch in non_ws if not ch.isalnum())
        if symbol_count / len(non_ws) > cfg.max_symbol_ratio:
            return False, "high_symbol_ratio"

    lines = [line.strip().lower() for line in stripped.splitlines() if line.strip()]
    if len(lines) >= 3:
        counts = Counter(lines)
        duplicate_lines = sum(cnt - 1 for cnt in counts.values() if cnt > 1)
        if duplicate_lines / len(lines) > cfg.max_duplicate_line_ratio:
            return False, "repetitive_lines"

    return True, "ok"


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact synthetic PII tokens (email, API key, 12-digit ID, VN phone) from text."""
    counts: dict[str, int] = {}

    patterns: list[tuple[str, re.Pattern[str], str]] = [
        ("email", _EMAIL_RE, "[EMAIL]"),
        ("api_key", _API_KEY_RE, "[API_KEY]"),
        ("id_number", _ID_NUMBER_RE, "[ID_NUMBER]"),
        ("phone", _PHONE_RE, "[PHONE]"),
    ]
    redacted = text
    for label, pattern, replacement in patterns:
        redacted, num_subs = pattern.subn(replacement, redacted)
        if num_subs:
            counts[label] = counts.get(label, 0) + num_subs
    return redacted, counts


def exact_deduplicate(
    records: list[dict[str, Any]],
    text_key: str = "text",
) -> tuple[list[dict[str, Any]], int]:
    """Remove exact duplicates using SHA-256 over normalized text."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    removed = 0

    for record in records:
        norm = _normalize_text(str(record.get(text_key, "")))
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in seen:
            removed += 1
            continue
        seen.add(digest)
        unique.append(record)

    return unique, removed


def _text_shingles(text: str) -> set[str]:
    norm = _normalize_text(text)
    words = norm.split()
    if len(words) >= 3:
        return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}
    if len(norm) >= 4:
        return {norm[i : i + 4] for i in range(len(norm) - 3)}
    return {norm} if norm else set()


def near_deduplicate_minhash(
    records: list[dict[str, Any]],
    text_key: str = "text",
    threshold: float = 0.7,
    num_perm: int = 64,
) -> tuple[list[dict[str, Any]], int]:
    """Remove near-duplicate records deterministically using MinHash + LSH."""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept: list[dict[str, Any]] = []
    removed = 0

    for idx, record in enumerate(records):
        shingles = _text_shingles(str(record.get(text_key, "")))
        mh = MinHash(num_perm=num_perm)
        # Determinism comes from MinHash's default seed=1 and sha1 hash (min is commutative).
        for shingle in shingles:
            mh.update(shingle.encode("utf-8"))

        if lsh.query(mh):
            removed += 1
            continue
        lsh.insert(f"r_{idx}", mh)
        kept.append(record)

    return kept, removed


def _word_ngrams(text: str, n: int) -> set[str]:
    words = re.findall(r"\w+", _normalize_text(text))
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def filter_contaminated(
    records: list[dict[str, Any]],
    eval_texts: list[str],
    text_key: str = "text",
    ngram_size: int = 5,
) -> tuple[list[dict[str, Any]], int]:
    """Remove records that overlap with evaluation benchmark texts via word n-grams."""
    eval_ngrams: set[str] = set()
    short_eval_norms: list[str] = []

    for eval_text in eval_texts:
        norm = _normalize_text(eval_text)
        ngrams = _word_ngrams(norm, ngram_size)
        if ngrams:
            eval_ngrams.update(ngrams)
        elif norm:
            short_eval_norms.append(norm)

    clean: list[dict[str, Any]] = []
    removed = 0

    for record in records:
        text = str(record.get(text_key, ""))
        norm = _normalize_text(text)
        rec_ngrams = _word_ngrams(norm, ngram_size)
        is_hit = bool(rec_ngrams & eval_ngrams) or any(s in norm for s in short_eval_norms)
        if is_hit:
            removed += 1
            continue
        clean.append(record)

    return clean, removed


def curate_corpus(
    records: list[dict[str, Any]],
    eval_texts: list[str],
    config: QualityConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the ordered LLM curation funnel and return cleaned rows plus funnel metrics.

    Note: ``pii_replacements_by_type`` and ``records_with_pii_redacted`` count matches in
    ``record["text"]`` (avoiding double-counting mirrored content), while ``prompt`` and
    ``response`` fields are also redacted in place.
    """
    cfg = config if config is not None else QualityConfig()
    quality_passed: list[dict[str, Any]] = []
    quality_reject_reasons: Counter[str] = Counter()

    for record in records:
        passed, reason = check_quality(str(record.get("text", "")), cfg)
        if passed:
            quality_passed.append(record)
        else:
            quality_reject_reasons[reason] += 1

    after_exact, exact_removed = exact_deduplicate(quality_passed, text_key="text")
    after_near, near_removed = near_deduplicate_minhash(
        after_exact, text_key="text", threshold=0.7, num_perm=64
    )
    after_contam, contam_removed = filter_contaminated(
        after_near, eval_texts, text_key="text", ngram_size=5
    )

    pii_totals: Counter[str] = Counter()
    records_with_pii = 0
    final_records: list[dict[str, Any]] = []

    for record in after_contam:
        updated = dict(record)
        text_redacted, text_counts = redact_pii(str(record.get("text", "")))
        prompt_redacted, _ = redact_pii(str(record.get("prompt", "")))
        resp_redacted, _ = redact_pii(str(record.get("response", "")))
        updated["text"] = text_redacted
        if "prompt" in updated:
            updated["prompt"] = prompt_redacted
        if "response" in updated:
            updated["response"] = resp_redacted
        if text_counts:
            records_with_pii += 1
            pii_totals.update(text_counts)
        final_records.append(updated)

    stats: dict[str, Any] = {
        "input_count": len(records),
        "quality_removed": len(records) - len(quality_passed),
        "quality_reject_reasons": dict(quality_reject_reasons),
        "after_quality_count": len(quality_passed),
        "exact_dup_removed": exact_removed,
        "after_exact_dedup_count": len(after_exact),
        "near_dup_removed": near_removed,
        "after_near_dedup_count": len(after_near),
        "contamination_removed": contam_removed,
        "after_contamination_count": len(after_contam),
        "records_with_pii_redacted": records_with_pii,
        "pii_replacements_by_type": dict(pii_totals),
        "output_count": len(final_records),
        "retention_rate_pct": round(100.0 * len(final_records) / len(records), 2)
        if records
        else 0.0,
    }
    return final_records, stats
