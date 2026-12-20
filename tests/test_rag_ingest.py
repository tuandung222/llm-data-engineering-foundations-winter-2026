"""Tests for Module 7: Markdown chunking, HashingEmbedder, and incremental DuckDB sync."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from course_pipeline.rag_ingest import DuckDBVectorStore, HashingEmbedder, chunk_markdown
from course_pipeline.sample_data import get_sample_data_dir


def test_chunk_markdown_preserves_headings() -> None:
    doc = "# Title\n\n## Section A\n" + ("alpha " * 90) + "\n\n## Section B\nShort section."
    chunks = chunk_markdown("sample.md", doc, max_chars=220, overlap=40)
    assert len(chunks) >= 3
    headings = {c.heading for c in chunks}
    assert "Section A" in headings
    assert "Section B" in headings
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_hashing_embedder_deterministic_and_normalized() -> None:
    emb = HashingEmbedder(dim=64)
    v1 = emb.embed("DuckDB Parquet window functions")
    v2 = emb.embed("DuckDB Parquet window functions")
    assert v1 == v2
    assert len(v1) == 64
    norm = math.sqrt(sum(x * x for x in v1))
    assert math.isclose(norm, 1.0, abs_tol=1e-3)


def test_incremental_sync_lifecycle_and_search(tmp_path: Path) -> None:
    src_docs = get_sample_data_dir() / "rag_docs"
    work_docs = tmp_path / "rag_docs"
    shutil.copytree(src_docs, work_docs)

    store = DuckDBVectorStore(tmp_path / "rag.duckdb")
    embedder = HashingEmbedder(dim=64)

    # 1. Initial sync
    s1 = store.sync_directory(work_docs, embedder)
    assert s1.added_docs == 4
    assert s1.modified_docs == 0
    assert s1.deleted_docs == 0
    assert s1.embedded_chunks > 0

    # 2. Idempotent re-sync (zero re-embeds)
    s2 = store.sync_directory(work_docs, embedder)
    assert s2.added_docs == 0
    assert s2.modified_docs == 0
    assert s2.deleted_docs == 0
    assert s2.unchanged_docs == 4
    assert s2.embedded_chunks == 0
    assert s2.total_chunks == s1.total_chunks

    # 3. Modify 1 doc + delete 1 doc
    mod_file = work_docs / "01_parquet_guide.md"
    mod_file.write_text(
        mod_file.read_text(encoding="utf-8") + "\n## Extra\nParquet Zstd test chunk.\n",
        encoding="utf-8",
    )
    (work_docs / "04_rag_sync.md").unlink()

    s3 = store.sync_directory(work_docs, embedder)
    assert s3.added_docs == 0
    assert s3.modified_docs == 1
    assert s3.deleted_docs == 1
    assert s3.unchanged_docs == 2
    assert s3.embedded_chunks > 0
    assert s3.deleted_chunks > 0

    # 4. Vector search returns relevant doc at rank 1
    hits = store.search("MinHash LSH deduplication SHA-256", embedder, top_k=3)
    assert len(hits) == 3
    assert hits[0]["doc_id"] == "03_dedup_minhash.md"
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]

    # 5. Punctuation-only query returns [] (never NaN)
    assert store.search("!!! ??? ...", embedder, top_k=2) == []

    # 6. NFD Vietnamese query produces identical embedding to NFC
    import unicodedata

    q_nfc = "Khử trùng lặp dữ liệu tiếng Việt"
    q_nfd = unicodedata.normalize("NFD", q_nfc)
    assert embedder.embed(q_nfc) == embedder.embed(q_nfd)


def test_chunk_markdown_ignores_headings_inside_fences() -> None:
    doc = "## Real Heading\n```python\n# This is a comment, not a heading\nx = 1\n```\n"
    chunks = chunk_markdown("code.md", doc, max_chars=400, overlap=0)
    assert len(chunks) == 1
    assert chunks[0].heading == "Real Heading"
