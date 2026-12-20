"""Module 7: Incremental RAG document ingestion and DuckDB cosine similarity search."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Chunk:
    """A single chunk extracted from a Markdown source document."""

    chunk_id: str
    doc_id: str
    heading: str
    text: str
    chunk_hash: str


@dataclass(frozen=True)
class SyncStats:
    """Summary counts from one incremental directory synchronization run."""

    added_docs: int
    modified_docs: int
    deleted_docs: int
    unchanged_docs: int
    embedded_chunks: int
    deleted_chunks: int
    total_chunks: int


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_markdown(
    doc_id: str,
    text: str,
    max_chars: int = 400,
    overlap: int = 60,
) -> list[Chunk]:
    """Split Markdown by headings, then sliding character windows preserving heading metadata."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must satisfy 0 <= overlap < max_chars")

    sections: list[tuple[str, list[str]]] = []
    current_heading = doc_id
    current_lines: list[str] = []

    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            current_lines.append(line)
            continue
        match = None if in_fence else _HEADING_RE.match(stripped)
        if match:
            if current_lines and "".join(current_lines).strip():
                sections.append((current_heading, current_lines))
            current_heading = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "".join(current_lines).strip():
        sections.append((current_heading, current_lines))

    chunks: list[Chunk] = []
    step = max_chars - overlap
    chunk_idx = 0

    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        start = 0
        while start < len(body):
            piece = body[start : start + max_chars].strip()
            if piece:
                chunk_idx += 1
                payload = f"{heading}\n{piece}"
                chunk_id = f"{doc_id}::c{chunk_idx:03d}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        heading=heading,
                        text=piece,
                        chunk_hash=_sha256_text(payload),
                    )
                )
            if start + max_chars >= len(body):
                break
            start += step

    return chunks


class HashingEmbedder:
    """Deterministic CPU-only feature-hashing embedder (zero external model downloads)."""

    def __init__(self, dim: int = 64) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        """Convert text into an L2-normalized dense float vector."""
        vec = [0.0] * self.dim
        lowered = unicodedata.normalize("NFC", text).lower()
        tokens = _TOKEN_RE.findall(lowered)
        features = list(tokens)
        for token in tokens:
            if len(token) >= 3:
                features.extend(token[i : i + 3] for i in range(len(token) - 2))

        if not features:
            return vec

        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [round(v / norm, 6) for v in vec]


class DuckDBVectorStore:
    """Local DuckDB vector store supporting transactional incremental Markdown sync."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id VARCHAR PRIMARY KEY,
                    doc_hash VARCHAR NOT NULL,
                    updated_at VARCHAR NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id VARCHAR PRIMARY KEY,
                    doc_id VARCHAR NOT NULL,
                    heading VARCHAR NOT NULL,
                    text VARCHAR NOT NULL,
                    chunk_hash VARCHAR NOT NULL,
                    embedding FLOAT[] NOT NULL
                )
                """
            )

    def sync_directory(self, docs_dir: Path, embedder: HashingEmbedder) -> SyncStats:
        """Incrementally sync all ``*.md`` files under ``docs_dir`` into DuckDB."""
        disk_files = {p.name: p for p in sorted(docs_dir.glob("*.md"))}
        disk_hashes = {
            doc_id: _sha256_text(path.read_text(encoding="utf-8"))
            for doc_id, path in disk_files.items()
        }

        added_docs = 0
        modified_docs = 0
        deleted_docs = 0
        unchanged_docs = 0
        embedded_chunks = 0
        deleted_chunks = 0
        now_iso = datetime.now(UTC).isoformat()

        with duckdb.connect(str(self.db_path)) as conn:
            existing_rows = conn.execute("SELECT doc_id, doc_hash FROM documents").fetchall()
            existing = {row[0]: row[1] for row in existing_rows}

            conn.execute("BEGIN TRANSACTION")
            try:
                # 1. Remove deleted documents and orphaned chunks
                for doc_id in sorted(set(existing) - set(disk_files)):
                    cnt = conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", [doc_id]
                    ).fetchone()[0]
                    conn.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
                    conn.execute("DELETE FROM documents WHERE doc_id = ?", [doc_id])
                    deleted_docs += 1
                    deleted_chunks += int(cnt)

                # 2. Add new or update modified documents
                for doc_id, path in disk_files.items():
                    new_hash = disk_hashes[doc_id]
                    if existing.get(doc_id) == new_hash:
                        unchanged_docs += 1
                        continue

                    if doc_id in existing:
                        old_cnt = conn.execute(
                            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", [doc_id]
                        ).fetchone()[0]
                        conn.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
                        deleted_chunks += int(old_cnt)
                        modified_docs += 1
                    else:
                        added_docs += 1

                    content = path.read_text(encoding="utf-8")
                    chunks = chunk_markdown(doc_id, content)
                    for chunk in chunks:
                        vector = embedder.embed(f"{chunk.heading}\n{chunk.text}")
                        conn.execute(
                            """
                            INSERT INTO chunks (
                                chunk_id, doc_id, heading, text, chunk_hash, embedding
                            )
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            [
                                chunk.chunk_id,
                                chunk.doc_id,
                                chunk.heading,
                                chunk.text,
                                chunk.chunk_hash,
                                vector,
                            ],
                        )
                        embedded_chunks += 1

                    conn.execute(
                        """
                        INSERT INTO documents (doc_id, doc_hash, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT (doc_id) DO UPDATE SET
                            doc_hash = excluded.doc_hash,
                            updated_at = excluded.updated_at
                        """,
                        [doc_id, new_hash, now_iso],
                    )

                total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return SyncStats(
            added_docs=added_docs,
            modified_docs=modified_docs,
            deleted_docs=deleted_docs,
            unchanged_docs=unchanged_docs,
            embedded_chunks=embedded_chunks,
            deleted_chunks=deleted_chunks,
            total_chunks=total_chunks,
        )

    def search(
        self,
        query: str,
        embedder: HashingEmbedder,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks ranked by DuckDB ``list_cosine_similarity``."""
        query_vec = embedder.embed(query)
        if all(v == 0.0 for v in query_vec):
            return []
        with duckdb.connect(str(self.db_path), read_only=True) as conn:
            rows = conn.execute(
                """
                SELECT
                    chunk_id,
                    doc_id,
                    heading,
                    text,
                    ROUND(list_cosine_similarity(embedding, ?::FLOAT[]), 4) AS score
                FROM chunks
                ORDER BY score DESC
                LIMIT ?
                """,
                [query_vec, int(top_k)],
            ).fetchall()

        return [
            {
                "chunk_id": row[0],
                "doc_id": row[1],
                "heading": row[2],
                "text": row[3],
                "score": 0.0 if (row[4] is None or math.isnan(float(row[4]))) else float(row[4]),
            }
            for row in rows
        ]
