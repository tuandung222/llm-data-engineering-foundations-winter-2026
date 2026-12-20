"""Lab 07: Incremental RAG document synchronization and DuckDB cosine search."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from course_pipeline.rag_ingest import DuckDBVectorStore, HashingEmbedder
from course_pipeline.sample_data import get_sample_data_dir


def main() -> None:
    src_docs = get_sample_data_dir() / "rag_docs"
    embedder = HashingEmbedder(dim=64)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        work_docs = tmp_path / "rag_docs"
        shutil.copytree(src_docs, work_docs)
        store = DuckDBVectorStore(tmp_path / "rag.duckdb")

        s1 = store.sync_directory(work_docs, embedder)
        print(f"Run 1 (initial)  : {s1}")

        s2 = store.sync_directory(work_docs, embedder)
        print(f"Run 2 (no change): {s2}")

        # Modify one doc and delete another to observe incremental delta
        modified = work_docs / "01_parquet_guide.md"
        modified.write_text(
            modified.read_text(encoding="utf-8")
            + "\n## Cập nhật mới\nDữ liệu nén Zstd tối ưu cho GitHub Actions runner.\n",
            encoding="utf-8",
        )
        (work_docs / "04_rag_sync.md").unlink()

        s3 = store.sync_directory(work_docs, embedder)
        print(f"Run 3 (mod+del)  : {s3}")

        print("\n=== Top-3 Search Results for 'MinHash LSH deduplication' ===")
        for hit in store.search("MinHash LSH deduplication", embedder, top_k=3):
            print(f"- score={hit['score']:.4f} | {hit['doc_id']} | {hit['heading']}")


if __name__ == "__main__":
    main()
