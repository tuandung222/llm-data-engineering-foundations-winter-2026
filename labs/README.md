# Labs thực hành độc lập

Mỗi script trong thư mục này có thể chạy trực tiếp bằng `uv run python labs/<tên-file>.py` và tự động dọn dẹp dữ liệu tạm để không làm bẩn git workspace.

| Lab | File | Mục tiêu |
| --- | --- | --- |
| Lab 01 | `lab01_formats_benchmark.py` | So sánh kích thước, tốc độ ghi/đọc của JSONL, CSV, Parquet (Zstd), Arrow IPC và demo streaming |
| Lab 02 | `lab02_duckdb_llm_logs.py` | Chạy SQL tổng hợp theo model và Window Functions theo phiên chat trên DuckDB |
| Lab 04 | `lab04_curation_pipeline.py` | Chạy đầy đủ phễu lọc chất lượng, dedup (exact + MinHash LSH), contamination check & PII redaction |
| Lab 07 | `lab07_rag_incremental_sync.py` | Mô phỏng thêm/giữ nguyên/sửa/xóa tài liệu Markdown và truy vấn cosine similarity trong DuckDB |
