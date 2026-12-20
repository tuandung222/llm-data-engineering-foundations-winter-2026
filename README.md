# Data Engineering cơ bản cho NLP/LLM Data Scientist

Repo bài giảng **local-first**, viết bằng **Quarto** + **Python (`uv`)**, tự động kiểm thử code thực hành, chạy demo data pipeline định kỳ và xuất bản lên **GitHub Pages** bằng **GitHub Actions** (không cần GPU hay tài khoản cloud trả phí).

- **Trang bài giảng trực tuyến:** https://tuandung222.github.io/llm-data-engineering-foundations-winter-2026/
- **Mã nguồn:** https://github.com/tuandung222/llm-data-engineering-foundations-winter-2026

## Nội dung 8 Module

| Module | Chủ đề | Công cụ chính |
| --- | --- | --- |
| 01 | Storage & Data Formats cho NLP/LLM | CSV, JSONL, Parquet (Zstd), Arrow IPC, streaming |
| 02 | SQL thực chiến trên dữ liệu Text & LLM Logs | DuckDB (CTE, Window Functions, Hive Partitioning) |
| 03 | Xử lý dữ liệu lớn ngoài Pandas | Polars Lazy API (`scan_ndjson`, expressions) |
| 04 | Data Curation đặc thù cho LLM | Heuristic filter, Exact/MinHash LSH dedup, PII redaction, contamination check |
| 05 | Data Quality, Schema Validation & Versioning | Pydantic v2, SHA-256 manifest, data lineage |
| 06 | Pipeline chuẩn kỹ thuật (Orchestration & Reliability) | DAG runner, idempotency, checkpoint/resume, retry, atomic writes |
| 07 | Data Ingestion Pipeline cho RAG | Markdown chunking, incremental sync, DuckDB vector similarity |
| 08 | Capstone End-to-End & Automated Data Report | Kết hợp toàn bộ pipeline -> xuất SFT Parquet + RAG DB + Quality Report |

## Cấu trúc thư mục

```text
llm-data-engineering-foundations-winter-2026/
├── .github/workflows/          # Deploy Pages, test labs, daily cron pipeline, lint & size guard
├── .devcontainer/              # Cấu hình GitHub Codespaces (Python 3.12 + uv + Quarto)
├── docs/                       # 8 bài giảng Quarto (.qmd) có code Python chạy thật
├── slides/                     # Slide thuyết trình Reveal.js build từ cùng nguồn Quarto
├── labs/                       # Script bài thực hành độc lập (lab01, lab02, lab04, lab07)
├── reports/                    # Data Quality Report tự động sinh từ Capstone
├── src/course_pipeline/        # Gói Python cốt lõi (có type hints & docstring)
├── tests/                      # Bộ pytest kiểm tra pipeline, workflows và code trong .qmd
├── data/sample/                # Dữ liệu mẫu nhỏ (< 5MB) để CI chạy nhanh
├── _quarto.yml                 # Cấu hình website & sidebar Quarto
├── glossary.qmd                # Từ điển thuật ngữ song ngữ Anh–Việt
├── Makefile                    # Các lệnh tắt thường dùng
└── pyproject.toml              # Dependency quản lý bằng uv
```

## Chạy nhanh trên máy local

Yêu cầu: Python 3.11–3.13 (CI chạy Python 3.12), [`uv`](https://docs.astral.sh/uv/), và tùy chọn [Quarto CLI](https://quarto.org/) nếu muốn render HTML cục bộ.

```bash
# 1. Cài đặt môi trường
uv sync

# 2. (Tùy chọn) Tái tạo dữ liệu mẫu deterministic
make generate-data

# 3. Chạy Capstone pipeline & cập nhật Data Quality Report
make capstone

# 4. Chạy 4 script bài lab
make labs

# 5. Kiểm tra lint, format và toàn bộ unit/integration tests
make lint
make test

# 6. Preview trang bài giảng (nếu đã cài Quarto)
QUARTO_PYTHON=.venv/bin/python quarto preview
```

## Deploy tự động lên GitHub Pages

1. Push repo lên GitHub (nhánh `main`).
2. Vào **Settings → Pages → Build and deployment → Source** và chọn **GitHub Actions**.
3. Workflow `.github/workflows/deploy-docs.yml` sẽ tự động:
   - Cài môi trường bằng `uv sync`
   - Chạy `course_pipeline.capstone` để sinh `reports/latest-quality-report.qmd`
   - Build toàn bộ web bài giảng + Reveal.js slides + Quality Report bằng `quarto render`
   - Deploy thư mục `_site/` lên GitHub Pages.
4. Các workflow bổ trợ:
   - `.github/workflows/test-labs.yml`: Chạy `pytest`, 4 bài lab và Capstone CLI trên mỗi push/PR.
   - `.github/workflows/demo-daily-pipeline.yml`: Chạy theo lịch (`0 2 * * *` UTC) hoặc chạy tay (`workflow_dispatch`), ghi tóm tắt vào `$GITHUB_STEP_SUMMARY` và lưu artifact 14 ngày.
   - `.github/workflows/lint-and-guard.yml`: Kiểm tra `ruff check`, `ruff format --check` và chặn commit file lớn hơn 5 MB.
