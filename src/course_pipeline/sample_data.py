"""Deterministic sample dataset generator and path helpers.

All lecture notebooks, labs, and tests resolve repository paths through
``get_project_root()`` and ``get_sample_data_dir()`` so they work regardless
of the caller's current working directory (e.g., Quarto executing ``docs/*.qmd``
with ``cwd=docs/``).
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from course_pipeline.paths import get_project_root, get_sample_data_dir

__all__ = ["generate_sample_data", "get_project_root", "get_sample_data_dir"]


_BASE_EVAL_ITEMS: list[tuple[str, str]] = [
    (
        "What is the primary benefit of Apache Parquet columnar compression for LLM logs?",
        "Columnar storage skips unused columns during scans and achieves high compression ratios.",
    ),
    (
        "Tại sao MinHash LSH được dùng để khử trùng lặp gần đúng trong tập dữ liệu pre-training?",
        "MinHash LSH ước lượng Jaccard similarity nhanh chóng "
        "mà không phải so sánh từng cặp O(n^2).",
    ),
    (
        "What does idempotency mean in an automated ETL data pipeline?",
        "Running the same pipeline task multiple times produces identical "
        "final state without duplicates.",
    ),
    (
        "Làm thế nào để ngăn chặn data contamination giữa tập huấn luyện và benchmark đánh giá?",
        "Áp dụng n-gram overlap filtering hoặc semantic similarity checks "
        "chống lại eval benchmark.",
    ),
    (
        "Why should vector ingestion pipelines support incremental document synchronization?",
        "Incremental sync avoids re-embedding unchanged files "
        "and removes stale chunks on deletion.",
    ),
    (
        "Sự khác biệt chính giữa JSONL và CSV khi lưu trữ dữ liệu hội thoại multi-turn là gì?",
        "JSONL hỗ trợ cấu trúc lồng nhau và xuống dòng tự do mà không cần escape phức tạp như CSV.",
    ),
    (
        "How do DuckDB window functions help analyze multi-turn LLM chat sessions?",
        "They compute running token totals, turn ordering, "
        "and latency gaps per session in one pass.",
    ),
    (
        "Tại sao Polars Lazy API giúp xử lý file văn bản lớn tiết kiệm bộ nhớ hơn Pandas?",
        "Lazy API tối ưu hóa query plan với predicate pushdown "
        "và projection pushdown trước khi collect.",
    ),
    (
        "What is the purpose of atomic writes when saving curated Parquet datasets?",
        "Writing to a temp file and renaming prevents partially written corrupt files on crash.",
    ),
    (
        "Vai trò của content SHA-256 hash trong dataset manifest và versioning là gì?",
        "SHA-256 xác nhận tính toàn vẹn dữ liệu và giúp truy vết "
        "chính xác phiên bản dataset đã train.",
    ),
    (
        "How does Hive-style partitioning improve query performance on LLM telemetry logs?",
        "Partition pruning skips entire date folders that do not match the SQL WHERE predicate.",
    ),
    (
        "Vì sao cần che giấu thông tin PII trước khi đưa dữ liệu vào fine-tuning mô hình ngôn ngữ?",
        "Che PII giảm rủi ro rò rỉ thông tin cá nhân và đáp ứng yêu cầu bảo mật dữ liệu.",
    ),
    (
        "What makes Apache Arrow IPC faster for zero-copy reads than text-based JSONL?",
        "Arrow stores typed columnar buffers directly in memory without text parsing overhead.",
    ),
    (
        "Khi nào nên dùng checkpoint và resume trong data orchestration pipeline?",
        "Khi pipeline gồm nhiều bước nặng và cần chạy tiếp từ bước lỗi "
        "mà không lặp lại bước đã xong.",
    ),
    (
        "Why do RAG chunking strategies retain section headings as metadata?",
        "Heading metadata preserves structural context so retrieval ranking stays accurate.",
    ),
]

_CLEAN_TOPICS_VI: list[tuple[str, str]] = [
    (
        "Giải thích lợi ích của định dạng Parquet khi lưu trữ dữ liệu văn bản lớn cho mô hình NLP.",
        "Parquet lưu trữ theo cột với nén Zstd hoặc Snappy giúp giảm dung lượng đĩa từ 3 đến 6 lần "
        "so với JSONL và cho phép DuckDB chỉ đọc những cột cần thiết.",
    ),
    (
        "Cách dùng CTE và Window Function trong DuckDB để tính chi phí token "
        "tích lũy theo phiên chat.",
        "Ta nhóm sự kiện theo session_id trong CTE, sau đó áp dụng SUM(total_tokens) OVER "
        "(PARTITION BY session_id ORDER BY timestamp) để theo dõi ngữ cảnh tăng dần.",
    ),
    (
        "Tại sao nên chuyển từ Pandas sang Polars Lazy API khi tiền xử lý "
        "hàng triệu dòng hội thoại?",
        "Polars viết bằng Rust, tận dụng đa nhân CPU, thực thi lazy với tối ưu hóa tự động "
        "và kiểm soát bộ nhớ hiệu quả hơn rất nhiều so với Pandas eager mode.",
    ),
    (
        "Quy trình chuẩn hóa văn bản tiếng Việt trước khi lọc chất lượng "
        "gồm những bước cơ bản nào?",
        "Nên chuẩn hóa Unicode NFC, loại bỏ ký tự điều khiển ẩn, gộp khoảng trắng thừa "
        "và thống nhất dấu câu nhưng giữ nguyên dấu thanh tiếng Việt có nghĩa.",
    ),
    (
        "Sự khác nhau giữa exact deduplication bằng SHA-256 và "
        "near-deduplication bằng MinHash LSH.",
        "SHA-256 phát hiện bản sao y hệt nhau từng ký tự, còn MinHash LSH tìm được các đoạn văn "
        "bị sửa vài từ hoặc khác tiêu đề nhờ ước lượng độ tương đồng Jaccard trên shingle.",
    ),
    (
        "Làm thế nào để thiết kế pipeline thu thập tài liệu RAG theo kiểu incremental sync?",
        "Lưu mã băm SHA-256 của từng tài liệu trong metadata store, chỉ chunk và embedding lại "
        "tài liệu mới hoặc bị đổi, đồng thời xóa chunk của tài liệu đã bị gỡ khỏi nguồn.",
    ),
    (
        "Tại sao Pydantic v2 hữu ích khi kiểm thử schema cho dataset fine-tuning SFT?",
        "Pydantic xác thực kiểu dữ liệu, vai trò system/user/assistant, cấm nội dung rỗng "
        "và trả về danh sách bản ghi lỗi kèm lý do rõ ràng trước khi xuất Parquet.",
    ),
    (
        "Chiến lược retry và backoff nên được áp dụng ra sao khi gọi API LLM "
        "để tạo synthetic data?",
        "Chỉ retry với lỗi tạm thời như rate limit 429 hoặc timeout, kết hợp exponential backoff "
        "có jitter và lưu checkpoint từng batch để tránh tốn tiền chạy lại từ đầu.",
    ),
    (
        "Vì sao nên lưu trữ log telemetry theo phân vùng ngày event_date=YYYY-MM-DD?",
        "Phân vùng theo ngày cho phép query pruning, dọn dẹp dữ liệu hết hạn dễ dàng "
        "và tái chạy backfill cục bộ cho từng ngày bị lỗi mà không đụng dữ liệu cũ.",
    ),
    (
        "Giải thích cơ chế atomic write bằng file tạm và lệnh rename trên hệ thống file POSIX.",
        "Ghi toàn bộ dữ liệu vào file tạm cùng thư mục rồi gọi os.replace giúp tránh tình trạng "
        "file đích bị hỏng hoặc ghi dở khi tiến trình dừng đột ngột.",
    ),
    (
        "Các tiêu chí heuristic phổ biến để lọc dữ liệu web rác trước khi huấn luyện LLM là gì?",
        "Có thể lọc theo độ dài tối thiểu/tối đa, số lượng từ, tỷ lệ ký tự đặc biệt, "
        "tỷ lệ dòng trùng lặp nội bộ và phát hiện ngôn ngữ mục tiêu.",
    ),
    (
        "Tại sao cần ghi nhận dataset manifest cùng mã băm nội dung cho mỗi lần phát hành dataset?",
        "Manifest ghi nguồn dữ liệu, thời điểm tạo, số dòng, thống kê lọc và SHA-256 giúp "
        "tái lập thí nghiệm ML và đối chiếu chính xác phiên bản dữ liệu khi có regression.",
    ),
]

_CLEAN_TOPICS_EN: list[tuple[str, str]] = [
    (
        "Compare streaming JSONL processing against loading an entire corpus into memory.",
        "Streaming reads fixed-size batches sequentially so memory stays O(batch_size), "
        "making it safe to preprocess multi-gigabyte text dumps on modest CI runners.",
    ),
    (
        "How does Apache Arrow IPC speed up handoffs between Python and analytics engines?",
        "Arrow defines a language-independent columnar memory layout that enables zero-copy "
        "reads across DuckDB, Polars, and PyArrow without expensive serialization.",
    ),
    (
        "Explain how projection pushdown reduces I/O during exploratory NLP data analysis.",
        "By reading only requested columns such as text length and language tag, Parquet "
        "engines avoid decompressing large raw response payloads from storage.",
    ),
    (
        "What metrics belong in an automated Data Quality Report for an LLM dataset release?",
        "Track input vs output row counts, rejection breakdowns by filter reason, exact and "
        "near-duplicate rates, PII redaction counts, token length distributions, and SHA-256.",
    ),
    (
        "Why is deterministic seeding important when splitting datasets or building CI fixtures?",
        "Fixed seeds ensure every pull request and lecture render produces reproducible "
        "outputs so regressions in pipeline logic are immediately visible in tests.",
    ),
    (
        "Describe a safe schema evolution strategy for production LLM request logs.",
        "Add new fields as nullable columns with sensible defaults, keep backward-compatible "
        "names, and validate records explicitly before writing partitioned Parquet.",
    ),
    (
        "How do you handle deleted source documents in a RAG vector store?",
        "Compare current source document IDs against the indexed metadata table and delete "
        "orphaned chunks transactionally so stale facts are never retrieved.",
    ),
    (
        "What trade-off exists between MinHash num_perm and deduplication accuracy?",
        "More permutations lower variance in Jaccard estimation and reduce false positives, "
        "at the cost of slightly higher CPU time and signature memory per document.",
    ),
]

_DOMAINS: list[str] = [
    "hệ thống chat hỗ trợ khách hàng",
    "kho tri thức nội bộ doanh nghiệp",
    "dữ liệu log suy luận API",
    "quy trình fine-tuning SFT tiếng Việt",
    "nền tảng đánh giá RAG tự động",
]

_EN_CONTEXTS: list[str] = [
    "in a local-first DuckDB workflow",
    "for CI-verified course pipelines",
    "during nightly SFT dataset builds",
    "when indexing technical Markdown docs",
    "across multi-turn evaluation logs",
]


def _build_raw_corpus(
    rng: random.Random, eval_items: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    idx = 0

    def add_record(source: str, prompt: str, response: str, tag: str) -> None:
        nonlocal idx
        idx += 1
        records.append(
            {
                "id": f"doc_{idx:04d}",
                "source": source,
                "prompt": prompt,
                "response": response,
                "text": f"{prompt}\n{response}",
                "meta_tag": tag,
            }
        )

    # 1. Clean bilingual records (~75 records)
    clean_pool: list[tuple[str, str, str]] = []
    for i, (prompt, response) in enumerate(_CLEAN_TOPICS_VI):
        for j in range(4):
            ctx = _DOMAINS[(i + j) % len(_DOMAINS)]
            clean_pool.append(
                (
                    "community_vi",
                    f"{prompt} (Bối cảnh {j + 1}: {ctx}).",
                    f"{response} Trong {ctx}, giải pháp này giúp kiểm soát chất lượng ổn định hơn "
                    f"ở phiên bản thực nghiệm số {i + 1}.{j + 1}.",
                )
            )
    for i, (prompt, response) in enumerate(_CLEAN_TOPICS_EN):
        for j in range(4):
            ctx = _EN_CONTEXTS[(i + j) % len(_EN_CONTEXTS)]
            if len(clean_pool) >= 75:
                break
            clean_pool.append(
                (
                    "docs_en",
                    f"{prompt} Focus: {ctx} (case {i + 1}.{j + 1}).",
                    f"{response} Applying this pattern {ctx} improves reproducibility and keeps "
                    f"resource usage predictable for batch #{i + 1}.{j + 1}.",
                )
            )
    for source, prompt, response in clean_pool[:75]:
        add_record(source, prompt, response, "clean")

    # 2. Low-quality records (12 records: too short, excessive symbols, repetitive spam)
    low_quality_samples = [
        ("ok", "hi"),
        ("12345", "???"),
        ("Quá ngắn", "không rõ"),
        ("!!!@@@###$$$%%%^^^&&&***((()))!!!@@@###", "$$$%%%^^^&&&***+++===~~~"),
        ("https://spam.example/a?x=1@@@###$$$%%%***", "###$$$%%%^^^&&&***((()))"),
        ("buy now\nbuy now\nbuy now\nbuy now\nbuy now", "spam line\nspam line\nspam line"),
        ("test line\ntest line\ntest line\ntest line", "ok\nok\nok\nok\nok"),
        ("@@@", "### !!! $$$ %%% ^^^ &&& *** ~~~ ``` |||"),
        ("lỗi encoding", "       "),
        ("click here!!!", "$$$$ ---- ++++ ==== #### @@@@ **** %%%%"),
        ("a b c", "d e"),
        ("row repeat\nrow repeat\nrow repeat\nrow repeat", "row repeat\nrow repeat\nrow repeat"),
    ]
    for prompt, response in low_quality_samples:
        add_record("web_crawl", prompt, response, "low_quality")

    # 3. Exact duplicates (10 records copying earlier clean records)
    for copy_idx in range(10):
        src = records[copy_idx]
        add_record("web_crawl_dup", src["prompt"], src["response"], "exact_dup")

    # 4. Near duplicates (10 records with tiny 1-2 word edits to trigger MinHash LSH)
    for nd_idx in range(10):
        src = records[12 + nd_idx]
        prompt_mod = src["prompt"].replace("Phiên bản", "Bản").replace(".", " nhé.")
        response_mod = src["response"] + " Đã cập nhật."
        add_record("forum_near_dup", prompt_mod, response_mod, "near_dup")

    # 5. Records containing synthetic PII (8 records)
    pii_samples = [
        (
            "Khách hàng liên hệ qua email user42@example.com "
            "để hỏi về tiến độ fine-tuning mô hình.",
            "Đã phản hồi xác nhận hướng dẫn qua email user42@example.com và cập nhật trạng thái.",
        ),
        (
            "Vui lòng gọi số điện thoại 0912345678 khi pipeline xử lý dữ liệu gặp sự cố timeout.",
            "Đội trực đã lưu số 0912345678 vào danh sách cảnh báo nội bộ cho hệ thống log.",
        ),
        (
            "Tôi vô tình dán khóa sk-demo1234567890abcdef "
            "vào script thử nghiệm đánh giá benchmark.",
            "Hãy thu hồi khóa sk-demo1234567890abcdef ngay lập tức và chuyển sang biến môi trường.",
        ),
        (
            "Mã định danh hồ sơ thử nghiệm là 079123456789 cần được ẩn trước khi xuất tập SFT.",
            "Pipeline sẽ tự động thay thế dãy số 079123456789 bằng thẻ chuẩn hóa trước khi train.",
        ),
        (
            "Support ticket từ qa.tester@example.org kèm số 0987654321 báo lỗi schema Parquet.",
            "Chúng tôi đã gửi bản vá tới qa.tester@example.org và xác nhận lại qua 0987654321.",
        ),
        (
            "Log hội thoại chứa token sk-testkey9988776655aa và email dev.ops@example.net.",
            "Cần lọc cả token sk-testkey9988776655aa lẫn địa chỉ dev.ops@example.net khỏi corpus.",
        ),
        (
            "Người dùng nhập CCCD giả định 001234567890 và số liên hệ 0901234567 trong form.",
            "Hệ thống che thông tin 001234567890 và 0901234567 trước khi lưu vào kho dữ liệu.",
        ),
        (
            "Cấu hình cũ để lộ API key sk-prodmock0011223344zz trong ghi chú huấn luyện RAG.",
            "Đã gỡ khóa sk-prodmock0011223344zz và bật kiểm tra tự động trong GitHub Actions.",
        ),
    ]
    for prompt, response in pii_samples:
        add_record("support_chat", prompt, response, "pii")

    # 6. Contaminated records overlapping eval_benchmark.jsonl (5 records)
    for c_idx in range(5):
        eq, ea = eval_items[c_idx]
        add_record(
            "external_scraped",
            f"Study note: {eq}",
            f"Reference answer from scraped blog: {ea}",
            "contaminated",
        )

    rng.shuffle(records)
    return records


def _build_llm_logs(rng: random.Random) -> list[dict[str, Any]]:
    models = [
        ("gpt-4o-mini", 0.00015, 0.0006, 420),
        ("claude-3-5-sonnet", 0.003, 0.015, 780),
        ("llama-3.1-70b", 0.0006, 0.0009, 550),
    ]
    statuses = ["ok"] * 84 + ["rate_limit"] * 10 + ["timeout"] * 6
    base_date = datetime(2026, 12, 13, 8, 0, 0)
    logs: list[dict[str, Any]] = []

    for i in range(150):
        session_num = (i // 3) + 1
        day_offset = (session_num - 1) % 7
        user_num = (session_num % 18) + 1
        turn_in_session = i % 3
        ts = base_date + timedelta(
            days=day_offset,
            hours=(session_num * 2) % 14,
            minutes=(turn_in_session * rng.randint(2, 7)) + (i % 3),
            seconds=rng.randint(0, 59),
        )
        model_name, in_rate, out_rate, base_latency = rng.choice(models)
        status = rng.choice(statuses)
        prompt_tokens = rng.randint(120, 1400)
        completion_tokens = 0 if status == "timeout" else rng.randint(60, 680)
        latency_ms = int(
            max(120, rng.gauss(base_latency, base_latency * 0.25))
            + (950 if status == "timeout" else 0)
            + (180 if status == "rate_limit" else 0)
        )
        cost_usd = round(
            (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate, 6
        )
        logs.append(
            {
                "event_id": f"evt_{i + 1:05d}",
                "timestamp": ts.isoformat() + "Z",
                "event_date": ts.strftime("%Y-%m-%d"),
                "user_id": f"user_{user_num:03d}",
                "session_id": f"sess_{session_num:04d}",
                "model": model_name,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_ms": latency_ms,
                "status": status,
                "cost_usd": cost_usd,
            }
        )
    return logs


def _build_rag_docs() -> dict[str, str]:
    return {
        "01_parquet_guide.md": (
            "# Hướng dẫn Apache Parquet cho dữ liệu NLP/LLM\n\n"
            "## Lưu trữ dạng cột và nén Zstd\n"
            "Apache Parquet tổ chức dữ liệu theo cột (columnar storage), giúp nén văn bản hiệu quả "
            "nhờ tận dụng sự lặp lại trong cùng một trường như source, language hay event_date. "
            "Khi sử dụng thuật toán nén Zstd, kích thước dataset thường giảm mạnh "
            "so với JSONL thuần trong khi tốc độ đọc vẫn đủ nhanh cho quy trình "
            "huấn luyện cục bộ và CI.\n\n"
            "## Projection pushdown và Partitioning\n"
            "Khi chỉ cần phân tích độ dài token hoặc chi phí API, engine như DuckDB hay Polars chỉ "
            "đọc đúng cột được yêu cầu (projection pushdown). Kết hợp với Hive-style partitioning "
            "theo event_date giúp bỏ qua toàn bộ thư mục ngày không liên quan.\n"
        ),
        "02_duckdb_tips.md": (
            "# Mẹo SQL thực chiến với DuckDB trên LLM Telemetry Logs\n\n"
            "## Query trực tiếp trên JSONL và Parquet\n"
            "DuckDB là cơ sở dữ liệu phân tích nhúng (in-process OLAP) không cần cài đặt server. "
            "Bạn có thể chạy câu lệnh SQL trực tiếp lên tệp JSONL hoặc tập Parquet phân vùng mà "
            "không tốn bước nạp dữ liệu rườm rà.\n\n"
            "## Theo dõi phiên chat bằng Window Functions\n"
            "Sử dụng ROW_NUMBER(), LAG() và SUM() OVER (PARTITION BY session_id "
            "ORDER BY timestamp) để tính khoảng cách thời gian giữa các lượt hỏi, "
            "lượng token tích lũy theo ngữ cảnh và phát hiện các phiên có latency bất thường.\n"
        ),
        "03_dedup_minhash.md": (
            "# Khử trùng lặp dữ liệu LLM bằng SHA-256 và MinHash LSH\n\n"
            "## Exact deduplication\n"
            "Với dữ liệu trùng lặp hoàn toàn, hãy chuẩn hóa chữ thường và khoảng trắng "
            "rồi băm bằng SHA-256. Cách này có chi phí bộ nhớ thấp, chạy O(n) và loại bỏ "
            "ngay các bản ghi copy y nguyên từ web crawl.\n\n"
            "## Near-deduplication với MinHash LSH\n"
            "Các bài viết hoặc câu hỏi chỉ sửa vài từ không thể phát hiện bằng hash chính xác. "
            "MinHash biến tập shingle (ví dụ 3 từ liên tiếp) thành chữ ký cố định, còn LSH gom "
            "những văn bản tương đồng vào cùng bucket để lọc nhanh gần đúng.\n"
        ),
        "04_rag_sync.md": (
            "# Thiết kế Incremental Sync cho RAG Ingestion Pipeline\n\n"
            "## Quản lý thay đổi bằng content hash\n"
            "Hệ thống RAG thực tế luôn cập nhật tài liệu mới, chỉnh sửa nội dung cũ và xóa tệp "
            "lỗi thời. Lưu mã băm SHA-256 theo từng doc_id giúp phát hiện chính xác tài liệu nào "
            "không đổi để bỏ qua bước embedding tốn kém.\n\n"
            "## Xử lý xóa và cập nhật trong transaction\n"
            "Khi tài liệu thay đổi hoặc bị xóa khỏi thư mục nguồn, hãy xóa toàn bộ chunk cũ của "
            "doc_id đó rồi chèn chunk mới trong cùng transaction DuckDB "
            "để tránh trả về thông tin cũ.\n"
        ),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_sample_data(output_dir: Path | None = None, seed: int = 42) -> dict[str, Path]:
    """Generate deterministic bilingual sample datasets for all course modules."""
    target_dir = output_dir if output_dir is not None else get_sample_data_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    rag_dir = target_dir / "rag_docs"
    rag_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    eval_records = [
        {"benchmark_id": f"eval_{i + 1:03d}", "question": q, "answer": a}
        for i, (q, a) in enumerate(_BASE_EVAL_ITEMS)
    ]
    eval_path = target_dir / "eval_benchmark.jsonl"
    _write_jsonl(eval_path, eval_records)

    raw_corpus = _build_raw_corpus(rng, _BASE_EVAL_ITEMS)
    raw_path = target_dir / "raw_corpus.jsonl"
    _write_jsonl(raw_path, raw_corpus)

    llm_logs = _build_llm_logs(rng)
    logs_path = target_dir / "llm_logs.jsonl"
    _write_jsonl(logs_path, llm_logs)

    for filename, content in _build_rag_docs().items():
        (rag_dir / filename).write_text(content, encoding="utf-8")

    return {
        "raw_corpus": raw_path,
        "llm_logs": logs_path,
        "eval_benchmark": eval_path,
        "rag_docs": rag_dir,
    }


if __name__ == "__main__":
    paths = generate_sample_data()
    for name, path in paths.items():
        print(f"[generated] {name}: {path}")
