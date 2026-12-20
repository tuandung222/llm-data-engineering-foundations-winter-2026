# Hướng dẫn Apache Parquet cho dữ liệu NLP/LLM

## Lưu trữ dạng cột và nén Zstd
Apache Parquet tổ chức dữ liệu theo cột (columnar storage), giúp nén văn bản hiệu quả nhờ tận dụng sự lặp lại trong cùng một trường như source, language hay event_date. Khi sử dụng thuật toán nén Zstd, kích thước dataset thường giảm mạnh so với JSONL thuần trong khi tốc độ đọc vẫn đủ nhanh cho quy trình huấn luyện cục bộ và CI.

## Projection pushdown và Partitioning
Khi chỉ cần phân tích độ dài token hoặc chi phí API, engine như DuckDB hay Polars chỉ đọc đúng cột được yêu cầu (projection pushdown). Kết hợp với Hive-style partitioning theo event_date giúp bỏ qua toàn bộ thư mục ngày không liên quan.
