# Mẹo SQL thực chiến với DuckDB trên LLM Telemetry Logs

## Query trực tiếp trên JSONL và Parquet
DuckDB là cơ sở dữ liệu phân tích nhúng (in-process OLAP) không cần cài đặt server. Bạn có thể chạy câu lệnh SQL trực tiếp lên tệp JSONL hoặc tập Parquet phân vùng mà không tốn bước nạp dữ liệu rườm rà.

## Theo dõi phiên chat bằng Window Functions
Sử dụng ROW_NUMBER(), LAG() và SUM() OVER (PARTITION BY session_id ORDER BY timestamp) để tính khoảng cách thời gian giữa các lượt hỏi, lượng token tích lũy theo ngữ cảnh và phát hiện các phiên có latency bất thường.
