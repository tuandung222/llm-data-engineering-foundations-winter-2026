# Thiết kế Incremental Sync cho RAG Ingestion Pipeline

## Quản lý thay đổi bằng content hash
Hệ thống RAG thực tế luôn cập nhật tài liệu mới, chỉnh sửa nội dung cũ và xóa tệp lỗi thời. Lưu mã băm SHA-256 theo từng doc_id giúp phát hiện chính xác tài liệu nào không đổi để bỏ qua bước embedding tốn kém.

## Xử lý xóa và cập nhật trong transaction
Khi tài liệu thay đổi hoặc bị xóa khỏi thư mục nguồn, hãy xóa toàn bộ chunk cũ của doc_id đó rồi chèn chunk mới trong cùng transaction DuckDB để tránh trả về thông tin cũ.
