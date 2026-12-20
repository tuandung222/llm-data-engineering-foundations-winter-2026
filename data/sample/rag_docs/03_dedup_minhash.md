# Khử trùng lặp dữ liệu LLM bằng SHA-256 và MinHash LSH

## Exact deduplication
Với dữ liệu trùng lặp hoàn toàn, hãy chuẩn hóa chữ thường và khoảng trắng rồi băm bằng SHA-256. Cách này có chi phí bộ nhớ thấp, chạy O(n) và loại bỏ ngay các bản ghi copy y nguyên từ web crawl.

## Near-deduplication với MinHash LSH
Các bài viết hoặc câu hỏi chỉ sửa vài từ không thể phát hiện bằng hash chính xác. MinHash biến tập shingle (ví dụ 3 từ liên tiếp) thành chữ ký cố định, còn LSH gom những văn bản tương đồng vào cùng bucket để lọc nhanh gần đúng.
