# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

- **Họ và tên:** Phạm Thành Tùng
- **MSSV:** 2A202603695
- **Repo:** `K5-L34-Track3-DAY18-PhamThanhTung-2A202603695-MemorySystems4Agent`

## 1. Kết quả Benchmark

### Standard Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 4316 | 19136 | 0.04 | 1.62 | 0 | 0 |
| Advanced | 3262 | 21317 | 0.50 | 3.25 | 300 | 0 |

### Long-Context Stress Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2929 | 24079 | 0.00 | 1.50 | 0 | 0 |
| Advanced | 2895 | 8723 | 0.33 | 2.67 | 301 | 13 |

## 2. Phân tích kết quả

- **Cross-session recall:** `BaselineAgent` chỉ lưu lịch sử theo từng `thread_id`, nên khi sang thread recall mới gần như quên toàn bộ (0.04 ở Standard, 0.00 ở Stress). `AdvancedAgent` lưu các fact ổn định vào `User.md` theo từng `user_id`, giúp truy xuất lại thông tin ở phiên mới (0.50 ở Standard, 0.33 ở Stress).
- **Xử lý đính chính (Correction) và nhiễu (Noise):** `extract_profile_updates` trong `memory_store.py` tách câu bằng `split_sentences()`, bỏ qua câu hỏi (`?`, các tiền tố hỏi) và câu nhiễu (`câu đùa`, `nơi đi họp`, `tạm thời`, ...). Khi có đính chính như `"không còn ở X, giờ chuyển sang ở Y"`, hệ thống ưu tiên giá trị mới trước cụm phủ định và ghi đè vào `User.md`.
- **Chi phí prompt và Compact Memory:** Ở Standard Benchmark (hội thoại ngắn), Advanced có `Prompt tokens processed` nhỉnh hơn Baseline (21,317 vs 19,136) do cộng thêm `User.md`. Tuy nhiên ở Long-Context Stress Benchmark, `CompactMemoryManager` thực hiện 13 lần nén (`Compactions = 13`), giảm `Prompt tokens processed` từ 24,079 xuống còn 8,723 (giảm ~63.8%).
- **Công thức Response quality (offline heuristic):** `heuristic_quality` trong `benchmark.py` tính điểm trong `[0, 5]`: `1.0` nếu câu trả lời không rỗng, cộng `3.5 * recall_points(answer, expected)`, cộng `0.5` nếu độ dài câu trả lời >= 15 ký tự. Đây chỉ là heuristic dựa trên từ khóa, không phải đánh giá ngữ nghĩa của LLM thật.
- **Giới hạn của mô phỏng offline:** Trích xuất fact dựa trên rule/regex tiếng Việt có thể bỏ sót các cách diễn đạt tự nhiên chưa lường trước; `summarize_messages` dùng cắt ghép heuristic thay vì tóm tắt ngữ nghĩa của LLM.

## 3. Kiểm chứng

- `python lab/tools/check_frozen.py`: `FROZEN OK: 39/39 protected files match.`
- `python lab/tools/test_lab.py lab/tests/autograder -q`: `27 passed` (log: `lab/results/autograder.txt`)
- `python lab/tools/test_lab.py lab/tests/student -q`: `4 passed` (log: `lab/results/student_tests.txt`)
- `python lab/src/benchmark.py`: hoàn tất Standard và Stress (log: `lab/results/benchmark.md`)
