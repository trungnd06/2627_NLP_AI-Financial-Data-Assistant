# Nguồn và phạm vi kiểm chứng

Ngày chuẩn bị: **08/12/2026**, múi giờ Asia/Saigon. Cập nhật số liệu cảnh báo sang `risk_519_v3`: **16/12/2026**.

## Repository và phạm vi đọc

Repo làm việc: `D:/DHCN/HK5/NLP/AI_Financial_Data_Assistant`, nhánh `main`, HEAD tại thời điểm đọc `5e30b285b6448077e5cfb1722a9397ab645f3b90`.

Đã kiểm kê và đọc bằng script 196 tệp văn bản được Git theo dõi (55.209 dòng), gồm mã nguồn, kiểm thử, tài liệu, cấu hình, bộ câu hỏi, LaTeX và 14 notebook. Các thành phần liên quan nội dung slide được đối chiếu sâu theo nguồn dưới đây. Không đọc `.env`; không đưa thông tin máy cục bộ, khóa API hoặc tài khoản vào tài nguyên slide. Bộ cũ `reports/slides/` có số liệu cũ nên không lấy làm căn cứ cho kết quả hiện tại.

| Nội dung | Nguồn chính | Cách trình bày trong slide |
|---|---|---|
| Giới hạn 20 slide; demo 2–3 phút | `de_bai.md` | 20 trang kể cả mở đầu, nội dung, tham khảo |
| Dữ liệu 519 DN, 9.489 DN–quý, 17 ngành | `reports/paper/results_summary.json`: data | Snapshot 2021Q1–2025Q4 |
| CFO thiếu 31,37%; khối 0 giả | results_summary: data_quality; `data/features.py`, chuẩn hóa | Không coi thiếu dữ liệu là 0 |
| Bốn nhóm 6/100/107/306 | `reports/paper/tables/data.tex` | Thiết kế mẫu, không gán nhãn gian lận |
| QueryFrame, điều kiện, loại trừ | `nlp/semantic_parser.py`, `conditions.py`, `exclusions.py`, `codegen.py` | Giữ đúng dấu so sánh và điều kiện kết hợp |
| Các chế độ và tự sửa | `nlp/generator.py`, `prompts.py`, `llm.py` | Gemini REST; không train LLM |
| AST, worker, đồng thời | `execution/validator.py`, `runner.py`, tests tương ứng | Kiểm soát thực thi, không tuyên bố an toàn tuyệt đối |
| Hội thoại và nhóm kết quả | `nlp/conversation.py`, `result_context.py`, `assistant/conversation.py`, notebook 12–13 | Giới hạn 100 mã, thứ tự gốc, cách ly phiên |
| Kết quả NLP | `reports/paper/tables/nlp_main.tex` | Độ đúng tổng thể; tách trước/sau sửa, stress/benchmark |
| Từ điển và nhiễu | `nlp_lexicon.tex`, `nlp_robustness.tex` | Test 100→60%; chat+typo 53,3→99,2% trên bản rút mới |
| Nhãn và split (v3) | `configs/risk_v3.yaml`, `risk/dataset.py`, `docs/risk_v3.md` | 2.876/812/1.216 cửa sổ; 108/36/33 ca dương; nhãn khởi phát suy giảm (LNST TTM < 0 hoặc VCSH ≤ 0), chỉ xét DN chưa suy giảm |
| 6 tín hiệu và GR | `mining/encode.py` (ItemsetEncoder), `miner.py`, `tables/patterns.tex` | Mẫu “biên thấp → lỗ”: 63,9% so với 13,9%, GR làm trơn 4,55 trên train; không phải xác suất |
| Kết quả chính risk_519_v3 | `evaluation/results/risk_519_v3/final/`, `tables/risk.tex`, `ablation.tex` | B1 test 0,263; B2 chọn trên validation (0,408), test 0,279; B2−B1 +0,016 [−0,020; 0,053] |
| So sánh v2/v3 và độ trùng mẫu | `tables/risk_versions.tex`, `scripts/analyze_pattern_redundancy.py` | Độ phủ 2026Q1: 122 → 436 + 18 đã suy giảm; AUC H đoán mẫu B2 0,90 → 0,76 |
| Kiểm thử phần mềm | Kết quả local ngày 16/12/2026 | 482 tests qua (có 8 test cho v3); không gọi là benchmark NLP hay CI mới |

## Web kiểm tra trực tiếp

URL: https://ai-financial-assistant-us.onrender.com/

Các endpoint `/api/meta`, `/api/overview`, `/api/evaluation`, `/api/methodology`, `/api/risk?top=5`, `/api/patterns` trả HTTP 200 khi chuẩn bị slide. Đối chiếu phiên bản `features_519_v2` và `risk_519_v2` với kết quả cục bộ. Ảnh `web_overview.png` và `web_risk.png` được chụp lại ngày 16/12/2026 từ app chạy local với `risk_519_v3`, vì bản Render chưa được deploy lại. Trang được mở bằng trình duyệt Chrome headless; ảnh là screenshot thực tế, không phải mockup.

Ba câu thử trực tiếp ở chế độ `rule_based` (không gọi Gemini):

1. `Top 5 doanh nghiệp doanh thu cao nhất năm 2024` — execute, chưa dùng ngữ cảnh.
2. `So sánh CFO của những công ty trên` — execute, dùng ngữ cảnh nhóm kết quả.
3. `ROE của công ty đầu tiên là bao nhiêu?` — execute, dùng ngữ cảnh thứ tự.

Tải trang hồ sơ HPG và cảnh báo để kiểm tra giao diện. Ảnh tổng quan, hội thoại và cảnh báo được dùng trong PDF; những ảnh khác được giữ làm phương án demo dự phòng. Nhãn “Gemini sẵn sàng” chỉ xác nhận server nhận cấu hình, không được dùng làm bằng chứng về chất lượng câu trả lời mới từ Gemini.

## Nguồn tham khảo ngoài repo

- Pourreza & Rafiei (2023), DIN-SQL: https://arxiv.org/abs/2304.11015 — phân rã và sửa theo phản hồi.
- Dong & Li (1999), Emerging Patterns: https://doi.org/10.1145/312129.312191 — khái niệm support và growth rate; tham chiếu có sẵn trong bibliography của repo.
- Saito & Rehmsmeier (2015): https://doi.org/10.1371/journal.pone.0118432 — precision–recall cho dữ liệu mất cân bằng; tham chiếu có sẵn trong repo.

## Giới hạn

Không chạy lại toàn bộ thí nghiệm NLP/Gemini, thu thập dữ liệu hoặc train mô hình để tạo slide. Số thực nghiệm là artifact đã lưu của phiên bản được nêu, không khẳng định toàn bộ các chỉ số đã được đo lại sau mọi lần sửa parser. Không đo RAM của Render. Ngày công bố là proxy luật định, không có lịch công bố/sửa BCTC thật; không đưa ra kết luận đầu tư, gian lận hay quan hệ nhân quả từ điểm cảnh báo.
