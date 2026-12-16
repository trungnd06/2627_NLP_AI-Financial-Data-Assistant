# Cập nhật slide sang số liệu cảnh báo v3 (`risk_519_v3`)

Bộ LaTeX (`main.tex`, `slides/*.tex`, `resources/`) đã được sửa sang v3. Bản trình chiếu `slides (1).pdf` được xuất từ HTML qua Chrome, và mã nguồn HTML không có trong repo, nên **PDF chưa được sửa**. Dưới đây là toàn bộ chữ và số cần đổi trên PDF. Lời dẫn trong `speaker_notes.md` đã theo nội dung mới.

Nguồn số liệu: `evaluation/results/risk_519_v3/final/risk_metrics.csv`, `ablation_deltas.csv`, `reports/paper/tables/patterns.tex`, `risk_versions.tex`, `docs/risk_v3.md`.

| Trang | Hiện tại (v2) | Đổi thành (v3) |
|---|---|---|
| 2 | “Chấm điểm rủi ro cho 2026Q1, kèm chuỗi trạng thái 4 quý và yếu tố đóng góp.” | “Chấm điểm khởi phát suy giảm cho 2026Q1, kèm chuỗi tín hiệu 8 quý, mẫu khớp và yếu tố đóng góp.” |
| 12 | “Mẫu tuần tự emerging theo ngành trên chuỗi trạng thái 4 quý” | “Mẫu tuần tự emerging theo ngành trên chuỗi tín hiệu 8 quý” |
| 13 | Tiêu đề “Mỗi quý thành một mã trạng thái 3 bit”; ba dòng 100/010/001 | Tiêu đề “Mỗi quý thành 6 tín hiệu suy yếu”. Các dòng: **L** lỗ trong quý · **C** CFO âm · **N** nợ/tài sản > Q75 · **B** biên LN ròng < Q25 · **D** doanh thu YoY < Q25 · **A** dồn tích/tài sản > Q75 · **x** thiếu số liệu. Ngưỡng học trên train theo ngành ICB2 → ICB1 → toàn thị trường (≥ 12 DN). |
| 13 | “Dự báo cho quý tới: Doanh nghiệp có rơi vào trạng thái LNST < 0 và CFO < 0 hay không” | “Dự báo cho quý tới: LNST cộng dồn 4 quý chuyển âm hoặc vốn chủ ≤ 0 (chỉ xét DN chưa suy giảm)” |
| 13 | Ví dụ OCH: “Chuỗi 2025Q1–Q4: 101 101 000 101 →”, điểm 0,444 | Ví dụ **HTN** (Hưng Thịnh Incons): 2025Q1 `N+D` → Q2 `N+D` (thiếu C, A) → Q3 `N+B` (thiếu C, A) → Q4 `L+N+B+D`; điểm **0,979**, mức rất cao. Chụp lại thẻ cảnh báo HTN từ web v3. |
| 14 | “… nhiều hơn ít nhất 2 lần …”, “GR = support(rủi ro)/support(bình thường) ≥ 2” | “… nhiều hơn ít nhất 1,5 lần, kiểm định Fisher p ≤ 0,05 …”, “GR làm trơn = (c₁+1)/(n₁+2) ÷ (c₀+1)/(n₀+2) ≥ 1,5” |
| 14 | Ba số: 40 mẫu phổ biến · 19 mẫu emerging · GR cao nhất ×12,5 | **40** mẫu phổ biến (B2, mô hình trên web) · **40** mẫu emerging sau lọc trùng · ví dụ “biên thấp → lỗ”: **63,9% so với 13,9%, GR 4,55, 65 DN** |
| 14 | “Liệt kê mọi chuỗi 2–3 quý … ≥ 3 doanh nghiệp; có chế độ khai phá riêng cho từng ngành ICB.” | “Mẫu 2–3 bước trên chuỗi 8 quý, mỗi bước 1–2 tín hiệu cùng quý, cách nhau ≤ 2 quý; ≥ 3 doanh nghiệp; bỏ mẫu trùng (Jaccard ≥ 0,8); khai phá riêng ngành có ≥ 15 ca dương.” |
| 15 | “Kiểm tra trên 297 cửa sổ của 156 doanh nghiệp năm 2025 …” | “Kiểm tra trên 1.216 cửa sổ của 455 doanh nghiệp năm 2025 (33 ca khởi phát, tỷ lệ nền 2,7%) …” |
| 15 | “3,4× PR-AUC so với đoán ngẫu nhiên (0,228 so với 0,067)” | “**9,7×** PR-AUC so với đoán ngẫu nhiên (0,263 so với 0,027)” |
| 15 | “0,75 ROC-AUC của mô hình lịch sử 4 quý” | “**0,75** ROC-AUC của mô hình lịch sử 4 quý” (giữ; B1 = 0,753) |
| 15 | “≈ 45 ngày” | “≈ 47 ngày ra quyết định trước khi quý dự báo kết thúc” |
| 15 | Biểu đồ PR-AUC v2 | Thay bằng `resources/risk_results.pdf` (đã vẽ lại với v3, có B1X). Nên thêm một dòng: “B2 (web) 0,279; hơn B1 +0,016, KTC [−0,020; +0,053]: chưa có ý nghĩa.” |
| 16 | “xếp hạng 122 doanh nghiệp đủ dữ liệu đến 2025Q4 … chuỗi trạng thái 4 quý” | “xếp hạng **436** doanh nghiệp, cộng **18** DN đã suy giảm được liệt kê riêng; **31** DN vượt ngưỡng; chuỗi tín hiệu của từng mã” và thay ảnh bằng `resources/web_risk.png` |
| 17 | “Điểm rủi ro, ngưỡng, chuỗi trạng thái 4 quý, mẫu emerging khớp và yếu tố đóng góp.” | “Điểm rủi ro, ngưỡng, chuỗi tín hiệu 8 quý (ô thiếu gạch đứt), mẫu tuần tự khớp và yếu tố đóng góp.” |
| 18 | “474 kiểm thử tự động” | “482 kiểm thử tự động” |
| 18, 19 | Ảnh tổng quan cũ (122, `risk_519_v2`) | Thay bằng `resources/web_overview.png`, chụp từ web v3. |
| 19 | “5 · HỒ SƠ — OCH / HPG” | “5 · HỒ SƠ — HTN / HPG” |

## Trước khi trình bày

- Web trên Render vẫn phục vụ v2 cho tới khi code mới được deploy. Sau khi deploy, kiểm tra góc trái dưới của web hiển thị `risk_519_v3` và trang Cảnh báo có 436 DN được chấm.
- Nói rõ: v3 được thiết kế sau khi đã thấy test v2, nên là giao thức mới trên cùng các kỳ. Trong v3, mọi lựa chọn chốt trên validation và test chỉ chạy một lần.
