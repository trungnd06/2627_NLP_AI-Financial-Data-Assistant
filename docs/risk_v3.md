# Cảnh báo sớm v3 (`risk_519_v3`)

Phiên bản v3 sửa ba điểm yếu của `risk_519_v2`. Bản v2 vẫn được giữ nguyên ([configs/risk.yaml](../configs/risk.yaml)), kết quả của nó không bị ghi đè. Web app hiện phục vụ v3 ([configs/app.yaml](../configs/app.yaml)).

```powershell
python scripts/run_risk_pipeline.py --config configs/risk_v3.yaml          # bước 06–09 + chấm điểm cho app
python scripts/analyze_pattern_redundancy.py --config configs/risk_v3.yaml # mẫu trùng thông tin với H đến đâu
python -m pytest tests/risk/test_risk_v3.py -q
```

## Ba vấn đề của v2 và cách sửa

| Vấn đề trong v2 | Nguyên nhân | Cách sửa trong v3 |
| --- | --- | --- |
| **A. Độ phủ thấp.** 71% cửa sổ bị loại; chỉ 122/≈500 doanh nghiệp có điểm cho 2026Q1. HSG chỉ có điểm đến 2023Q2. | Cửa sổ phải đủ CFO, nợ/TS, biên LN ở cả 4 quý (*complete-case*). CFO quý thiếu 62–72% ở 2023Q3, 2024Q3, 2025Q2, 2025Q3. | `eligibility.missing_policy: allow`: giữ cửa sổ có số liệu thiếu. Hồi quy logistic dùng biến chỉ báo thiếu (`missing:<cột>`). Tín hiệu thiếu được mã là `x` và không bao giờ thỏa một phần tử mẫu. Cửa sổ cần quý t và ≥ 3/4 quý lịch sử. |
| **B. Mẫu trùng với H.** C1/B4 không hơn B1. | 3 bit được tính thẳng từ các cột đã có trong H. Chỉ có 8 trạng thái, mẫu liên tiếp dài 2–3 trong 4 quý, nên hồi quy logistic trên H đã học được hết. | Itemset 6 tín hiệu (lỗ quý, CFO âm, nợ/TS cao, biên LN thấp, doanh thu giảm mạnh so cùng kỳ, dồn tích cao) trên **8 quý** (H chỉ 4 quý). Mẫu có quãng cách (≤ 2 quý), mỗi phần tử gồm 1–2 tín hiệu. Ngưỡng phân vị lùi cấp ICB2 → ICB1 → toàn thị trường. GR làm trơn (α = 1), lọc Fisher một phía p ≤ 0,05, xếp hạng theo p rồi đến GR, bỏ mẫu trùng (Jaccard tập cửa sổ khớp ≥ 0,8). B4 chỉ khai phá ngành có ≥ 15 cửa sổ rủi ro, còn lại lùi về nhóm ngành cấp 1, rồi toàn thị trường. Số mẫu giữ lại {10, 20, 40} được chọn trên validation. Thêm baseline **B1X** (H trên 8 quý + tín hiệu thô) để kiểm tra lợi ích có phải chỉ do "nhiều lịch sử hơn" hay không. |
| **C. Nhãn yếu.** | "Quý sau LNST < 0 và CFO < 0" gần như là trạng thái hiện tại (persistence) và phụ thuộc vào CFO, cột thiếu nhiều nhất. | **Khởi phát suy giảm** (`label_v2`): y = 1 nếu ở quý t+1, LNST 4 quý gần nhất (TTM) < 0 hoặc vốn chủ ≤ 0. Chỉ xét doanh nghiệp **chưa** suy giảm tại t (TTM ≥ 0 và vốn chủ > 0). Nhãn không dùng CFO. Doanh nghiệp đang suy giảm không được chấm điểm khởi phát; app hiện họ là *đang suy giảm* (cảnh báo hiện hữu). TTM không xác định (thiếu một quý trong 4 quý) thì không gán nhãn. |

Lỗ 12 tháng và vốn chủ âm là hai tình huống mà quy định niêm yết dùng để xét cảnh báo/kiểm soát. Nhãn này vì vậy gần với sự kiện rủi ro thực hơn, nhưng **không** phải danh sách cảnh báo chính thức của Sở. Danh sách 100 ứng viên rủi ro trong `configs/universes/` chỉ có một ngày cho mỗi công ty, phần lớn rơi vào năm 2026 (sau dữ liệu), và file ghi rõ không dùng làm nhãn huấn luyện.

## Dữ liệu và độ phủ

| Tập | v2: mẫu / DN / dương | v3: mẫu / DN / dương |
| --- | --- | --- |
| Train | 2.070 / – / 133 | 2.876 / 480 / 108 |
| Validation | 236 / – / 22 | 812 / 431 / 36 (4,4%) |
| Test | 297 / 156 / 20 | **1.216 / 455 / 33 (2,7%)** |
| Suy luận 2026Q1 | 122 DN | **436 DN được chấm + 18 DN đang suy giảm = 454** |

Cửa sổ còn bị loại vì: TTM không xác định (1.493, chủ yếu do nguồn thiếu cả kỳ 2024Q2 cho 268 mã và 2021Q1–Q3 chưa đủ 4 quý), chưa đủ 3/4 quý lịch sử (1.087), đã suy giảm (703), embargo (583), thiếu quý đích (283). Tầm dự báo 1 quý được chọn **trước khi xem hiệu năng**, chỉ dựa trên số nhãn: với 2 quý, mỗi sự kiện bị đếm cho hai cửa sổ liên tiếp và tập test giảm còn 784 mẫu.

## Kết quả

Validation (chọn mô hình): P0 0,132 · B0 0,180 · B1 0,330 · B1X 0,343 · **B2 0,408** · B3 0,350 · C1 0,368 · B4 0,350. Mô hình được chọn là B2 (H + mẫu phổ biến itemset, 40 mẫu, C = 0,3, class_weight balanced), ngưỡng F1 trên validation là 0,837.

Test đóng băng (chạy một lần sau khi cấu hình đã chốt; 1.216 mẫu, 455 DN, 33 dương, tỷ lệ nền 2,7%; KTC 95% bootstrap theo doanh nghiệp):

| Phương pháp | PR-AUC [KTC 95%] | ROC-AUC | F1 | Precision | Recall | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| P0 quý gần nhất lỗ | 0,069 [0,034; 0,125] | 0,641 | 0,210 | 0,153 | 0,333 | 0,068 |
| B0 quý gần nhất | 0,111 [0,065; 0,219] | 0,728 | 0,206 | 0,156 | 0,303 | 0,145 |
| B1 lịch sử 4 quý (H) | 0,263 [0,144; 0,432] | 0,753 | 0,292 | 0,222 | 0,424 | 0,116 |
| B1X H mở rộng 8 quý | 0,237 [0,135; 0,406] | 0,780 | 0,299 | 0,294 | 0,303 | 0,089 |
| **B2 H + mẫu phổ biến (chọn)** | **0,279 [0,157; 0,440]** | 0,760 | 0,303 | 0,227 | 0,455 | 0,103 |
| B3 H + emerging chung | 0,263 [0,142; 0,429] | 0,766 | 0,283 | 0,212 | 0,424 | 0,119 |
| C1 H + emerging, ngưỡng theo ngành | 0,230 [0,123; 0,405] | 0,768 | 0,282 | 0,263 | 0,303 | 0,026 |
| B4 H + khai phá theo ngành (lùi cấp) | 0,212 [0,108; 0,396] | 0,774 | **0,327** | **0,409** | 0,273 | 0,028 |

So sánh ghép cặp (PR-AUC, bootstrap theo doanh nghiệp): B1 − P0 = +0,194 [+0,092; +0,337]; B2 − B1 = +0,016 [−0,020; +0,053]; B3 − B1 = −0,001 [−0,029; +0,029]; C1 − B1X = −0,007 [−0,072; +0,053]; B4 − B1 = −0,051 [−0,111; +0,018].

**Đọc kết quả:**

* **A và C đã được giải quyết.** Độ phủ tăng từ 122 lên 454 doanh nghiệp cho quý mới nhất; tập test lớn gấp 4 lần. Nhãn mới không còn là persistence: luật "quý gần nhất lỗ" chỉ đạt PR-AUC 0,069, trong khi lịch sử 4 quý đạt 0,263, gấp khoảng 10 lần tỷ lệ nền.
* **B đã được sửa ở mức thiết kế, nhưng lợi ích dự báo chưa có ý nghĩa thống kê.** Trên validation, mọi khối mẫu đều hơn H (0,350–0,408 so với 0,330), khác với v2 nơi C1/B4 giữ 0 mẫu. Trên test, mô hình được chọn (B2) cao nhất nhưng khoảng tin cậy của phần chênh lệch vẫn chứa 0. Các biến thể industry-aware (C1, B4) không hơn H về PR-AUC. Ở ngưỡng đã chọn trên validation, B4 có F1 và precision cao nhất (0,327; 0,409 so với 0,222 của B1), tức ít báo động giả hơn; đây là chỉ số phụ, không phải tiêu chí chính đã định trước.
* **Mẫu v3 ít trùng H hơn.** Theo [scripts/analyze_pattern_redundancy.py](../scripts/analyze_pattern_redundancy.py), ROC-AUC trung vị khi dùng H dự đoán từng mẫu (đo trên validation) là: v2 B2 0,898, B3 0,805; v3 B2 0,758, C1 0,803, B4 0,687. Mẫu v3 mang thông tin mà H không có, nhưng với 33 ca dương trên test, phần thông tin thêm này chưa đủ để tạo khác biệt có ý nghĩa.

## Minh bạch về giao thức

* Nhóm đã thấy kết quả test của v2 trước khi thiết kế v3. Vì vậy v3 là **giao thức mới trên cùng giai đoạn thời gian**, không phải tập giữ lại chưa ai nhìn. Trong nội bộ v3, mọi lựa chọn (tầm dự báo, lưới tham số, loại mẫu trùng, số mẫu giữ lại) được quyết định trước bước 09. Bước 09 chạy đúng một lần với cấu hình có SHA-256 `c55824b2…94ff`.
* Trong quá trình phát triển, có hai thay đổi được thêm sau khi xem **validation** (không phải test): loại mẫu trùng với xếp hạng theo p, và đưa `max_patterns` vào lưới. Cả hai đều áp dụng như nhau cho mọi phương pháp dùng mẫu.
* Ngày khả dụng vẫn là proxy theo hạn công bố (+45 ngày); kết quả là backtest hồi cứu. Điểm là xếp hạng, không phải xác suất đã hiệu chỉnh (B2 dùng `class_weight=balanced`).
* Bước chấm điểm dùng lại bundle đã huấn luyện. Việc thêm giá trị vào mục "yếu tố đóng góp" (để ghi "không khớp mẫu …" khi mẫu vắng mặt) không thay đổi điểm.
