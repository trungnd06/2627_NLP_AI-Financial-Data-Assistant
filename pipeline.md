# Pipeline phát triển theo module và notebook

> Cập nhật ngày 07/12/2026. **Đã triển khai 14 notebook `00–13`** và web app. Dữ liệu mở rộng lên **519 doanh nghiệp** (6 pilot + 100 ứng viên rủi ro + 107 đối chứng cùng ngành + 306 tổng thể thị trường), 9.489 doanh nghiệp–quý 2021Q1–2025Q4, 17 ngành ICB cấp 2 (VNDirect). Ngày công bố thật chưa có nên phần rủi ro là backtest hồi cứu với proxy hạn công bố (+45 ngày, `point_in_time_eligible=False`).
>
> Kết quả đã khóa (dữ liệu `cafef_clean_519_2021_2025_v4` + BCTC năm `cafef_annual_clean_519_2021_2025_v1`, đặc trưng `features_519_v2`): bước 02 coi khối số liệu toàn 0 của nguồn và tổng lưu chuyển tiền = 0 cạnh các dòng khác 0 là **thiếu** (7.607 quan sát; trước đây làm sai CFO quý). Bảng năm `dfy` lấy BCTC năm đã kiểm toán (cùng cơ sở hợp nhất/riêng lẻ), thiếu mới cộng đủ 4 quý, kèm cột chênh lệch LNST sau kiểm toán; năm 2024 có 504 doanh nghiệp (trước 234). Text-to-Pandas `rule_based` đạt 100% trên test của benchmark khuôn mẫu `nlp_bench_v2` (180 câu, 60 họ mẫu); bộ 38 câu viết tay `nlp_stress_v2`, khóa trước khi sửa parser, đạt **71,1%** (ước lượng held-out); sau khi sửa các lỗi tổng quát, `nlp_stress_v1` và `nlp_stress_v2` đều 100% (không còn held-out). Các phương pháp `llm_*` chạy bằng Gemini 3.5 Flash-Lite (784 lượt gọi, có lưu đệm): trên test `llm_schema` 65,0%, `llm_dict` 65,0%, `llm_full` 96,7%, `hybrid` 100%; trên v2 (LLM chưa từng thấy) `llm_full` 89,5%, `hybrid` 97,4%; thiếu từ điển/ví dụ thì LLM chủ yếu lấy sai tập dòng, còn lỗi của `llm_full` gần như toàn là từ chối sai. Bộ chat viết tay `nlp_stress_v3` (29 câu, khóa trước khi chạy): luật 96,6%, `llm_full` 89,7%. Kiểm tra độ bền (`run_robustness.py`): trước khi thêm sửa chính tả/viết tắt, một lỗi gõ làm luật còn 66,7% và kiểu chat + lỗi gõ còn 53,3%; sau khi sửa, trên bản rút nhiễu mới, 100% và 99,2%. Phân tích ghép cặp (`analyze_nlp.py`: McNemar chính xác + Holm, Wilson, phân loại lỗi, chi phí) và bộ kiểm thử tấn công sandbox (đã vá lỗ hổng ghi file qua tên hàm dạng chuỗi của pandas) được thêm vào. Ablation từ điển (`run_lexicon_ablation.py`): bỏ đồng nghĩa/viết tắt làm giảm 28–40 điểm (McNemar p<0,01). Cảnh báo sớm `risk_519_v2` (test 297 mẫu, 156 doanh nghiệp, tỷ lệ nền 6,7%; mẫu nhỏ vì CFO quý thiếu ở 31% doanh nghiệp–quý): B1 PR-AUC 0,228 [0,094; 0,381] so với persistence 0,111, B1 − P0 = +0,117 [+0,018; +0,227]; mô hình chọn trên validation là B2 (0,373) nhưng trên test các khối mẫu tuần tự không cải thiện so với B1. Giao diện là **FastAPI + SPA tĩnh** (`app/`) thay cho Streamlit trong thiết kế ban đầu; cùng gọi `assistant.service`. Khai phá mẫu dùng bộ khai phá mẫu liên tiếp tự viết (`mining/miner.py`), Seq2Pat là tùy chọn. Các mô tả bên dưới giữ thiết kế gốc; chỗ nào khác bản cài đặt được ghi chú trong README.

## 1. Mục tiêu và phạm vi

**Tên đề tài:** Trợ lý truy vấn báo cáo tài chính tiếng Việt kết hợp khai phá mẫu tuần tự theo ngành để cảnh báo sớm rủi ro doanh nghiệp.

Hai mục tiêu cần đánh giá:

1. **NLP:** chuyển câu hỏi tiếng Việt thành mã Pandas, thực thi và trả kết quả đúng. Đánh giá tác động của từ điển tài chính, công thức và ví dụ truy vấn.
2. **Cảnh báo:** khai phá các mẫu tuần tự theo ngành để dự báo trạng thái tài chính bất lợi của quý đích. MVP chọn cảnh báo trước khi quý đích kết thúc; điều kiện thời gian và trường hợp chỉ ước lượng trước công bố được tách rõ ở bước `06`.

Phạm vi ban đầu đề xuất: 60–120 doanh nghiệp thuộc 2–3 ngành phi tài chính, khoảng 20–24 quý nếu thu thập được. Chốt quy mô sau khảo sát độ phủ và nhãn. Bản đầu dùng LLM có sẵn và Logistic Regression; chưa cần fine-tune LLM, OCR toàn bộ PDF hoặc cập nhật thời gian thực.

**Dùng mỗi notebook cho một bước là hợp lý.** Các thuật toán và hàm dùng chung được viết trong module; notebook gọi các hàm đó, kiểm tra và trình bày kết quả. Web app (`app/server.py`, FastAPI) gọi cùng bộ module và các mô hình đã lưu.

## 2. Nguyên tắc tổ chức

| Thành phần | Trách nhiệm |
| --- | --- |
| `src/financial_assistant/` | Mã xử lý dữ liệu, NLP, khai phá, dự báo và đánh giá |
| `notebooks/` | Điều phối từng bước, xem dữ liệu, chạy thí nghiệm và ghi nhận xét |
| `configs/` | Công thức, tham số, nguồn dữ liệu và mốc thời gian |
| `data/` | Dữ liệu gốc, dữ liệu chuẩn và các đặc trưng theo phiên bản |
| `artifacts/` | Prompt, từ điển, encoder, mẫu, mô hình và manifest đã lưu |
| `app/` | Web app FastAPI + SPA tĩnh gọi package để trả lời câu hỏi |
| `evaluation/`, `reports/` | Bộ câu hỏi, đáp án chuẩn, kết quả và tài liệu nộp |

### 2.1. Bố cục chung của một notebook

Mỗi notebook gồm các phần theo thứ tự:

1. **Mục tiêu và đầu vào:** bước này làm gì, cần kết quả nào trước đó.
2. **Thiết lập:** import package, đọc cấu hình, xác định đường dẫn gốc và seed.
3. **Xử lý:** gọi các hàm trong module.
4. **Kiểm tra:** schema, số dòng hoặc các điều kiện phù hợp với bước.
5. **Quan sát:** bảng mẫu, hình minh họa và nhận xét ngắn.
6. **Lưu kết quả:** tệp đầu ra, phiên bản và hướng dẫn cho bước tiếp theo.

Notebook giữ phần diễn giải và điều phối. Khi một đoạn xử lý ổn định, chuyển nó vào module tương ứng để notebook khác và ứng dụng có thể gọi lại.

### 2.2. Import module và đường dẫn

Đóng gói mã dưới `src/financial_assistant/`, khai báo trong `pyproject.toml`. Sau khi triển khai các tệp này, cài package ở chế độ editable từ thư mục gốc:

```powershell
python -m pip install -e .
```

Notebook chọn kernel thuộc cùng môi trường Python đã cài package. Bước `00` kiểm tra đường dẫn Python và import để tránh cài ở một môi trường nhưng chạy ở môi trường khác.

Dùng một hàm chung như `get_project_root()` để tìm gốc dự án từ dấu mốc `pyproject.toml` hoặc cấu hình. Các đường dẫn dữ liệu tính từ gốc, thay vì giả định notebook luôn chạy ở một thư mục cố định.

Ví dụ giao diện gọi hàm dự kiến, chưa phải mã có sẵn:

```python
from financial_assistant.utils.paths import get_project_root
from financial_assistant.data.normalize import normalize_financials

root = get_project_root()
normalized = normalize_financials(raw_data, config=data_config)
display(normalized.head())
```

### 2.3. Truyền kết quả giữa các bước

- Notebook sau đọc tệp đầu ra của notebook trước. Không phụ thuộc biến đang còn trong kernel và không import trực tiếp tệp `.ipynb`.
- Mỗi lần chạy có `run_id`, phiên bản dữ liệu, hash cấu hình, seed, phiên bản thư viện/LLM và danh sách đầu ra.
- Dữ liệu thô lưu theo snapshot. Chạy lại cùng cấu hình phải không sinh bản ghi trùng hoặc làm mất dữ liệu gốc.
- Lưu tệp vào thư mục theo phiên bản; cấu hình chọn rõ bộ kết quả cần dùng. Không tự lấy một tệp “mới nhất” không rõ nguồn.
- Thiếu đầu vào hoặc phiên bản không khớp thì báo cần chạy lại bước nào.
- Khóa API đọc từ môi trường, không ghi vào notebook hoặc đầu ra ô lệnh.

**Điều kiện chung:** mỗi notebook chạy được bằng **Restart Kernel & Run All** khi có đủ các tệp đầu vào.

## 3. Danh sách notebook và quan hệ phụ thuộc

| Bước | Notebook trong `notebooks/` | Nhiệm vụ | Đầu ra chính |
| --- | --- | --- | --- |
| 00 | `00_setup.ipynb` | Kiểm tra môi trường và import | Thông tin môi trường |
| 01 | `01_collect_data.ipynb` | Thu thập và lưu nguồn | Snapshot dữ liệu thô |
| 02 | `02_clean_standardize.ipynb` | Chuẩn hóa báo cáo | Bảng tài chính chuẩn |
| 03 | `03_eda_financial_features.ipynb` | Khảo sát và tính chỉ tiêu | Bảng chỉ tiêu, độ phủ |
| 04 | `04_build_nlp_benchmark.ipynb` | Tạo câu hỏi và đáp án | Examples, dev, test NLP |
| 05 | `05_text_to_pandas.ipynb` | Phát triển luồng NLP | Prompt, từ điển, kết quả dev |
| 06 | `06_build_risk_dataset.ipynb` | Tạo cửa sổ, nhãn và split | Các tập dữ liệu rủi ro |
| 07 | `07_mine_sequential_patterns.ipynb` | Mã hóa và khai phá mẫu | Encoder, mẫu, đặc trưng |
| 08 | `08_train_risk_model.ipynb` | Huấn luyện và chọn cấu hình | Mô hình, ngưỡng cảnh báo |
| 09 | `09_evaluate.ipynb` | Đánh giá cuối và phân tích lỗi | Kết quả NLP và dự báo |
| 10 | `10_assistant_demo.ipynb` | Chạy thử trợ lý hoàn chỉnh | Kịch bản hỏi đáp và căn cứ |
| 11 | `11_export_report.ipynb` | Xuất hình, bảng và tài nguyên | Tài nguyên báo cáo và demo |

Số notebook thể hiện trách nhiệm của từng bước. Thứ tự phát triển ưu tiên một luồng nhỏ chạy xuyên suốt: **`00–03 → 04–05 → 10` bản chỉ hỏi số liệu**, rồi mở rộng `06–08` và bản demo có dự báo. Sau khi chốt các cấu hình đối chứng, chạy `09` và xuất tài nguyên ở `11`. Về dữ liệu, hai nhánh tách ra sau bước `03`:

```mermaid
flowchart TD
    N00["00 · Môi trường"] --> N01["01 · Thu thập"]
    N01 --> N02["02 · Chuẩn hóa"]
    N02 --> N03["03 · Khảo sát và chỉ tiêu"]
    N03 --> N04["04 · Bộ câu hỏi chuẩn"]
    N04 --> N05["05 · Text-to-Pandas"]
    N03 --> N06["06 · Cửa sổ, nhãn và split"]
    N06 --> N07["07 · Khai phá mẫu"]
    N07 --> N08["08 · Huấn luyện dự báo"]
    N05 --> N09["09 · Đánh giá cuối"]
    N08 --> N09
    N05 --> N10["10 · Chạy thử trợ lý"]
    N08 --> N10
    N09 --> N11["11 · Xuất báo cáo"]
    N10 --> N11
```

Bước `10` có hai mốc: bản `analytics_only` sau `05` để hỏi số liệu, và bản có dự báo sau `08`. Bản đầu chưa cần artifact rủi ro. Chọn cấu hình bằng dev/validation rồi mới đánh giá test ở `09`; `11` chỉ đọc các kết quả đã lưu để xuất tài nguyên.

## 4. Chi tiết từng notebook

### 00 — Thiết lập môi trường

**File:** `00_setup.ipynb`.

**Trạng thái:** đã có notebook, `configs/setup.yaml`, package, smoke test Pandas, ghi manifest và script kiểm tra bằng kernel mới. Xem README để cài trong môi trường Conda đang dùng.

**Đầu vào:** package cài editable với extra `[notebook]` và cấu hình `configs/setup.yaml`.

**Module đã có:** `utils/paths.py`, `utils/config.py`, `utils/reproducibility.py`, `utils/diagnostics.py`.

**Thứ tự thực hiện:**

1. Hiển thị phiên bản Python, đường dẫn kernel, gốc dự án và thư viện.
2. Import `financial_assistant`; đọc cấu hình và kiểm tra các thư mục.
3. Thử Pandas trên bảng nhỏ và Seq2Pat trên chuỗi minh họa.
4. Kiểm tra Docker CLI/daemon và sự hiện diện biến cấu hình LLM. Chưa thực thi mã sinh bởi LLM hoặc gửi yêu cầu API; sandbox/kết nối thực tế được kiểm chứng trước `05`.
5. Lưu thông tin môi trường và ghi rõ phần chưa được cấu hình.

**Đầu ra:** `artifacts/manifests/<run_id>/environment.json`.

**Điều kiện chuyển bước:** Python/dependencies nền tảng phù hợp, import được package, tìm đúng đường dẫn, Pandas smoke test đạt và manifest đọc lại được. Seq2Pat thiếu được ghi rõ và phải kiểm chứng trước `07`; LLM/sandbox phải hoàn tất trước `05`. Không gọi thành phần chưa kiểm tra là đã sẵn sàng.

Package hỗ trợ Python 3.10–3.13 (đã kiểm chứng 3.13 trên Windows, `.venv`). Dependencies và các extra (`notebook`, `data`, `mining`, `ml`, `llm`, `app`, `dev`, `all`) khai báo trong `pyproject.toml`; cài một lần bằng `make install`. Seq2Pat có Cython/C++, cần kiểm tra riêng trước khi dùng. [Tài liệu cài đặt](https://fidelity.github.io/seq2pat/installation.html).

### 01 — Thu thập dữ liệu

**File:** `01_collect_data.ipynb`.

**Trạng thái thực tế:** snapshot `cafef_market_519_2021_2025_v3` gồm 519 doanh nghiệp phi tài chính HOSE/HNX (6 mẫu + 100 ứng viên rủi ro + 107 đối chứng cùng ngành + 306 còn lại), nhãn năm 2021–2025: 519/519 mã có dữ liệu tài chính, 416 mã đạt ngưỡng tối thiểu, 183 mã đủ sáu chỉ tiêu ở mọi quý, 737.379 dòng chỉ tiêu gốc; 3/3 đối chiếu HPG quý III/2025 đạt. Notebook chạy lại offline bằng kernel mới (`python scripts/check_notebooks.py 01`). Chưa có lịch sử công bố/bản sửa nên nhánh rủi ro là backtest hồi cứu. Bản pilot 6 mã và bản 106 mã trước đó đã được thay thế và không còn trong repo.

**Đầu vào:** danh sách doanh nghiệp/ngành, khoảng thời gian và cấu hình nguồn.

**Module đã có:** `data/adapters/cafef.py`, `data/storage.py`, `data/collection_config.py`, `data/collect.py`, `data/reference.py` (phân ngành ICB VNDirect) và `data/annual.py` (BCTC năm). Cấu hình `configs/data_market.yaml` ghim ba manifest danh sách mã trong `configs/universes/` bằng SHA-256; `configs/data_annual.yaml` dùng cùng danh sách cho BCTC năm.

**Thứ tự thực hiện:**

1. Thử 5–10 mã; kiểm tra đủ bảng cân đối, kết quả kinh doanh và lưu chuyển tiền tệ.
2. Lấy thông tin ngành, kỳ, đơn vị, loại báo cáo và nguồn.
3. Đối chiếu một số kỳ với báo cáo doanh nghiệp công bố.
4. Lưu ngày công bố, ngày thu thập và phiên bản điều chỉnh nếu có.
5. Mở rộng khi nguồn đáp ứng; ghi các mã/kỳ bị lỗi để có thể thu thập lại.

Có thể khảo sát Vnstock làm adapter hoặc đọc CSV/Excel đã đối chiếu. Kiểm tra tài liệu, quyền truy cập và phiên bản hiện hành; kho GitHub cũ không còn là nơi phát triển mã hiện hành. [Thông báo dự án](https://github.com/thinh-vu/vnstock), [tài liệu nguồn](https://vnstocks.com/docs/vnstock).

Adapter hiện triển khai dùng CafeF công khai và không phụ thuộc Vnstock. JSON/PDF/HTML gốc được lưu nguyên byte cùng URL, checksum và thời điểm thu thập. Không suy ra ngày công bố tài chính từ ngày tải hoặc `MarginDocumentDate` trong profile. Nhóm ngành là phân nhóm pilot, cần kiểm chứng riêng trước nghiên cứu industry-aware.

**Đầu ra:**

- `data/raw/<dataset_version>/`: tệp gốc.
- `data/metadata/<dataset_version>/sources.parquet`: nguồn và ngày công bố.
- `data/metadata/<dataset_version>/collection_log.csv`: tình trạng thu thập.
- `data/metadata/<dataset_version>/source_inventory.parquet`: mã/nhãn/kỳ và giá trị nguồn dạng chuỗi, giữ độ chính xác số nguyên; chưa chuyển số quý/lũy kế.
- `companies.parquet`, `metric_coverage.csv`, `spot_checks.csv` và `pilot_summary.csv`: hồ sơ, độ phủ, đối chiếu HPG (tên `pilot_summary.csv` giữ để tương thích, nội dung giống `company_collection_summary.csv`).
- `company_collection_summary.csv`: trạng thái đủ sáu chỉ tiêu/thiếu/không có dữ liệu của mọi mã; log checkpoint sau từng mã, chạy lại dùng cache và thử các nguồn chưa lấy được.
- `artifacts/manifests/<dataset_version>/collection_manifest.json`: cấu hình, nguồn và checksum; `source_feasibility.json`: quyết định nguồn.

**Quyết định tính khả thi trước khi mở rộng thu thập:**

| Nội dung phải kiểm tra trên mẫu 5–10 mã | Quyết định |
| --- | --- |
| Có đủ chỉ tiêu, đơn vị, loại báo cáo và quý liên tiếp | Chốt nguồn và phạm vi dữ liệu số |
| Xác minh được ngày công bố và bản gốc hoặc các phiên bản báo cáo đã dùng | Cho phép thiết kế đánh giá point-in-time ở `06` |
| Chỉ có số mới nhất, không truy được thời điểm/bản đã biết trong quá khứ | Tiếp tục NLP; nhánh rủi ro chỉ là nghiên cứu hồi cứu, chưa xác nhận cảnh báo sớm |
| Ngành quá ít doanh nghiệp hoặc dữ liệu thiếu nhiều | Điều chỉnh phạm vi trước khi tải đại trà |

Không dùng ngày tải dữ liệu hôm nay làm ngày dữ liệu đã có trong quá khứ. Nếu nguồn chỉ có độ chính xác đến ngày, mặc định cho phép sử dụng từ ngày tiếp theo theo múi giờ đã khai báo để tránh giả định biết số liệu trước giờ công bố.

**Đầu ra bổ sung:** `artifacts/manifests/<dataset_version>/source_feasibility.json` lưu quyết định, bằng chứng và các giới hạn. Nguồn, checksum và hướng dẫn tái tạo cần có bản được Git theo dõi vì `data/` bị ignore.

**Điều kiện chuyển bước:** có snapshot, biết độ đầy đủ và chế độ nghiên cứu khả thi. Demo sử dụng snapshot; việc có snapshot không tự chứng minh dữ liệu đã tồn tại tại thời điểm dự báo lịch sử.

**Cách chạy đã có:** Restart Kernel → Run All trong `01_collect_data.ipynb` (mặc định `configs/data_market.yaml`). Terminal: `make data` (lần đầu, cần mạng) hoặc `make replay` (chỉ kiểm tra checksum). Replay một snapshot đã hoàn tất không ghi lại bất kỳ tệp nào, nên hash mà manifest chuẩn hóa ghim luôn khớp. Snapshot đã có phải khớp URL/checksum; cấu hình khác cần dataset_version mới. Mã lỗi hoặc đã hủy niêm yết có thể không đủ dữ liệu: giữ log và tiếp tục mã khác. `ready_for_step02` là ngưỡng tập con dùng được; không đồng nghĩa `all_configured_companies_complete`. Bằng chứng rủi ro năm 2026 là căn cứ chọn mẫu, chưa phải nhãn huấn luyện cho dữ liệu 2021–2025.

### 02 — Làm sạch và chuẩn hóa

**File:** `02_clean_standardize.ipynb`.

**Trạng thái thực tế:** `cafef_clean_519_2021_2025_v4`: 121.314 quan sát (gồm 23.423 dòng tiền quý suy ra từ lũy kế), 9.983 dòng doanh nghiệp–kỳ–loại báo cáo, 6.804 dòng đủ chỉ tiêu cốt lõi, 6.717 dòng đủ điều kiện khảo sát; cân đối đạt/lệch/không kiểm tra được 9.779/183/21; 8.198 quan sát bị cách ly; 3/3 đối chiếu HPG đạt. Số 0 giả của nguồn được gắn cờ thay vì coi là giá trị. Các cờ này không phải kết luận sai phạm doanh nghiệp.

**Đầu vào:** dữ liệu và metadata của bước `01`.

**Module đã có:** `data/normalize.py`, `data/preprocessing/numbers.py`, `data/preprocessing/periods.py`, `data/quality.py`, `data/asof.py`; cấu hình `configs/normalization_market.yaml`. Chi tiết: [docs/data_pipeline_00_02.md](docs/data_pipeline_00_02.md).

**Chạy:** Restart Kernel → Run All. Terminal: `python scripts/normalize_data.py` (mặc định cấu hình market); kiểm tra bằng kernel mới, chặn HTTP: `python scripts/check_notebooks.py 02`.

**Thứ tự thực hiện:**

1. Ánh xạ cột sang schema chung; chuẩn hóa mã doanh nghiệp và hệ phân ngành.
2. Quy đổi tiền về đơn vị thống nhất và giữ thông tin đơn vị gốc.
3. Tách số phát sinh trong quý khỏi số lũy kế. Với dòng phát sinh dạng lũy kế, lấy chênh lệch các kỳ tương thích; Q4 có thể cần lấy cả năm trừ 9 tháng.
4. Giữ các khoản trên bảng cân đối là số tại thời điểm báo cáo.
5. Xử lý niên độ khác năm dương lịch, hợp nhất/riêng lẻ, bản điều chỉnh và khóa trùng.
6. Đánh dấu dữ liệu thiếu hoặc không hợp lệ; không tự điền thiếu thành 0.
7. Kiểm tra một số trường hợp đại diện với số gốc và lưu báo cáo chất lượng.

| Bảng chuẩn | Các trường chính |
| --- | --- |
| `companies` | Mã, tên, ngành, hệ phân ngành, thời điểm hiệu lực |
| `financials` | Mã, kỳ, năm/quý tài chính, loại báo cáo, doanh thu, LNST, tài sản, nợ, dòng tiền kinh doanh |
| `provenance` | ID bản ghi/nguồn, ngày công bố, ngày thu thập, phiên bản và cờ điều chỉnh |

**Khóa bản ghi và lưu nhiều phiên bản:**

- Khóa logic một chỉ tiêu: `(ticker, fiscal_period_id, report_type, statement_type, metric_id)`. `report_type` phân biệt hợp nhất/riêng lẻ; `statement_type` phân biệt các bảng báo cáo.
- Khóa bất biến của một quan sát: `observation_id`, gắn khóa logic với `source_id` và `revision_id`/checksum của tài liệu. Mỗi bản sửa tạo quan sát mới, giữ bản cũ.
- Mỗi quan sát lưu `published_at`, `available_at`, `collected_at`, `source_document_id` và đơn vị. `available_at` là thời điểm được phép sử dụng trong nghiên cứu, dựa trên bằng chứng công bố, khác ngày thu thập.
- Khi có nhiều nguồn, chốt thứ tự ưu tiên trong cấu hình và ghi nguồn được chọn. Không chọn bản công bố muộn hơn mốc truy vấn dù nó có chất lượng tốt hơn.
- Truy vấn `as_of=T` chọn bản có `available_at <= T` theo chính sách cố định. Bảng “mới nhất” phục vụ phân tích hiện tại cần được phân biệt với bảng lịch sử dùng đánh giá.

**Đầu ra đã có:** `data/processed/cafef_clean_519_2021_2025_v4/` gồm `companies.parquet`, `financials.parquet`, `observations.parquet`, `provenance.parquet`, `quarantine.parquet`, `quality_report.json`, `raw_numeric_issues.csv`, `unmapped_metrics.csv`, `balance_checks.csv`, `normalization_spot_checks.csv`, `review_queue.csv`. Manifest checksum đầu vào/code/chính sách/đầu ra tại `artifacts/manifests/<version>/normalization_manifest.json`. Tệp dữ liệu vẫn bị Git ignore.

**Quy tắc triển khai hiện tại:**

- Chọn 9 chỉ tiêu nền tảng; đối chiếu cả mã và tên vì LCTT trực tiếp/gián tiếp tái sử dụng slot. Chỉ tiêu còn lại giữ ở nguồn và thống kê để mở rộng.
- Tiền lưu Decimal/Parquet decimal128(38,6); không chuyển float, không điền 0, không xóa số âm hợp lệ. Số vượt ngưỡng kiểm tra bị cách ly, giữ số gốc.
- H/N tạm ánh xạ hợp nhất/riêng lẻ; M/X/s chưa giải nghĩa bị cách ly. Giả định đơn vị VND hệ số 1 và cơ sở kỳ được lưu cờ; chỉ HPG Q3/2025 có review đối chiếu tại mốc cụ thể, không suy rộng xác minh này.
- CDKT là thời điểm; KQKD theo quy ước quý công khai. CFO/CFI/CFF: Q1 giữ lũy kế; Q2–Q4 trừ kỳ liền trước cùng năm nguồn/loại báo cáo/hệ số. Thiếu đầu vào hoặc không tương thích thì null. Mỗi giá trị suy ra lưu ID tất cả đầu vào.
- Chưa xác minh niên độ/cách gán nhãn nguồn thì giữ provider year/quarter và `fiscal_period_id=provider:YYYYQn`, không tự gán ngày. Số dòng tiền quý dựa trên kỳ nguồn giữ cờ tạm thời. Ngành giữ chưa xác minh và ngày hiệu lực null; chưa dựng lịch sử phân ngành.
- Trùng bằng nhau chọn đại diện cố định nhưng giữ mọi provenance; các số hợp lệ cùng khóa xung đột thì cách ly. Không chọn nguồn/bản sửa theo ngày tải; chưa có lịch sử bản điều chỉnh từ CafeF.
- `as_of` chỉ chọn quan sát có `available_at` đã biết và không muộn hơn mốc. Ngày khả dụng giá trị suy ra là mốc lớn nhất của toàn bộ đầu vào nếu đều biết. Snapshot hiện tại thiếu bằng chứng này nên chế độ point-in-time bị chặn.

**Điều kiện chuyển bước:** có thể sang `03` để khảo sát hồi cứu có điều kiện khi `ready_for_step03_exploration=True`, lọc `exploration_eligible` và đọc cờ chất lượng. Hiện `strict_normalization_complete=False`, `point_in_time_eligible=False`; điều kiện xác minh đầy đủ schema/ngành/đơn vị/lũy kế/loại báo cáo và lịch sử thời điểm vẫn chưa đạt. Trước nghiên cứu rủi ro chính thức, bổ sung review có bằng chứng trong cấu hình, chọn version mới rồi chạy lại. Không coi nhãn ứng viên năm 2026 hoặc lỗi chất lượng dữ liệu là nhãn gian lận.

### 03 — Khảo sát và tính chỉ tiêu tài chính

**File:** `03_eda_financial_features.ipynb`.

**Đầu vào:** bảng chuẩn của bước `02`.

**Module cần viết:** `data/features.py` và `data/quality.py`.

**Thứ tự thực hiện:**

1. Thống kê số doanh nghiệp, số quý và độ phủ chỉ tiêu theo ngành.
2. Kiểm tra quý liên tiếp, dữ liệu bất thường, ô thiếu và mẫu số bằng 0.
3. Tính chỉ tiêu theo công thức cố định: biên lợi nhuận, nợ/tài sản, tăng trưởng cùng kỳ và dấu dòng tiền.
4. Vẽ chuỗi minh họa, đối chiếu một số phép tính.
5. Lập từ điển chỉ tiêu: ý nghĩa, công thức, đơn vị và cách tổng hợp theo năm.

Bước này chỉ tính công thức đã định nghĩa và khảo sát chất lượng. Ngưỡng phân vị theo ngành, scaler và bộ điền thiếu dựa trên phân phối được fit trên train ở các bước sau.

**Đầu ra:**

- `data/features/<dataset_version>/financial_features.parquet`.
- `data/features/<dataset_version>/feature_lineage.parquet`: các quan sát nguồn tạo ra từng phiên bản đặc trưng.
- `data/metadata/<dataset_version>/data_dictionary.json`.
- `evaluation/results/<run_id>/data_coverage.csv` và các hình khảo sát.

**Hợp đồng dữ liệu `03 → 06`:**

| Trường | Ý nghĩa |
| --- | --- |
| `feature_record_id` | ID bất biến của một phiên bản đặc trưng |
| `ticker`, `fiscal_period_id`, `report_type` | Doanh nghiệp, kỳ và loại báo cáo |
| `feature_name`, `value`, `unit`, `formula_version` | Giá trị và định nghĩa phép tính |
| `source_observation_ids` | Toàn bộ quan sát nguồn đã dùng, có thể tách thành bảng lineage |
| `available_at` | Thời điểm sớm nhất được dùng phiên bản đặc trưng này |
| `quality_flags` | Thiếu đầu vào, mẫu số bằng 0 hoặc tình trạng chưa đối chiếu |

`available_at` của đặc trưng phải ít nhất bằng thời điểm lớn nhất của tất cả đầu vào. Giữ nhiều phiên bản theo thời gian: bước `06` chọn bộ đầu vào `as_of=decision_at` rồi lấy/tính đặc trưng từ đúng bộ đó. Không tính từ bảng mới nhất rồi chỉ gắn lại ngày công bố cũ.

Ví dụ: CFO Q2 = CFO lũy kế 6 tháng − CFO Q1. Bản CFO Q1 điều chỉnh sau `decision_at` không được dùng trong phép trừ ở thời điểm đó. Tương tự, tăng trưởng cùng kỳ cần lineage của cả hai kỳ. Khi một nguồn thay đổi, tạo phiên bản đặc trưng mới có thời điểm sử dụng mới.

**Điều kiện chuyển bước:** biết công thức, chất lượng và lineage của từng phiên bản đặc trưng; bước `06` đọc được cả `financial_features.parquet`, `feature_lineage.parquet` và provenance của `02`. Nếu không dựng được lịch sử đáng tin cậy, chế độ hồi cứu phải được ghi rõ.

### 04 — Xây dựng bộ câu hỏi NLP

**File:** `04_build_nlp_benchmark.ipynb`.

**Đầu vào:** dữ liệu, chỉ tiêu và từ điển ở bước `03`.

**Module cần viết:** `nlp/benchmark.py`.

**Thứ tự thực hiện:**

1. Xác định nhóm câu: lọc, tổng hợp, xếp hạng, so sánh cùng kỳ, chuỗi thời gian và câu thiếu thông tin.
2. Tạo khoảng 150–200 câu tiếng Việt, mã Pandas và kết quả chuẩn có người kiểm tra.
3. Lưu `question_id`, `query_type`, `template_family_id`, phiên bản dữ liệu và kết quả/hành động mong đợi.
4. Chia bộ few-shot examples, dev và test theo `template_family_id`: gom cả paraphrase và câu chỉ thay mã doanh nghiệp/năm từ cùng mẫu vào cùng split. Tạo đủ nhiều họ mẫu để có độ phủ các dạng truy vấn, lưu split cố định.
5. Chạy mã chuẩn trên snapshot cố định; kiểm tra đơn vị, phép tổng hợp và dung sai số học.
6. Với câu mơ hồ hoặc thiếu dữ liệu, ghi rõ cần hỏi lại hoặc trả thông báo nào.

**Đầu ra:** `evaluation/questions/<benchmark_version>/` chứa `examples.jsonl`, `dev.jsonl`, `test.jsonl`; đáp án ở `evaluation/ground_truth/<benchmark_version>/`; manifest tham chiếu snapshot dữ liệu.

**Hợp đồng chấm đáp án, lưu trong `configs/evaluation.yaml` trước khi so sánh:**

- Chấm kết quả và hành động; không yêu cầu mã Pandas giống hệt mã chuẩn.
- Mỗi câu xác định đơn vị, quy tắc làm tròn, `atol`/`rtol` theo loại chỉ tiêu và cách so sánh giá trị thiếu.
- Ghi rõ hàng có cần đúng thứ tự không. Top-k mặc định dùng khóa phụ như mã doanh nghiệp tăng dần để xử lý đồng hạng; câu yêu cầu lấy tất cả đồng hạng có chính sách riêng.
- Phân biệt kết quả bảng rỗng hợp lệ với thiếu dữ liệu nguồn. Ghi `expected_action` như `execute`, `clarify`, `no_data` hoặc `out_of_scope` và schema đầu ra mong đợi.
- Ví dụ “lợi nhuận năm X” cần định nghĩa chỉ tiêu và cách tổng hợp; câu thiếu kỳ cần có tiêu chí hỏi lại cụ thể.
- Bộ examples dùng làm few-shot, không phải train trọng số LLM. Dùng chung snapshot tài chính giữa các split là được; câu hỏi–đáp án test không được đưa vào prompt, kho ví dụ hoặc quá trình cải tiến.

**Đầu ra bổ sung:** `benchmark_manifest.json` lưu split theo họ mẫu, chính sách chấm và snapshot. Người viết bộ benchmark có thể tạo gold test ở bước này; quá trình phát triển `05` chỉ được dùng examples/dev.

**Điều kiện chuyển bước:** examples/dev dùng được, test và quy tắc chấm được chốt. Tình huống hỏi điểm rủi ro được kiểm tra tích hợp với mô hình ở bước `10`.

### 05 — Phát triển Text-to-Pandas

**File:** `05_text_to_pandas.ipynb`.

**Đầu vào:** dữ liệu bước `03`, examples/dev bước `04` và cấu hình LLM.

**Module cần viết:** `nlp/schema_linking/`, `nlp/prompts.py`, `nlp/generator.py`, `execution/runner.py`.

**Thứ tự thực hiện:**

1. Ánh xạ tên doanh nghiệp, ngành và thuật ngữ như “LNST”, “lãi ròng”.
2. Nhận diện chỉ tiêu, kỳ, đơn vị, phép so sánh và trường hợp cần hỏi lại.
3. Chạy baseline chỉ cung cấp schema.
4. Thử thêm từ điển, công thức và ví dụ đã kiểm chứng.
5. Sinh Pandas; kiểm tra AST/tập phép toán và thực thi trong container giới hạn thời gian, bộ nhớ, mạng và quyền ghi.
6. Cho sửa lỗi thực thi tối đa 1–2 lần; không thay đổi dữ liệu để làm câu trả lời hợp lệ.
7. Đánh giá trên dev, xem lỗi; chốt và lưu từng cấu hình ablation sẽ so sánh, cùng một LLM và điều kiện chạy.
8. Trả cấu trúc kết quả gồm mã, bảng/biểu đồ, nguồn, câu hỏi đã hiểu và lỗi nếu có.

Khóa LLM không được chuyển vào môi trường chạy mã sinh ra. Kiểm tra AST là lớp lọc bổ sung, cần đi cùng môi trường thực thi cô lập.

**Đầu ra:** từ điển thuật ngữ nằm trong mã (`nlp/terms.py`, `nlp/schema_linking/`), cấu hình phương pháp trong `configs/app.yaml` (`nlp`), đệm phản hồi LLM trong `data/llm_cache/`, kết quả dev ở `evaluation/results/nlp_bench_v2/nlp_dev/`.

Năm phương pháp (`rule_based`, `llm_schema`, `llm_dict`, `llm_full`, `hybrid`) dùng chung bộ thực thi; prompt và ví dụ few-shot ở `nlp/prompts.py`, lựa chọn mặc định của sản phẩm là `nlp.default_method` trong `configs/app.yaml` (`hybrid`, tự lùi về `rule_based` khi không có khóa LLM). Khóa đọc từ biến môi trường hoặc `.env` (Git bỏ qua), không bao giờ vào sandbox, log hay đệm.

**Điều kiện chuyển bước:** các dạng câu đã đăng ký chạy được, có kết quả dev và căn cứ kiểm tra. Bước này chỉ dùng examples/dev; test dùng ở `09`.

PandasAI là repo tham khảo/đối chứng. Prompt v3 hiện hướng tổng hợp và join sang SQL, nên cần kiểm chứng luồng của nhóm đáp ứng Text-to-Pandas. [Mã prompt tham khảo](https://github.com/sinaptik-ai/pandas-ai/blob/main/pandasai/core/prompts/templates/generate_python_code_with_sql.tmpl).

### 06 — Tạo dữ liệu dự báo và chia thời gian

**File:** `06_build_risk_dataset.ipynb`.

**Đầu vào bắt buộc:** các phiên bản đặc trưng và `feature_lineage` của `03`, provenance của `02`, quyết định tính khả thi của `01`. Bước này không phụ thuộc biến hoặc kết quả NLP của `05`.

**Module cần viết:** `risk/dataset.py`, `risk/splits.py` và hàm chọn dữ liệu point-in-time trong `data/`.

#### 06.1. Đặc tả một mẫu

| Trường | Định nghĩa |
| --- | --- |
| `sample_id` | ID ổn định theo doanh nghiệp, `decision_at`, kỳ đích và phiên bản định nghĩa mẫu |
| `decision_at` | Thời điểm dữ liệu được phép dùng để đưa ra dự báo |
| `window_period_ids` | 4 quý tài chính liên tiếp kết thúc tại quý `t` |
| `input_feature_record_ids` | Các phiên bản đặc trưng và lineage thực sự dùng |
| `target_period_start`, `target_period_end` | Đầu và cuối quý tài chính `t+1` |
| `label_available_at` | Thời điểm có đủ số liệu theo chính sách nhãn đã chốt |
| `label_source_ids` | Quan sát nguồn tạo nhãn, dùng cho chấm điểm; không đưa vào X |
| `protocol` | `before_period_end` hoặc chế độ nghiên cứu khác được ghi riêng |
| `eligible_for_comparison`, `exclusion_reason` | Cờ vào tập so sánh chung và lý do loại |

MVP tạo một mẫu cho mỗi doanh nghiệp/quý `t`: `decision_at` là thời điểm sớm nhất tất cả chỉ tiêu bắt buộc của cửa sổ đã có theo chính sách dữ liệu. Tại mốc đó, chọn đúng các phiên bản `available_at <= decision_at` và tính lại đặc trưng nếu cần. Các bản điều chỉnh sau mốc không được quay ngược vào cửa sổ.

Chốt chính sách ra quyết định này trước thí nghiệm; không tùy chọn ngày tốt nhất cho từng doanh nghiệp. Các mốc thời gian dùng cùng múi giờ và độ chính xác.

#### 06.2. Chọn rõ ý nghĩa của “cảnh báo sớm”

| Tuyên bố | Điều kiện cần |
| --- | --- |
| Dự báo trước khi quý bắt đầu | `decision_at < target_period_start` |
| Cảnh báo trước khi quý kết thúc | `decision_at < target_period_end` |
| Ước lượng trước công bố (nowcast) | `decision_at < label_available_at`; quý đích có thể đã kết thúc |

**MVP chọn `protocol=before_period_end`:** kỳ đích cố định là quý tài chính `t+1`; yêu cầu cả `decision_at < target_period_end` và `decision_at < label_available_at`. Báo số ngày từ quyết định đến cuối quý và đến khi nhãn được công bố. Không tuyên bố dự báo trước khi quý bắt đầu nếu mẫu không thỏa điều kiện đó.

Ví dụ giả lập: cửa sổ kết thúc Q4/2022, đủ thông tin ngày 20/04/2023, kỳ đích Q1/2023 đã kết thúc 31/03/2023. Mẫu này bị loại khỏi tập cảnh báo trước cuối quý. Có thể giữ trong tập nowcast riêng nếu còn trước công bố nhãn; không trộn hai chế độ trong bảng kết quả chính và không tự đổi kỳ đích thành Q2 để giữ mẫu.

Nếu không có đủ mẫu thỏa điều kiện, điều chỉnh phạm vi hoặc ghi nhận chỉ làm nghiên cứu hồi cứu. Có số liệu mới nhất nhưng thiếu lịch sử công bố/điều chỉnh không đủ để chứng minh cảnh báo sớm point-in-time.

#### 06.3. Nhãn và tập so sánh chung

`y=1` nếu **LNST và CFO phát sinh của quý đích đều âm**; `y=0` nếu có đủ hai chỉ tiêu và không đồng thời thỏa điều kiện. Thiếu kỳ đích thì không gán 0.

Chính sách nhãn MVP dùng bộ số liệu tương thích có thể xác định lần đầu cho quý đích; `label_available_at` là thời điểm muộn nhất trong các nguồn tạo bộ số liệu đó, kể cả nguồn cần để tách CFO lũy kế. Giữ `label_version`, không tự cập nhật nhãn bằng bản sửa mới nhất. Nếu đánh giá thêm theo số liệu điều chỉnh cuối cùng, tạo phiên bản nhãn và thí nghiệm riêng.

Nhãn này đo **trạng thái tài chính bất lợi**, bao gồm cả trạng thái âm kéo dài; chưa xác định thời điểm bắt đầu suy giảm và chưa phải nhãn phá sản. Muốn nghiên cứu sự khởi phát cần định nghĩa nhãn khác và thí nghiệm riêng.

MVP chọn **complete-case cho ba tín hiệu khai phá**: đủ dữ liệu hợp lệ để tính dấu CFO, nợ/tài sản và biên lợi nhuận ở cả 4 quý; đồng thời đủ chỉ tiêu cho persistence baseline. Không có NaN hoặc tỷ số không xác định trong các tín hiệu này. Lưu số mẫu bị loại theo ngành, kỳ và lý do trước/sau lọc.

Mọi phương pháp trong bảng đối chứng chính dùng đúng cùng `sample_id` đã lọc. Mẫu có nhãn còn thiếu tách vào suy luận. Dữ liệu thiếu ở một chỉ tiêu phụ có thể được impute trên train, nhưng không dùng imputer ở `08` để sửa ngược chuỗi ở `07`.

#### 06.4. Mốc thời gian để fit, chọn cấu hình và test

Tỷ lệ 60/20/20 chỉ là tham khảo. `configs/risk.yaml` và split manifest phải ghi các mốc cụ thể:

| Thành phần | Điều kiện kiểm tra |
| --- | --- |
| Mọi đầu vào | Toàn bộ quan sát nguồn có `available_at <= decision_at` |
| Train tại mốc `F=train_fit_cutoff` | Mẫu có quyết định trước F và nhãn đã biết trước F |
| Validation | Quyết định từ F trở đi; dự báo bằng thành phần fit từ train; chỉ dùng nhãn có `label_available_at < S` khi chọn cấu hình |
| `S=selection_cutoff` | Thời điểm thông tin mô phỏng để chốt phương pháp và ngưỡng, sau khi các nhãn validation được dùng đã biết |
| Test | `decision_at > S`; mô hình/ngưỡng giữ cố định, không dùng nhãn test khi chọn |
| Chấm test | Nhãn đã trưởng thành ở `evaluation_as_of`; mẫu chưa có nhãn báo riêng |

Các cutoff được áp dụng theo timestamp, không cắt tỷ lệ theo vị trí hàng của bảng nhiều doanh nghiệp. Kiểm tra ngày nhãn riêng vì bộ chia chuỗi theo thứ tự thông thường không thay thế hợp đồng thông tin công bố của thí nghiệm.

Giữa validation và test có thể có khoảng chờ để nhãn validation được công bố. Ví dụ validation gồm kỳ kết thúc tháng 9 nhưng nhãn đến giữa tháng 11 mới biết, thì không dùng toàn bộ validation đó để chọn mô hình cho test bắt đầu 01/11. Chọn S muộn hơn hoặc chỉ dùng phần validation đã đủ nhãn.

Đây là các cutoff thông tin của backtest. Manifest lưu riêng `executed_at` và `artifact_created_at` thực tế để tránh diễn giải rằng dự báo đã được phát hành trong quá khứ.

**Cùng doanh nghiệp có thể xuất hiện ở train và test**, vì mục tiêu là dự báo các kỳ tương lai của doanh nghiệp đã biết. Các cửa sổ dùng chung một phần lịch sử cũng được phép; điều cần kiểm tra là dữ liệu, nhãn và các bước fit không vượt cutoff. Đánh giá doanh nghiệp chưa từng thấy là thí nghiệm phụ với split riêng.

**Thứ tự thực hiện:** chọn chế độ khả thi → tạo cửa sổ point-in-time → áp dụng định nghĩa kỳ đích/nhãn → lọc cohort chung → chốt cutoff → kiểm tra điều kiện thời gian → lưu split và thống kê train/validation. Không dùng kết quả dự báo test để điều chỉnh các quyết định này.

**Đầu ra:**

- `data/features/<dataset_version>/risk/<split_version>/`: `train.parquet`, `validation.parquet`, `test.parquet`, `inference.parquet` và `excluded_samples.parquet`.
- `artifacts/manifests/<split_version>/split.json`: cutoff, chính sách nhãn, danh sách ID hoặc tham chiếu checksum.
- `splits/<split_version>/`: danh sách ID đã chốt nếu có quyền chia sẻ; không lưu số liệu tài chính trong Git. Nếu không chia sẻ được ID, lưu manifest và checksum cùng hướng dẫn lấy split qua nguồn có quyền.

**Điều kiện chuyển bước:** kiểm tra được lineage, thời điểm và cohort chung; train/validation đủ lớp để triển khai. Nếu không đủ, điều chỉnh dữ liệu trước khi đóng băng thiết kế; không gán lại nhãn hoặc chia ngẫu nhiên để làm đẹp kết quả.

### 07 — Khai phá mẫu tuần tự theo ngành

**File:** `07_mine_sequential_patterns.ipynb`.

**Đầu vào:** train và các ID eligible đã chốt ở `06`. Validation chỉ được biến đổi; test xử lý ở `09`.

**Module cần viết:** `mining/encode.py`, `mining/miner.py`, `mining/matching.py` và `mining/features.py`.

#### 07.1. Mã hóa và dữ liệu thiếu

1. Kiểm tra lại đủ ba tín hiệu của 4 quý. Nếu còn thiếu, dừng và trả lỗi hợp đồng dữ liệu; không so sánh NaN với ngưỡng để ra `"000"`.
2. Fit phân vị cao/thấp trên train, với hai encoder đối chứng: ngưỡng chung và ngưỡng theo ngành. Khử trùng lặp các `feature_record_id` khi fit phân vị để cửa sổ chồng nhau không nhân trọng số một quan sát.
3. Chốt định nghĩa từng bit: CFO < 0; nợ/tài sản > ngưỡng cao; biên lợi nhuận < ngưỡng thấp. Điểm đúng bằng ngưỡng không bật bit; lưu mức phân vị, số mẫu và fallback cho ngành ít dữ liệu.
4. Mỗi quý là một token string `"000"`–`"111"`, giữ số 0 ở đầu. Các tín hiệu đồng thời không bị tạo thứ tự giả.
5. Với suy luận thiếu tín hiệu: không mã hóa hoặc khớp mẫu; service trả `insufficient_data` hoặc gọi mô hình số dự phòng đã kiểm chứng và đánh dấu rõ. Những mẫu này không được ghép vào chỉ số của cohort chính.

#### 07.2. Quy tắc mẫu, matching, support và growth rate

**MVP chốt mẫu liền quý**, dài 2 hoặc 3 trạng thái trong cửa sổ 4 quý. Gap là chênh lệch chỉ số quý và bằng 1; số quý bỏ qua bằng 0. Nếu sau này cho phép bỏ qua quý, tạo phiên bản quy tắc/thí nghiệm khác.

Adapter Seq2Pat gắn thuộc tính chỉ số quý và ràng buộc gap tương ứng; giới hạn độ dài mẫu riêng. Hàm `matches_pattern` của dự án phải tái hiện đúng ràng buộc này ở bước khai phá, tạo đặc trưng, đánh giá và demo. Không mặc định hàm matching không ràng buộc của thư viện sẽ giữ các điều kiện đã khai phá.

Ví dụ cần kiểm tra trước khi chạy dữ liệu thật, với mẫu `["100", "110"]`:

| Chuỗi | Kết quả MVP |
| --- | --- |
| `["000", "100", "110", "111"]` | Khớp |
| `["100", "000", "110", "111"]` | Không khớp vì có quý chen giữa |
| `["100", "110", "100", "110"]` | Khớp, đóng góp support đúng một cửa sổ |
| Chuỗi có token thiếu/unknown | Không đưa vào khai phá MVP |

Với một tập cửa sổ D, `count_D(p)` là số `sample_id` có ít nhất một lần khớp; `support_D(p)=count_D(p)/len(D)`. Ba chuỗi đầy đủ trong bảng trên cho count=2, support=2/3. Số lần khớp lặp lại trong một cửa sổ không làm tăng support.

- Bộ mẫu phổ biến chung lấy ứng viên từ train gộp bằng ngưỡng số cửa sổ và số doanh nghiệp.
- Bộ emerging chung lọc ứng viên theo nhãn train, dùng `GR(p)=support_risk(p)/support_normal(p)`.
- Bộ emerging theo ngành dùng train của ngành g, tính cả tử và mẫu trong đúng ngành: `GR_g(p)=support_g,risk(p)/support_g,normal(p)`. Chỉ khớp đặc trưng ngành cho mẫu của ngành đó.
- Nếu một nhóm không có cửa sổ, không tính GR cho nhóm đó; dùng phương án dự phòng. Nếu support_normal=0 và support_risk>0, lưu `zero_normal_support=true`, `growth_rate=null` và chỉ xét khi đủ số cửa sổ/doanh nghiệp rủi ro tối thiểu.
- Ngưỡng khởi đầu có thể là 5 cửa sổ, 3 doanh nghiệp, GR≥2; với emerging, số hỗ trợ tối thiểu xét trong nhóm rủi ro. Chọn cấu hình cuối trên validation ở `08`, giữ cùng tập cấu hình ứng viên cho các đối chứng tương ứng.

Quy tắc adapter cần lưu và kiểm tra: Seq2Pat trả hàng `[event_1, ..., event_n, frequency]`; tách `tokens=row[:-1]` và `count=row[-1]`. `min_frequency=5` kiểu int là 5 chuỗi; `0.2` kiểu float là tỷ lệ 20%; `1` và `1.0` có ý nghĩa khác nhau. MVP truyền `min_count` kiểu int sau khi xác định cohort; nếu nhận tỷ lệ, quy đổi sang số lượng với quy tắc làm tròn đã chốt. [Seq2Pat API](https://fidelity.github.io/seq2pat/api.html), [mã nguồn get_patterns](https://github.com/fidelity/seq2pat/blob/master/sequential/seq2pat.py).

**Thứ tự thực hiện:** kiểm tra cohort → fit encoder train → mã hóa → khai phá ứng viên → đếm lại bằng matching chung → tính support/GR và lọc → tạo đặc trưng train/validation → lưu cả bộ đối chứng cần dùng.

**Đầu ra:**

- `artifacts/patterns/<pattern_version>/<method_id>/encoder.json`, `patterns.json` và `matching_config.json`.
- `data/features/<dataset_version>/patterns/<pattern_version>/<method_id>/`: đặc trưng có `sample_id`.
- Manifest chỉ ra split, cohort, encoder, nguồn ứng viên và cấu hình matching.

**Điều kiện chuyển bước:** các ví dụ nhỏ đúng; tần suất thư viện và count do matcher tính thống nhất; không có thiếu dữ liệu bị mã hóa thành trạng thái bình thường. Không có mẫu đạt điều kiện là kết quả hợp lệ, cần ghi nhận và dùng dự phòng.

### 08 — Huấn luyện và chọn mô hình rủi ro

**File:** `08_train_risk_model.ipynb`.

**Đầu vào:** train/validation cùng cohort từ `06`, các encoder và bộ mẫu đối chứng từ `07`.

**Module cần viết:** `risk/train.py`, `risk/predict.py` và `risk/baselines.py`.

#### 08.1. Các đối chứng bắt buộc

Gọi H là cùng một vector chỉ tiêu số của 4 quý, cùng thứ tự lag và công thức. Mô hình có mẫu đều được dùng H.

| ID | Cấu hình | Câu hỏi kiểm chứng |
| --- | --- | --- |
| P0 | Persistence: lấy trạng thái LNST và CFO cùng âm của quý gần nhất đã biết | Mô hình có vượt được dự đoán trạng thái cũ tiếp tục? |
| B0 | Logistic Regression với chỉ tiêu quý mới nhất | Mức nền đơn giản |
| B1 | Logistic Regression với H, không có mẫu | Lợi ích của lịch sử 4 quý |
| B2 | H + mẫu phổ biến chung, encoder chung | Giá trị bổ sung của mẫu |
| B3 | H + mẫu emerging chung, encoder chung | Tác động của cơ chế emerging |
| C1 | H + encoder theo ngành, emerging vẫn khai phá gộp | Tách tác động của ngưỡng theo ngành |
| B4 | H + emerging khai phá riêng theo ngành, encoder theo ngành | Tác động của khai phá riêng theo ngành so với C1 |

C1 và B4 dùng cùng encoder theo ngành; B2 và B3 dùng cùng encoder chung. So B3→C1 đánh giá phần ngưỡng ngành, C1→B4 đánh giá phần khai phá theo ngành. Không chỉ thay hai thành phần cùng lúc rồi quy toàn bộ cải thiện cho một thành phần.

Tất cả dùng cùng `sample_id`, nhãn và quy trình lựa chọn cấu hình. Nếu dùng mã ngành như đặc trưng số/one-hot, áp dụng nhất quán cho các mô hình số. Báo riêng số cửa sổ và số doanh nghiệp để không nhầm số cửa sổ chồng nhau với số mẫu độc lập.

Persistence dùng đúng số liệu quý gần nhất biết ở `decision_at`; không dùng số liệu quý đích. P0 trả điểm 0/1, ngưỡng cố định; các chỉ số theo xếp hạng từ điểm nhị phân phải được diễn giải theo giới hạn đó.

#### 08.2. Fit và đóng băng các phương pháp

1. Join bằng `sample_id`; loại nhãn, kỳ đích và thông tin tương lai khỏi X.
2. Fit tiền xử lý và Logistic Regression trên train có nhãn trưởng thành trước F. Imputer chỉ áp dụng cho chỉ tiêu phụ còn thiếu; ba tín hiệu tạo chuỗi đã hợp lệ từ `06–07`.
3. Áp dụng cùng ngân sách chọn tham số, seed và tiêu chí validation cho các phương pháp tương ứng.
4. Dùng validation có nhãn trước S để chọn regularization, cân bằng lớp, ngưỡng GR và ngưỡng cảnh báo. Chốt tiêu chí, ví dụ PR-AUC chọn mô hình và F1 chọn ngưỡng; quy tắc xử lý đồng điểm cũng lưu trong cấu hình.
5. Lưu mô hình đã fit và ngưỡng cho **mọi phương pháp sẽ báo cáo**, kể cả baseline/persistence. MVP giữ fit train, không refit train+validation trước test.
6. Tải lại từng bundle bằng kernel mới; kiểm tra thứ tự đặc trưng, phiên bản và kết quả dự báo.

**Đầu ra:**

- `artifacts/models/<experiment_id>/methods/<method_id>/`: mô hình hoặc quy tắc P0, tiền xử lý, tên/thứ tự feature, encoder, mẫu, matching, ngưỡng, fallback và manifest.
- `artifacts/manifests/<experiment_id>/comparison_registry.json`: toàn bộ phương pháp để `09` chấm.
- `artifacts/manifests/<experiment_id>/selected_model.json`: phương pháp phục vụ sản phẩm; có thể chỉ là một phần của registry.
- `evaluation/results/<run_id>/risk_validation.csv`: chỉ số và cấu hình đã thử.

**Điều kiện chuyển bước:** mọi phương pháp trong registry đều có bundle tải được, truy ngược train/validation và cutoff; S sớm hơn quyết định test đầu tiên. Cùng yêu cầu lưu cấu hình ablation áp dụng cho NLP từ `05`.

Điểm mô hình chỉ gọi là xác suất nếu đã kiểm tra hiệu chỉnh. Dữ liệu thiếu hoặc ngành không đủ điều kiện dùng phương án dự phòng đã kiểm chứng, hoặc trả chưa đủ dữ liệu; ghi rõ phương án trong kết quả.

### 09 — Đánh giá cuối và phân tích lỗi

**File:** `09_evaluate.ipynb`.

**Đầu vào:** registry và bundle NLP từ `05`; registry rủi ro và mọi bundle từ `08`; test và chính sách chấm đã đóng băng.

**Module cần viết:** `evaluation/nlp.py`, `evaluation/risk.py`.

**Bước này chỉ tải → biến đổi bằng thành phần đã fit → dự đoán → chấm.** Không fit/refit, khai phá lại, chọn ngưỡng hoặc sửa prompt. Thiếu bundle thì dừng, quay lại chuẩn bị ở `05`/`08` trước khi đọc kết quả test.

**Thứ tự thực hiện:**

1. Kiểm tra registry, manifest, cutoff và checksum cohort; test của mọi phương pháp phải có cùng ID.
2. Chạy từng cấu hình NLP trên đúng snapshot, chấm theo hợp đồng ở `04`.
3. Biến đổi test rủi ro bằng encoder/mẫu/tiền xử lý đã lưu; dự báo mọi baseline và mô hình.
4. Chấm tập cảnh báo trước cuối quý riêng; nếu có nowcast/hồi cứu, lưu bảng khác và diễn giải theo chế độ đó.
5. Tổng hợp theo dạng câu, ngành, số mẫu/lớp và thời gian dẫn trước. Báo cả tỷ lệ bị loại vì thiếu dữ liệu hoặc không đáp ứng điều kiện thời gian.
6. Phân tích sai và xuất bảng/hình; việc sửa phương pháp từ những lỗi test này thuộc vòng nghiên cứu tiếp theo, không còn là đánh giá độc lập trên cùng test.

| Phần | Chỉ số |
| --- | --- |
| NLP | Execution Accuracy, accuracy hành động, tỷ lệ thực thi, độ trễ và chi phí; ghi rõ mẫu số |
| Rủi ro | PR-AUC theo định nghĩa metric đã chốt, precision, recall, F1 tại ngưỡng lưu sẵn; theo ngành và số mẫu từng lớp |
| Thời gian/phạm vi | Ngày từ quyết định đến cuối kỳ/công bố; tỷ lệ bao phủ sau lọc và số mẫu không đủ dữ liệu |

Execution Accuracy chấm câu yêu cầu thực thi theo kết quả, đơn vị, dung sai và thứ tự quy định, không so chuỗi code. Báo accuracy hành động trên các câu hỏi lại/thiếu dữ liệu; nếu báo điểm tổng hợp phải công bố công thức. Nếu một tập thiếu lớp, ghi rõ chỉ số không xác định thay vì gán 0. Có thể lấy mẫu lại theo doanh nghiệp để ước lượng độ bất định vì các cửa sổ cùng doanh nghiệp phụ thuộc nhau.

**Đầu ra:** `evaluation/results/<run_id>/final/` có dự đoán từng phương pháp, ID cohort, metrics, phạm vi thời gian và phân tích lỗi; manifest ghi đúng registry đã dùng.

**Điều kiện chuyển bước:** tái tạo chấm điểm được từ các bundle có sẵn; kết luận trung thực cả khi mẫu tuần tự không vượt persistence hoặc baseline lịch sử.

### 10 — Chạy thử trợ lý hoàn chỉnh

**File:** `10_assistant_demo.ipynb`.

**Đầu vào:** bản `analytics_only` dùng snapshot và bundle NLP sau `05`; bản đầy đủ dùng thêm mẫu/mô hình đã chọn ở `08`. Dùng tình huống demo riêng, không dùng test để chỉnh service.

**Module cần viết:** `assistant/service.py`, `explanation/formatter.py`; tái sử dụng các module NLP, thực thi và dự báo.

**Thứ tự thực hiện:**

1. Tải trợ lý theo các phiên bản cụ thể và chế độ hoạt động. Bản chỉ hỏi số liệu trả rõ chức năng dự báo chưa được cấu hình nếu người dùng hỏi rủi ro.
2. Thử câu hỏi số liệu, xếp hạng, so sánh và chuỗi dấu hiệu.
3. Thử hỏi cảnh báo tại một thời điểm có đủ dữ liệu.
4. Kiểm tra phân tuyến: hỏi số liệu gọi Pandas; hỏi rủi ro gọi mô hình, rồi lọc/xếp hạng kết quả bằng Pandas khi cần.
5. Hiển thị điểm, `decision_at`, khoảng thời gian đích, protocol, ngưỡng, mẫu khớp, chỉ tiêu và nguồn. Kiểm tra các mốc thời gian của `06` trước khi gọi một kết quả là cảnh báo trước cuối quý.
6. Thử thiếu dữ liệu, câu mơ hồ và mô hình dự phòng; lưu tình huống demo.

Ví dụ API dự kiến, chưa được triển khai:

```python
from financial_assistant.assistant.service import FinancialAssistant

assistant = FinancialAssistant.from_config(root / "configs" / "app.yaml")
answer = assistant.ask(
    "Doanh nghiệp nào trong ngành thép có dấu hiệu suy giảm?",
    as_of=demo_cutoff,
)
display(answer.table)
print(answer.explanation)
```

`demo_cutoff` là mốc dữ liệu cụ thể từ cấu hình demo. Service chọn dữ liệu point-in-time và bundle có cutoff phù hợp; nếu chỉ có snapshot mới nhất, trả rõ chế độ hồi cứu. LLM diễn đạt từ căn cứ; điểm rủi ro lấy từ mô hình đã lưu.

**Đầu ra:** `reports/demo/<run_id>/scenarios.jsonl` và kết quả minh họa.

**Điều kiện chuyển bước:** luồng câu hỏi → kết quả → căn cứ gọi được qua một service. Web app import service này trực tiếp; khi chat không cần chạy lần lượt notebook hoặc huấn luyện lại.

### 11 — Xuất tài nguyên báo cáo

**File:** `11_export_report.ipynb`.

**Đầu vào:** kết quả cuối `09`, demo `10` và các manifest liên quan.

**Module cần viết:** `evaluation/reporting.py`.

Notebook này chỉ tổng hợp tệp kết quả, không gọi lại LLM, mô hình hoặc khai phá để tạo số liệu mới. Thiếu kết quả thì báo cần chạy bước nào trước.

**Thứ tự thực hiện:**

1. Tổng hợp độ phủ, số mẫu từng tập, chỉ số và cấu hình.
2. Xuất bảng CSV/LaTeX, hình chất lượng cao và mẫu chuỗi minh họa.
3. Chuẩn bị thông tin nhãn, mốc thời gian và giới hạn dữ liệu cho phần phương pháp.
4. Gom tài nguyên slide/video, xuất manifest bộ kết quả cuối.
5. Kiểm tra số liệu giữa bảng, hình và nội dung demo nhất quán.

**Đầu ra:** `reports/figures/`, `reports/paper/tables/`, tài nguyên trong `reports/demo/` và manifest tổng kết.

**Điều kiện hoàn thành:** tài nguyên xuất được từ kết quả đã lưu. Viết nội dung báo cáo, làm slide và quay video vẫn là đầu việc riêng.

## 5. Cây cấu trúc thực tế

```text
.
├── notebooks/                 # 00–13, mỗi notebook một bước; chạy lại: python scripts/check_notebooks.py
├── src/financial_assistant/   # package dùng chung (notebook, script, web app cùng import)
│   ├── utils/                 # đường dẫn, cấu hình, chẩn đoán môi trường, seed
│   ├── data/                  # thu thập (collect, adapters/cafef), ICB (reference), chuẩn hóa, BCTC năm, đặc trưng
│   ├── nlp/                   # semantic parser, sửa lỗi gõ/viết tắt, sinh Pandas, LLM (Gemini), benchmark
│   │   └── schema_linking/    # catalog cột, doanh nghiệp, ngành
│   ├── execution/             # kiểm tra AST + sandbox tiến trình riêng
│   ├── mining/                # mã hóa chuỗi sự kiện, khai phá mẫu nổi bật theo ngành
│   ├── risk/                  # tập dữ liệu dự báo, mô hình B0–C1, pipeline
│   ├── evaluation/            # chấm NLP, McNemar/Holm, nhiễu giữ nghĩa, chỉ số rủi ro
│   ├── explanation/           # diễn giải câu trả lời và tín hiệu rủi ro
│   ├── assistant/             # điều phối hỏi đáp cho web app
│   └── reporting.py           # bảng LaTeX và hình cho báo cáo
├── scripts/                   # điểm vào dòng lệnh, gọi qua Makefile
├── app/                       # server.py (HTTP + API JSON) và static/ (giao diện)
├── configs/                   # data_market, normalization_market, data_annual, features, risk, evaluation, app, setup
│   └── universes/             # ba danh sách mã có SHA-256
├── data/                      # (Git bỏ qua) raw/, metadata/, processed/, features/, llm_cache/
├── artifacts/
│   ├── manifests/             # manifest checksum của từng phiên bản dữ liệu/kết quả
│   ├── models/, patterns/     # (risk_519_v2) mô hình và mẫu tuần tự đã chốt
├── evaluation/
│   ├── questions/, ground_truth/   # nlp_bench_v2 (sinh từ khuôn), nlp_stress_v1–v3 (viết tay)
│   └── results/               # (Git bỏ qua) nlp_bench_v2/, risk_519_v2/, notebook_checks/
├── tests/                     # data/, nlp/, execution/, mining/, risk/, evaluation/ (pytest, offline)
├── reports/                   # paper/ (ACL), slides/, figures/, demo/
├── docs/data_pipeline_00_02.md
├── Makefile, pyproject.toml, .env.example, README.md, pipeline.md
```

Mã nằm trong `src/financial_assistant/`, tệp dữ liệu ở `data/` cấp gốc. Tương tự, module `evaluation/` chứa hàm đánh giá, còn thư mục `evaluation/` cấp gốc chứa câu hỏi, đáp án và kết quả. Mỗi lớp dữ liệu chỉ giữ phiên bản đang dùng; các phiên bản thử nghiệm trước đó đã được xóa sau khi bị thay thế. Riêng các thư mục `*_prefix` trong kết quả NLP là bằng chứng giữ lại có chủ đích: kết quả chụp trước khi sửa parser.

## 6. Khi thay đổi một bước, chạy lại những gì?

| Thay đổi | Các bước bị ảnh hưởng |
| --- | --- |
| Nguồn, dữ liệu thô, cách chuẩn hóa | `02 → 03` rồi các bước phụ thuộc; đáp án NLP cần tái tạo trên snapshot mới |
| Công thức chỉ tiêu | `03` trở đi ở cả hai nhánh; tăng phiên bản dữ liệu |
| Prompt hoặc từ điển NLP | `05` trên dev và kiểm tra `10`; đánh giá cuối theo quy trình test |
| Lineage, nhãn, kỳ đích, decision protocol hoặc cutoff | `06 → 07 → 08` rồi đánh giá/tích hợp; tăng phiên bản split/thí nghiệm |
| Encoder, ngưỡng ngành, khớp mẫu | `07 → 08` rồi đánh giá/tích hợp |
| Tham số mô hình | `08` trên train/validation; sau khi khóa mới đánh giá cuối |
| Giao diện | Kiểm tra `10` và ứng dụng, dùng lại artifact |
| Trình bày bảng/hình | `11` |

Nhánh không đổi đầu vào có thể dùng lại artifact đã kiểm tra phiên bản. Nếu đã xem test rồi mới chỉnh phương pháp, ghi lại lịch sử thực nghiệm và giữ đánh giá độc lập cho kết luận mới khi cần.

## 7. Lịch triển khai và phân công

Lịch đề xuất giả định khoảng 8 tuần làm việc; điều chỉnh để có MVP và số liệu sơ bộ trước tuần học 14–15. Tuần triển khai và tuần học là hai cách đánh số khác nhau.

| Tuần triển khai | Notebook ưu tiên | Mốc kiểm tra |
| --- | --- | --- |
| 1 | `00–01` | Import package, thử khai phá, có dữ liệu mẫu |
| 2 | `02–03` | Chuẩn hóa đúng, có chỉ tiêu và độ phủ |
| 3 | `04–05` và bản đầu `10` | Hỏi tiếng Việt → Pandas → service, có baseline |
| 4 | `06` và cải tiến `05` | Chốt hợp đồng point-in-time, cohort, nhãn và cutoff |
| 5 | `07–08` | Có mẫu, persistence và baseline lịch sử bắt buộc |
| 6 | `08` và bản đầy đủ `10` | Lưu mọi đối chứng, chốt cấu hình validation, tích hợp |
| 7 | `09` và `11` | Đánh giá cuối, xuất bảng/hình, viết báo cáo |
| 8 | `10–11` và giao diện | Hoàn thiện slide, video và khả năng chạy lại |

Nếu có 4 thành viên: chia dữ liệu (`01–03`), NLP (`04–05`), khai phá/dự báo (`06–08`), tích hợp/đánh giá (`09–11` và `app/`). Mọi người cùng làm bước `00` và kiểm chứng phần mình; điều chỉnh theo số thành viên thực tế.

Commit theo đầu việc có ý nghĩa và giữ tác giả đóng góp khi merge. Notebook đưa lên Git cần đầu ra gọn, nhận xét hữu ích và không chứa bí mật. Với dữ liệu lớn hoặc không có quyền chia sẻ, cung cấp bộ mẫu phù hợp và hướng dẫn tái tạo.

## 8. Điều kiện hoàn tất và sản phẩm nộp

Dự án hoàn tất khi:

- Từng notebook chạy được bằng kernel mới với đầu vào đã khai báo.
- Dữ liệu, prompt, mẫu và mô hình có phiên bản để truy ngược.
- Text-to-Pandas được đánh giá bằng đáp án chuẩn.
- Cảnh báo đáp ứng protocol đã chọn, lineage và cutoff; nowcast hoặc đánh giá hồi cứu được tách rõ.
- Dữ liệu thiếu không trở thành trạng thái bình thường; mọi đối chứng dùng chung cohort.
- Có persistence, baseline lịch sử 4 quý và bundle cho mọi phương pháp cần so sánh.
- Có đối chứng cho đóng góp của từ điển, chuỗi, emerging và ngành.
- Giao diện gọi package, dùng artifact đã lưu và trả căn cứ kiểm tra được.
- Có đủ sản phẩm theo `de_bai.md`.

Yêu cầu nộp:

| Sản phẩm | Yêu cầu |
| --- | --- |
| GitHub | Lịch sử commit thường xuyên; mỗi thành viên có ít nhất một commit có ý nghĩa trên `main` |
| Báo cáo | PDF theo ACL format LaTeX, tối đa 10 trang |
| Thuyết trình | Tối đa 20 slides; mọi thành viên đều trình bày |
| Video | Demo sản phẩm 2–3 phút |
| Tiến độ | Báo cáo và trao đổi trên lớp tuần học 14–15 |

Xác nhận cách tính tài liệu tham khảo/phụ lục trong giới hạn trang với giảng viên; bản đầu giữ tổng PDF trong 10 trang.

PandasAI hỗ trợ tham khảo luồng hỏi đáp dữ liệu, Seq2Pat hỗ trợ khai phá chuỗi. Phần nhóm phát triển gồm dữ liệu Việt Nam, ánh xạ tiếng Việt, thực thi Pandas, cơ chế ngành, growth rate và bộ đánh giá. Khi tái sử dụng mã, ghi nguồn và giữ giấy phép. [PandasAI LICENSE](https://github.com/sinaptik-ai/pandas-ai/blob/main/LICENSE), [Seq2Pat LICENSE](https://github.com/fidelity/seq2pat/blob/master/LICENSE.md).

## 9. Kết quả rà soát các nhận xét

Các nhận xét chính đều có cơ sở và đã được tiếp thu. Một số góp ý là đặc tả thêm cho ý đã có; các điểm về lineage, thời gian kỳ đích, xử lý thiếu và đối chứng lịch sử là thay đổi cần thiết trước khi viết code.

| Nhận xét | Kết luận và cách xử lý |
| --- | --- |
| Hợp đồng `03 → 06` thiếu nguồn/thời điểm | Đồng ý; thêm khóa phiên bản, lineage mọi đầu vào và lựa chọn as-of |
| Quý tiếp theo có thể đã kết thúc | Đồng ý; MVP chọn trước cuối quý, giữ target t+1 cố định và loại mẫu muộn; nowcast tách riêng |
| Split cần mốc fit và nhãn trưởng thành | Đồng ý; chốt F, S, evaluation cutoff và điều kiện thông tin cho từng tập |
| NaN có thể bị mã hóa thành `"000"` | Đồng ý; complete-case trước mining, có thống kê loại và fallback khi suy luận |
| Baseline lịch sử 4 quý phải bắt buộc | Đồng ý; B1 là đối chứng chính trước khi đánh giá giá trị mẫu |
| Nhãn hiện tại chưa đo khởi phát suy giảm | Đồng ý; giữ proxy trạng thái bất lợi cho MVP và thêm P0 persistence |
| Chấm benchmark cần hợp đồng cụ thể | Đồng ý; split họ mẫu, chốt đơn vị/dung sai/thứ tự/đồng hạng và chấm hành động |
| Bước `09` cần đủ đối chứng đã fit | Đồng ý; `05/08` lưu registry mọi phương pháp, tách cấu hình sản phẩm |
| Gap/support/GR và adapter cần rõ | Đồng ý; chốt mẫu liền quý, support một lần mỗi cửa sổ và kiểm tra định dạng Seq2Pat |

Hai điểm không cần áp dụng máy móc: cùng doanh nghiệp/cửa sổ lịch sử giao nhau giữa các tập không tự gây leakage; dùng chung snapshot cho benchmark NLP không tự làm lộ test. Kiểm tra nằm ở cutoff thông tin, thao tác fit/chọn cấu hình và việc giữ test ngoài vòng cải tiến.

### Các kiểm tra cần triển khai trước thí nghiệm đầy đủ

1. Sửa CFO Q1 sau `decision_at` không làm thay đổi CFO Q2 đã tính cho mốc đó.
2. Mẫu Q4/2022 đủ dữ liệu 20/04/2023 không lọt vào cohort trước cuối Q1/2023.
3. Nhãn validation công bố sau S không được dùng để chọn cấu hình tại S.
4. Một tín hiệu thiếu làm cửa sổ không eligible, không tạo token `"000"`.
5. Matcher phân biệt liền quý/bỏ qua quý; nhiều lần khớp chỉ tăng count một lần.
6. Adapter tách đúng token/tần suất; phân biệt `min_frequency=1` và `1.0`.
7. Tập `sample_id` của persistence, baseline lịch sử và mọi phương pháp khớp nhau.
8. Mọi bundle trong registry tải lại được; `09` không gọi `fit` hoặc khai phá.
9. Paraphrase và câu chỉ đổi mã/năm cùng họ không rơi sang các split NLP khác nhau.
10. `11` chỉ đọc kết quả đã lưu; chạy lại không phát sinh yêu cầu LLM hoặc huấn luyện.

Các mục trên là yêu cầu kiểm chứng khi triển khai, chưa phải các kiểm tra đã chạy trên mã nguồn dự án.


## 12 — Hội thoại có ngữ cảnh

Notebook `12_conversation.ipynb` gọi module `nlp/conversation.py` và `assistant/conversation.py` dùng chung với web: bổ sung mã/chỉ tiêu/kỳ cho câu nối tiếp, xử lý kỳ trước, thêm doanh nghiệp, hỏi lại khi đại từ mơ hồ và xóa phiên. Dùng dữ liệu hiện có, chạy demo bằng luật, không gọi Gemini hoặc train lại. Mỗi cell có markdown mô tả mục tiêu. Kiểm thử số liệu và cách ly phiên nằm ở `tests/nlp/test_conversation.py`; kiểm thử giao diện ở `tests/app/test_conversation_ui.cjs`. Xem [thiết kế và giới hạn](docs/conversation.md).


## 13 — Hỏi tiếp trên bảng kết quả

Notebook `13_result_context.ipynb` gọi module `nlp/result_context.py` dùng chung với web để kiểm tra tham chiếu `trong số đó`, `những công ty trên`, chọn công ty theo thứ tự, giữ đúng kỳ và phạm vi. Mỗi phiên chỉ giữ tối đa 100 mã và metadata kỳ/thứ tự/chỉ tiêu, không sao chép bảng số liệu; bảng rỗng, bị cắt hoặc quá lớn được hỏi lại. Có markdown trước từng cell; chạy offline với dữ liệu hiện có. Xem [thiết kế và giới hạn](docs/result-context.md).
