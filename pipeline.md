# Pipeline phát triển theo module và notebook

> Bản thiết kế cập nhật ngày 28/11/2026. Mỗi notebook là một bước có đầu vào, đầu ra và điều kiện hoàn thành rõ ràng. Các tên hàm, cấu hình và tệp kết quả dưới đây là đề xuất để triển khai; hiện dự án mới có tài liệu và khung thư mục.

## 1. Mục tiêu và phạm vi

**Tên đề tài:** Trợ lý truy vấn báo cáo tài chính tiếng Việt kết hợp khai phá mẫu tuần tự theo ngành để cảnh báo sớm rủi ro doanh nghiệp.

Hai mục tiêu cần đánh giá:

1. **NLP:** chuyển câu hỏi tiếng Việt thành mã Pandas, thực thi và trả kết quả đúng. Đánh giá tác động của từ điển tài chính, công thức và ví dụ truy vấn.
2. **Cảnh báo:** khai phá các mẫu tuần tự phân biệt nhóm kết quả theo ngành, dùng mẫu làm đặc trưng để dự báo trạng thái suy giảm ở quý tiếp theo.

Phạm vi ban đầu đề xuất: 60–120 doanh nghiệp thuộc 2–3 ngành phi tài chính, khoảng 20–24 quý nếu thu thập được. Chốt quy mô sau khảo sát độ phủ và nhãn. Bản đầu dùng LLM có sẵn và Logistic Regression; chưa cần fine-tune LLM, OCR toàn bộ PDF hoặc cập nhật thời gian thực.

**Dùng mỗi notebook cho một bước là hợp lý.** Các thuật toán và hàm dùng chung được viết trong module; notebook gọi các hàm đó, kiểm tra và trình bày kết quả. Streamlit sau này gọi cùng bộ module và các mô hình đã lưu.

## 2. Nguyên tắc tổ chức

| Thành phần | Trách nhiệm |
| --- | --- |
| `src/financial_assistant/` | Mã xử lý dữ liệu, NLP, khai phá, dự báo và đánh giá |
| `notebooks/` | Điều phối từng bước, xem dữ liệu, chạy thí nghiệm và ghi nhận xét |
| `configs/` | Công thức, tham số, nguồn dữ liệu và mốc thời gian |
| `data/` | Dữ liệu gốc, dữ liệu chuẩn và các đặc trưng theo phiên bản |
| `artifacts/` | Prompt, từ điển, encoder, mẫu, mô hình và manifest đã lưu |
| `app/` | Giao diện Streamlit gọi package để trả lời câu hỏi |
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

Lần đầu triển khai có thể đi theo số thứ tự. Về dữ liệu, nhánh NLP và nhánh dự báo tách ra sau bước `03`:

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

Bước `10` có thể chạy sớm bằng các tình huống demo riêng để kiểm tra tích hợp. Chọn cấu hình bằng dev/validation rồi mới đánh giá test ở bước `09`.

## 4. Chi tiết từng notebook

### 00 — Thiết lập môi trường

**File:** `00_setup.ipynb`.

**Đầu vào:** cấu hình, package và dependencies sau khi được triển khai.

**Module cần viết:** `utils/paths.py`, `utils/config.py`, `utils/reproducibility.py`.

**Thứ tự thực hiện:**

1. Hiển thị phiên bản Python, đường dẫn kernel, gốc dự án và thư viện.
2. Import `financial_assistant`; đọc cấu hình và kiểm tra các thư mục.
3. Thử Pandas trên bảng nhỏ và Seq2Pat trên chuỗi minh họa.
4. Kiểm tra môi trường thực thi mã cô lập; thử LLM bằng một yêu cầu nhỏ khi đã cấu hình khóa.
5. Lưu thông tin môi trường và ghi rõ phần chưa được cấu hình.

**Đầu ra:** `artifacts/manifests/<run_id>/environment.json`.

**Điều kiện chuyển bước:** import được package, xác định đúng đường dẫn. Có thể làm dữ liệu khi chưa có LLM; phải hoàn tất LLM và môi trường thực thi trước bước `05`.

Stack đề xuất: Python 3.11, Pandas, Parquet, scikit-learn, Seq2Pat, Jupyter, Streamlit và Docker. Khóa phiên bản sau khi thử. Seq2Pat có yêu cầu Cython/C++; kiểm tra sớm và dùng Docker/WSL nếu cần. [Tài liệu cài đặt](https://fidelity.github.io/seq2pat/installation.html).

### 01 — Thu thập dữ liệu

**File:** `01_collect_data.ipynb`.

**Đầu vào:** danh sách doanh nghiệp/ngành, khoảng thời gian và cấu hình nguồn.

**Module cần viết:** `data/adapters/` và `data/collect.py`.

**Thứ tự thực hiện:**

1. Thử 5–10 mã; kiểm tra đủ bảng cân đối, kết quả kinh doanh và lưu chuyển tiền tệ.
2. Lấy thông tin ngành, kỳ, đơn vị, loại báo cáo và nguồn.
3. Đối chiếu một số kỳ với báo cáo doanh nghiệp công bố.
4. Lưu ngày công bố, ngày thu thập và phiên bản điều chỉnh nếu có.
5. Mở rộng khi nguồn đáp ứng; ghi các mã/kỳ bị lỗi để có thể thu thập lại.

Có thể khảo sát Vnstock làm adapter hoặc đọc CSV/Excel đã đối chiếu. Kiểm tra tài liệu, quyền truy cập và phiên bản hiện hành; kho GitHub cũ không còn là nơi phát triển mã hiện hành. [Thông báo dự án](https://github.com/thinh-vu/vnstock), [tài liệu nguồn](https://vnstocks.com/docs/vnstock).

**Đầu ra:**

- `data/raw/<dataset_version>/`: tệp gốc.
- `data/metadata/<dataset_version>/sources.parquet`: nguồn và ngày công bố.
- `data/metadata/<dataset_version>/collection_log.csv`: tình trạng thu thập.

**Điều kiện chuyển bước:** có snapshot đọc lại được; biết phạm vi còn thiếu, đơn vị và loại báo cáo. Demo sử dụng snapshot để giảm phụ thuộc API trực tiếp.

### 02 — Làm sạch và chuẩn hóa

**File:** `02_clean_standardize.ipynb`.

**Đầu vào:** dữ liệu và metadata của bước `01`.

**Module cần viết:** `data/normalize.py`, `data/preprocessing/`, `data/quality.py`.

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

**Đầu ra:** `data/processed/<dataset_version>/` gồm `companies.parquet`, `financials.parquet`, `provenance.parquet` và `quality_report.json`.

**Điều kiện chuyển bước:** schema, đơn vị, lũy kế và loại báo cáo đã kiểm chứng; lưu được các phiên bản phục vụ truy vấn tại một thời điểm.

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
- `data/metadata/<dataset_version>/data_dictionary.json`.
- `evaluation/results/<run_id>/data_coverage.csv` và các hình khảo sát.

**Điều kiện chuyển bước:** biết dữ liệu nào sử dụng được; công thức và cách xử lý các trường hợp không hợp lệ đã rõ. Từ đây có thể phát triển cả nhánh NLP và nhánh dự báo.

### 04 — Xây dựng bộ câu hỏi NLP

**File:** `04_build_nlp_benchmark.ipynb`.

**Đầu vào:** dữ liệu, chỉ tiêu và từ điển ở bước `03`.

**Module cần viết:** `nlp/benchmark.py`.

**Thứ tự thực hiện:**

1. Xác định nhóm câu: lọc, tổng hợp, xếp hạng, so sánh cùng kỳ, chuỗi thời gian và câu thiếu thông tin.
2. Tạo khoảng 150–200 câu tiếng Việt, mã Pandas và kết quả chuẩn có người kiểm tra.
3. Lưu `question_id`, nhóm truy vấn, nhóm diễn đạt, phiên bản dữ liệu và kết quả/hành động mong đợi.
4. Chia bộ ví dụ đưa vào prompt, dev để cải tiến và test cuối. Các câu diễn đạt lại từ cùng một mẫu phải thuộc cùng tập.
5. Chạy mã chuẩn trên snapshot cố định; kiểm tra đơn vị, phép tổng hợp và dung sai số học.
6. Với câu mơ hồ hoặc thiếu dữ liệu, ghi rõ cần hỏi lại hoặc trả thông báo nào.

**Đầu ra:** `evaluation/questions/<benchmark_version>/` chứa `examples.jsonl`, `dev.jsonl`, `test.jsonl`; đáp án ở `evaluation/ground_truth/<benchmark_version>/`; manifest tham chiếu snapshot dữ liệu.

**Điều kiện chuyển bước:** examples/dev dùng được, test được tách riêng. Bộ này phục vụ prompt và đánh giá, chưa cần fine-tune LLM. Tình huống hỏi điểm rủi ro được kiểm tra tích hợp với mô hình ở bước `10`.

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
7. Đánh giá trên dev, xem lỗi, lưu cấu hình được chọn.
8. Trả cấu trúc kết quả gồm mã, bảng/biểu đồ, nguồn, câu hỏi đã hiểu và lỗi nếu có.

Khóa LLM không được chuyển vào môi trường chạy mã sinh ra. Kiểm tra AST là lớp lọc bổ sung, cần đi cùng môi trường thực thi cô lập.

**Đầu ra:** `artifacts/dictionaries/<nlp_version>/financial_terms.json`, `artifacts/nlp/<nlp_version>/` và `evaluation/results/<run_id>/nlp_dev/`.

**Điều kiện chuyển bước:** các dạng câu đã đăng ký chạy được, có kết quả dev và căn cứ kiểm tra. Bước này chỉ dùng examples/dev; test dùng ở `09`.

PandasAI là repo tham khảo/đối chứng. Prompt v3 hiện hướng tổng hợp và join sang SQL, nên cần kiểm chứng luồng của nhóm đáp ứng Text-to-Pandas. [Mã prompt tham khảo](https://github.com/sinaptik-ai/pandas-ai/blob/main/pandasai/core/prompts/templates/generate_python_code_with_sql.tmpl).

### 06 — Tạo dữ liệu dự báo và chia thời gian

**File:** `06_build_risk_dataset.ipynb`.

**Đầu vào:** chỉ tiêu, phiên bản báo cáo và ngày công bố từ bước `03`. Bước này không phụ thuộc biến hoặc kết quả NLP của bước `05`.

**Module cần viết:** `risk/dataset.py`, `risk/splits.py`.

| Thành phần | Định nghĩa MVP |
| --- | --- |
| Một mẫu | Một doanh nghiệp tại một thời điểm ra quyết định |
| Đầu vào | 4 quý liên tiếp đã công bố |
| Kỳ đích | Quý tiếp theo sau cửa sổ |
| Nhãn dương | LNST và dòng tiền kinh doanh phát sinh của quý đích đều âm |
| Nhãn âm | Có đủ hai chỉ tiêu đích và không đồng thời thỏa điều kiện trên |
| Thiếu kỳ đích | Bỏ khỏi tập có nhãn; có thể giữ riêng để suy luận |

Đây là nhãn đại diện cho suy giảm tài chính; chưa đủ căn cứ diễn giải thành xác suất phá sản.

**Thứ tự thực hiện:**

1. Tạo cửa sổ, lưu `sample_id`, ngành, các quý đầu vào, thời điểm quyết định, kỳ đích và ngày nhãn được biết.
2. Chỉ chọn dữ liệu đã công bố ở thời điểm đầu vào; kỳ đích phải chưa được biết khi ra quyết định.
3. Chốt train → validation → test theo thời gian, khởi đầu gần 60/20/20 nếu dữ liệu phù hợp.
4. Tại mốc fit, chỉ dùng mẫu có nhãn đã công bố; loại mẫu có kỳ đích vượt ranh giới huấn luyện tương ứng.
5. Lưu split manifest; kiểm tra số mẫu và số doanh nghiệp mỗi lớp trên train/validation.
6. Kiểm tra thiếu quý, sai thời điểm và trường hợp một tập chỉ có một lớp.

**Đầu ra:** `data/features/<dataset_version>/risk/<split_version>/` chứa `train.parquet`, `validation.parquet`, `test.parquet` và `inference.parquet`; `artifacts/manifests/<split_version>/split.json`.

**Điều kiện chuyển bước:** mọi mô hình dùng cùng split; kiểm tra được nhãn và thời điểm thông tin được biết. Nếu train thiếu một lớp hoặc validation quá ít, mở rộng dữ liệu/điều chỉnh phạm vi trước khi chốt thí nghiệm.

Ngày kết thúc quý khác ngày công bố. Nếu chỉ có bản điều chỉnh mới nhất hoặc thiếu ngày công bố lịch sử đáng tin cậy, cần ghi rõ giới hạn của đánh giá hồi cứu. Phân ngành hiện tại cũng có thể không phản ánh ngành ở quá khứ.

### 07 — Khai phá mẫu tuần tự theo ngành

**File:** `07_mine_sequential_patterns.ipynb`.

**Đầu vào:** train bước `06` và cấu hình khai phá. Validation chỉ được biến đổi bằng thành phần fit trên train; test được xử lý ở `09`.

**Module cần viết:** `mining/encode.py`, `mining/miner.py`, `mining/features.py`.

**Thứ tự thực hiện:**

1. Fit ngưỡng trên train cho ba tín hiệu: dòng tiền âm, nợ/tài sản cao và biên lợi nhuận thấp. Ngưỡng cao/thấp ước lượng theo ngành; quy định cách dự phòng khi ngành ít dữ liệu.
2. Mỗi quý tạo một token ba bit: `"110"` là dòng tiền âm, đòn bẩy cao, biên lợi nhuận chưa thuộc nhóm thấp.
3. Tạo chuỗi theo quý, ví dụ `["000", "100", "110", "111"]`. Các tín hiệu cùng quý được giữ trong một trạng thái.
4. Chia train theo ngành và nhãn tương lai, dùng Seq2Pat khai phá ứng viên dài 2–3 trạng thái; giới hạn gap theo chỉ số quý.
5. Tính support là tỷ lệ cửa sổ chứa mẫu trong mỗi nhóm; dùng cùng quy tắc khớp khi khai phá, tạo đặc trưng và suy luận.
6. Tính `GR_g(p) = support_g,risk(p) / support_g,normal(p)`. Khi mẫu số bằng 0, lưu cờ riêng, không ghi số vô hạn như một số JSON thông thường.
7. Lọc bằng số cửa sổ, số doanh nghiệp hỗ trợ và growth rate. Có thể khảo sát mốc ít nhất 5 cửa sổ, 3 doanh nghiệp trước; ghi rõ mọi cấu hình thử.
8. Tạo đặc trưng nhị phân có/không chứa từng mẫu cho train và validation. Các cấu hình ứng viên được so sánh bằng validation ở `08`.

**Đầu ra:**

- `artifacts/patterns/<pattern_version>/encoder.json`: ngưỡng ngành và mã hóa.
- `artifacts/patterns/<pattern_version>/patterns.json`: mẫu, ngành, support, số doanh nghiệp và growth rate.
- `data/features/<dataset_version>/patterns/<pattern_version>/`: đặc trưng có `sample_id`.
- Manifest chứa split train và quy tắc khớp mẫu.

**Điều kiện chuyển bước:** đối chiếu được mẫu với chuỗi gốc; encoder và mẫu chỉ học từ train. Nếu không có mẫu đạt điều kiện, ghi nhận và giữ mô hình chỉ tiêu làm phương án dự phòng.

“Emerging” được định nghĩa là mẫu có support lớn hơn rõ rệt trong nhóm rủi ro. Seq2Pat cung cấp khai phá chuỗi và đối chiếu hai nhóm; cơ chế ngành, growth rate và bộ lọc là phần phát triển của nhóm. [Tài liệu Seq2Pat](https://fidelity.github.io/seq2pat/).

### 08 — Huấn luyện và chọn mô hình rủi ro

**File:** `08_train_risk_model.ipynb`.

**Đầu vào:** train/validation và các bộ mẫu từ `07`.

**Module cần viết:** `risk/train.py`, `risk/predict.py`.

**Thứ tự thực hiện:**

1. Join bảng bằng `sample_id`, kiểm tra khóa và nhãn; loại nhãn, kỳ đích, thông tin tương lai khỏi đặc trưng.
2. Fit bộ xử lý thiếu, scaler và Logistic Regression trên train; biến đổi validation bằng các thành phần đã fit.
3. So sánh cấu hình dưới đây trên cùng nhãn, split và đặc trưng cơ bản.
4. Chọn regularization, cách xử lý lệch lớp, bộ mẫu và ngưỡng cảnh báo bằng validation.
5. Lưu mô hình được chọn và baseline chỉ tiêu để dự phòng.
6. Tải lại trong kernel mới và kiểm tra suy luận không cần train lại.

| Cấu hình | Mục đích |
| --- | --- |
| B0: chỉ tiêu tài chính hiện tại | Baseline |
| B1: B0 + mẫu tuần tự chung | Đo tác động của chuỗi |
| B2: B0 + mẫu lọc emerging | Đo tác động của chênh lệch hai nhóm |
| B3: B0 + mẫu emerging theo ngành | Đo tác động của ngành |

Nếu có thời gian, thêm baseline chỉ tiêu trễ qua 4 quý để đối chiếu với thông tin lịch sử đơn giản. Nếu thay cả ngưỡng ngành và cách khai phá, bổ sung đối chứng tách hai tác động khi dữ liệu cho phép.

**Đầu ra:** `artifacts/models/<model_version>/` chứa mô hình, tiền xử lý, thứ tự đặc trưng, tham chiếu encoder/mẫu, ngưỡng và manifest; `evaluation/results/<run_id>/risk_validation.csv`.

**Điều kiện chuyển bước:** mô hình dự báo được từ artifact đã lưu; cấu hình được đóng băng trước `09`. MVP giữ nguyên mô hình fit trên train cho đánh giá cuối.

Điểm chỉ trình bày như xác suất sau khi kiểm tra hiệu chỉnh. Ngành thiếu dữ liệu hoặc không có mẫu phù hợp dùng phương án dự phòng và ghi rõ chế độ dự báo.

### 09 — Đánh giá cuối và phân tích lỗi

**File:** `09_evaluate.ipynb`.

**Đầu vào:** cấu hình NLP đóng băng từ `05`, mẫu/mô hình đã chọn từ `08`, test NLP và test rủi ro.

**Module cần viết:** `evaluation/nlp.py`, `evaluation/risk.py`.

**Thứ tự thực hiện:**

1. Kiểm tra manifest; ghi danh sách cấu hình đối chứng trước khi xem kết quả test.
2. Chạy NLP test trên đúng snapshot và so với đáp án chuẩn.
3. Biến đổi risk test bằng encoder/mẫu/tiền xử lý đã lưu rồi dự báo.
4. Tổng hợp kết quả chung, theo dạng câu và theo ngành.
5. Phân tích các trường hợp sai: chỉ tiêu, kỳ, đơn vị, thực thi, mẫu hiếm, cảnh báo nhầm/bỏ sót.
6. Xuất dự đoán theo mẫu, metrics, bảng đối chứng và biểu đồ.

| Phần | Chỉ số |
| --- | --- |
| NLP | Execution Accuracy, tỷ lệ thực thi được, độ trễ, chi phí, hành vi hỏi lại |
| Rủi ro | PR-AUC, precision, recall, F1 tại ngưỡng đã chọn, số mẫu từng lớp/ngành |

Execution Accuracy đo kết quả đúng với dung sai số học và quy tắc thứ tự phù hợp; mã chạy được chưa đồng nghĩa câu trả lời đúng. Câu mơ hồ chấm theo hành động mong đợi. Nếu tập thiếu một lớp, ghi rõ chỉ số không tính được thay vì gán 0.

Có thể lấy mẫu lại theo doanh nghiệp để ước lượng khoảng tin cậy vì các cửa sổ cùng doanh nghiệp phụ thuộc nhau. Test dùng cho kết luận cuối; không điều chỉnh ngưỡng hoặc chọn prompt từ kết quả test.

**Đầu ra:** `evaluation/results/<run_id>/final/` gồm dự đoán, metrics và phân tích lỗi.

**Điều kiện chuyển bước:** kết quả truy ngược được về dữ liệu/cấu hình; báo cáo trung thực cả trường hợp phương pháp mới không cải thiện baseline.

### 10 — Chạy thử trợ lý hoàn chỉnh

**File:** `10_assistant_demo.ipynb`.

**Đầu vào:** snapshot, cấu hình NLP, mẫu và mô hình đã lưu. Dùng tình huống demo riêng, có thể chạy bước này sớm để kiểm tra tích hợp.

**Module cần viết:** `assistant/service.py`, `explanation/formatter.py`; tái sử dụng các module NLP, thực thi và dự báo.

**Thứ tự thực hiện:**

1. Tải trợ lý theo các phiên bản cụ thể.
2. Thử câu hỏi số liệu, xếp hạng, so sánh và chuỗi dấu hiệu.
3. Thử hỏi cảnh báo tại một thời điểm có đủ dữ liệu.
4. Kiểm tra phân tuyến: hỏi số liệu gọi Pandas; hỏi rủi ro gọi mô hình, rồi lọc/xếp hạng kết quả bằng Pandas khi cần.
5. Hiển thị điểm, kỳ đích, ngưỡng, mẫu khớp, chỉ tiêu và nguồn.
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

`demo_cutoff` là mốc dữ liệu cụ thể từ cấu hình demo. LLM diễn đạt từ căn cứ; điểm rủi ro lấy từ mô hình đã lưu.

**Đầu ra:** `reports/demo/<run_id>/scenarios.jsonl` và kết quả minh họa.

**Điều kiện chuyển bước:** luồng câu hỏi → kết quả → căn cứ gọi được qua một service. Streamlit import service này trực tiếp; khi chat không cần chạy lần lượt notebook hoặc huấn luyện lại.

### 11 — Xuất tài nguyên báo cáo

**File:** `11_export_report.ipynb`.

**Đầu vào:** kết quả cuối `09`, demo `10` và các manifest liên quan.

**Module cần viết:** `evaluation/reporting.py`.

**Thứ tự thực hiện:**

1. Tổng hợp độ phủ, số mẫu từng tập, chỉ số và cấu hình.
2. Xuất bảng CSV/LaTeX, hình chất lượng cao và mẫu chuỗi minh họa.
3. Chuẩn bị thông tin nhãn, mốc thời gian và giới hạn dữ liệu cho phần phương pháp.
4. Gom tài nguyên slide/video, xuất manifest bộ kết quả cuối.
5. Kiểm tra số liệu giữa bảng, hình và nội dung demo nhất quán.

**Đầu ra:** `reports/figures/`, `reports/paper/tables/`, tài nguyên trong `reports/demo/` và manifest tổng kết.

**Điều kiện hoàn thành:** tài nguyên xuất được từ kết quả đã lưu. Viết nội dung báo cáo, làm slide và quay video vẫn là đầu việc riêng.

## 5. Cây cấu trúc mục tiêu

Cây này bổ sung notebooks và gom module vào package để import thống nhất. Các thư mục rỗng `src/data/`, `src/nlp/`... hiện có sẽ được sắp xếp dưới package khi triển khai. Bản cập nhật tài liệu chưa di chuyển hoặc tạo mã nguồn.

```text
2627_NLP_AI-Financial-Data-Assistant/
│
├── notebooks/                       # Mỗi file là một bước
│   ├── 00_setup.ipynb
│   ├── 01_collect_data.ipynb
│   ├── 02_clean_standardize.ipynb
│   ├── 03_eda_financial_features.ipynb
│   ├── 04_build_nlp_benchmark.ipynb
│   ├── 05_text_to_pandas.ipynb
│   ├── 06_build_risk_dataset.ipynb
│   ├── 07_mine_sequential_patterns.ipynb
│   ├── 08_train_risk_model.ipynb
│   ├── 09_evaluate.ipynb
│   ├── 10_assistant_demo.ipynb
│   └── 11_export_report.ipynb
│
├── src/                             # Mã nguồn Python
│   └── financial_assistant/         # Package dùng chung
│       ├── __init__.py
│       ├── utils/                   # Đường dẫn, cấu hình, manifest
│       ├── data/                    # Thu thập, chuẩn hóa, chỉ tiêu
│       │   ├── adapters/
│       │   └── preprocessing/
│       ├── nlp/                     # Hiểu câu hỏi, sinh Pandas
│       │   └── schema_linking/
│       ├── execution/               # Kiểm tra và thực thi cô lập
│       ├── mining/                  # Mã hóa chuỗi và khai phá
│       ├── risk/                    # Dataset, huấn luyện, suy luận
│       ├── evaluation/              # Hàm đánh giá và xuất kết quả
│       ├── explanation/             # Diễn giải từ căn cứ
│       └── assistant/               # Điều phối truy vấn
│
├── app/
│   ├── components/
│   ├── pages/
│   └── main.py
│
├── data/                            # Tệp dữ liệu theo phiên bản
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── metadata/
│
├── configs/
│   ├── data.yaml
│   ├── nlp.yaml
│   ├── risk.yaml
│   ├── mining.yaml
│   ├── evaluation.yaml
│   └── app.yaml
│
├── artifacts/                       # Thành phần đã lưu
│   ├── nlp/
│   ├── dictionaries/
│   ├── patterns/
│   ├── models/
│   └── manifests/
│
├── evaluation/                      # Dữ liệu và kết quả đánh giá
│   ├── questions/
│   ├── ground_truth/
│   └── results/
│
├── tests/                           # Kiểm tra module
│   ├── data/
│   ├── nlp/
│   ├── execution/
│   ├── mining/
│   └── risk/
│
├── reports/
│   ├── paper/
│   │   └── tables/
│   ├── figures/
│   ├── slides/
│   └── demo/
│
├── pyproject.toml                   # Package và dependencies
├── .env.example                     # Mẫu biến môi trường
├── .gitignore
├── README.md
├── de_bai.md
└── pipeline.md
```

Các thư mục module cần khai báo package phù hợp, chẳng hạn thêm `__init__.py`; cây chỉ hiển thị một tệp đại diện. Quản lý dependencies trong `pyproject.toml`; xuất tệp khóa hoặc `requirements.txt` cho môi trường triển khai sau khi kiểm chứng.

`src/financial_assistant/data/` chứa mã, `data/` cấp gốc chứa tệp dữ liệu. Tương tự, module `evaluation/` chứa hàm đánh giá; thư mục `evaluation/` cấp gốc chứa câu hỏi, đáp án và kết quả. Các ví dụ few-shot được lưu cùng phiên bản NLP trong artifacts để ứng dụng tải lại.

## 6. Khi thay đổi một bước, chạy lại những gì?

| Thay đổi | Các bước bị ảnh hưởng |
| --- | --- |
| Nguồn, dữ liệu thô, cách chuẩn hóa | `02 → 03` rồi các bước phụ thuộc; đáp án NLP cần tái tạo trên snapshot mới |
| Công thức chỉ tiêu | `03` trở đi ở cả hai nhánh; tăng phiên bản dữ liệu |
| Prompt hoặc từ điển NLP | `05` trên dev và kiểm tra `10`; đánh giá cuối theo quy trình test |
| Nhãn, cửa sổ, split | `06 → 07 → 08` rồi đánh giá/tích hợp |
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
| 3 | `04–05` | Hỏi tiếng Việt → Pandas → kết quả, có baseline |
| 4 | `06` và cải tiến `05` | Chốt nhãn/split, có dữ liệu dự báo |
| 5 | `07–08` | Có mẫu, baseline tài chính và mô hình có mẫu |
| 6 | `08` và `10` | Chọn cấu hình validation, trợ lý chạy xuyên suốt |
| 7 | `09` và `11` | Đánh giá cuối, xuất bảng/hình, viết báo cáo |
| 8 | `10–11` và giao diện | Hoàn thiện slide, video và khả năng chạy lại |

Nếu có 4 thành viên: chia dữ liệu (`01–03`), NLP (`04–05`), khai phá/dự báo (`06–08`), tích hợp/đánh giá (`09–11` và `app/`). Mọi người cùng làm bước `00` và kiểm chứng phần mình; điều chỉnh theo số thành viên thực tế.

Commit theo đầu việc có ý nghĩa và giữ tác giả đóng góp khi merge. Notebook đưa lên Git cần đầu ra gọn, nhận xét hữu ích và không chứa bí mật. Với dữ liệu lớn hoặc không có quyền chia sẻ, cung cấp bộ mẫu phù hợp và hướng dẫn tái tạo.

## 8. Điều kiện hoàn tất và sản phẩm nộp

Dự án hoàn tất khi:

- Từng notebook chạy được bằng kernel mới với đầu vào đã khai báo.
- Dữ liệu, prompt, mẫu và mô hình có phiên bản để truy ngược.
- Text-to-Pandas được đánh giá bằng đáp án chuẩn.
- Cảnh báo dùng nhãn tương lai, split thời gian và thông tin công bố phù hợp.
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
