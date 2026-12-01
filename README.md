# AI Financial Data Assistant

Bài tập lớn môn **Xử lý ngôn ngữ tự nhiên (NLP)**, hướng đến xây dựng trợ lý truy vấn và phân tích báo cáo tài chính của doanh nghiệp niêm yết Việt Nam bằng tiếng Việt.

Hệ thống dự kiến chuyển câu hỏi thành mã **Pandas** để tính toán trên dữ liệu tài chính, đồng thời kết hợp **khai phá mẫu tuần tự theo ngành** để nghiên cứu dự báo trạng thái tài chính bất lợi.

## Chức năng dự kiến

- Hỏi đáp số liệu tài chính bằng tiếng Việt: doanh thu, lợi nhuận, tài sản, nợ và dòng tiền.
- Lọc, xếp hạng và so sánh doanh nghiệp theo ngành hoặc kỳ báo cáo.
- Hiển thị bảng kết quả, biểu đồ và mã Pandas dùng để phân tích.
- Phát hiện các chuỗi dấu hiệu tài chính qua nhiều quý.
- Dự báo trạng thái tài chính bất lợi của quý đích và giải thích dựa trên số liệu, mẫu đã khớp. MVP chọn cảnh báo trước khi quý đích kết thúc; các mẫu chỉ đủ điều kiện ước lượng trước công bố được tách riêng.

Ví dụ câu hỏi:

> “So sánh doanh thu và lợi nhuận sau thuế của HPG và HSG trong năm 2025.”
>
> “Những doanh nghiệp nào trong ngành thép có dòng tiền kinh doanh âm hai quý liên tiếp?”

## Hướng tiếp cận

```text
Dữ liệu báo cáo tài chính
    → Chuẩn hóa dữ liệu và chỉ tiêu
    → Hiểu câu hỏi tiếng Việt
    → Sinh và thực thi mã Pandas
    → Trả bảng, biểu đồ và giải thích

Dữ liệu lịch sử theo quý
    → Mã hóa chuỗi trạng thái theo ngành
    → Khai phá mẫu tuần tự phân biệt nhóm rủi ro
    → Huấn luyện mô hình dự báo
    → Cung cấp điểm và căn cứ cảnh báo cho trợ lý
```

Phần NLP sử dụng LLM có sẵn, kết hợp từ điển tài chính và ví dụ truy vấn. Bản đầu dự kiến dùng Logistic Regression cho dự báo; chưa cần fine-tune LLM. Hướng nghiên cứu gắn với **Industry-Aware Emerging Sequential Pattern Mining for Financial Risk Early Warning**.

Kế hoạch phát triển chia thành **12 notebook từ `00_setup.ipynb` đến `11_export_report.ipynb`**, mỗi file tương ứng một bước trong pipeline. Mã xử lý dùng chung dự kiến được đóng gói trong `src/financial_assistant/`; notebook gọi module, kiểm tra và lưu kết quả để bước sau đọc lại. Giao diện cũng sử dụng cùng package này.

Thứ tự ưu tiên: dữ liệu `00–03` → NLP `04–05` → service tối thiểu ở `10`, rồi mở rộng dự báo `06–08`. Bước `09` chỉ chấm các phương pháp đã đóng băng, `11` chỉ xuất kết quả đã lưu.

Nhánh dự báo giữ phiên bản dữ liệu và thời điểm công bố để chọn đầu vào đúng tại mốc dự báo. Các đối chứng dùng chung tập mẫu, gồm persistence và baseline lịch sử bốn quý. Khả năng kết luận về cảnh báo sớm phụ thuộc dữ liệu point-in-time thực tế thu thập được.

## Công nghệ dự kiến

Python, Pandas, scikit-learn, Seq2Pat, Streamlit và Docker. Tham khảo [PandasAI](https://github.com/sinaptik-ai/pandas-ai) cho luồng hỏi đáp dữ liệu và [Seq2Pat](https://github.com/fidelity/seq2pat) cho khai phá chuỗi.

## Cấu trúc thư mục

```text
.
├── app/          # Giao diện ứng dụng
├── src/          # Mã xử lý dữ liệu, NLP, khai phá và dự báo
├── notebooks/    # Các bước điều phối và thực nghiệm theo thứ tự
├── data/         # Dữ liệu gốc, dữ liệu chuẩn hóa và đặc trưng
├── configs/      # Cấu hình dữ liệu, LLM và mô hình
├── artifacts/    # Mô hình, mẫu tuần tự và từ điển đã lưu
├── evaluation/   # Bộ câu hỏi chuẩn và kết quả đánh giá
├── splits/       # ID cohort/split cố định dự kiến, nếu được chia sẻ
├── tests/        # Kiểm tra các thành phần hệ thống
├── reports/      # Báo cáo, hình minh họa, slides và demo
├── de_bai.md     # Yêu cầu bài tập lớn
└── pipeline.md   # Kế hoạch phát triển và cây thư mục chi tiết
```

## Dữ liệu và tệp cục bộ

`.gitignore` bỏ qua toàn bộ nội dung trong `data/`, mô hình trong `artifacts/models/` và kết quả sinh ra trong `evaluation/results/`. Các tệp `.gitkeep` trong những thư mục này vẫn được phép đưa lên GitHub để giữ cấu trúc thư mục.

Môi trường Python, cache, checkpoint notebook và tệp `.env` cũng được bỏ qua. Mã nguồn, notebook `.ipynb`, cấu hình, bộ câu hỏi, đáp án chuẩn và `.env.example` vẫn có thể được Git theo dõi.

Lưu hướng dẫn tải dữ liệu, nguồn và checksum trong các tệp được Git theo dõi, chẳng hạn `artifacts/manifests/`, để thành viên khác tái tạo dữ liệu trên máy của mình. Dữ liệu trong `data/metadata/` cũng thuộc phạm vi bỏ qua của `data/`.

## Chạy notebook 00 — Thiết lập môi trường

Đã triển khai `notebooks/00_setup.ipynb` và package `financial_assistant`. Notebook có Markdown giới thiệu ở đầu, mô tả trước từng cell code và comment mục tiêu ngay dòng đầu của cell.

Từ terminal ở **gốc repo**, kích hoạt môi trường Conda đang sử dụng, ví dụ:

```powershell
conda activate data_processing
python --version
python -m pip install -e ".[notebook]"
```

Package hỗ trợ Python **3.10 hoặc 3.11**. Các thành viên có thể dùng môi trường khác tên với cùng phiên bản Python được hỗ trợ; không cần cùng đường dẫn Conda. Nếu tạo mới, ví dụ:

```powershell
conda create -n nlp_finance python=3.10 pip -y
conda activate nlp_finance
python -m pip install -e ".[notebook]"
```

Mở [00_setup.ipynb](notebooks/00_setup.ipynb), chọn **Select Kernel → Python Environments → đúng môi trường vừa cài** rồi chạy **Restart Kernel & Run All**. Với môi trường hiện tại của bạn, chọn `data_processing`. Notebook không tự cài thư viện hoặc tải dữ liệu.

Nếu kernel chưa nhận package editable, cell đầu tự tìm `src/` theo vị trí repo và bổ sung vào đường dẫn import của kernel đó. Cell in interpreter, chế độ import và vị trí package để kiểm tra. Việc cài editable vẫn cần cho các lệnh terminal; phần bổ sung đường dẫn chỉ có hiệu lực trong phiên notebook.

Các bước trong notebook: kiểm tra interpreter/package → đọc `configs/setup.yaml` → kiểm tra dependencies → chuẩn bị thư mục → đặt seed → thử Pandas trên dữ liệu giả lập → ghi trạng thái các tích hợp → lưu và đọc lại manifest.

Manifest nằm tại `artifacts/manifests/setup-<timestamp>-<id>/environment.json`. Báo cáo môi trường cục bộ được Git bỏ qua; các manifest nguồn dữ liệu dùng chung vẫn có thể theo dõi.

Seq2Pat chỉ chạy smoke test nếu đã cài. Docker chỉ kiểm tra CLI/daemon, chưa kiểm chứng sandbox. LLM chỉ báo sự hiện diện biến môi trường, chưa gửi yêu cầu API; `.env.example` là mẫu và không được nạp tự động. Các trạng thái thiếu/chưa kiểm tra phải được hoàn thiện trước bước sử dụng tương ứng.

Chạy kiểm tra từ cùng môi trường Conda:

```powershell
python -m unittest discover -s tests -p test_setup.py -v
python scripts/check_setup_notebook.py
```

Lệnh thứ hai dùng chính interpreter đang chạy để khởi tạo kernel mới và chạy toàn bộ notebook từ thư mục `notebooks/`. Bản có output lưu ở `evaluation/results/setup_notebook_check/00_setup.executed.ipynb`; script không sửa notebook nguồn. Trước khi commit, có thể dùng **Clear All Outputs** trong VS Code để giữ notebook nguồn gọn.

Kiểm chứng bằng Conda `data_processing`, Python 3.10.18, Pandas 2.3.3; có kiểm tra riêng tình huống kernel chưa nạp đường dẫn editable từ cả gốc repo và `notebooks/`. Chưa kiểm chứng trên máy khác. Nếu kernel đang giữ trạng thái cũ, dùng **Restart Kernel & Run All**.

Phụ thuộc được khai báo trong `pyproject.toml`; `[notebook]` dùng cho Jupyter, `[data]` dành cho Parquet/thu thập và `[mining]` dành cho Seq2Pat. Hai extra sau chưa bắt buộc ở bước `00`.

## Chạy notebook 01 — Thu thập dữ liệu

Đã triển khai [01_collect_data.ipynb](notebooks/01_collect_data.ipynb), có Markdown mục đích ở đầu, mô tả trước từng cell code và comment mục tiêu ngay dòng đầu.

Trong Conda `data_processing`, cài phần phụ thuộc dữ liệu nếu chưa có:

```powershell
python -m pip install -e ".[data,notebook]"
```

Phiên bản đã dùng để kiểm chứng: Python 3.10.18, Pandas 2.3.3, requests 2.32.5, pyarrow 19.0.1. Không cần cài Vnstock hoặc cấu hình khóa API cho adapter CafeF hiện tại.

Chạy notebook sau `00_setup`: chọn kernel **data_processing → Restart Kernel → Run All**. Notebook mặc định đọc [configs/data_expanded.yaml](configs/data_expanded.yaml), tải **106 mã = HPG, HSG, NKG, FPT, CMG, ELC + 100 ứng viên rủi ro**, phạm vi nhãn năm/quý **2021–2025**. Cell thu thập hiện tiến độ từng mã. Giữ [configs/data.yaml](configs/data.yaml) cho bộ pilot 6 mã; có thể chọn lại bằng `CONFIG_FILE` ở Cell 2.

Snapshot mở rộng: `cafef_expanded_106_2021_2025_v1`, lưu riêng với pilot. 100 mã được đọc từ manifest ứng viên đã ghim SHA-256; ngành giữ `unverified`. Dữ liệu tải là bảng JSON từ API và hai tài liệu HPG đối chiếu, chưa phải toàn bộ PDF BCTC hoặc tài liệu xử phạt của 106 mã. Lần đầu có thể mất nhiều phút; mã thiếu dữ liệu hoặc lỗi sẽ được ghi lại, các mã khác tiếp tục. Dừng giữa chừng rồi Run All lại sẽ tận dụng các phản hồi đã lưu hợp lệ.

Nếu kernel đã mở trước khi cập nhật code, có thể gặp `collect_pilot() got an unexpected keyword argument 'progress'` hoặc vẫn chỉ thấy 6 mã dù chọn cấu hình mở rộng. Cell 2 và Cell 4 đã nạp lại module cấu hình/thu thập trước khi dùng. Chọn Restart Kernel → Run All để chạy đồng bộ; Cell 3 phải hiện 106 mã khi dùng cấu hình mở rộng.

- Cell `ALLOW_NETWORK=True` cho phép tải khi thiếu snapshot; đã có snapshot hợp lệ thì không gọi mạng.
- Đặt `ALLOW_NETWORK=False` để chỉ dùng dữ liệu đã lưu.
- Import module không tự kết nối, tải dữ liệu hoặc ghi kết quả.
- Khi đổi cấu hình/phạm vi hoặc muốn lấy snapshot mới, đổi `dataset_version`. Không thay dữ liệu của phiên bản đã chốt bằng số cập nhật từ nhà cung cấp.

Có thể chạy từ terminal ở gốc repo:

```powershell
# Tải 106 mã theo cùng cấu hình mặc định của notebook.
python scripts/collect_data.py --config configs/data_expanded.yaml --allow-network

# Tải riêng bộ mẫu 6 mã khi chưa có snapshot.
python scripts/collect_data.py --allow-network

# Chạy lại dữ liệu đã có, không gọi mạng.
python scripts/collect_data.py

# Kiểm tra notebook bằng kernel mới và bắt buộc offline trên cache pilot.
python scripts/check_collect_notebook.py

# Kiểm tra cache 106 mã sau khi đã thu thập, bắt buộc offline.
python scripts/check_collect_notebook.py --expanded

# Kiểm tra các module bằng dữ liệu giả lập, không gọi API.
python -m unittest discover -s tests -p "test_*.py" -v
```

Sau khi chạy, mở `data/metadata/cafef_expanded_106_2021_2025_v1/company_collection_summary.csv`: có tổng số quý đủ sáu chỉ tiêu và trạng thái `complete_core_metrics`, `partial`, `no_financial_data` từng mã. `collection_log.csv` ghi chi tiết lỗi và được lưu sau mỗi mã. `ready_for_step02` chỉ cho biết đạt ngưỡng tối thiểu để làm sạch; muốn xem toàn bộ phạm vi đã đủ chưa, đọc `all_configured_companies_complete`. Kiểm tra đủ sáu chỉ tiêu không đồng nghĩa toàn bộ BCTC đã được kiểm định.

Đã kiểm chứng luồng 106 mã bằng dữ liệu giả lập, gồm một mã lỗi và chạy lại chỉ tải nguồn còn thiếu; notebook chạy bằng kernel mới trên snapshot pilot offline. Snapshot mở rộng thực tế hiện có dữ liệu tài chính của 106/106 mã: 83 mã đạt ngưỡng tối thiểu bước 01, 36 mã đủ sáu slot kiểm tra trong mọi quý yêu cầu. Đây là đánh giá độ phủ bước thu thập; bước 02 kiểm tra tên chỉ tiêu, template LCTT và quy ước kỳ riêng.

Kết quả pilot thật đã kiểm chứng:

| Nội dung | Kết quả |
| --- | --- |
| Snapshot | `cafef_pilot_2021_2025_v1` |
| Doanh nghiệp | 6/6 lấy được profile và dữ liệu tài chính |
| Dòng chỉ tiêu gốc trong phạm vi | 8.816 |
| Quý đủ 6 chỉ tiêu kiểm tra | HPG 20, HSG 18, NKG 19, FPT 20, CMG 19, ELC 20 |
| Đối chiếu với tài liệu HPG | 3/3: tài sản, doanh thu thuần và CFO lũy kế Q3/2025 |
| Kiểm chứng thực thi | 26 tests đạt; 11 cell notebook chạy bằng kernel mới, offline |

Nguồn được adapter sử dụng là các endpoint đọc công khai của [trang tài chính CafeF](https://cafef.vn/du-lieu/hose/hpg-tai-chinh.chn). Các số đối chiếu được đọc từ [PDF hợp nhất HPG quý III/2025](https://file.hoaphat.com.vn/hoaphat-com-vn/2025/11/20251029-hpg-bao-cao-tai-chinh-hop-nhat-quy-iii-2025.pdf) và ngày công bố tham chiếu từ [trang quan hệ cổ đông Hòa Phát](https://www.hoaphat.com.vn/quan-he-co-dong/bao-cao-tai-chinh?page=2). Cấu hình ghi vị trí và giá trị kiểm tra; module so với tham chiếu đã đọc, không tự OCR PDF.

Đầu ra:

```text
data/raw/cafef_pilot_2021_2025_v1/
├── HPG/, HSG/, NKG/, FPT/, CMG/, ELC/
│   ├── profile.json
│   ├── summary_page1.json
│   ├── cashflow_page1.json
│   └── *.meta.json               # URL, ngày lấy và checksum từng phản hồi
└── references/                   # PDF và trang công bố đối chiếu

data/metadata/cafef_pilot_2021_2025_v1/
├── sources.parquet
├── source_inventory.parquet      # Giá trị/mã nguồn, chưa chuẩn hóa
├── companies.parquet
├── collection_log.csv
├── metric_coverage.csv
├── spot_checks.csv
└── pilot_summary.csv

artifacts/manifests/cafef_pilot_2021_2025_v1/
├── collection_manifest.json      # Phiên bản, nguồn, checksum và môi trường
└── source_feasibility.json       # Quyết định và giới hạn nguồn
```

**Giới hạn nguồn đã phát hiện:** có thể chuyển sang bước 02 để làm sạch/phát triển NLP và nghiên cứu hồi cứu. API không cung cấp lịch sử ngày công bố/bản sửa đầy đủ, nên `published_at` và `available_at` của các chỉ tiêu giữ null, `point_in_time_eligible=False`. Chưa đủ bằng chứng để kết luận về cảnh báo sớm. CFO trong đối chiếu là số lũy kế tháng 1–9, không phải riêng quý III; niên độ, đơn vị và hợp nhất/riêng lẻ cần được xác minh ở bước 02.

Giữ dữ liệu nguồn trong `data/` đã bị Git ignore. Để nhóm dùng đúng snapshot, chia sẻ tệp qua nơi được phép và kiểm tra checksum; gọi API ngày khác có thể không tái tạo cùng byte. Nếu nhà cung cấp trả dữ liệu khác manifest đã chốt, collector dừng yêu cầu đó thay vì ghi đè. Cần snapshot gốc hoặc dataset_version mới. Bản notebook đã chạy để kiểm chứng lưu tại `evaluation/results/collection_notebook_check/01_collect_data.executed.ipynb`.

## Danh sách mở rộng: 100 ứng viên rủi ro

Đã rà nguồn ngày **30/11/2026**, chọn **100 doanh nghiệp bổ sung**, không trùng HPG, HSG, NKG, FPT, CMG, ELC. Đây là danh sách chọn mẫu để tìm hiểu rủi ro, không có xác suất sai phạm hoặc nhãn “công ty ma”. Manifest/CSV ứng viên giữ trạng thái tại lúc tạo danh sách; tình trạng tải thực tế sau đó xem trong `company_collection_summary.csv` của bước 01, hiện đã có dữ liệu bảng cho cả 106 mã.

- [Manifest 100 doanh nghiệp và danh mục nguồn](configs/universes/risk_candidates_20261130.json): đầu vào nhỏ để nhóm cùng sử dụng, có tên, mã, lý do, ngày tài liệu, thứ tự đọc và URL nguồn.
- [CSV để đọc bằng Excel/VS Code](data/metadata/risk_screen_20261130/risk_candidates_100.csv): UTF-8 BOM, mỗi dòng một doanh nghiệp. File trong `data/` bị Git ignore; clone repo thì xuất lại bằng lệnh dưới.
- [Script xuất và kiểm tra danh sách](scripts/export_risk_universe.py): chỉ dùng thư viện chuẩn Python, chạy offline, kiểm tra đủ 100 mã duy nhất, nguồn chính thức và ngày hợp lệ.

```powershell
conda activate data_processing
python scripts/export_risk_universe.py
```

Nhóm lý do chính (mỗi doanh nghiệp chỉ tính một nhóm; có thể có bằng chứng bổ sung trong cùng dòng):

| Nhóm bằng chứng | Số doanh nghiệp | Cách hiểu |
| --- | ---: | --- |
| Xử phạt CBTT sai lệch số liệu BCTC | 5 | ASP, DQC, HU1, PDR, SDA; ưu tiên đọc trước |
| Xử phạt nghĩa vụ CBTT | 1 | GKM; không tự suy ra BCTC có số liệu sai |
| Sở ghi nhận chậm công bố/nộp BCTC | 4 | AME, BNA, CDN, KLF; chưa đồng nghĩa quyết định xử phạt |
| Kiểm toán/soát xét không chấp nhận toàn phần | 4 | AAT, GIL, SHN, VTB; cần đọc báo cáo gốc để xác định loại ý kiến |
| Sở ghi nhận kết luận vi phạm thuế | 3 | CAR, ITD, NRC; tách với sai lệch BCTC |
| Có chỉ tiêu lợi nhuận âm | 29 | Dấu hiệu tài chính, chưa phải bằng chứng sai phạm |
| Trạng thái cảnh báo/kiểm soát/hạn chế/đình chỉ | 54 | Cần đọc quyết định riêng để xác định căn nguyên |

SDA còn có bằng chứng hủy niêm yết bắt buộc ngày 22/05/2026 vì kiểm toán ngoại trừ ba năm liên tiếp; KLF có thông báo xác nhận từng bị hủy niêm yết bắt buộc do vi phạm nghiêm trọng nghĩa vụ CBTT. Hủy niêm yết không đồng nghĩa doanh nghiệp giải thể. Các mốc này là lịch sử trong nguồn, không phải xác nhận trạng thái hiện tại của toàn bộ 100 mã.

Nguồn chính gồm [bảng HNX](https://www.hnx.vn/vi-vn/co-phieu-etfs/chung-khoan-ny-khong-ky-quy.html), [PDF HOSE ngày 08/10/2026](https://staticfile.hsx.vn/Uploads/UploadDocuments/2503178/20261008%20-%20Danh%20sach%20bo%20sung%20khong%20duoc%20giao%20dich%20ky%20quy-FUCTVGF4-FUCTVGF5.pdf) và thông báo xử phạt UBCKNN liên kết trong manifest. Đã loại quỹ/ETF, lý do chỉ mới niêm yết hoặc chỉ chưa đủ thời gian chờ; bỏ các ngân hàng/công ty chứng khoán trong phần chọn mẫu để tránh dùng cùng bộ tỷ số với doanh nghiệp thông thường. Đây là mẫu có chủ đích, không phải toàn thị trường hay bảng xếp hạng xác suất gian lận.

`priority` P1–P4 là thứ tự đọc bằng chứng: sai lệch BCTC đã bị xử phạt → nghĩa vụ CBTT/ý kiến kiểm toán → thuế/lỗ → trạng thái cần làm rõ. `document_date` là ngày tài liệu/ngày đăng tin, không mặc nhiên là ngày sự kiện bắt đầu hay ngày thông tin đầu tiên xuất hiện. `source_location` chỉ vị trí trong bảng/PDF; `source_urls` cho phép kiểm tra lại. PDF và bảng HTML đã tải nằm trong `data/raw/risk_screen_20261130/`, checksum ghi ở manifest; những nguồn chỉ đọc qua văn bản được công cụ tìm kiếm lập chỉ mục có `sha256: null`, không giả định đã lưu bản gốc.

**Trước khi đưa vào mô hình:** kiểm tra khả năng lấy BCTC, mã định danh doanh nghiệp, lịch sử tên/ngành và lịch công bố. Bằng chứng năm 2026 không được coi là thông tin đã biết trong giai đoạn 2021–2025. Cần định nghĩa nhãn, thời điểm dự báo, bổ sung nhóm đối chứng và chốt split theo doanh nghiệp/thời gian; danh sách 100 ứng viên này chưa phải bộ nhãn huấn luyện. Notebook 01 mặc định dùng cấu hình mở rộng 106 mã; giữ cấu hình 6 mã để chạy pilot và kiểm tra offline.

## Chạy notebook 02 — Làm sạch và chuẩn hóa

Mở [02_clean_standardize.ipynb](notebooks/02_clean_standardize.ipynb), chọn kernel **data_processing → Restart Kernel → Run All** sau khi bước 01 hoàn tất. Notebook có mục đích ở đầu, Markdown trước từng cell code và comment mục tiêu ở dòng đầu. Bước 02 chạy offline, không sửa JSON gốc, không tải thêm dữ liệu, không huấn luyện mô hình.

Đầu vào mặc định là snapshot `cafef_expanded_106_2021_2025_v1`. Đầu ra là `data/processed/cafef_clean_106_2021_2025_v1/`; manifest ở `artifacts/manifests/cafef_clean_106_2021_2025_v1/normalization_manifest.json`. Có thể chạy từ terminal ở gốc repo:

```powershell
conda activate data_processing
python scripts/normalize_data.py
python scripts/check_normalize_notebook.py
python -m unittest discover -s tests -p "test_*.py" -v
```

Luồng xử lý:

```text
Snapshot bước 01 + configs/normalization.yaml
    ↓ Kiểm tra checksum nguồn và metadata
    ↓ Chọn 9 chỉ tiêu bằng cả mã và tên, giữ loại báo cáo riêng
    ↓ Đọc số chính xác bằng Decimal, ghi đơn vị gốc và hệ số quy đổi
    ↓ Giữ phiên bản; cách ly số lỗi, mã lạ hoặc xung đột
    ↓ Tách CFO/CFI/CFF quý từ lũy kế, lưu ID mọi đầu vào
    ↓ Tạo bảng tài chính, kiểm tra cân đối và ba số HPG
Processed + bảng chất lượng + provenance + manifest
```

Các file triển khai:

| File | Trách nhiệm |
| --- | --- |
| `configs/normalization.yaml` | Phiên bản, đơn vị, ngưỡng kiểm tra, ánh xạ loại báo cáo, từ điển 9 chỉ tiêu và review có nguồn |
| `src/financial_assistant/data/normalize.py` | Điều phối bước 02; ánh xạ, xử lý trùng, tạo quan sát/bảng rộng, xuất Parquet và manifest |
| `src/financial_assistant/data/preprocessing/__init__.py` | Khai báo package chứa các hàm tiền xử lý; import không có tác dụng phụ |
| `src/financial_assistant/data/preprocessing/numbers.py` | Đọc số JSON bằng Decimal, phân biệt thiếu/0/lỗi, đổi hệ số đơn vị và chặn giá trị vượt ngưỡng |
| `src/financial_assistant/data/preprocessing/periods.py` | Chuyển năm/quý tài chính sang ngày bắt đầu/kết thúc chỉ khi có review xác minh cách gán nhãn và niên độ |
| `src/financial_assistant/data/quality.py` | Kiểm tra tài sản ≈ nợ + vốn chủ; tổng hợp độ phủ, cờ chất lượng và điều kiện dùng tiếp |
| `src/financial_assistant/data/asof.py` | Chọn quan sát khả dụng tại mốc thời gian đã biết; chặn thiếu `available_at`, không thay bằng ngày tải |
| `scripts/normalize_data.py` | Chạy cùng module như notebook từ terminal |
| `scripts/check_normalize_notebook.py` | Chạy notebook bằng kernel mới; chặn HTTP trong bản kiểm chứng; lưu bản executed dưới `evaluation/results/` |
| `tests/test_normalization.py` | Kiểm thử tiền chính xác, loại báo cáo, trùng/xung đột, đơn vị, niên độ, lũy kế, lineage, as_of và toàn vẹn đầu ra |

Từ điển hiện chọn doanh thu, LNST, LNST cổ đông công ty mẹ, tổng tài sản, nợ phải trả, vốn chủ, CFO, CFI và CFF. EPS và các chỉ tiêu khác nằm ngoài phạm vi bảng chuẩn hiện tại; vẫn giữ nguyên trong dữ liệu thô và thống kê tại `unmapped_metrics.csv`.

Các quy tắc đáng chú ý:

- **Số tiền:** Parquet dùng `decimal128(38,6)`, đọc bằng Pandas ra Decimal. Không đổi số nguyên lớn sang float; thiếu giữ null, số 0 và số âm hợp lệ được giữ. Ngưỡng trị tuyệt đối `10^19` VND là ngưỡng để rà nguồn, không phải kết luận sai phạm. Số quá ngưỡng được giữ ở raw/provenance và cách ly khỏi giá trị dùng tiếp.
- **Đơn vị:** API hiện trả đơn vị null. Hệ số mặc định 1/VND là giả định có cờ `unit_unverified`; chỉ review HPG Q3/2025 có phạm vi xác minh cụ thể. Nếu nguồn có đơn vị trong từ điển thì quy đổi theo hệ số; đơn vị khác chưa hỗ trợ bị cách ly. Không tự suy ra hệ số từ độ lớn số tiền.
- **Loại báo cáo:** giữ `provider_report_type`; H/N tạm ánh xạ thành `consolidated`/`standalone` và gắn cờ ngoài review. M/X/s giữ là unknown và cách ly. Không gộp hoặc lấy trung bình hợp nhất và riêng lẻ.
- **Quý/lũy kế:** các chỉ tiêu cân đối là thời điểm. KQKD theo quy ước quý đã công khai. Dòng tiền mặc định YTD: Q1 giữ nguyên; Q2–Q4 lấy lũy kế hiện tại trừ lũy kế ngay trước, cùng năm nguồn và loại báo cáo, hệ số tương thích. Thiếu kỳ trước thì quý suy ra giữ null. `input_observation_ids` lưu cả hai đầu vào. Đây là phép biến đổi tạm thời ngoài các kỳ đã review, không mặc nhiên đúng với mọi niên độ.

Nếu review xác định một kỳ KQKD là lũy kế, có thể cấu hình `income_basis: year_to_date`: module giữ quan sát doanh thu/LNST lũy kế với hậu tố `_ytd`, rồi suy ra số quý bằng cùng quy tắc kỳ liền trước. Không gán số lũy kế trực tiếp vào cột doanh thu/LNST quý.
- **Lịch tài chính/ngành:** chưa xác minh thì `fiscal_year`, `period_start/end` và ngày hiệu lực ngành giữ null; `fiscal_period_id=provider:2025Q3` để tránh nhận nhầm là lịch dương. `provider_year/quarter` luôn giữ. Hàm lịch tài chính hỗ trợ năm kết thúc tháng khác 12 qua review; test có năm kết thúc tháng 9. Không đoán ngành ICB từ tên doanh nghiệp. Tên/profile là snapshot hiện tại, chưa phải lịch sử hồ sơ.
- **Phiên bản/trùng:** `observation_id` gắn khóa chỉ tiêu với nguồn và chính sách; mỗi nguồn vẫn có quan sát riêng. Nếu nhiều bản có cùng giá trị, chọn đại diện cố định theo ID và giữ mọi provenance. Nếu các giá trị hợp lệ cùng khóa xung đột, cách ly thay vì chọn bản tải sau. Slot LCTT có tên không khớp bị loại trước khi so xung đột để không làm mất chỉ tiêu đúng.
- **Theo thời điểm:** `published_at/available_at` giữ thiếu nếu không có bằng chứng. Dòng tiền suy ra chỉ có ngày khả dụng khi mọi đầu vào đều có; lấy mốc lớn nhất. `select_as_of` loại quan sát khả dụng sau mốc truy vấn và từ chối khi không có quan sát hợp lệ. Với snapshot thật hiện tại, chưa dùng được chế độ point-in-time.

Các file kết quả:

| File trong thư mục processed | Nội dung và cách dùng |
| --- | --- |
| `companies.parquet` | Hồ sơ doanh nghiệp, ngành dự án, hệ phân ngành và trạng thái xác minh; không giả lập lịch sử ngành |
| `financials.parquet` | Bảng rộng theo mã × năm/quý nguồn × loại báo cáo, dùng cho Pandas; giữ CFO lũy kế và CFO quý ở hai cột khác nhau |
| `observations.parquet` | Bảng dài từng chỉ tiêu gốc đã ánh xạ và chỉ tiêu tính ra; số tiền, ID bất biến, cờ và trạng thái chọn/cách ly |
| `provenance.parquet` | Metadata từng quan sát: nguồn, URL, file gốc, checksum, thời điểm, phép biến đổi, ID đầu vào; nối bằng `observation_id` |
| `quarantine.parquet` | Quan sát chưa được chọn vì mã loại báo cáo lạ, tên không khớp, số lỗi hoặc xung đột |
| `quality_report.json` | Tổng kết số dòng, độ phủ, cờ, kiểm tra cân đối, đối chiếu và giới hạn sử dụng |
| `raw_numeric_issues.csv` | Số không hợp lệ/vượt ngưỡng ở toàn bộ inventory, kể cả chỉ tiêu ngoài từ điển |
| `unmapped_metrics.csv` | Tên/mã và số dòng của các chỉ tiêu chưa ánh xạ; đầu vào để mở rộng từ điển sau này |
| `balance_checks.csv` | Cân đối đạt/lệch/không đủ số để kiểm tra; sai lệch không được tự sửa |
| `normalization_spot_checks.csv` | So sánh sau chuẩn hóa với ba giá trị HPG có tài liệu gốc |
| `review_queue.csv` | Độ phủ từng mã và tổng hợp vấn đề cần review |

`normalization_manifest.json` nằm trong `artifacts/manifests/<version>/`, lưu hash code/chính sách/đầu vào và checksum các đầu ra. Khi đổi một trong các phần đó, dùng dataset_version mới; không sửa tay processed. Toàn bộ `data/processed` vẫn bị Git ignore. Không cần cài thêm dependency so với extra `[data,notebook]`.

Kết quả trên snapshot 106 doanh nghiệp:

| Nội dung | Kết quả |
| --- | ---: |
| Dòng chỉ tiêu nguồn | 147.956 |
| Dòng quan sát sau ánh xạ và suy ra dòng tiền quý | 25.650 |
| Dòng doanh nghiệp–kỳ–loại báo cáo | 2.007 |
| Dòng đủ sáu chỉ tiêu, gồm CFO quý tạm suy ra | 1.898 |
| Dòng đủ chỉ tiêu và cân đối đạt để khảo sát | 1.865 |
| Đối chiếu HPG | 3/3 |
| Số gốc cần kiểm tra do vượt ngưỡng | 7 |
| Phương trình cân đối đạt/lệch/chưa kiểm tra được | 1.963 / 36 / 8 |

**Điều kiện sử dụng:** `ready_for_step03_exploration=True` cho phép khảo sát hồi cứu có điều kiện; lọc `exploration_eligible` và tiếp tục đọc `quality_flags`. Đây không phải chứng nhận dữ liệu sạch hoàn toàn: `strict_normalization_complete=False`, `point_in_time_eligible=False`. Cần xác minh đơn vị, H/N, kỳ/lũy kế, niên độ và ngành cho phạm vi nghiên cứu chính thức. Cờ lỗi/tên không khớp hoặc lệch cân đối không phải nhãn gian lận.

Đã đạt **43 tests**, gồm 14 tests bước 02. Cả 13 cell xử lý của notebook 02 chạy bằng kernel Conda mới trên snapshot thật, có guard chặn HTTP; bản đã chạy để xem output nằm ở `evaluation/results/normalization_notebook_check/02_clean_standardize.executed.ipynb`. Bản notebook nguồn giữ output sạch để thành viên Run All lại.

## Trạng thái dự án

Đã có notebook `00_setup`, `01_collect_data` và `02_clean_standardize`. Đã tải dữ liệu thật 106 doanh nghiệp và chuẩn hóa theo chế độ hồi cứu có giả định/cờ chất lượng. Các bước `03–11` và ứng dụng vẫn là kế hoạch; chưa huấn luyện mô hình dự báo và chưa xác minh đầy đủ điều kiện point-in-time.

Xem [pipeline phát triển](pipeline.md) để đọc các giai đoạn triển khai, cách đánh giá và phân công dự kiến. Yêu cầu sản phẩm nộp được ghi trong [đề bài](de_bai.md).
