# AI Financial Data Assistant

Bài tập lớn môn **Xử lý ngôn ngữ tự nhiên (NLP)**: trợ lý hỏi đáp báo cáo tài chính doanh nghiệp niêm yết Việt Nam bằng tiếng Việt (**Text-to-Pandas**), kết hợp **khai phá mẫu tuần tự emerging theo ngành** để cảnh báo sớm rủi ro tài chính (*Industry-Aware Emerging Sequential Pattern Mining for Financial Risk Early Warning*).

```text
"5 công ty ngành thép có ROA thấp nhất năm 2024"
   → hiểu câu hỏi (kỳ, mã, ngành ICB, chỉ tiêu, điều kiện)  → QueryFrame
   → sinh mã Pandas (luật an toàn hoặc LLM Gemini)     → kiểm tra AST allow-list
   → chạy trong tiến trình sandbox trên dữ liệu đóng băng     → bảng + biểu đồ + giải thích + nguồn

Lịch sử 8 quý của doanh nghiệp → mỗi quý 6 tín hiệu (1/0/x = thiếu) theo phân vị ngành (lùi cấp ICB2→ICB1→thị trường)
   → mẫu tuần tự itemset (GR làm trơn, Fisher, bỏ trùng) → hồi quy logistic → điểm khởi phát suy giảm + căn cứ
```

## Kết quả chính

| Hạng mục | Kết quả |
| --- | --- |
| Dữ liệu | **519 doanh nghiệp** phi tài chính HOSE/HNX, **9.489** doanh nghiệp–quý (2021Q1–2025Q4), 17 ngành ICB cấp 2; bảng năm `dfy` lấy **BCTC năm đã kiểm toán** (477–483 DN/năm), thiếu mới cộng 4 quý |
| Chất lượng dữ liệu | Phát hiện nguồn trả **khối số liệu toàn 0** cho báo cáo chưa có (6.946 quan sát) và tổng LCTT = 0 bên cạnh các dòng khác 0 (661): coi là **thiếu**, không phải 0 — trước đây làm sai CFO quý (ví dụ HPG 2024Q3) và nhãn rủi ro |
| Thiết kế mẫu | 6 pilot + 100 ứng viên rủi ro + 107 đối chứng cùng ngành (ngẫu nhiên có seed) + 306 tổng thể thị trường |
| Benchmark NLP | 180 câu (60 họ mẫu × 3), 20 loại truy vấn, mã vàng độc lập, chấm theo kết quả thực thi |
| Text-to-Pandas (rule-based) | test benchmark **100%**; bộ viết tay **v2 (38 câu, khóa trước khi sửa parser): 71,1%** — ước lượng held-out; sau khi sửa lỗi tổng quát (alias thương hiệu, "âm" đứng trước chỉ tiêu, "liên tiếp N quý", so sánh hai chỉ tiêu, xu hướng theo năm, chênh lệch sau kiểm toán): v1 100%, v2 100% (không còn là held-out) |
| Text-to-Pandas với LLM (Gemini 3.5 Flash-Lite) | test: `llm_schema` 65,0% → `llm_dict` 65,0% → `llm_full` (ví dụ + tự sửa) **96,7%**; `hybrid` **100%**. Bộ viết tay v2 (LLM chưa từng thấy): `llm_full` 89,5%, `hybrid` 97,4%. Thiếu từ điển/ví dụ, LLM chủ yếu lấy sai tập dòng (14–15/60 câu test); với `llm_full`, lỗi còn lại gần như toàn là **từ chối sai** (trả lời khi không có dữ liệu/câu mơ hồ) — đúng chỗ luật mạnh |
| Bộ chat viết tay v3 (29 câu, khóa trước khi chạy) | luật **96,6%**, `hybrid` 96,6%, `llm_full` 89,7%; câu luật sai ("diễn biến lợi nhuận" không dấu chứa "biên lợi nhuận") thì LLM làm đúng → hợp luật ∪ LLM = 100% |
| Độ bền với nhiễu (120 câu dev+test) | trước khi sửa: 1 lỗi gõ **66,7%**, kiểu chat 75,8%, chat + lỗi gõ **53,3%** (McNemar–Holm p<0,05); sau khi thêm sửa chính tả có kiểm soát + viết tắt chat, đo trên **bản rút nhiễu mới**: 100% / 99,2% / 99,2%. `llm_full` trên mẫu 40 câu: 95,0% / 82,5% / 87,5% |
| An toàn sandbox | tìm và vá lỗ hổng ghi file qua `df.apply("to_pickle", ...)` (pandas gọi hàm theo tên chuỗi); thêm audit hook PEP 578 chặn ghi file/tạo tiến trình; bộ 23 kiểu tấn công đều thất bại, không để lại file |
| Ablation từ điển tài chính | bỏ đồng nghĩa/viết tắt: dev 65%, test 60%, stress v1 72,2%, stress v2 63,2% (**−28 đến −40 điểm**, McNemar p<0,01); bỏ alias doanh nghiệp/ngành: gần như không đổi |
| **Cảnh báo sớm `risk_519_v3`** (app đang dùng; [chi tiết](docs/risk_v3.md)) | Nhãn mới **khởi phát suy giảm** (LNST 12 tháng chuyển âm hoặc vốn chủ ≤ 0, chỉ xét DN chưa suy giảm, không cần CFO); giữ cửa sổ thiếu số liệu. Độ phủ 2026Q1: **454 DN** (436 được chấm + 18 đang suy giảm) so với 122 ở v2. Test 1.216 mẫu, 455 DN, 33 dương (2,7%): mô hình chọn B2 (H + mẫu itemset) PR-AUC **0,279** [0,157; 0,440], B1 0,263, luật "quý gần nhất lỗ" 0,069. B2 − B1 = +0,016 [−0,020; +0,053]: chưa có ý nghĩa thống kê; C1/B4 không hơn H về PR-AUC, B4 có precision cao nhất (0,41). Mẫu v3 ít trùng H hơn (AUC trung vị dự đoán mẫu từ H: 0,69–0,80 so với 0,90 ở v2) |
| Cảnh báo sớm `risk_519_v2` (bản cũ, giữ nguyên; test 297 mẫu, 156 DN, 20 dương) | B1 lịch sử 4 quý: PR-AUC **0,228** [0,094; 0,381], ROC-AUC 0,753, so với persistence 0,111 (tỷ lệ nền 6,7%) |
| Ablation | B1 − P0 = **+0,117** [+0,018; +0,227]; mô hình chọn trên validation là B2 (0,373) nhưng trên test các khối mẫu tuần tự (B2/B3/C1/B4) **không cải thiện** so với B1 (KTC chứa 0) |
| Vì sao C1/B4 = B1 | Cấu hình tốt nhất trên validation giữ **0 mẫu** nên trùng B1. Phân tích hậu kiểm buộc giữ ≥ 1 mẫu (`scripts/run_risk_sensitivity.py`): C1 với 7 mẫu đạt PR-AUC **0,308**, Δ = +0,080 [−0,010; +0,132] (gợi ý nhưng chưa có ý nghĩa thống kê); B4 kém hơn vì 15/17 ngành không đủ ca dương để khai phá riêng |

Sau khi bỏ các số 0 giả, CFO quý thiếu ở 31% doanh nghiệp–quý (nguồn không có LCTT, đặc biệt 2023Q3 và 2025Q2), nên số cửa sổ đủ tín hiệu giảm mạnh so với `risk_519_v1` (1.069 → 297 mẫu test); kết quả v1 dựa trên CFO bị làm sai nên đã bị loại khỏi repo. Kết quả rủi ro là **backtest hồi cứu**: ngày khả dụng ước tính bằng hạn công bố luật định (+45 ngày), không phải ngày công bố thật. Con số 100% trên test của benchmark sinh từ khuôn mẫu là cận trên; bộ câu viết tay cho ước lượng thực tế hơn. Chi tiết: tab **Đánh giá** trong web app, [notebook 09](notebooks/09_final_evaluation.ipynb), `reports/paper/tables/`.

## Chạy nhanh

Yêu cầu: Python 3.10–3.13 (đã kiểm chứng 3.13 trên Windows).

```powershell
python -m venv .venv
.venv\Scripts\activate                       # macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[all]"
```

### Chạy từ bản zip (không cần mạng, không cần API key)

Bản zip nộp bài có sẵn toàn bộ `data/`: trang nguồn thô đã lưu, metadata kèm checksum, bảng đã chuẩn hóa, đặc trưng và bộ đệm câu trả lời Gemini (`data/llm_cache/`). Vì vậy mọi bước đều chạy offline và kết quả LLM được phát lại từ bộ đệm.

```powershell
python -m pytest -q                       # 482 tests
python scripts/check_notebooks.py         # chạy lại notebook 00–13 bằng kernel mới (01–02 chặn HTTP)
python scripts/collect_data.py --config configs/data_market.yaml   # bước 01: kiểm checksum snapshot, không gọi mạng
python scripts/normalize_data.py --config configs/normalization_market.yaml  # bước 02: tái lập đúng bản v4
python app/server.py                      # web app: http://127.0.0.1:8000
```

Chỉ cần `.env` (sao chép từ `.env.example`) khi muốn hỏi LLM những câu **mới** chưa có trong bộ đệm. Không có khóa thì trợ lý vẫn chạy bằng parser luật (đường chính của hệ thống hybrid).

Toàn bộ pipeline từ terminal (cùng module với notebook):

```powershell
python scripts/build_reference.py --allow-network                 # ICB + danh mục niêm yết (VNDirect)
python scripts/collect_data.py --config configs/data_market.yaml --allow-network   # 519 mã, ~1 giờ lần đầu
python scripts/normalize_data.py --config configs/normalization_market.yaml       # bước 02
python scripts/collect_annual.py --allow-network                  # BCTC năm (kiểm toán), ~25 phút lần đầu
python scripts/normalize_annual.py                                # chuẩn hóa BCTC năm
python scripts/build_features.py                                  # bước 03: df, dfy, đặc trưng
python scripts/build_benchmark.py                                 # bước 04: 180 câu + mã vàng
python scripts/evaluate_nlp.py --split dev                        # bước 05: phát triển trên dev
python scripts/run_risk_pipeline.py                               # bước 06–09 rủi ro v2 (bản cũ, giữ để tái lập)
python scripts/run_risk_pipeline.py --config configs/risk_v3.yaml # bước 06–09 rủi ro v3 + chấm điểm cho app
python scripts/analyze_pattern_redundancy.py --config configs/risk_v3.yaml  # mẫu trùng thông tin với H đến đâu
python scripts/evaluate_nlp.py --split test --final               # bước 09: NLP trên test
python scripts/build_stress_set.py --version nlp_stress_v1        # bộ 36 câu viết tay
python scripts/build_stress_set.py --version nlp_stress_v2        # 38 câu viết tay, khóa trước khi sửa parser
python scripts/build_stress_set.py --version nlp_stress_v3        # 29 câu kiểu chat, khóa trước khi chạy
python scripts/run_robustness.py --salt v2                         # độ bền với nhiễu (bản rút mới)
python scripts/analyze_nlp.py                                     # McNemar–Holm, phân loại lỗi, chi phí
python scripts/run_lexicon_ablation.py                            # ablation từ điển (không cần LLM)
python scripts/export_report.py                                   # bước 11: hình + bảng LaTeX
python scripts/make_architecture_figure.py                        # sơ đồ kiến trúc
python scripts/package_reports.py                                 # gói báo cáo + slide cho Overleaf
```

Báo cáo ACL (`reports/paper/main.tex`), slide (`reports/slides_ipbeja/`, ≤20 trang) và kịch bản video (`reports/demo/demo_script.md`): xem [reports/paper/README.md](reports/paper/README.md).

Hoặc dùng `make all` (xem [Makefile](Makefile)). Kiểm thử: `python -m pytest -q` (482 tests); chạy lại toàn bộ notebook 00–13 bằng kernel mới (01–02 offline, chặn HTTP): `python scripts/check_notebooks.py`.

### Web app

```powershell
python app/server.py          # http://127.0.0.1:8000
```

Bảy trang: **Tổng quan** · **Trợ lý hỏi đáp** (cách hiểu câu hỏi, mã Pandas, bảng, biểu đồ, giả định, nguồn) · **Doanh nghiệp** (hồ sơ, biểu đồ quý, thẻ cảnh báo có chuỗi trạng thái 8 quý, mẫu khớp và yếu tố đóng góp; doanh nghiệp đã lỗ 12 tháng hiện là *đang suy giảm*) · **Cảnh báo sớm** (xếp hạng quý tới theo ngành) · **Mẫu tuần tự** (mẫu emerging chung/theo ngành) · **Đánh giá** (benchmark NLP, PR-AUC kèm KTC, ablation) · **Phương pháp & dữ liệu**. Có giao diện sáng/tối, tìm mã bằng phím `/`, và đường dẫn chia sẻ câu hỏi `#/assistant?q=...`.

Trợ lý xếp hạng được cả **ngành** ("Top 5 ngành có ROE cao nhất 2024": trung vị theo ngành, chỉ xét ngành có ≥ 5 doanh nghiệp, hoặc trung bình nếu câu hỏi nói "trung bình"). Với chỉ tiêu nguồn dữ liệu không có (lợi nhuận gộp, giá vốn, EBITDA, EPS), trợ lý trả lời *chưa có dữ liệu* thay vì thay bằng một chỉ tiêu gần nghĩa. Hai nhánh này được thêm sau khi đóng băng đánh giá: parser cũ và mới cho cùng frame và cùng mã trên cả 1.402 câu đã chấm, nên mọi kết quả trong báo cáo không đổi.

### Sandbox khi có nhiều truy vấn đồng thời

Các request dùng chung một `SandboxRunner` được xử lý lần lượt bằng một khóa bao trọn gửi–nhận và vòng đời worker. Một request không thể đọc kết quả của request khác hoặc thay worker đang được sử dụng. Khi timeout, kết nối hỏng hay truy vấn bị ngắt, worker và pipe cũ được hủy trước khi xử lý request tiếp theo. `close()` chờ lượt đang chạy kết thúc/timeout rồi mới đóng tài nguyên.

Timeout là thời gian chờ phản hồi worker sau khi gửi yêu cầu; không tính thời gian chờ lấy khóa. Cách này ưu tiên kết quả đúng với worker dùng chung; không thực thi song song nhiều truy vấn trong cùng runner. Regression tests bao phủ khởi động đồng thời, kết quả scalar/bảng, timeout có request đang đợi, lỗi send/poll/recv, đóng trong lúc chạy, worker chết và lỗi khởi tạo process: `python -m pytest tests/execution/test_sandbox_concurrency.py -q`.

### Lọc đồng thời nhiều điều kiện

Parser giữ một cây điều kiện trong `QueryFrame.condition_expression`, gắn từng ngưỡng với đúng chỉ tiêu, hỗ trợ VÀ/đồng thời/nhưng, HOẶC và nhóm ngoặc (VÀ được ưu tiên trước HOẶC). Trường `condition` giữ điều kiện đầu tiên để tương thích; phần sinh mã và giao diện đọc toàn bộ cây điều kiện. Giữ đúng `>`, `<`, `>=`, `<=`, `=`, dấu âm, tỷ/nghìn tỷ, tỷ lệ %, và so sánh chỉ tiêu với chỉ tiêu. Dữ liệu thiếu không thỏa điều kiện tương ứng.

Ví dụ: **“Doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024”** áp dụng đồng thời `(revenue > 1000) & (net_income < 0)`. Trên bộ dữ liệu `features_519_v2`, kết quả đúng là **9 doanh nghiệp**: HII, HSG, KHP, PGD, SHN, SMC, THT, TLH, VOS. Trước khi sửa, chỉ lọc doanh thu nên trả về 99 doanh nghiệp. Điều kiện được áp dụng trước khi đếm hoặc lấy top; cũng được kiểm tra ở từng quý của truy vấn chuỗi liên tiếp. Phạm vi mã, ngành và quý/năm được giữ lại.

Nếu chưa hiểu đầy đủ một mệnh đề, toán tử hoặc nhóm ngoặc, nhánh luật yêu cầu làm rõ thay vì chạy một phần điều kiện. Truy vấn lọc hiện chọn một quý hoặc một năm; lọc theo khoảng nhiều năm hoặc kết hợp tổng hợp ngành cần tách thành câu hỏi rõ hơn. Trong chế độ hybrid, câu hỏi parser đã hiểu được thực thi bằng luật; với câu hỏi cần làm rõ, LLM vẫn có thể được dùng theo cơ chế hiện có.

Kiểm tra hồi quy: `python -m pytest tests/nlp/test_compound_conditions.py -q` (52 trường hợp). Toàn bộ test khi đó (393) qua; bộ benchmark đóng băng 60 câu test được chạy lại trên dữ liệu thật đạt 60/60. Các kết quả benchmark lịch sử trong báo cáo chưa được tính lại toàn bộ sau thay đổi này.

### Loại trừ doanh nghiệp và nhận diện chỉ tiêu xu hướng

Mã cần tra cứu nằm trong `tickers`; mã cần bỏ khỏi phạm vi nằm trong `excluded_tickers`. Các cụm “loại trừ”, “ngoại trừ”, “trừ”, “không tính”, “không bao gồm”, “bỏ qua” được nhận diện riêng, hỗ trợ nhiều mã/tên doanh nghiệp và mã có chữ số. Phạm vi loại trừ được áp dụng **trước** khi lấy top, đếm, tổng hợp, xét chuỗi liên tiếp hoặc xếp hạng rủi ro. Giao diện và phần diễn giải hiển thị rõ mã bị loại trừ. Mã không xác định, danh sách chưa đầy đủ hoặc yêu cầu loại toàn bộ mã đang so sánh sẽ được hỏi lại.

Ví dụ **“Top 3 doanh nghiệp doanh thu cao nhất năm 2024, loại trừ HPG”** vẫn là xếp hạng ba doanh nghiệp, không chuyển thành tra cứu HPG. Bộ lọc chỉ tạo phạm vi cục bộ cho từng truy vấn, không thay đổi dữ liệu nguồn hay ảnh hưởng câu hỏi tiếp theo.

**“Diễn biến lợi nhuận của HPG từ 2021 đến 2025”** trả cột `net_income`, đơn vị tỷ đồng. Tín hiệu xu hướng được tách khỏi tên chỉ tiêu trước khi so khớp vì “diễn biến” bỏ dấu có thể chồng lên “biên lợi nhuận”. Câu **“diễn biến biên lợi nhuận”** vẫn trả `net_margin` (%); có thể hỏi cả hai chỉ tiêu cùng lúc hoặc xem theo năm. Diễn giải và biểu đồ tự chọn cột `period`/`year` tương ứng, tránh lỗi web khi xem xu hướng theo năm.

Kiểm thử: `python -m pytest tests/nlp/test_exclusions_and_trends.py -q` (56 trường hợp), gồm loại trừ trước top-k, điều kiện kết hợp, kiểm tra giá trị lợi nhuận trực tiếp, giữ đúng biên lợi nhuận và dữ liệu không bị thay đổi giữa các câu hỏi. Bộ benchmark 60 câu test được kiểm tra lại trên dữ liệu thật; kết quả báo cáo lịch sử không tự cập nhật.

### Dấu so sánh, nguồn import notebook 00 và dependency CI

Nhánh luật giữ nguyên `>=`/`<=` từ câu hỏi đến mã Pandas, bao gồm giá trị đúng bằng ngưỡng. `LNST >= 0` gồm cả lợi nhuận bằng 0; `LNST <= 0` cũng gồm lợi nhuận bằng 0; dữ liệu thiếu không được coi là 0. Hỗ trợ thêm `≥`, `≤`, `> =`, `< =` và cách nói lớn/cao hơn hoặc bằng, nhỏ/thấp hơn hoặc bằng. Toán tử được chuẩn hóa trước khi nhận diện kỳ để ngưỡng tiền như `≥ 2024 tỷ` không bị hiểu thành năm.

Cell 1 của notebook 00 tìm gốc repo từ thư mục làm việc **trước khi import package**, luôn đưa `src/` hiện tại lên đầu `sys.path`, xóa mọi module `financial_assistant` và `financial_assistant.*` đã cache, rồi kiểm tra `Package file` thuộc repo đó. Cách này xử lý cả editable install trỏ repo cũ và kernel đã import module cũ. Cell dừng nếu thư mục làm việc không thuộc một repo hợp lệ. Chọn kernel Conda `data_processing`, mở notebook trong repo hiện tại và **Run All**; manifest ghi thêm `project_root`, `package_file`, `import_mode`. Thay đổi chỉ áp dụng cho kernel, không cài lại hoặc sửa cấu hình Conda.

Workflow CI cài `.[data,ml,app,dev]`, rồi chạy `pip check` và toàn bộ pytest. Gemini dùng REST qua thư viện chuẩn Python, không cần SDK riêng. Các luồng LLM được kiểm tra bằng transport giả lập, không cần khóa và không gửi yêu cầu API. Ma trận GitHub Actions là Ubuntu/Windows với Python 3.11 và 3.13.

Trên Windows, đường dẫn ngắn 8.3 như `C:/Users/RUNNER~1/...` và đường dẫn dài `C:/Users/runneradmin/...` có thể trỏ cùng thư mục nhưng khác nhau khi so sánh bằng `relative_to()`. Hàm thu thập chuẩn hóa cả `root` và `config_path` bằng `Path.resolve()` ngay từ đầu, đồng nhất với `project_path()`, rồi mới tạo đường dẫn tương đối trong manifest. Kiểm thử `tests/data/test_collection.py` bao phủ đường dẫn tương đối, `..`, thu thập online/offline và tên ngắn Windows thực qua `GetShortPathNameW`; phát lại bằng tên dài vẫn kiểm tra đúng checksum và giữ nguyên manifest. Test 8.3 chỉ chạy trên Windows khi hệ thống tệp hỗ trợ tên ngắn.

Kiểm thử riêng: `python -m pytest tests/nlp/test_inclusive_comparisons.py tests/test_setup_import_origin.py -q` (33 trường hợp), bao gồm giá trị bằng ngưỡng, đếm theo quý/năm, so sánh hai chỉ tiêu, dữ liệu thiếu và kernel có cache module cũ. Kiểm tra notebook thật: `python scripts/check_notebooks.py 00`; bản có output nằm trong `evaluation/results/notebook_checks/`.

### Giải thích kiến thức tài chính

App tách câu hỏi **khái niệm** khỏi câu hỏi **tính số liệu doanh nghiệp**. “Giải thích các chỉ số” trả ngay phần tổng quan doanh thu, lợi nhuận, biên lợi nhuận, ROA, ROE, tỷ lệ nợ, CFO và dồn tích; không yêu cầu chọn mã/kỳ trước. Có thể hỏi “ROA và ROE khác nhau thế nào?”, “CFO âm có ý nghĩa gì?”, “EPS là gì?”. Khái niệm EPS/EBITDA/lợi nhuận gộp vẫn được giải thích, đồng thời nêu rõ dữ liệu hiện chưa có để tra cứu giá trị doanh nghiệp.

Luồng này dùng `action=explain`, `intent=explain_metric`, trả nội dung văn bản và nguồn từ điển. Khi có Gemini (các phương pháp LLM hoặc hybrid), app gửi prompt giải thích gọn với các định nghĩa liên quan, không kèm toàn bộ schema/bảng mẫu của luồng Pandas. Thiếu khóa hoặc phản hồi không phù hợp thì dùng phần giải thích được biên soạn trong `nlp/knowledge.py`. Luồng kiến thức không chạy code do mô hình sinh. Công thức phản ánh quy ước thực tế của dự án, như ROA/ROE dùng số dư cuối kỳ và ROA/ROE quý chưa quy đổi thành năm.

Câu hỏi “ROE của HPG năm 2024 là bao nhiêu?” vẫn truy vấn số liệu và được kiểm tra trong sandbox. Web đã có hội thoại theo phiên: “còn lợi nhuận?”, “so với năm trước tăng bao nhiêu?”, “so sánh thêm HSG”. Với đại từ mơ hồ sau khi so sánh nhiều công ty, trợ lý hỏi lại. Xem [hội thoại có ngữ cảnh](docs/conversation.md) và [notebook 12](notebooks/12_conversation.ipynb). Có thể hỏi tiếp “trong số đó”, “công ty đầu tiên” theo đúng bảng vừa trả về, tối đa 100 mã; xem [hướng dẫn tham chiếu kết quả](docs/result-context.md) và [notebook 13](notebooks/13_result_context.ipynb). Các kết quả benchmark đóng băng trước đây chỉ đánh giá luồng phân tích số liệu. Luồng kiến thức có 46 trường hợp kiểm thử riêng: `python -m pytest tests/nlp/test_knowledge.py -q`.

### Bật các phương pháp LLM với Gemini

Không có khóa, trợ lý chạy chế độ luật (`rule_based`/`hybrid`) và các phương pháp `llm_*` được bỏ qua.

* **Gemini** (mặc định, `nlp.llm_provider: gemini`, mô hình `gemini-3.5-flash-lite`): sao chép `.env.example` thành `.env` (đã bị Git bỏ qua) và điền `GEMINI_API_KEYS=khóa1,khóa2`. Hết hạn mức ngày ở khóa này thì tự chuyển sang khóa sau (hạn mức tính theo project Google Cloud). Câu trả lời được lưu đệm trong `data/llm_cache/`: chạy lại hoặc chấm lại không tốn lượt, lần chạy bị dừng vì hết hạn mức sẽ tiếp tục từ chỗ dừng.

Đầu ra JSON theo schema, `llm_full` thêm từ điển dữ liệu + 6 ví dụ truy hồi + tự sửa lỗi theo phản hồi thực thi (tối đa 2 lần). Khóa không bao giờ vào notebook, log, bộ đệm hay sandbox.

## Kiến trúc

| Thư mục | Nội dung |
| --- | --- |
| `src/financial_assistant/data/` | Thu thập (CafeF, VNDirect ICB), chuẩn hóa, đặc trưng `features.py` |
| `src/financial_assistant/nlp/` | `terms` (từ vựng tài chính), `spelling` (sửa lỗi gõ có kiểm soát, viết tắt chat), `schema_linking/catalog`, `semantic_parser`, `conditions` (cây điều kiện VÀ/HOẶC), `exclusions` (phạm vi loại trừ), `knowledge` (giải thích chỉ số), `codegen`, `prompts`, `llm` (Gemini REST, lưu đệm, xoay khóa), `generator`, `benchmark`, `experiment` |
| `src/financial_assistant/execution/` | `validator` (AST allow-list, chặn cả tên hàm dạng chuỗi), `runner` (sandbox tiến trình riêng, timeout, không mạng, tắt I/O pandas, audit hook PEP 578) |
| `src/financial_assistant/mining/` | `encode` (3 bit theo ngành ở v2; `ItemsetEncoder` 6 tín hiệu có giá trị thiếu, lùi cấp ngành ở v3), `miner` (mẫu liên tiếp/itemset có quãng cách, support, GR làm trơn, Fisher, bỏ mẫu trùng) |
| `src/financial_assistant/risk/` | `dataset` (cửa sổ, chính sách thiếu số liệu, nhãn persistence v1 / khởi phát suy giảm v2, chia theo thời gian, embargo), `models` (P0, B0, B1, B1X, B2–B4, C1), `pipeline` |
| `src/financial_assistant/evaluation/` | Chấm Text-to-Pandas theo kết quả thực thi; `compare` (McNemar chính xác + Holm, Wilson, phân loại lỗi, chi phí); `perturb` (nhiễu giữ nghĩa có seed); PR-AUC, bootstrap theo doanh nghiệp |
| `src/financial_assistant/explanation/`, `assistant/` | Diễn giải có căn cứ, service dùng chung cho notebook 10 và web app |
| `src/financial_assistant/reporting.py` | Xuất hình và bảng LaTeX cho báo cáo |
| `app/` | FastAPI (`server.py`) + SPA tĩnh (`static/`: HTML/CSS/JS, biểu đồ SVG tự viết, không CDN) |
| `notebooks/` | `00`–`11`, mỗi notebook một bước, gọi module dùng chung |
| `configs/` | Phiên bản dữ liệu, đặc trưng, hợp đồng chấm điểm, giao thức rủi ro, app |
| `evaluation/questions/`, `ground_truth/` | Benchmark đóng băng (được Git theo dõi) |

## Các bước 03–11

| Bước | Notebook | Nội dung | Đầu ra |
| --- | --- | --- | --- |
| 03 | [03_features](notebooks/03_features.ipynb) | `df` quý, `dfy` năm (BCTC năm kiểm toán, thiếu mới cộng đủ 4 quý; chênh lệch LNST sau kiểm toán), 11 tỷ số, ICB, ngày khả dụng proxy | `data/features/features_519_v2/` |
| 04 | [04_nlp_benchmark](notebooks/04_nlp_benchmark.ipynb) | 180 câu, tách theo họ mẫu, mã vàng độc lập | `evaluation/questions/nlp_bench_v2/`, `nlp_stress_v1/`, `nlp_stress_v2/` |
| 05 | [05_text_to_pandas](notebooks/05_text_to_pandas.ipynb) | Parser → codegen → sandbox; đánh giá dev, phân tích lỗi | `evaluation/results/nlp_bench_v2/nlp_dev/` |
| 06 | [06_risk_dataset](notebooks/06_risk_dataset.ipynb) | Cửa sổ 4 quý, nhãn quý t+1, giao thức trước cuối quý, embargo | `data/features/features_519_v2/risk/risk_519_v2/`, manifest split |
| 07 | [07_pattern_mining](notebooks/07_pattern_mining.ipynb) | Mã hóa toàn thị trường vs theo ngành, mẫu emerging | `artifacts/patterns/risk_519_v2/` |
| 08 | [08_model_selection](notebooks/08_model_selection.ipynb) | 7 phương pháp, cùng lưới tham số, chọn bằng PR-AUC validation | bundle + `selected_model.json` |
| 09 | [09_final_evaluation](notebooks/09_final_evaluation.ipynb) | Test đóng băng: chỉ nạp bundle; KTC bootstrap; ablation; theo ngành/nhóm mẫu | `evaluation/results/risk_519_v2/final/` |
| 10 | [10_assistant_demo](notebooks/10_assistant_demo.ipynb) | Service hoàn chỉnh (dùng chung với web app) | — |
| 11 | [11_report_export](notebooks/11_report_export.ipynb) | Hình PDF/PNG, bảng LaTeX, `results_summary.json` | `reports/` |

Bước 00–02 (môi trường, thu thập, chuẩn hóa) được mô tả chi tiết trong [docs/data_pipeline_00_02.md](docs/data_pipeline_00_02.md). Kế hoạch tổng thể và tiêu chí hoàn thành: [pipeline.md](pipeline.md); yêu cầu nộp bài: [de_bai.md](de_bai.md).

## Dữ liệu và mẫu nghiên cứu

* **Nguồn:** API công khai CafeF (BCTC quý và BCTC năm `TypeTime=NAM`, loại HK/K = đã kiểm toán), VNDirect FinFo (ICB cấp 1–4, danh mục niêm yết). Mỗi phản hồi lưu checksum; snapshot có phiên bản, không ghi đè.
* **Ba nhóm mẫu** để giảm thiên lệch chọn mẫu: 100 ứng viên rủi ro (chọn có chủ đích theo bằng chứng xử phạt/kiểm toán/cảnh báo), 107 đối chứng cùng ngành ICB cấp 2 (thứ tự băm SHA-256 có seed), 306 mã còn lại đủ điều kiện (niêm yết trước 2020, HOSE/HNX). Loại ngân hàng, bảo hiểm, chứng khoán (ICB 8300/8500/8700).
* **Đơn vị:** tiền tệ tỷ đồng, tỷ số %; mỗi doanh nghiệp một cơ sở báo cáo, không đổi trong chuỗi: cơ sở có dữ liệu tới kỳ gần nhất được chọn (16 doanh nghiệp đã ngừng lập BCTC hợp nhất, ví dụ DHG), hòa thì nhiều kỳ đủ điều kiện hơn, rồi hợp nhất.
* **Số 0 giả của nguồn:** báo cáo chưa có được trả về dưới dạng khối toàn 0/null; tổng lưu chuyển tiền = 0 trong khi các dòng chi tiết khác 0 cũng là ô chưa điền. Cả hai được coi là **thiếu** ở bước 02 (cờ `provider_zero_placeholder`, `provider_zero_total`) và ở BCTC năm.
* `data/`, mô hình và kết quả đánh giá bị Git bỏ qua; manifest (checksum, phiên bản) được theo dõi để tái tạo.

## Giới hạn

* Không có ngày công bố thật → `point_in_time_eligible=False`; kết quả rủi ro là backtest hồi cứu với proxy hạn công bố.
* Rủi ro v3 được thiết kế sau khi đã thấy kết quả test v2, nên là giao thức mới trên cùng giai đoạn, không phải tập giữ lại chưa nhìn; trong nội bộ v3, test chỉ chạy một lần sau khi chốt cấu hình ([docs/risk_v3.md](docs/risk_v3.md)). Nhãn khởi phát suy giảm gần với tiêu chí cảnh báo niêm yết (lỗ 12 tháng, vốn chủ âm) nhưng không phải danh sách cảnh báo chính thức của Sở. Báo cáo ACL, slide LaTeX và kịch bản thuyết trình đã cập nhật số liệu v3; v2 được giữ trong bài dưới dạng giao thức đầu tiên (bảng `risk_versions.tex`).
* **Lỗ hổng nguồn:** API quý của CafeF không có kỳ Q2-2024 cho 268/519 mã và không có lưu chuyển tiền tệ cho phần lớn doanh nghiệp ở 2023Q3 (61%) và 2025Q2 (68%); tổng cộng CFO quý thiếu ở 31% doanh nghiệp–quý. Số liệu năm đã được bù bằng BCTC năm kiểm toán (2024: 504 doanh nghiệp có LNST năm, trước là 234). Cửa sổ rủi ro vẫn cần đủ 4 quý tín hiệu nên mẫu test nhỏ (297). Không bù Q4 bằng BCTC năm cho mô hình rủi ro vì BCTC kiểm toán công bố sau hạn 45 ngày của proxy (sẽ rò rỉ thông tin tương lai). Trợ lý ghi rõ độ phủ trong mỗi câu trả lời năm.
* Phân ngành ICB là hiện hành, không phải lịch sử. Lịch tài chính và đơn vị nguồn mang cờ "chưa xác minh" ngoài các điểm đã đối chiếu.
* Điểm rủi ro dùng để xếp hạng, không phải xác suất đã hiệu chỉnh; không phải khuyến nghị đầu tư. Cờ chất lượng dữ liệu không phải nhãn gian lận.
* Benchmark sinh từ khuôn mẫu ưu ái bộ phân tích luật do cùng nhóm viết: 100% trên test là cận trên. Ước lượng held-out của luật: v2 chấm **trước** khi sửa parser (71,1%) và bộ chat v3 khóa trước khi chạy (96,6%, nhưng viết sau khi đã sửa chính tả nên có thể thiên lệch). Các con số 100% sau khi sửa không còn là held-out. Ví dụ của `llm_full` lấy từ split `examples` cùng họ mẫu với dev/test, nên bộ viết tay mới là phép thử sạch cho LLM.
* Độ bền: lỗi gõ và từ đệm được rút ngẫu nhiên lại (bản rút mới chưa từng thấy); bỏ dấu, chữ thường và viết tắt là biến đổi cố định nên kết quả sau khi sửa của ba loại này không phải held-out.
* `hybrid` chỉ gọi LLM khi luật xin làm rõ; khi đó LLM có xu hướng trả lời thay vì hỏi lại (v2: 97,4% < 100% của luật), và khi luật tự tin nhưng sai (v3) LLM không được gọi. Định tuyến theo độ tin cậy là hướng mở rộng.
* Độ trễ LLM đo trên gói miễn phí Gemini (p50 ≈ 4,9 s/câu); con số phụ thuộc mạng và hạn mức.

## Tham khảo

PandasAI (luồng hỏi đáp dữ liệu, làm sạch mã), DIN-SQL / DAIL-SQL (schema linking, chọn ví dụ few-shot), Vanna (truy hồi ví dụ), Spider / BIRD (execution accuracy), Dong & Li 1999 (emerging patterns), Seq2Pat (khai phá chuỗi có ràng buộc).

## Deploy Render Free

Xem [hướng dẫn Render Free](docs/render-free.md) để đưa web lên mạng, cấu hình Gemini và tải gói dữ liệu mà không commit `data/` vào Git.

## Website

Bản demo: **https://ai-financial-assistant-us.onrender.com/** (Render Free, Oregon).

Xem [GitHub Deployments tự động từ Render](docs/github-deployments.md).
