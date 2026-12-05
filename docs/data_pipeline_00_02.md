# Chi tiết bước 00–02: môi trường, thu thập, chuẩn hóa

Ba bước đầu tạo snapshot dữ liệu đóng băng mà mọi bước sau (đặc trưng, benchmark NLP, cảnh báo sớm) đọc lại. Toàn bộ dữ liệu nguồn nằm trong `data/` (Git bỏ qua). Mỗi snapshot có manifest checksum trong `artifacts/manifests/<version>/`. Chuỗi phiên bản hiện hành:

| Lớp | Phiên bản | Cấu hình |
| --- | --- | --- |
| Phân ngành ICB (VNDirect) | `vndirect_icb_20261204_v1` | `scripts/build_reference.py` |
| BCTC quý, thô (CafeF) | `cafef_market_519_2021_2025_v3` | `configs/data_market.yaml` |
| BCTC quý, chuẩn hóa | `cafef_clean_519_2021_2025_v4` | `configs/normalization_market.yaml` |
| BCTC năm, thô / chuẩn hóa | `cafef_annual_519_2021_2025_v1` / `cafef_annual_clean_519_2021_2025_v1` | `configs/data_annual.yaml` |

```powershell
python -m pip install -e ".[all]"
make data      # lần đầu, cần mạng: tham chiếu ICB → thu thập quý → chuẩn hóa → thu thập năm → chuẩn hóa
make replay    # có snapshot rồi: kiểm tra checksum và chuẩn hóa lại, không gọi mạng
python scripts/check_notebooks.py 00 01 02   # chạy notebook bằng kernel mới, 01–02 bị chặn HTTP
```

## 00 — Thiết lập môi trường

[00_setup.ipynb](../notebooks/00_setup.ipynb) kiểm tra interpreter và package, đọc `configs/setup.yaml`, kiểm tra dependencies, tạo thư mục, đặt seed, chạy thử Pandas trên dữ liệu giả lập. Nó cũng ghi trạng thái các tích hợp: Seq2Pat, Docker, và biến môi trường LLM (chỉ ghi có hay không, không bao giờ in giá trị). Báo cáo môi trường lưu ở `artifacts/manifests/setup-<timestamp>-<id>/environment.json`, Git bỏ qua vì nó mô tả máy cục bộ. Hỗ trợ Python 3.10–3.13 (đã kiểm chứng 3.13 trên Windows).

## 01 — Thu thập dữ liệu (519 doanh nghiệp, 2021–2025)

[01_collect_data.ipynb](../notebooks/01_collect_data.ipynb) và `scripts/collect_data.py` dùng chung `collect_pilot()` với `configs/data_market.yaml`. Danh sách mã được ghim SHA-256 qua ba manifest trong `configs/universes/`:

| Nhóm | Số mã | Nguồn |
| --- | ---: | --- |
| Doanh nghiệp mẫu (thép, công nghệ) | 6 | cấu hình |
| Ứng viên rủi ro (xử phạt CBTT, kiểm toán ngoại trừ, cảnh báo/kiểm soát…) | 100 | `risk_candidates_20261130.json` |
| Đối chứng cùng ngành ICB | 107 | `control_sample_20261204.json` |
| Các mã phi tài chính HOSE/HNX còn lại | 306 | `market_universe_20261204.json` |

Mỗi phản hồi API lưu nguyên JSON trong `data/raw/<version>/<ticker>/` kèm sidecar URL, thời điểm và checksum. Khi một mã thiếu dữ liệu hoặc lỗi, collector ghi lại rồi tiếp tục mã sau, không điền số 0. Chạy lại khi không có mạng chỉ kiểm tra checksum: snapshot đã hoàn tất được giữ nguyên từng byte, kể cả `sources.parquet` và log, vì manifest chuẩn hóa ghim hash của chúng. Nếu nhà cung cấp trả nội dung khác bản đã ghi, collector dừng yêu cầu đó thay vì ghi đè. Đổi phạm vi, năm hoặc tham số API thì phải đặt `dataset_version` mới.

Kết quả snapshot `cafef_market_519_2021_2025_v3`:

- 519/519 mã có dữ liệu tài chính.
- 416 mã đạt ngưỡng tối thiểu (≥ 4 quý đủ chỉ tiêu).
- 183 mã đủ sáu chỉ tiêu kiểm tra ở mọi quý.
- 1.563 tệp nguồn, 737.379 dòng chỉ tiêu gốc.
- Đối chiếu HPG Q3/2025 với PDF doanh nghiệp đạt 3/3: tổng tài sản, doanh thu thuần, CFO lũy kế.

**Giới hạn nguồn:** API là ảnh chụp mới nhất, không có lịch sử ngày công bố hay bản sửa. Vì vậy `published_at`/`available_at` giữ null và `point_in_time_eligible=False`. Các bước sau dùng ngày khả dụng ước tính theo hạn công bố luật định (+45 ngày), tức backtest hồi cứu.

Danh sách 100 ứng viên rủi ro là mẫu có chủ đích, không phải nhãn gian lận. Bằng chứng năm 2026 không được coi là thông tin đã biết trong 2021–2025. `scripts/export_risk_universe.py` xuất danh sách ra CSV để đọc và kiểm tra (offline).

## 02 — Làm sạch và chuẩn hóa

[02_clean_standardize.ipynb](../notebooks/02_clean_standardize.ipynb) và `scripts/normalize_data.py` chạy offline trên snapshot bước 01 với `configs/normalization_market.yaml`. Luồng xử lý:

```text
Snapshot bước 01 + normalization_market.yaml
    ↓ kiểm tra checksum nguồn và metadata
    ↓ chọn 9 chỉ tiêu bằng cả mã và tên; giữ hợp nhất/riêng lẻ tách biệt
    ↓ đọc số bằng Decimal, ghi đơn vị gốc và hệ số quy đổi
    ↓ cách ly số lỗi, mã lạ, xung đột; tách CFO/CFI/CFF quý từ lũy kế (lưu ID mọi đầu vào)
    ↓ kiểm tra cân đối tài sản = nợ + vốn chủ và ba số HPG
Processed (Parquet decimal128) + provenance + báo cáo chất lượng + manifest
```

| Module | Trách nhiệm |
| --- | --- |
| `data/normalize.py` | Điều phối; ánh xạ, xử lý trùng, bảng dài/rộng, Parquet, manifest |
| `data/preprocessing/numbers.py` | Decimal, phân biệt thiếu/0/lỗi, hệ số đơn vị, ngưỡng rà soát |
| `data/preprocessing/periods.py` | Năm/quý tài chính → ngày, chỉ khi có review xác minh |
| `data/quality.py` | Cân đối, độ phủ, cờ chất lượng, điều kiện dùng tiếp |
| `data/asof.py` | Chọn quan sát khả dụng tại một mốc thời gian; không thay ngày thiếu bằng ngày tải |

Các quy tắc chính:

- **Số tiền:** không đổi số nguyên lớn sang float; thiếu giữ null. Số 0 giả (nguồn trả 0 cho cả dòng tổng) được gắn cờ `provider_zero_placeholder` / `provider_zero_total`.
- **Loại báo cáo:** H/N ánh xạ thành hợp nhất/riêng lẻ, không gộp. Loại lạ bị cách ly.
- **Dòng tiền:** nguồn trả lũy kế. Quý Q2–Q4 = lũy kế hiện tại − lũy kế kỳ trước, cùng năm và cùng loại báo cáo; thiếu kỳ trước thì giữ null.
- **Phiên bản:** `run_identity` gồm cấu hình, hash đầu vào và hash mã nguồn chuẩn hóa. Đổi bất kỳ phần nào thì cần `dataset_version` mới; không sửa tay thư mục processed.

Kết quả `cafef_clean_519_2021_2025_v4`:

| Nội dung | Kết quả |
| --- | ---: |
| Dòng chỉ tiêu nguồn / đã ánh xạ | 737.379 / 97.891 |
| Quan sát (gồm 23.423 dòng tiền quý suy ra) | 121.314 |
| Dòng doanh nghiệp–kỳ–loại báo cáo | 9.983 |
| Đủ chỉ tiêu cốt lõi / đủ điều kiện khảo sát | 6.804 / 6.717 |
| Cân đối đạt / lệch / không kiểm tra được | 9.779 / 183 / 21 |
| Quan sát bị cách ly | 8.198 |
| Đối chiếu HPG | 3/3 |

`ready_for_step03_exploration=True`: được khảo sát hồi cứu sau khi lọc `exploration_eligible` và đọc `quality_flags`. Đây không phải chứng nhận dữ liệu sạch hoàn toàn: `strict_normalization_complete=False`, vì đơn vị, H/N và niên độ chỉ được xác minh ở mốc HPG. Cờ lệch cân đối không phải nhãn gian lận.

Bảng năm (`dfy`) đi theo cùng quy trình: `scripts/collect_annual.py` rồi `scripts/normalize_annual.py`. Kiểm thử offline cho bước 01–02 nằm ở `tests/test_collection.py`, `tests/test_normalization.py`, `tests/test_annual.py` (dữ liệu giả lập, không gọi API).
