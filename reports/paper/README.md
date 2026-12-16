# Báo cáo ACL (≤ 10 trang) và slide (≤ 20)

Máy hiện không cài TeX, nên báo cáo và slide được biên dịch trên **Overleaf**.

```powershell
python scripts/export_report.py              # bảng tables/*.tex + hình reports/figures/
python scripts/make_architecture_figure.py   # sơ đồ kiến trúc
python scripts/package_reports.py            # -> reports/build/report_overleaf.zip, slides_overleaf.zip
```

## Báo cáo (`main.tex`)

1. Overleaf → *New Project* → *Templates* → tìm **ACL** (ví dụ "ACL Rolling Review / ACL 2023 Proceedings Template"). Template này có sẵn `acl.sty` và `acl_natbib.bst`.
2. Xóa file `.tex` mẫu, sau đó *Upload* → chọn `report_overleaf.zip`. Overleaf sẽ giải nén ra `main.tex`, `references.bib`, `tables/` và `figures/`.
3. *Menu* → **Compiler: XeLaTeX** (cần cho các ví dụ tiếng Việt), *Main document*: `main.tex` → *Recompile*.
4. Điền tên thành viên vào `\author{...}` (bài dùng `\usepackage[final]{acl}` nên hiện tên tác giả, không có số dòng). Kiểm tra PDF không quá 10 trang (ước tính khoảng 7 trang nội dung, 1 trang tài liệu tham khảo, 1 trang phụ lục).

Mọi số liệu trong bài lấy từ `tables/*.tex` và `reports/paper/results_summary.json`, do `export_report.py` sinh ra từ kết quả đã lưu. Phần cảnh báo sớm dùng kết quả `risk_519_v3` (`configs/risk_v3.yaml`); `tables/risk_versions.tex` so sánh v2 và v3. Bảng hậu kiểm `tables/risk_sensitivity.tex` chỉ thuộc v2 và không còn được bài báo dùng. Chạy lại thí nghiệm thì chỉ cần xuất lại bảng; câu chữ trong `main.tex` dẫn số liệu nên cần rà lại nếu số thay đổi.

Cấu trúc bài: tóm tắt; giới thiệu; nghiên cứu liên quan; dữ liệu; Text-to-Pandas (phương pháp, giao thức, kết quả: parser và LLM, độ bền held-out, hybrid, chi phí, ablation từ điển); cảnh báo sớm (giao thức, mã hóa, phương pháp, kết quả, phân tích độ nhạy); web app; giới hạn và đạo đức; kết luận. Phụ lục: kết quả NLP chi tiết, phân loại lỗi, tái lập.

## Slide (`reports/slides/slides.tex`)

1. Overleaf → *New Project* → *Upload Project* → `slides_overleaf.zip`.
2. **Compiler: XeLaTeX**. Font Raleway được nạp từ `Fonts/`.
3. Điền `\presAuthor`, `\presRole`, `\presDate`. Phân công người nói và lời thoại nằm trong `reports/slides/speaker_notes.md`.
4. Logo và badge "Supported by the DataIA Institute" của template mặc định **tắt** (`\showbrandingfalse`), vì badge này khẳng định dự án được viện DataIA tài trợ. Chỉ bật (`\showbrandingtrue`) nếu điều đó đúng. Template gốc được giữ ở `template_original.tex`.

## Video demo

Kịch bản 2:30–2:50 theo từng cảnh: `reports/demo/demo_script.md`.
