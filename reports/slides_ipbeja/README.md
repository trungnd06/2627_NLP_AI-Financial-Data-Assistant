# Slide báo cáo theo template IPBeja

Bộ mới nằm riêng tại `reports/slides_ipbeja/`, không ghi đè bộ cũ trong `reports/slides/`.

- `main.pdf`: bản trình chiếu đã biên dịch và kiểm tra, **20 trang**.
- `main.tex`: điểm vào của Beamer; dùng XeLaTeX, tỉ lệ 16:9.
- `metadata.tex`: sửa tên và lớp/giảng viên tại đây; ngày đã được ẩn. Tên được cung cấp: Trần Hồng Việt.
- `slides/01_overview.tex`: bài toán, kiến trúc, dữ liệu, pipeline.
- `slides/02_nlp.tex`: QueryFrame, hybrid, sandbox, hội thoại, thực nghiệm NLP.
- `slides/03_risk.tex`: nhãn khởi phát suy giảm, 6 tín hiệu, emerging patterns, kết quả v3 và lý do thiết kế lại từ v2.
- `slides/04_product.tex`: web, kiểm chứng, triển khai, giới hạn và kết luận.
- `main.bib`: thông tin đầy đủ của ba tài liệu phương pháp để tra cứu; bản slide dùng tên ngắn và link ở trang cuối.
- `resources/`: ảnh web US và biểu đồ từ số liệu thật của repo.
- `fonts/`: TeX Gyre Pagella cùng thông tin giấy phép để tái lập font.
- `speaker_notes.md`: lời dẫn từng slide, demo 2–3 phút, chia phần và câu hỏi thường gặp.
- `evidence.md`: nguồn số liệu, phiên bản và phạm vi kiểm tra.
- `cap_nhat_v3.md`: danh sách chữ/số cần đổi trên `slides (1).pdf` (bản xuất từ HTML, không có nguồn trong repo) để khớp v3.

Số liệu cảnh báo trong bộ LaTeX, `resources/risk_results.pdf`, `web_overview.png`, `web_risk.png` và `speaker_notes.md` đã theo `risk_519_v3` (16/12/2026). `validation.json` và `main.pdf` thuộc lần biên dịch trước, cần biên dịch lại trên Overleaf.

## Mở trên Overleaf

1. Upload ZIP `ai_financial_assistant_overleaf.zip` ở cùng thư mục dưới dạng **New Project → Upload Project**.
2. Chọn **Main document: main.tex**, **Compiler: XeLaTeX**.
3. Recompile; không cần Biber vì tài liệu tham khảo được viết trực tiếp, ngắn gọn kèm link.
4. Sửa `metadata.tex`; thay phần tác giả để mọi thành viên có tên đúng, không suy từ tài khoản GitHub.

ZIP chỉ chứa nguồn cần thiết và tài nguyên slide; không chứa `.env`, API key, dữ liệu thô, mô hình hay file thực thi công cụ.

## Biên dịch ở máy có TeX

Mở terminal trong thư mục này:

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

Nếu có latexmk: `latexmk -xelatex main.tex`.

## Những điều chỉnh từ template được gửi

Giữ Rochester, outer theme infolines, bảng màu `estigred`/`ipbgreen`/`ipbbrown`, footline số trang, cấu trúc `slides/<topic>.tex`, font Pagella. Theo yêu cầu chỉnh sửa, bỏ các dòng nguồn nhỏ dưới từng trang, ẩn ngày bìa và gom tài liệu tham khảo ngắn kèm link vào trang cuối. Chuyển ngôn ngữ sang tiếng Việt, đổi tỉ lệ 16:9. Font sans của Beamer cũng được đặt Pagella để font có tác dụng lên nội dung slide. Logo IPBeja không được cung cấp và dự án không có liên kết IPBeja; dùng biểu tượng biểu đồ TikZ của dự án, không tự gắn tên trường của template lên bài báo cáo.

Thông tin giảng viên/lớp và các thành viên khác chưa được xác nhận nên không bịa vào slide. Tối đa 20 slide là yêu cầu của `de_bai.md`, kể cả tài liệu tham khảo; không dùng overlay để sinh thêm trang.

## Lưu ý trước khi thuyết trình

Mở web trước để kiểm tra server. Dữ liệu đóng băng đến 2025Q4; cảnh báo 2026Q1 là kết quả suy luận của snapshot, không phải dự báo quý kế tiếp so với ngày trình bày. Các số liệu thực nghiệm là kết quả đã lưu, không được tính lại bằng cách gọi Gemini trong quá trình làm slide. Xem `speaker_notes.md` để trình bày đúng giới hạn và kết quả âm.
