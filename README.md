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

## Trạng thái dự án

Đang ở giai đoạn lập kế hoạch và chuẩn bị cấu trúc thư mục. Chưa có ứng dụng chạy hoàn chỉnh hoặc kết quả thực nghiệm; hướng dẫn cài đặt và chạy sẽ được bổ sung khi có mã nguồn.

Xem [pipeline phát triển](pipeline.md) để đọc các giai đoạn triển khai, cách đánh giá và phân công dự kiến. Yêu cầu sản phẩm nộp được ghi trong [đề bài](de_bai.md).
