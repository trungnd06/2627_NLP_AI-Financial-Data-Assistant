# Kịch bản video demo (2:30–2:50)

Quay màn hình 1440×900 trở lên, trình duyệt toàn màn hình, chế độ sáng. Trước khi quay:

```powershell
.venv\Scripts\activate
python app/server.py            # mở http://127.0.0.1:8000
```

Mở sẵn trang Tổng quan và tắt thông báo hệ thống. Nếu đã cấu hình khóa Gemini trong `.env`, chọn phương pháp *hybrid*; nếu chưa thì dùng chế độ luật (mặc định), vẫn quay được đầy đủ.

| Thời điểm | Màn hình / thao tác | Lời thoại (gợi ý) |
| --- | --- | --- |
| 0:00–0:15 | **Tổng quan**: rê chuột qua các ô số liệu và biểu đồ tỷ lệ | "Đây là trợ lý dữ liệu tài chính cho 519 doanh nghiệp niêm yết, 9.489 báo cáo quý từ 2021 đến 2025, kèm cảnh báo sớm rủi ro cho quý tới." |
| 0:15–0:50 | **Trợ lý hỏi đáp**: bấm gợi ý *5 công ty ngành thép có ROA thấp nhất năm 2024*. Lần lượt mở các tab Kết quả → Biểu đồ → Mã Pandas → Cách hiểu → Nguồn | "Câu hỏi tiếng Việt được hiểu thành ý định, chỉ tiêu, ngành và kỳ, hiện thành các chip phía trên. Hệ thống sinh mã Pandas, kiểm tra an toàn rồi chạy trong tiến trình cách ly. Ghi chú độ phủ cho biết chỉ 4 trên 12 doanh nghiệp thép có đủ 4 quý năm 2024." |
| 0:50–1:10 | Gõ **không dấu**: `lnst hpg q2 2025`, rồi `Công ty nào lỗ 3 quý liên tiếp?` | "Gõ không dấu hay viết tắt như *lnst* vẫn hiểu được, nhờ từ điển tài chính 104 cụm từ. Ablation cho thấy bỏ từ điển này thì độ chính xác giảm 28 đến 40 điểm." |
| 1:10–1:25 | Gõ `Có nên mua cổ phiếu HPG không?`, sau đó `HPG thế nào?` | "Câu hỏi khuyến nghị đầu tư bị từ chối vì ngoài phạm vi. Câu mơ hồ thì hệ thống hỏi lại, không đoán." |
| 1:25–1:55 | Gõ `/` → tìm **HTN** (Hưng Thịnh Incons) → hồ sơ doanh nghiệp. Rê chuột biểu đồ doanh thu, sau đó cuộn tới thẻ **Cảnh báo sớm cho 2026Q1** (mức rất cao, vượt ngưỡng) | "Hồ sơ doanh nghiệp có biểu đồ theo quý. Thẻ cảnh báo cho điểm khởi phát suy giảm so với ngưỡng, chuỗi trạng thái 8 quý với 6 tín hiệu theo ngưỡng ngành (ô gạch đứt là quý thiếu số liệu), các mẫu tuần tự khớp và yếu tố đóng góp." |
| 1:55–2:15 | **Cảnh báo sớm**: lọc một ngành (ví dụ Xây dựng & Vật liệu), cuộn tới danh sách *đang suy giảm*; sau đó vào **Mẫu tuần tự** và chuyển giữa chế độ theo ngành và chung | "454 doanh nghiệp được theo dõi cho quý tới: 436 được chấm điểm khởi phát suy giảm, 18 đã lỗ 12 tháng nên được cảnh báo hiện hữu. Đây là các mẫu emerging, ví dụ biên lợi nhuận thấp rồi lỗ quý, xuất hiện ở nhóm rủi ro nhiều hơn nhóm bình thường." |
| 2:15–2:45 | **Đánh giá**: chuyển các tab Dev/Test/Stress, cuộn qua ablation từ điển và biểu đồ PR-AUC kèm khoảng tin cậy | "Trên tập test đóng băng, tỷ lệ nền 2,7%: mô hình chọn đạt PR-AUC 0,279, gấp khoảng 10 lần tỷ lệ nền, so với 0,263 của lịch sử 4 quý. Phần mẫu tuần tự đóng góp thêm chưa có ý nghĩa thống kê, và chúng tôi báo cáo trung thực điều này. Mẫu vẫn có giá trị để giải thích cảnh báo." |
| 2:45–2:50 | Bật chế độ tối bằng nút góc phải và quay về Tổng quan | "Mã nguồn, notebook 00–13 và báo cáo có trong repository. Cảm ơn thầy cô và các bạn." |

Mẹo: quay một lần liền mạch rồi cắt; tốc độ gõ chậm vừa phải; phóng to trình duyệt 110% nếu chữ nhỏ.
