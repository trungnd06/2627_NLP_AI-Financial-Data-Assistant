# Kịch bản video demo (2:30–2:50)

Quay màn hình 1440×900 trở lên, trình duyệt toàn màn hình, chế độ sáng. Trước khi quay:

```powershell
.venv\Scripts\activate
python app/server.py            # mở http://127.0.0.1:8000
```

Mở sẵn trang Tổng quan và tắt thông báo hệ thống. Nếu đã đăng nhập Claude (`ant auth login`), chọn phương pháp *hybrid*; nếu chưa thì dùng chế độ luật (mặc định), vẫn quay được đầy đủ.

| Thời điểm | Màn hình / thao tác | Lời thoại (gợi ý) |
| --- | --- | --- |
| 0:00–0:15 | **Tổng quan**: rê chuột qua các ô số liệu và biểu đồ tỷ lệ | "Đây là trợ lý dữ liệu tài chính cho 519 doanh nghiệp niêm yết, 9.489 báo cáo quý từ 2021 đến 2025, kèm cảnh báo sớm rủi ro cho quý tới." |
| 0:15–0:50 | **Trợ lý hỏi đáp**: bấm gợi ý *5 công ty ngành thép có ROA thấp nhất năm 2024*. Lần lượt mở các tab Kết quả → Biểu đồ → Mã Pandas → Cách hiểu → Nguồn | "Câu hỏi tiếng Việt được hiểu thành ý định, chỉ tiêu, ngành và kỳ, hiện thành các chip phía trên. Hệ thống sinh mã Pandas, kiểm tra an toàn rồi chạy trong tiến trình cách ly. Ghi chú độ phủ cho biết chỉ 4 trên 12 doanh nghiệp thép có đủ 4 quý năm 2024." |
| 0:50–1:10 | Gõ **không dấu**: `lnst hpg q2 2025`, rồi `Công ty nào lỗ 3 quý liên tiếp?` | "Gõ không dấu hay viết tắt như *lnst* vẫn hiểu được, nhờ từ điển tài chính 104 cụm từ. Ablation cho thấy bỏ từ điển này thì độ chính xác giảm 28 đến 40 điểm." |
| 1:10–1:25 | Gõ `Có nên mua cổ phiếu HPG không?`, sau đó `HPG thế nào?` | "Câu hỏi khuyến nghị đầu tư bị từ chối vì ngoài phạm vi. Câu mơ hồ thì hệ thống hỏi lại, không đoán." |
| 1:25–1:55 | Gõ `/` → tìm **HSG** → hồ sơ doanh nghiệp. Rê chuột biểu đồ doanh thu, sau đó cuộn tới thẻ **Cảnh báo sớm 2026Q1** | "Hồ sơ doanh nghiệp có biểu đồ theo quý. Thẻ cảnh báo cho điểm rủi ro so với ngưỡng, chuỗi trạng thái 4 quý (CFO âm, nợ cao, biên thấp theo ngưỡng ngành) và các yếu tố đóng góp lớn nhất." |
| 1:55–2:15 | **Cảnh báo sớm**: lọc một ngành (ví dụ Bất động sản), sau đó vào **Mẫu tuần tự** và chuyển giữa chế độ theo ngành và chung | "Xếp hạng rủi ro quý tới theo ngành. Đây là các mẫu emerging: chuỗi trạng thái xuất hiện ở nhóm rủi ro nhiều hơn nhóm bình thường." |
| 2:15–2:45 | **Đánh giá**: chuyển các tab Dev/Test/Stress, cuộn qua ablation từ điển và biểu đồ PR-AUC kèm khoảng tin cậy | "Trên tập test đóng băng, lịch sử 4 quý nâng PR-AUC từ 0,059 lên 0,165. Mẫu tuần tự theo ngành không cải thiện thêm, và chúng tôi báo cáo trung thực kết quả âm này. Mẫu vẫn có giá trị để giải thích cảnh báo." |
| 2:45–2:50 | Bật chế độ tối bằng nút góc phải và quay về Tổng quan | "Mã nguồn, notebook 00–11 và báo cáo có trong repository. Cảm ơn thầy cô và các bạn." |

Mẹo: quay một lần liền mạch rồi cắt; tốc độ gõ chậm vừa phải; phóng to trình duyệt 110% nếu chữ nhỏ.
