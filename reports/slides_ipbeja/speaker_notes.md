# Kịch bản thuyết trình theo bản slides (1).pdf mới

**Bản áp dụng:** `reports/slides_ipbeja/slides (1).pdf`, 20 trang, bố cục màu xanh “Báo cáo sản phẩm”. Không dùng thứ tự của bản slide.pdf cũ.

**Thời lượng:** khoảng 16–18 phút, gồm demo 2 phút 30 giây. Đoạn “Lời nói” có thể dùng trực tiếp. Đoạn “Thao tác / lưu ý” không đọc thành tiếng. Kịch bản đã giới hạn các nhận định về độ chính xác, độ trễ, mẫu emerging và mô hình đang chạy để khớp repo. Phần cảnh báo (slide 12–17) dùng số liệu `risk_519_v3`; danh sách nội dung cần sửa trên PDF nằm trong `cap_nhat_v3.md`.

| Phần | Slide | Thời lượng gợi ý |
| --- | --- | --- |
| Giới thiệu sản phẩm, dữ liệu, kiến trúc | 1–4 | 2 phút 25 giây |
| Trợ lý NLP, hội thoại, đánh giá | 5–11 | 5 phút 10 giây |
| Cảnh báo sớm và hồ sơ doanh nghiệp | 12–17 | 5 phút 20 giây |
| Tái lập, demo và kết thúc | 18–20 | 3 phút 25 giây |

## Slide 01 — Trợ lý Dữ liệu Tài chính AI

**Thời lượng:** 20 giây.

**Lời nói:**

Kính chào thầy/cô và các bạn. Hôm nay, nhóm em xin giới thiệu sản phẩm AI Financial Data Assistant, một trợ lý hỗ trợ hỏi đáp số liệu tài chính bằng tiếng Việt và cảnh báo sớm trạng thái tài chính bất lợi của doanh nghiệp niêm yết.

Nhóm hướng tới việc người dùng đặt câu hỏi tự nhiên, nhưng vẫn kiểm tra được số liệu, cách hiểu và nguồn của câu trả lời.

**Chuyển ý:** Trước hết, em xin giới thiệu những chức năng chính của sản phẩm.

## Slide 02 — Sản phẩm: trợ lý phân tích tài chính bằng tiếng Việt

**Thời lượng:** 35 giây.

**Lời nói:**

Sản phẩm có bốn điểm chính. Thứ nhất, người dùng hỏi bằng tiếng Việt và nhận bảng số liệu, biểu đồ, mã Pandas cùng nguồn dữ liệu.

Thứ hai, hệ thống có trang cảnh báo sớm với điểm mô hình và chuỗi trạng thái bốn quý. Kỳ minh họa hiện tại là quý một năm 2026, được tính từ dữ liệu đóng băng đến quý bốn năm 2025.

Thứ ba, câu trả lời hiển thị cách hiểu và giả định để người dùng đối chiếu. Thứ tư, các chức năng được tích hợp trong một ứng dụng web gồm bảy trang, từ tổng quan đến đánh giá và phương pháp.

**Chuyển ý:** Những chức năng này được xây dựng trên bộ dữ liệu sau.

## Slide 03 — Dữ liệu: báo cáo tài chính doanh nghiệp niêm yết, 2021–2025

**Thời lượng:** 50 giây.

**Thao tác / lưu ý:** Chỉ biểu đồ số doanh nghiệp theo ngành và các thẻ 9.489, 17, 20. Không đọc checksum thành một bảo đảm tự động về khả năng chạy offline.

**Lời nói:**

Dữ liệu tài chính được lấy từ CafeF, còn thông tin phân ngành ICB được lấy từ VNDirect. Bộ dữ liệu gồm 519 doanh nghiệp phi tài chính, với 9.489 quan sát doanh nghiệp–quý, thuộc 17 ngành và nằm trong phạm vi 20 quý từ năm 2021 đến 2025.

Biểu đồ bên trái cho thấy số doanh nghiệp giữa các ngành không đồng đều. Biểu đồ bên phải thể hiện tỷ lệ xuất hiện các tín hiệu như lỗ hoặc CFO âm theo quý.

Một giới hạn quan trọng là không phải doanh nghiệp nào cũng có đủ chỉ tiêu ở mọi quý. Hệ thống giữ thông tin thiếu dữ liệu, không tự coi thiếu là bằng không.

Dữ liệu được lưu theo snapshot và có checksum. Khi có đủ snapshot và artifact, nhóm có thể tái lập các bước xử lý mà không phải tải lại nguồn; với Gemini, chỉ các câu đã có cache mới phát lại được mà không gọi API.

**Chuyển ý:** Từ nguồn dữ liệu này, hệ thống được tổ chức thành hai nhánh phân tích.

## Slide 04 — Kiến trúc hệ thống

**Thời lượng:** 45 giây.

**Thao tác / lưu ý:** Chỉ ba hàng của hình: dữ liệu, trợ lý, cảnh báo.

**Lời nói:**

Ở hàng đầu tiên, dữ liệu được thu thập, chuẩn hóa và chuyển thành các đặc trưng dùng chung.

Nhánh trợ lý tiếp nhận câu hỏi tiếng Việt, nhận diện yêu cầu, sinh mã Pandas rồi chạy mã trong sandbox. Từ kết quả thực thi, hệ thống tạo bảng, biểu đồ và phần giải thích.

Nhánh cảnh báo sử dụng lịch sử bốn quý, mã hóa thành trạng thái tài chính, khai phá các mẫu và đưa đặc trưng vào mô hình chấm điểm.

Hai nhánh này được kết nối với cùng ứng dụng web. Phần xử lý nằm trong module Python dùng chung cho web và notebook, giúp kết quả demo và kết quả thí nghiệm sử dụng cùng logic.

**Chuyển ý:** Em sẽ trình bày nhánh trợ lý hỏi đáp trước.

## Slide 05 — Phần 1: Trợ lý hỏi đáp tiếng Việt

**Thời lượng:** 10 giây.

**Lời nói:**

Ở phần này, em sẽ giới thiệu cách một câu hỏi tiếng Việt được chuyển thành số liệu có thể kiểm tra, rồi trình bày khả năng hội thoại và kết quả đánh giá của hệ thống.

## Slide 06 — Một câu hỏi, câu trả lời đầy đủ

**Thời lượng:** 40 giây.

**Lời nói:**

Một câu trả lời không chỉ gồm đoạn văn. Trước hết, ứng dụng hiển thị yêu cầu đã hiểu, như loại truy vấn, chỉ tiêu và kỳ dữ liệu.

Sau đó, kết quả được trình bày thành bảng hoặc biểu đồ phù hợp. Người dùng có thể xem thêm mã Pandas, cách hiểu và nguồn tại các tab bên dưới.

Phần giả định cũng cho biết độ phủ dữ liệu. Ví dụ, với chỉ tiêu lợi nhuận sau thuế năm 2024 trong snapshot hiện tại, có 504 trên 509 doanh nghiệp có số liệu; trong đó 499 giá trị lấy từ báo cáo năm đã kiểm toán.

Đây là thông tin của đúng năm và chỉ tiêu đang xét, không phải mọi truy vấn đều có cùng độ phủ.

**Chuyển ý:** Tiếp theo là các bước để tạo ra câu trả lời đó.

## Slide 07 — Từ câu hỏi đến kết quả

**Thời lượng:** 55 giây.

**Thao tác / lưu ý:** Chỉ lần lượt năm bước; đọc ROE là tỷ suất lợi nhuận trên vốn chủ sở hữu nếu cần.

**Lời nói:**

Ví dụ ở đây là câu “Top 5 doanh nghiệp ngành thép có ROE cao nhất năm 2024”.

Đầu tiên, hệ thống chuẩn hóa cách viết và liên kết tên ngành với dữ liệu. Tiếp theo, câu hỏi được chuyển thành QueryFrame, tức một cấu trúc ghi rõ ý định xếp hạng, chỉ tiêu ROE, ngành thép, năm 2024 và số lượng năm kết quả.

Từ đó, hệ thống sinh mã Pandas, kiểm tra mã rồi thực thi. Kết quả được trả thành bảng và giải thích tiếng Việt.

Trong dữ liệu đang dùng, danh sách đầu gồm KKC, HPG, VGS, KMT và NKG. Các giá trị này đã được đối chiếu với bảng năm trong repo.

Luật xử lý những câu đã hiểu rõ; Gemini hỗ trợ khi luật chưa đủ chắc chắn. Thời gian hiển thị trên slide là một lần minh họa, không phải thời gian được bảo đảm cho mọi câu hỏi.

**Chuyển ý:** Người dùng cũng không cần lặp lại toàn bộ thông tin ở mỗi lượt hỏi.

## Slide 08 — Hội thoại nhiều lượt và hỏi tiếp trên kết quả

**Thời lượng:** 60 giây.

**Lời nói:**

Hệ thống hỗ trợ hai kiểu kế thừa ngữ cảnh. Với kiểu đầu tiên, người dùng hỏi “Doanh thu HPG năm 2024”, sau đó hỏi “Còn lợi nhuận?”. Trợ lý giữ mã HPG và năm 2024, rồi thay chỉ tiêu cần tra cứu.

Người dùng có thể tiếp tục hỏi tăng trưởng so với năm trước hoặc thêm doanh nghiệp để so sánh. Câu đã bổ sung ngữ cảnh được hiển thị để người dùng kiểm tra.

Kiểu thứ hai là hỏi trên nhóm kết quả. Sau khi lấy Top 5 doanh thu, câu “So sánh CFO của những công ty trên” chỉ xét năm mã vừa trả về. Nếu muốn xem một vị trí, người dùng có thể hỏi “ROE của công ty thứ hai là bao nhiêu?”.

Mỗi tab có phiên riêng. Ngữ cảnh nhóm chỉ giữ tối đa 100 mã cùng kỳ và thứ tự gốc, không giữ thêm bản sao bảng dữ liệu. Trường hợp không xác định được nhóm, hệ thống hỏi lại.

**Chuyển ý:** Ngoài ngữ cảnh, cách viết tiếng Việt thực tế cũng là một thách thức.

## Slide 09 — Hiểu tiếng Việt đời thường

**Thời lượng:** 40 giây.

**Lời nói:**

Người dùng thường viết thiếu dấu, viết tắt hoặc gõ nhầm. Ví dụ, “dthu” có thể được mở rộng thành “doanh thu”, “q3 2025” được nhận thành quý ba năm 2025, còn tên thương hiệu như Vinamilk được liên kết với mã VNM.

Nhóm kiểm tra các biến đổi này trên 120 câu dev và test. Sau khi bổ sung chuẩn hóa, kết quả được cải thiện rõ trên các dạng nhiễu đã đánh giá.

Cần phân biệt rằng lỗi gõ và từ đệm có thể được rút ngẫu nhiên lại; còn biến đổi cố định như bỏ dấu vẫn là kiểm tra hồi quy sau sửa.

Nếu cách diễn đạt vẫn chưa được luật hiểu rõ, hệ thống có thể chuyển sang Gemini. Ảnh bên phải minh họa một trường hợp như vậy.

**Chuyển ý:** Trang tiếp theo tổng hợp độ chính xác trên các bộ câu hỏi.

## Slide 10 — Độ chính xác: hệ thống lai dẫn đầu

**Thời lượng:** 55 giây.

**Lời nói:**

Trong các phương pháp và bộ câu hỏi đã đánh giá, hệ thống lai đạt kết quả cao. Trên 60 câu test khuôn mẫu, hybrid và luật đạt 100%, trong khi LLM chỉ có schema đạt 65%.

Trên bộ 29 câu chat viết tay được khóa trước khi chạy, hybrid đạt 96,6%. Như vậy, kết quả tốt không chỉ xuất hiện ở một vài câu demo.

Tuy nhiên, 100% ở đây là kết quả trên một bộ test cụ thể, không phải cam kết với mọi câu hỏi tiếng Việt. Các bộ đã được dùng để tìm và sửa lỗi cũng không còn là dữ liệu hoàn toàn chưa từng thấy.

Vì vậy, kết luận của nhóm là hybrid phù hợp trong phạm vi đã kiểm tra, còn khả năng tổng quát hóa cần tiếp tục được đánh giá bằng câu hỏi và người dùng độc lập.

**Chuyển ý:** Bên cạnh độ đúng, nhóm còn đo thời gian và mức sử dụng LLM.

## Slide 11 — Nhanh, tiết kiệm và an toàn

**Thời lượng:** 50 giây.

**Thao tác / lưu ý:** Khi nói dùng khoảng 0,095 giây hoặc gần một phần mười giây; số chính xác là 94,898ms. Không khẳng định web miễn phí luôn phản hồi trong thời gian này.

**Lời nói:**

Trong phép đo 60 câu test, thời gian phản hồi trung vị của hybrid khoảng một phần mười giây, trong khi LLM đầy đủ khoảng 4,93 giây. Trên bộ này, hybrid nhanh hơn khoảng 50 lần theo thời gian trung vị.

Lý do là 95% câu hỏi được luật xử lý mà không gọi LLM. Tổng token trung bình mỗi câu khoảng 235, so với khoảng 4.775 của LLM đầy đủ, tương đương chênh lệch khoảng 20 lần.

Các con số này phụ thuộc bộ câu hỏi, môi trường và mạng. Câu trả lời Gemini đã có cache có thể phát lại mà không gọi API.

Về kiểm soát thực thi, sandbox đã chặn 23 trên 23 chương trình tấn công trong bộ kiểm thử. Đây là bằng chứng cho các trường hợp đã kiểm tra, không phải bảo đảm chống được mọi dạng tấn công.

**Chuyển ý:** Sau phần hỏi đáp, em chuyển sang chức năng cảnh báo sớm.

## Slide 12 — Phần 2: Cảnh báo sớm rủi ro tài chính

**Thời lượng:** 10 giây.

**Lời nói:**

Ở phần này, hệ thống dùng chuỗi trạng thái tài chính tám quý, đọc theo ngưỡng của từng ngành, để dự báo doanh nghiệp có bắt đầu suy giảm ở quý tới hay không. Em sẽ trình bày cách biểu diễn trước, rồi đến kết quả và giao diện sản phẩm.

## Slide 13 — Mỗi quý thành 6 tín hiệu suy yếu

**Thời lượng:** 60 giây.

**Lời nói:**

Mỗi quý được biểu diễn bằng sáu tín hiệu: L là lỗ trong quý, C là CFO âm, N là nợ trên tổng tài sản cao, B là biên lợi nhuận ròng thấp, D là doanh thu giảm mạnh so với cùng kỳ, A là dồn tích cao. Quý nào thiếu số liệu thì tín hiệu đó ghi là x, chứ không coi là bằng không.

Ngưỡng cao, thấp là phân vị 75 và 25 học trên tập huấn luyện, tính riêng theo ngành cấp 2; ngành ít hơn 12 doanh nghiệp thì dùng ngưỡng của lĩnh vực cấp 1, rồi đến toàn thị trường. Ví dụ “nợ cao” với bất động sản là trên 66,8%, nhưng với y tế chỉ là trên 39,1%.

Nhãn mục tiêu là khởi phát suy giảm: ở quý tới, lợi nhuận sau thuế cộng dồn bốn quý chuyển sang âm, hoặc vốn chủ sở hữu không còn dương. Mô hình chỉ chấm những doanh nghiệp chưa suy giảm tại thời điểm dự báo; doanh nghiệp đã suy giảm được hiển thị riêng. Đây là nhãn khó khăn tài chính, không phải nhãn gian lận.

Ví dụ HTN: bốn quý năm 2025 lần lượt là N+D, N+D (thiếu C và A), N+B (thiếu C và A), rồi L+N+B+D ở 2025Q4. Điểm 0,979 là điểm xếp hạng của mô hình, không nên đọc thành xác suất 97,9% vì mô hình chưa được hiệu chỉnh xác suất.

**Chuyển ý:** Từ các chuỗi tín hiệu, nhóm tìm những mẫu xuất hiện khác nhau giữa hai nhóm cửa sổ.

## Slide 14 — Khai phá mẫu tuần tự emerging

**Thời lượng:** 65 giây.

**Lời nói:**

Một mẫu là chuỗi hai đến ba bước; mỗi bước gồm một hoặc hai tín hiệu cùng quý, hai bước liên tiếp cách nhau không quá hai quý, trong chuỗi tám quý. Nhóm đếm tỷ lệ cửa sổ chứa mẫu trong nhóm sắp khởi phát suy giảm và nhóm bình thường.

Growth rate, hay GR, là tỷ số giữa hai tỷ lệ này, có làm trơn để mẫu hiếm không có GR ảo. Nhóm giữ mẫu có GR từ 1,5 trở lên, kiểm định Fisher p ≤ 0,05, đủ số cửa sổ và doanh nghiệp, rồi bỏ những mẫu gần như trùng nhau.

Mẫu tiêu biểu: “biên lợi nhuận thấp rồi lỗ” xuất hiện ở 63,9% cửa sổ sắp suy giảm so với 13,9% cửa sổ bình thường, GR 4,55, trên 65 doanh nghiệp. GR là tỷ số tần suất mẫu, không phải xác suất hay mức tăng rủi ro nhân quả của một công ty.

Mô hình trên web là B2, dùng 40 mẫu phổ biến cộng với lịch sử bốn quý. Các cấu hình emerging chung, emerging theo ngưỡng ngành và khai phá riêng từng ngành dùng để đối chứng.

**Chuyển ý:** Việc một mẫu nổi bật trên train chưa đủ; nhóm cần kiểm tra khả năng dự báo trên dữ liệu sau đó.

## Slide 15 — Hiệu quả dự báo trên dữ liệu năm 2025

**Thời lượng:** 75 giây.

**Lời nói:**

Kết quả được đánh giá trên 1.216 cửa sổ của 455 doanh nghiệp năm 2025, trong đó có 33 ca khởi phát suy giảm, tức tỷ lệ nền 2,7%. Dữ liệu chia theo thời gian; các thanh ngang là khoảng tin cậy bootstrap theo doanh nghiệp.

Quy tắc đơn giản “quý gần nhất lỗ” chỉ đạt PR-AUC 0,069. Mô hình B1 dùng lịch sử bốn quý đạt 0,263, gấp khoảng mười lần tỷ lệ nền; chênh lệch so với quy tắc đơn giản là +0,194, khoảng tin cậy không chứa 0.

Mô hình đang chạy trên web là B2, được chọn bằng validation trước khi chạy test. B2 đạt 0,279 trên test, nhưng hơn B1 chỉ +0,016 và khoảng tin cậy chứa 0, nên chưa thể nói mẫu tuần tự cải thiện dự báo.

Khoảng 47 ngày (45–47) là thời gian báo trước, dựa trên mốc khả dụng ước tính. Đây vẫn là backtest hồi cứu, chưa có lịch công bố thật để kiểm chứng một hệ thống thời gian thực.

**Chuyển ý:** Trên giao diện, kết quả của mô hình được trình bày thành bảng cảnh báo sau.

## Slide 16 — Bảng cảnh báo sớm cho quý 1/2026

**Thời lượng:** 45 giây.

**Lời nói:**

Với dữ liệu đến 2025Q4, hệ thống chấm điểm 436 doanh nghiệp cho quý một năm 2026 và liệt kê riêng 18 doanh nghiệp đã ở trạng thái suy giảm. Bản trước chỉ chấm được 122 doanh nghiệp vì loại mọi cửa sổ thiếu CFO; bản này giữ cửa sổ thiếu và đánh dấu ô thiếu.

Có 31 doanh nghiệp vượt ngưỡng cảnh báo. Điều này không có nghĩa họ chắc chắn sẽ suy giảm, chỉ là điểm mô hình vượt ngưỡng đã chọn trên validation.

Người dùng có thể lọc ngành, xem chuỗi tín hiệu của từng mã và điểm trung bình theo ngành. Các con số gắn với dữ liệu đến 2025Q4, không phải bảng dự báo tự cập nhật theo ngày hiện tại.

**Chuyển ý:** Khi chọn một doanh nghiệp, người dùng có thể xem sâu hơn trên trang hồ sơ.

## Slide 17 — Hồ sơ doanh nghiệp: số liệu và cảnh báo trên một trang

**Thời lượng:** 50 giây.

**Thao tác / lưu ý:** Trong lời nói dùng “mẫu tuần tự khớp”, không dùng “mọi mẫu emerging khớp”. B2 chứa mẫu phổ biến, có mẫu GR nhỏ hơn hai.

**Lời nói:**

Trang hồ sơ tổng hợp các thông tin của một doanh nghiệp. Phía trên là chỉ tiêu quý mới nhất như doanh thu, lợi nhuận, biên lợi nhuận, ROE và tỷ lệ nợ trên tài sản.

Phía dưới là biểu đồ lịch sử và thẻ cảnh báo. Thẻ này hiển thị điểm, ngưỡng, chuỗi tín hiệu tám quý (ô gạch đứt là quý thiếu số liệu), các mẫu tuần tự khớp và những đặc trưng đóng góp vào điểm. Với doanh nghiệp đã suy giảm, thẻ ghi rõ trạng thái thay vì cho điểm.

Các yếu tố đóng góp giúp giải thích cách mô hình tính điểm, ghi rõ mẫu có khớp hay không; chúng không phải bằng chứng về nguyên nhân kinh tế gây ra rủi ro.

Nút “Hỏi về HPG” chuyển sang trợ lý và gửi một câu hỏi xu hướng doanh thu của HPG. Từ kết quả đó, người dùng có thể hỏi tiếp, thay vì phải tự nhập lại một câu hỏi đầy đủ ngay từ đầu.

**Chuyển ý:** Để sản phẩm có thể sử dụng và kiểm tra lại, nhóm tổ chức thêm kiểm thử và tài nguyên tái lập.

## Slide 18 — Sẵn sàng sử dụng và tái lập

**Thời lượng:** 50 giây.

**Thao tác / lưu ý:** Chỉ bốn con số trên cùng, ảnh trang Đánh giá, giao diện tối và hàng công nghệ bên dưới. Phân biệt số kiểm thử phần mềm với số câu hỏi đánh giá NLP.

**Lời nói:**

Dự án có bộ kiểm thử tự động và workflow GitHub Actions. Trong lượt kiểm tra local gần nhất, có 482 tests chạy thành công, gồm các test cho cảnh báo phiên bản v3. Ngoài ra, 14 notebook từ 00 đến 13 chia pipeline thành từng bước để chạy lại khi có đủ dữ liệu và artifact.

Về đánh giá NLP, nhóm có 180 câu benchmark và 103 câu viết tay thuộc ba bộ, tổng cộng 283 câu. Các bộ có mục đích khác nhau, không nên gộp để coi là 283 câu kiểm tra độc lập chưa từng thấy.

Ảnh bên trái là trang Đánh giá, cho phép xem kết quả giữa các phương pháp. Ảnh bên phải minh họa giao diện tối; người dùng có thể chuyển giữa giao diện sáng và tối.

Về công nghệ, Python và Pandas phụ trách dữ liệu, FastAPI cung cấp backend, Gemini hỗ trợ ngôn ngữ, scikit-learn phục vụ mô hình và truy hồi ví dụ. GitHub Actions chạy kiểm thử, còn Render triển khai ứng dụng web.

**Chuyển ý:** Sau đây, em xin minh họa một luồng trải nghiệm sản phẩm.

## Slide 19 — Trải nghiệm sản phẩm

**Thời lượng:** khoảng 2 phút 30 giây.

**Chuẩn bị:** Mở sẵn web, trang trợ lý, cảnh báo và hồ sơ HTN/HPG. Kiểm tra web đang phục vụ `risk_519_v3` (góc trái dưới). Chọn chế độ luật khi demo số liệu. Dùng “Hội thoại mới” để tách hai ví dụ dưới đây. Nếu có video quay trước, dùng video thay cho thao tác trực tiếp.

### 0:00–0:15 — Tổng quan

**Thao tác:** Mở Tổng quan, chỉ số doanh nghiệp và kỳ dữ liệu.

**Lời nói:**

Đầu tiên, người dùng kiểm tra phạm vi dữ liệu và kỳ mới nhất ở trang tổng quan. Nhờ vậy, người dùng biết câu hỏi của mình có nằm trong phạm vi hệ thống hay không.

### 0:15–0:50 — Nhóm kết quả

**Thao tác:** Gửi `Top 8 doanh nghiệp doanh thu cao nhất năm 2024`, sau đó `So sánh lợi nhuận của những công ty trên`.

**Lời nói:**

Em hỏi danh sách tám doanh nghiệp có doanh thu cao nhất năm 2024, rồi hỏi lợi nhuận của đúng những công ty đó. Hệ thống hiển thị nhóm mã đang xét để kiểm tra rằng câu hỏi nối tiếp không bị mở rộng sang toàn thị trường.

### 0:50–1:35 — Ngữ cảnh một doanh nghiệp

**Thao tác:** Nhấn Hội thoại mới; gửi lần lượt `Doanh thu HPG năm 2024`, `Còn lợi nhuận?`, `So với năm trước tăng bao nhiêu?`. Nếu đủ thời gian, thêm `So sánh thêm HSG`.

**Lời nói:**

Tiếp theo, em bắt đầu một ví dụ khác với HPG. Câu “Còn lợi nhuận?” kế thừa doanh nghiệp và năm từ câu trước. Câu hỏi tăng trưởng tiếp tục dựa vào chỉ tiêu đang xem.

Đây là ngữ cảnh mã, kỳ và chỉ tiêu. Nó khác với ví dụ hỏi trên nhóm kết quả vừa rồi. Việc tách hai ví dụ giúp người dùng kiểm soát rõ điều đang phân tích.

### 1:35–2:00 — Cảnh báo

**Thao tác:** Mở Cảnh báo, chỉ mô hình B2, kỳ dự báo và bảng xếp hạng.

**Lời nói:**

Ở trang cảnh báo, người dùng xem điểm xếp hạng, chuỗi tín hiệu và danh sách doanh nghiệp đã suy giảm. Kỳ 2026Q1 được tính từ snapshot đến 2025Q4; đây không phải bảng dự báo thời gian thực theo ngày sử dụng.

### 2:00–2:30 — Hồ sơ doanh nghiệp

**Thao tác:** Mở HTN (mức rất cao), chỉ thẻ cảnh báo, chuỗi tín hiệu 8 quý và lịch sử chỉ tiêu.

**Lời nói:**

Trang hồ sơ đặt số liệu và điểm cảnh báo cạnh nhau để người dùng xem căn cứ. Từ đây có thể quay lại trợ lý để đặt câu hỏi cụ thể hơn. Người dùng nên xem đồng thời dữ liệu, độ phủ và giải thích, thay vì chỉ dựa vào một điểm số.

**Nếu web không tải:** Dùng ảnh trên slide và nói “Em xin minh họa luồng sử dụng bằng ảnh của bản web đã kiểm tra.” Không tuyên bố vừa chạy thành công nếu chưa chạy được.

**Chuyển ý:** Phần trình bày sản phẩm của nhóm em xin kết thúc tại đây.

## Slide 20 — Cảm ơn!

**Thời lượng:** 15 giây.

**Lời nói:**

Qua sản phẩm này, nhóm em đã kết nối dữ liệu tài chính, hỏi đáp tiếng Việt, hội thoại có ngữ cảnh và cảnh báo sớm trong cùng một ứng dụng.

Kết quả NLP tích cực trong phạm vi đã kiểm tra. Với cảnh báo sớm, lịch sử bốn quý vượt xa quy tắc quý cuối; giá trị dự báo bổ sung của mẫu tuần tự vẫn cần thêm quý kết quả để xác nhận.

Nhóm em xin cảm ơn thầy/cô và các bạn đã lắng nghe. Nhóm xin tiếp nhận câu hỏi và mời mọi người trải nghiệm sản phẩm.


---

## Các câu cần tránh khi thuyết trình

| Tránh nói | Nên nói |
| --- | --- |
| Hệ thống chính xác 100% | Đạt 100% trên 60 câu template test được đánh giá |
| Mọi câu trả lời đều dưới 0,1 giây | p50 hybrid khoảng 0,095 giây trên phép đo 60 câu |
| Mẫu tuần tự giúp mô hình tốt hơn hẳn | B2 đạt 0,279 so với 0,263 của B1, chênh +0,016 với khoảng tin cậy chứa 0: chưa có ý nghĩa |
| Mô hình trên web dùng mẫu emerging theo ngành | App chọn B2 trên validation: lịch sử 4 quý + 40 mẫu phổ biến; mẫu emerging theo ngành là cấu hình đối chứng |
| GR 4,55 nghĩa rủi ro cao gấp 4,55 lần | Mẫu xuất hiện ở nhóm sắp suy giảm nhiều gấp khoảng 4,55 lần nhóm bình thường trên tập huấn luyện |
| Điểm 0,979 của HTN là xác suất 97,9% | Đây là điểm mô hình chưa được hiệu chỉnh xác suất |
| Có checksum nên mọi thứ đều chạy offline | Cần đủ snapshot, artifact và cache; câu Gemini mới cần API |
| Toàn bộ kiểm thử GitHub mới nhất đã qua | Có workflow CI; 482 tests local đã được ghi nhận, chỉ nói CI qua nếu đã kiểm tra đúng run |
| API key chỉ có thể đặt trong .env | Local có thể dùng .env; triển khai dùng biến môi trường |
| Sandbox bảo đảm an toàn tuyệt đối | Chặn được 23/23 chương trình trong bộ tấn công đã kiểm tra |

## Trả lời phản biện ngắn

**Vì sao không chỉ dùng Gemini?** Luật xử lý nhiều truy vấn trong phạm vi dữ liệu với kết quả xác định; Gemini bổ sung cách diễn đạt linh hoạt. Hai nhánh đều đi qua kiểm soát thực thi.

**Có huấn luyện Gemini không?** Không. Nhóm gọi Gemini qua API; mô hình Logistic Regression cho cảnh báo được huấn luyện offline riêng.

**Vì sao dùng B2?** B2 có PR-AUC validation cao nhất (0,408) nên được chọn trước khi chạy test. Không đổi mô hình theo kết quả test, nếu không test sẽ trở thành tập chọn mô hình.

**Mẫu theo ngành có hiệu quả không?** Chưa có bằng chứng cải thiện PR-AUC: C1 0,230 và B4 0,212 không vượt B1 0,263. B4 có precision cao nhất (0,41 so với 0,22 của B1), nghĩa là ít báo động nhầm hơn, nhưng đây là chỉ số phụ không đặt trước. Mẫu hiện có giá trị chủ yếu để giải thích cảnh báo.

**Vì sao có phiên bản v3?** Bản v2 chỉ chấm được 122 doanh nghiệp vì loại cửa sổ thiếu CFO, mẫu 3 bit gần như lặp lại lịch sử chỉ tiêu (lịch sử đoán được mẫu với AUC 0,90), và nhãn “lỗ và CFO âm quý tới” gần với trạng thái hiện tại. V3 sửa cả ba. Vì v3 được thiết kế sau khi đã thấy kết quả test của v2, nhóm công bố cả hai và nói rõ điều này; trong v3, mọi lựa chọn chốt trên validation và test chỉ chạy một lần.

**Dữ liệu có phải thời gian thực không?** Không. Dữ liệu phục vụ hiện đóng băng đến 2025Q4, mốc khả dụng dùng proxy, chưa có kho lịch sử công bố/sửa báo cáo.

**Có dùng để kết luận gian lận hoặc đầu tư không?** Không. Nhãn là lợi nhuận cộng dồn bốn quý chuyển âm hoặc vốn chủ không dương, gần với tiêu chí cảnh báo của sàn nhưng không phải danh sách chính thức; đây là công cụ hỗ trợ quan sát và nghiên cứu, không phải kết luận pháp lý hay khuyến nghị đầu tư.

**Vì sao Top 8 rồi “Còn lợi nhuận?” có thể khác “những công ty trên”?** Câu đầu có thể được hiểu là đổi chỉ tiêu của yêu cầu xếp hạng. Nếu muốn giữ đúng tám mã, cần nói rõ “lợi nhuận của những công ty trên”.
