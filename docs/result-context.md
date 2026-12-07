# Hỏi tiếp trên bảng kết quả

Ví dụ sử dụng:

1. `Top 5 doanh nghiệp doanh thu cao nhất năm 2024`.
2. `Trong số đó, công ty nào có lợi nhuận âm?`.
3. `So sánh CFO của những công ty trên` — xét bảng công ty vừa lọc ở lượt 2.

Nếu lượt 2 trả bảng rỗng, lượt 3 hỏi lại vì không có doanh nghiệp để tham chiếu.
Để xem CFO của nhóm Top 5 ban đầu, hãy yêu cầu lại bảng Top 5 rồi hỏi tiếp.

## Cách xác định nhóm và thứ tự

- `Trong số đó`, `trong đó`, `những công ty trên`, `các doanh nghiệp đó`: dùng các mã thực sự có trong bảng trước.
- `Công ty đầu tiên`, `doanh nghiệp thứ hai`, `mã thứ 3`, `công ty cuối cùng`: chọn theo thứ tự doanh nghiệp trong bảng gốc.
- `Hai công ty đầu tiên`, `2 doanh nghiệp cuối cùng`: chọn đúng số lượng và thứ tự đó.
- `Hai công ty này` chỉ đủ rõ khi bảng trước có đúng hai mã; nếu nhiều hơn, app hỏi chọn mã nào.
- Mã nêu cụ thể trong câu tham chiếu phải thuộc bảng trước. Muốn thêm mã ngoài nhóm, hãy hỏi một câu độc lập.

Bảng có thể sắp xếp lại khi nhấn tiêu đề cột. Cột **Thứ tự DN** giữ nguyên vị trí doanh nghiệp do máy chủ trả về để bạn xác định đúng khi hỏi theo thứ tự.
Mỗi doanh nghiệp có một thứ tự, kể cả bảng chứa nhiều kỳ cho cùng mã.

## Giữ đúng phép phân tích

Phạm vi mới là danh sách mã của kết quả trước; không giữ ngầm Top-k, điều kiện lọc hay ngành của truy vấn đã tạo nhóm đó.
Ví dụ lấy Top 5 doanh thu 2024 rồi hỏi CFO 2023: truy vấn CFO 2023 cho đúng năm mã đã chọn, không xếp hạng lại thị trường năm 2023.
Điều kiện và mã loại trừ mới tiếp tục được kiểm tra bởi parser và sandbox hiện có.

Trường hợp hỗ trợ gồm tra cứu, so sánh, lọc, đếm theo điều kiện, xếp hạng trong nhóm và chọn công ty theo thứ tự.
Tính tăng trưởng/kỳ cực trị cần chọn một mã. Tổng/trung bình/trung vị cả nhóm, so với toàn ngành, và chọn kỳ lịch sử cho điểm rủi ro sẽ hỏi lại thay vì trả một bảng không đúng yêu cầu.
Yêu cầu đếm thuần túy được thông báo nhóm có bao nhiêu mã và hỏi thêm điều kiện nếu cần; không giả làm truy vấn lọc.

## Kỳ dữ liệu

Nếu không nêu kỳ mới, dùng kỳ thực tế của những mã được chọn trong bảng trước.
Nếu có nhiều kỳ hoặc không xác định được kỳ thống nhất, app yêu cầu chọn năm/quý.
Chọn một mã có kỳ rõ ràng thì dùng kỳ của chính mã đó.
`Quý trước` và `năm trước` được tính từ mốc bảng trước; không lấy ngày máy chủ làm mốc.

Giao diện hiển thị **Đang xét N doanh nghiệp từ kết quả lượt X** cùng các mã và kỳ, để người dùng kiểm tra phạm vi.
API trả thông tin này trong `conversation.result_scope`. `conversation.result_available` cho biết có một bảng đủ điều kiện tham chiếu hay không.

## Giới hạn bộ nhớ và trạng thái

- Mỗi phiên chỉ giữ tối đa **100 mã** theo thứ tự, một nhãn kỳ hoặc cờ nhiều kỳ cho mỗi mã, tên chỉ tiêu và số lượt nguồn.
- Không giữ bản sao DataFrame, các giá trị số liệu, biểu đồ hoặc toàn bộ câu trả lời LLM trong bộ nhớ ngữ cảnh.
- Bảng trên 100 mã, bảng bị cắt, bảng rỗng hoặc không có cột mã doanh nghiệp không được dùng làm một nhóm đầy đủ. App yêu cầu thu hẹp/tạo lại bảng, không âm thầm lấy 100 mã đầu.
- Câu tham chiếu hợp lệ thực thi bằng luật và sandbox. Không gọi Gemini để tránh mô hình mở rộng ra ngoài nhóm.
- Lọc ra nhóm mới thì lượt tiếp theo tham chiếu nhóm mới; trả một giá trị scalar thay cho bảng thì cần tạo lại bảng để tham chiếu nhóm.
- Chào hỏi/cảm ơn và giải thích khái niệm giữ bảng gần nhất. Câu hỏi độc lập tạo bảng mới sẽ thay nhóm cũ.
- Nút Hội thoại mới, hết hạn phiên hoặc Render restart xóa ngữ cảnh này cùng các thông tin hội thoại khác.

Giới hạn phiên/TTL vẫn dùng `conversation.max_sessions` và `ttl_seconds` hiện có. Kích thước metadata nhỏ không thay cho việc đo RAM tổng của Pandas và sandbox trên Render.

## Code và kiểm tra

Module `nlp/result_context.py` nhận diện tham chiếu và chụp metadata kết quả; `nlp/conversation.py` và `assistant/conversation.py` kết nối với phiên hiện có.
Parser được bổ sung xếp hạng một danh sách mã tường minh, để `Top 2` trong nhóm vẫn xếp hạng đúng phạm vi.
Notebook `13_result_context.ipynb` minh họa từng bước bằng dữ liệu local hiện có, có markdown trước mỗi cell.

```powershell
python -m pytest tests/nlp/test_result_context.py tests/nlp/test_conversation.py -q
node tests/app/test_conversation_ui.cjs
python scripts/check_notebooks.py 13
```

Các ví dụ phát triển và unit test này không được coi là benchmark độc lập mới để thay số liệu nghiên cứu cũ.
