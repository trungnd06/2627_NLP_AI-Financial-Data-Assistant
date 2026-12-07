# GitHub Deployments cho dịch vụ Render US

Website: **https://ai-financial-assistant-us.onrender.com/**.
Environment dùng chính thức trên GitHub: **main - ai-financial-assistant-us**.

Render hiện đã tự gửi trạng thái triển khai vào GitHub. Mỗi lần push lên nhánh liên kết,
Render deploy theo cấu hình Auto-Deploy và cập nhật environment này khi có kết quả.

## Vì sao từng xuất hiện hai mục cùng URL?

- `main - ai-financial-assistant-us`: do tích hợp Render/GitHub cập nhật.
- `production-us`: bản ghi được tạo khi chạy workflow thủ công `Register Render US` trước đây.

Đó là hai environment ghi nhận cùng một website, không phải hai Release dữ liệu hoặc hai dịch vụ Render.
Workflow thủ công, script đăng ký và các test dành riêng cho script đã được bỏ để dùng một cơ chế từ Render.

## Bỏ mục production-us đã tạo trước đây

Sau khi push thay đổi bỏ workflow:

1. Vào repo GitHub → **Settings → Environments**.
2. Tìm đúng **production-us**, nhấn biểu tượng thùng rác.
3. Xác nhận **I understand, delete this environment**.
4. Tải lại trang repo; giữ **main - ai-financial-assistant-us** làm environment chính thức.

Xóa file workflow trong Git không tự xóa environment đã tạo trên GitHub; bước trên được thực hiện riêng trong tài khoản của bạn.

## Quy trình cập nhật code

1. Test local rồi commit/push lên `main`.
2. Mở đúng dịch vụ US trên Render và theo dõi lần deploy mới.
3. Khi Render báo **Live**, mở web và kiểm tra chức năng vừa sửa.
4. GitHub hiển thị trạng thái của environment do Render quản lý; không cần nhập SHA hoặc chạy workflow đăng ký riêng.

Nếu không có lần deploy mới, kiểm tra repo/branch liên kết và **Settings → Auto-Deploy** của dịch vụ US.
Nếu push xong GitHub chưa đổi trạng thái, xem tiến độ trên Render trước khi tạo thêm bản ghi thủ công.

`render.yaml` mô tả tên dịch vụ `ai-financial-assistant-us`, region `oregon`.
Nếu Blueprint Singapore cũ `financial-assistant` còn kết nối, ngắt Blueprint đó để tránh tái tạo dịch vụ cũ.

Có thể đặt URL website trong ô **About → Website** trên trang chính repo để người xem dễ truy cập.

Tài liệu: [Render deploys](https://render.com/docs/deploys),
[xóa GitHub environment](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments#deleting-an-environment).
