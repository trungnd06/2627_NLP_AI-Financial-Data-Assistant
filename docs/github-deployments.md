# Ghi nhận bản Render US trong GitHub Deployments

Website đang dùng: **https://ai-financial-assistant-us.onrender.com/**.
Mục Deployments cũ `main - ai-financial-data-assistant` thuộc dịch vụ Singapore đã xóa.

`render.yaml` hiện mô tả dịch vụ US: tên `ai-financial-assistant-us`, region `oregon`.
Dịch vụ US tạo thủ công tiếp tục dùng cấu hình của nó trên Render; sửa YAML không tự kết nối lại Blueprint.
Nếu Blueprint Singapore `financial-assistant` vẫn còn, vào Settings của Blueprint và **Disconnect Blueprint** trước khi push thay đổi YAML để tránh nó đồng bộ vào dịch vụ US hoặc tạo lại tài nguyên.

## 1. Push các file đã chuẩn bị

```powershell
cd D:\DHCN\HK5\NLP\AI_Financial_Data_Assistant
git add render.yaml README.md docs/render-free.md docs/github-deployments.md .github/workflows/register-render-us.yml scripts/register_render_deployment.py tests/deployment/test_register_render.py
git commit -m "Track Render US deployment"
git push origin main
```

## 2. Xác định đúng commit đang chạy

Mở dịch vụ US trong Render, tìm lần deploy có trạng thái **Live**.
Nhấn vào mã commit của lần đó để mở commit trên GitHub, rồi dùng nút copy SHA để lấy **đủ 40 ký tự**.
Nếu Render đang tự deploy commit vừa push, chờ hoàn thành rồi lấy SHA của lần Live mới.
Không lấy SHA mới nhất của GitHub nếu Render chưa chạy phiên bản đó.

## 3. Ghi nhận vào GitHub

1. Vào repo → **Actions → Register Render US**.
2. Nhấn **Run workflow**, chọn branch `main`.
3. Dán SHA 40 ký tự từ lần deploy Live vào ô `deployed_sha`.
4. Nhấn **Run workflow** và chờ kết quả thành công.
5. Về trang repo → **Deployments**, kiểm tra environment **production-us** và nút mở website trỏ tới link US.

Workflow chỉ ghi nhận một bản đã triển khai: kiểm tra commit tồn tại, kiểm tra `/api/meta` của dịch vụ US, rồi tạo deployment/status có URL mới.
Web chưa cung cấp SHA qua API nên SHA nguồn do bạn xác nhận từ Render; kiểm tra HTTP không tự chứng minh phiên bản code.
Workflow không build/deploy lại, không gọi Gemini, không cập nhật kết quả tests CI.
Nó dùng `GITHUB_TOKEN` tự cấp trong Actions, quyền `contents: read`, `deployments: write`; không cần tạo PAT hay đưa key Gemini vào GitHub.
Tên bản ghi là `production-us`; bản Singapore cũ có thể được giữ như lịch sử inactive.

Nếu workflow chưa xuất hiện, kiểm tra file đã push lên nhánh mặc định `main` và Actions đang bật.
Nếu báo 403, kiểm tra chính sách Actions có cho workflow quyền `deployments: write` không.
Nếu kiểm tra web thất bại, mở Logs của dịch vụ US và xử lý trước; workflow sẽ không ghi success khi health check thất bại.
Free instance có thể mất thời gian thức dậy nên script thử lại tối đa bốn lần.

Khi đổi URL dịch vụ về sau, cập nhật hằng `LIVE_URL` trong script, README và tài liệu này rồi chạy workflow với SHA đang Live tương ứng.

## 4. Đặt link dễ thấy ở About

Trong trang chính repo, nhấn bánh răng cạnh **About**, điền ô **Website**:

```text
https://ai-financial-assistant-us.onrender.com/
```

Nhấn Save changes. Đây là link giới thiệu riêng; mục Deployments được tạo bởi bước 3.

Tài liệu: [GitHub Deployments API](https://docs.github.com/en/rest/deployments/deployments),
[chạy workflow thủ công](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow).
