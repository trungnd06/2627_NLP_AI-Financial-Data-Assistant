# Đưa ứng dụng lên Render Free

Web chạy trên máy chủ Render nên người khác có thể dùng khi bạn tắt máy tính.
Gói Free ngủ sau 15 phút không có truy cập; khi có người mở lại, thường cần khoảng một phút để thức dậy.
Tài liệu: [Render Free](https://render.com/docs/free), [FastAPI](https://render.com/docs/deploy-fastapi).

## 1. Chuẩn bị code và gói dữ liệu trên máy

Mở terminal PowerShell tại repo đang dùng:

```powershell
cd D:\DHCN\HK5\NLP\AI_Financial_Data_Assistant
conda activate data_processing
python scripts/render_data.py pack
```

Lệnh tạo ba file trong `dist/` (đã được `.gitignore` bỏ qua):

- `render-runtime.zip`: dữ liệu đã xử lý phục vụ tra cứu, cảnh báo và kết quả đánh giá hiện có.
- `render-runtime.sha256`: mã kiểm tra để Render tải đúng bản ZIP.
- `render-runtime.files.txt`: danh sách file trong gói, để bạn kiểm tra trước khi đưa lên mạng.

Gói không chứa `.env`, dữ liệu thô, model huấn luyện, cache Gemini hay log phản hồi LLM.
Code, cấu hình và mẫu tuần tự đã được Git theo dõi nên không cần đóng gói lại.
Không cần chạy notebook hoặc train trên Render. Nếu `pack` báo thiếu input, phải tạo/khôi phục dữ liệu bước 03 và điểm số bước 08 trước.

Commit riêng các file triển khai; không lấy thay đổi khác đang làm dở:

```powershell
git add render.yaml scripts/render_data.py docs/render-free.md tests/deployment/test_render_data.py README.md
git commit -m "Add Render deployment"
git push origin main
```

## 2. Đưa ZIP lên GitHub Releases

`data/` vẫn không được commit lên Git. ZIP sẽ được tải riêng khi Render build.
Với repo public, file trên Releases cũng công khai: hãy xem `render-runtime.files.txt` và chỉ upload khi bạn đồng ý chia sẻ các bảng đã xử lý đó.

1. Mở repo [2627_NLP_AI-Financial-Data-Assistant](https://github.com/trungnd06/2627_NLP_AI-Financial-Data-Assistant).
2. Vào **Releases → Draft a new release**.
3. Tạo tag `web-data-v1`, đặt tên `Web data v1`.
4. Kéo **chỉ file `dist/render-runtime.zip`** vào vùng upload asset; đừng upload `.env`.
5. Nhấn **Publish release**.
6. Copy link của asset ZIP. Với tag trên, link là:

```text
https://github.com/trungnd06/2627_NLP_AI-Financial-Data-Assistant/releases/download/web-data-v1/render-runtime.zip
```

Mở thử link trong cửa sổ ẩn danh: phải tải được ZIP, không phải trang HTML/đăng nhập.
Cách này dành cho repo public và dữ liệu bạn đồng ý công khai. Nếu cần giữ dữ liệu riêng, hãy dùng nơi lưu trữ cấp link HTTPS trực tiếp phù hợp và đặt link đó ở `RUNTIME_DATA_URL`.

Lấy SHA-256 để điền ở bước sau:

```powershell
Get-Content dist/render-runtime.sha256
```

## 3. Tạo Web Service Free

1. Mở [Render Dashboard](https://dashboard.render.com/), đăng nhập bằng GitHub.
2. Chọn **New + → Web Service**, kết nối GitHub và chọn đúng repo.
3. Điền bảng dưới đây; để trống **Root Directory** vì `pyproject.toml` nằm ở gốc repo.

| Trường | Giá trị |
| --- | --- |
| Name | `ai-financial-assistant-us` hoặc tên còn trống |
| Branch | `main` |
| Region | Oregon, USA (US West) |
| Language / Runtime | Python 3 |
| Root Directory | Để trống |
| Build Command | `pip install ".[data,ml,app]" && python scripts/render_data.py restore` |
| Start Command | `uvicorn app.server:app --host 0.0.0.0 --port $PORT --workers 1` |
| Instance Type | **Free** |
| Health Check Path | `/api/meta` (nếu mục này nằm trong Advanced) |

Các lệnh trên chạy trên Render/Linux; không chạy lệnh có `$PORT` trong PowerShell local.
Chỉ dùng một Uvicorn worker để hạn chế bộ nhớ; dữ liệu và sandbox vốn đã dùng nhiều tiến trình.
Không cần cài Conda trên Render. Extra `ml` vẫn cần thiết vì bộ chọn ví dụ câu hỏi dùng TF-IDF của scikit-learn, dù web không train lại model.

## 4. Thêm Environment Variables trước khi deploy

| Key | Value |
| --- | --- |
| `PYTHON_VERSION` | `3.13.5` |
| `PYTHONUNBUFFERED` | `1` |
| `OPENBLAS_NUM_THREADS` | `1` |
| `OMP_NUM_THREADS` | `1` |
| `RUNTIME_DATA_URL` | Link trực tiếp đến asset ZIP ở bước 2 |
| `RUNTIME_DATA_SHA256` | Toàn bộ chuỗi 64 ký tự từ `render-runtime.sha256` |
| `GEMINI_API_KEYS` | Khóa Gemini của bạn, giống giá trị đang dùng trong `.env` local |

Phải chọn Python cụ thể vì repo yêu cầu Python `<3.14`.
Không tự điền `PORT`: Render cấp biến này. Không đưa API key vào GitHub, README hay `render.yaml`.
Render không tự đọc file `.env` trên máy của bạn. Thiếu Gemini key thì app dùng luật; key sai/hết quota thì phần gọi Gemini sẽ không hoạt động như mong đợi.
Render Free và quota Gemini là hai dịch vụ riêng; hosting miễn phí không làm API có quota vô hạn.

Sau đó nhấn **Create Web Service / Deploy Web Service**.
Nếu đã tạo service trước khi thêm biến, vào **Environment**, lưu với tùy chọn **Save, rebuild, and deploy** để gói dữ liệu được tải trong build.

Có thể dùng **New + → Blueprint** thay cho bước 3–4: chọn repo có `render.yaml`, điền các biến được hỏi và kiểm tra dịch vụ dùng plan **Free**. Chỉ tạo một service theo một trong hai cách.

## 5. Kiểm tra sau khi deploy

Trong **Logs**, tìm:

```text
Restored ... runtime files; SHA-256 verified.
Application startup complete.
Uvicorn running on http://0.0.0.0:...
```

Mở URL `https://<ten-service>.onrender.com` mà Render cấp, kiểm tra:

- Trang tổng quan, tra cứu doanh nghiệp, cảnh báo, mẫu tuần tự và đánh giá.
- `https://<ten-service>.onrender.com/api/meta`: có phiên bản dữ liệu; `llm_available: true` nghĩa là app nhận thấy key, chưa chứng minh key còn quota/hợp lệ.
- Câu hỏi tra cứu HPG và câu hỏi giải thích ROA/ROE.
- Mở link bằng điện thoại hoặc cửa sổ ẩn danh để kiểm tra truy cập bên ngoài.

Tôi đã kiểm tra gói dữ liệu ở môi trường local; chưa xác nhận mức RAM hoặc triển khai thật trên tài khoản Render của bạn. Theo dõi **Metrics/Logs** sau khi chạy để biết gói Free có đủ tài nguyên cho lượng truy cập thực tế hay không.

## 6. Cập nhật về sau và xử lý lỗi

- **Chỉ sửa code:** commit/push `main`; Render có thể tự deploy khi bật Auto-Deploy.
- **Đổi dữ liệu:** chạy lại `pack`, tạo release mới `web-data-v2`, cập nhật cả URL và SHA-256 trên Render rồi **rebuild and deploy**. Không dùng checksum cũ cho ZIP mới.
- **HTTP 404 khi build:** sai URL/tag/asset, release còn nháp hoặc repo cần đăng nhập.
- **Checksum mismatch:** ZIP và SHA-256 không cùng bản.
- **Thiếu `analytics.parquet`:** xem log restore và kiểm tra Build Command có chạy `render_data.py restore` không.
- **Không tìm thấy cổng:** kiểm tra Start Command có `--host 0.0.0.0 --port $PORT`.
- **Process bị kill / hết RAM:** kiểm tra Metrics/Logs; giảm dữ liệu/tài nguyên sau khi đo. Không khắc phục bằng cách thêm worker.
- **Gemini báo lỗi:** xem key, model cấu hình trong `configs/app.yaml` và quota của Google AI Studio; không dán key vào log công khai.

Dữ liệu được restore trong **build** nên có trong bản triển khai để khởi động lại; không phụ thuộc vào file bạn tải lên khi app đang chạy.
Cache Gemini tạo lúc chạy có thể mất khi restart/ngủ/redeploy do filesystem tạm của Render Free. Dịch vụ Free cũng có giới hạn giờ chạy dùng chung cho workspace và băng thông/build; xem [giới hạn hiện hành](https://render.com/docs/free).

Dịch vụ đang dùng là bản Oregon: **https://ai-financial-assistant-us.onrender.com/**. Render tự cập nhật mục Deployments trên GitHub; xem [hướng dẫn quản lý Deployments](github-deployments.md).
