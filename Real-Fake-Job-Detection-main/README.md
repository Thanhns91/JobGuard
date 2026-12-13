# JobGuard — Phát hiện tin tuyển dụng giả mạo

Ứng dụng Python/Streamlit hỗ trợ sàng lọc tin tuyển dụng, tra cứu dữ liệu EMSCAD
và giải thích các đặc trưng tác động đến kết quả dự đoán.

## Chạy nhanh tự động (khuyến nghị)

Yêu cầu máy có sẵn **Python 3.9+** (khuyến nghị Python 3.11–3.13; khi cài trên Windows nhớ chọn **"Add python.exe to PATH"**).

- **Windows:** Nhấp đúp `run_app.bat` (ở thư mục gốc hoặc trong `Real-Fake-Job-Detection-main/`). Lần đầu chạy (cần Internet), script sẽ tự tạo `.venv`, cài thư viện trong `requirements.txt` và tự động mở trình duyệt tại `http://127.0.0.1:8501`.
- **macOS / Linux:** Chạy `bash run_app.sh`.

## Cài đặt thủ công (tùy chọn)

Mở PowerShell/Terminal tại thư mục `Real-Fake-Job-Detection-main` và chạy:

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Lưu ý về phiên bản `scikit-learn`:** Mô hình có sẵn (`fake_job_model.pkl`)
> được lưu với `scikit-learn==1.6.1` và được giữ nguyên gốc. Nếu dùng Python 3.11–3.13,
> bạn có thể cài `pip install scikit-learn==1.6.1` để tránh cảnh báo phiên bản
> (`InconsistentVersionWarning`); không lưu đè lại file mô hình.

## Chạy ứng dụng

- **Windows:** Mở file `run_app.bat` (ở thư mục gốc gói gửi hoặc trong `Real-Fake-Job-Detection-main/`).
- **Mọi hệ điều hành:** Tại thư mục `Real-Fake-Job-Detection-main` (đã kích hoạt `.venv`), chạy:

```bash
python -m streamlit run app.py
```

Ứng dụng sẽ chạy cục bộ tại `http://127.0.0.1:8501`.

## Hướng dẫn sử dụng nhanh trong giao diện

- **Trang chủ:** Xem tổng quan mô hình `LinearSVC`, bộ dữ liệu và ví dụ kết quả đánh giá.
- **Khám phá tin tuyển dụng:** Tìm kiếm/lọc `17.880` bản ghi EMSCAD; bấm **Xem chi tiết** hoặc **Phân tích AI** / **Phân tích bằng AI** để đối chiếu kết quả dự đoán với nhãn gốc.
- **Kiểm tra tin tuyển dụng:** Chọn **Dán toàn bộ tin** hoặc **Nhập từng phần** (nên dùng tiếng Anh), giữ mặc định **Không rõ / Missing** cho các siêu dữ liệu chưa biết rồi bấm **Kiểm tra tin** để xem **Decision Score** và bảng yếu tố tác động.
- **Hướng dẫn sử dụng:** Xem các dấu hiệu tin giả mạo, checklist kiểm chứng doanh nghiệp và thông số từ `fake_job_model.pkl`.

## Cấu trúc gói chạy web

```text
app.py                          Giao diện Streamlit 4 trang
run_app.bat                     Launcher tự tìm .venv hoặc Python hệ thống
requirements.txt                Thư viện tối thiểu để chạy web
fake_job_model.pkl              Pipeline LinearSVC + TF-IDF + One-Hot (giữ nguyên gốc)
Data/raw/fake_job_postings.csv  Tập dữ liệu EMSCAD (17.880 tin tuyển dụng)
static/                         robots.txt và sitemap.xml
src/
  prediction.py                 Nạp model, dự đoán và giải thích đặc trưng
  data_loader.py                Đọc và kiểm tra dữ liệu đầu vào
  job_input.py                  Bóc tách bài đăng và nhận diện tiếng Việt
  routes.py                     Điều hướng trang và URL chuẩn
  ui_helpers.py                 Thành phần hiển thị dùng chung
  styles.css                    CSS giao diện
```

## Phạm vi và giới hạn

Mô hình học trên dữ liệu tiếng Anh EMSCAD. Kết quả cho tin tiếng Việt chỉ mang
tính tham khảo và có cảnh báo trong giao diện; không thay thế việc tự xác minh
doanh nghiệp, kênh tuyển dụng và yêu cầu tài chính.
