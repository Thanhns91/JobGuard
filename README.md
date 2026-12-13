# JobGuard — Hướng dẫn giải nén và chạy ngay

Đây là gói ứng dụng web **JobGuard** (đã lược bỏ `.venv` phụ thuộc từng máy để nén gọn nhẹ; mô hình `fake_job_model.pkl` và tập dữ liệu `fake_job_postings.csv` được giữ nguyên đầy đủ).

## Yêu cầu duy nhất trên máy người nhận
- Cài sẵn **Python 3.9+** (khuyến nghị **Python 3.11 – 3.13**).
- Trên Windows khi cài Python nhớ tích chọn **"Add python.exe to PATH"**.

## Cách chạy (chỉ cần 1 bước)

### Trên Windows
1. Giải nén toàn bộ file `.zip` thành thư mục `JobGuard`.
2. Mở thư mục vừa giải nén và **nhấp đúp chuột vào `run_app.bat`**.
3. **Lần chạy đầu tiên** (cần Internet): cửa sổ dòng lệnh sẽ tự động tạo `.venv`, cài thư viện trong `requirements.txt` (mất khoảng 1–3 phút), sau đó **tự mở trình duyệt** tại `http://127.0.0.1:8501`.
4. Từ những lần mở sau, `run_app.bat` dùng lại `.venv` đã cài nên chạy lên ngay lập tức.

### Trên macOS / Linux
Mở Terminal tại thư mục `JobGuard` vừa giải nén và chạy:

```bash
chmod +x run_app.sh Real-Fake-Job-Detection-main/run_app.sh
./run_app.sh
```

## Hướng dẫn sử dụng (sau khi mở web tại `http://127.0.0.1:8501`)

- **Thanh điều hướng bên trái** (có nút `[|]` ở góc trên để thu gọn thành dải icon hoặc mở rộng):
  1. **Trang chủ:** Xem tổng quan hệ thống, số lượng bản ghi/đặc trưng thực tế và ví dụ kết quả phân tích.
  2. **Khám phá tin tuyển dụng:** Tìm kiếm và lọc **17.880** tin tuyển dụng từ `fake_job_postings.csv`; bấm **Xem chi tiết** để đọc toàn bộ bài đăng hoặc bấm **Phân tích AI** / **Phân tích bằng AI** để chạy mô hình `LinearSVC` và đối chiếu với nhãn gốc.
  3. **Kiểm tra tin tuyển dụng:**
     - Chọn **Dán toàn bộ tin** (dán cả tin tuyển dụng, dòng đầu là tiêu đề) hoặc **Nhập từng phần** (5 trường văn bản + 7 siêu dữ liệu doanh nghiệp). Nếu không rõ logo/câu hỏi/ngành nghề, giữ nguyên mặc định **Không rõ / Missing**.
     - Bấm **Kiểm tra tin** để xem kết luận (**Tin thật** / **Tin giả**), đồng hồ đo **Decision Score** (`< 0` nghiêng về Tin thật, `> 0` nghiêng về Tin giả) và bảng đóng góp từng từ khóa/thuộc tính.
     - *(Lưu ý: Mô hình huấn luyện trên dữ liệu tiếng Anh EMSCAD, nên tin tiếng Anh cho kết quả chính xác hơn.)*
  4. **Hướng dẫn sử dụng:** Xem ngay trong ứng dụng 4 dấu hiệu lừa đảo thường gặp, checklist an toàn trước khi ứng tuyển và thông số đọc trực tiếp từ `fake_job_model.pkl`.

Xem thêm cấu trúc mã nguồn chi tiết trong [Real-Fake-Job-Detection-main/README.md](Real-Fake-Job-Detection-main/README.md).

## Triển khai Vercel

Import repository từ thư mục gốc và bật Fluid Compute để phục vụ kết nối WebSocket của Streamlit. Điểm vào ASGI là `index.py`.

Repository lưu bản nén không mất dữ liệu của EMSCAD. [Nguồn dữ liệu EMSCAD trên Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).
