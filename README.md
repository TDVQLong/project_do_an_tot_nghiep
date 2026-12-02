# Interactive Document AI — Trích xuất Thông tin từ Biểu đồ & Hình ảnh trong Văn bản

Đồ án tốt nghiệp ngành **Khoa học Máy tính (KHMT K22A)** — Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU Thái Nguyên).

- **Sinh viên thực hiện:** Trần Đặng Vương Quốc Long (MSSV: `DTC235200472`)
- **Giảng viên hướng dẫn:** TS. Trần Văn Khánh (Viện Trí tuệ Nhân tạo IAI — ICTU)

---

## 1. Giới thiệu bài toán

Hệ thống xây dựng một **Trình đọc & Bóc tách Tài liệu Thông minh (Smart Interactive Document AI)** theo mô hình **Kiến trúc Phân tầng Lai (Hybrid Multi-Tier Architecture)**:

- **Bên trái — Full Document Viewer:** Hiển thị nguyên vẹn toàn bộ các trang văn bản A4 cuộn liên tục, giữ nguyên dòng chảy ngữ cảnh của tài liệu.
  - **Biểu đồ & Sơ đồ quy trình (Bar, Line, Pie, Flowchart, Org Chart...):** VLM tự động phát hiện và tạo các **khung viền trong suốt (Transparent Clickable Boxes)** cho từng bước/thành phần, không che khuất nội dung gốc.
  - **Bản đồ & Hình ảnh tự do (Map, Photo, Seal):** Hỗ trợ tương tác **chấm điểm trực tiếp (Point-based Visual Grounding)**.
  - **Văn bản thường:** Giữ nguyên sạch sẽ để đọc nội dung và làm nguồn ngữ cảnh trích dẫn.
- **Bên phải — Dynamic Context Knowledge Panel:** Khi người dùng click vào một Box hoặc điểm trên hình, hệ thống lập tức:
  1. Phóng to cục bộ (Local Patch) vùng vừa chọn.
  2. Trích xuất bảng số liệu (**Chart-to-Table**) hoặc diễn giải chi tiết bước quy trình.
  3. **Liên kết ngữ cảnh hai chiều (Context Linking):** Đối chiếu và trích dẫn trực tiếp điều khoản văn bản liên quan trong tài liệu.
  4. Hỗ trợ hỏi đáp mở rộng (Follow-up Q&A) theo ngữ cảnh toàn văn bản.

---

## 2. Cấu trúc thư mục dự án

```text
project_do_an_tot_nghiep/
├── .gitignore                 # Bỏ qua file mật (.env), ảnh/PDF và file tạm
├── .env.example               # Mẫu biến môi trường cấu hình API key
├── README.md                  # Tài liệu tổng quan dự án
├── requirements.txt           # Danh sách thư viện Python
│
├── app/                       # Mã nguồn chính của hệ thống Web & AI Pipeline
│   ├── main.py                # Khởi chạy FastAPI server & phục vụ static/template
│   ├── config.py              # Cấu hình ứng dụng & nạp biến môi trường
│   ├── api/
│   │   └── routes.py          # REST API: upload tài liệu, phân tích điểm/box, hỏi đáp
│   ├── core/
│   │   ├── pdf_processor.py   # Render PDF sang ảnh & trích xuất text (PyMuPDF)
│   │   ├── vlm_client.py      # Giao tiếp VLM API (OpenRouter: Gemini, GPT-4o, Qwen-VL)
│   │   ├── layout_analyzer.py # Bước 2: Dùng VLM định vị & phân loại biểu đồ/sơ đồ
│   │   ├── visual_grounding.py# Bước 3 & 4: Cắt patch, trích xuất số liệu & liên kết văn bản
│   │   └── prompts/           # Quản lý tập trung các prompt dạng văn bản (.txt)
│   │       ├── layout_detection.txt
│   │       ├── chart_extraction.txt
│   │       └── context_linking.txt
│   ├── schemas/
│   │   └── models.py          # Định nghĩa schema dữ liệu (Pydantic)
│   └── web/
│       ├── templates/
│       │   └── index.html     # Giao diện Split-Screen
│       └── static/
│           ├── css/style.css  # Giao diện & khung Box trong suốt
│           └── js/viewer.js   # Tương tác cuộn trang, zoom, click Box & chấm điểm
│
├── experiments/               # Mã nguồn thực nghiệm & đánh giá mô hình cho khóa luận
│   ├── benchmark_vlms.py      # Đánh giá so sánh các VLM trên tập biểu đồ mẫu
│   └── metrics.py             # Độ đo IoU, Precision/Recall, Relaxed Accuracy
│
├── docs/                      # Tài liệu đặc tả kiến trúc & phân loại biểu đồ
│   ├── architecture.md
│   └── chart_taxonomy.md
│
└── scripts/
    └── run_web.bat            # Script khởi chạy nhanh trên Windows
```

---

## 3. Hướng dẫn cài đặt và khởi chạy

### Bước 1: Clone repository
```bash
git clone https://github.com/tdvqlong/project_do_an_tot_nghiep.git
cd project_do_an_tot_nghiep
```

### Bước 2: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 3: Cấu hình API Key
Sao chép file `.env.example` thành `.env` và điền OpenRouter API key của bạn:
```bash
cp .env.example .env
```
Mở `.env` và cập nhật:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
DEFAULT_VLM_MODEL=google/gemini-2.5-flash
```

### Bước 4: Khởi chạy Web Demo
```bash
python -m app.main
```
Sau đó mở trình duyệt tại địa chỉ: **http://127.0.0.1:8000**

---

## 4. Tài liệu tham khảo & Đặc tả
- Chi tiết kiến trúc 5 tầng: xem [docs/architecture.md](docs/architecture.md)
- Phân loại các dạng biểu đồ & sơ đồ trong văn bản: xem [docs/chart_taxonomy.md](docs/chart_taxonomy.md)
