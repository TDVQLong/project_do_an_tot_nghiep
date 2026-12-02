# Đặc tả Kiến trúc Hệ thống — Interactive Document AI

## 1. Tổng quan Kiến trúc Phân tầng Lai (Hybrid Multi-Tier Architecture)

Hệ thống tách biệt rõ ràng giữa **Luồng tiền xử lý (Offline Indexing Pipeline)** và **Luồng tương tác thời gian thực (Online Interactive Query Pipeline)** nhằm giải quyết đánh đổi giữa độ chính xác ngữ nghĩa của VLM và trải nghiệm tương tác mượt mà.

```mermaid
flowchart LR
    U[Người dùng tải PDF / Ảnh] --> L2[Tầng 2: VLM Layout & Chart Taxonomy]
    L2 --> L5[(Tầng 5: Lưu trữ & Ngữ cảnh văn bản)]
    L5 --> L1[Tầng 1: Full-A4 Document Viewer + Transparent Overlays]
    L1 -->|Click Box / Chấm điểm| L3[Tầng 3: Local Patch Grounding]
    L3 --> L4[Tầng 4: VLM Chart-to-Table & Context Linking]
    L5 -->|Toàn văn điều khoản| L4
    L4 --> L1
```

## 2. Chức năng từng tầng

1. **Tầng 1 — Giao diện & Tương tác Người dùng (`app/web/`):**
   - Hiển thị nguyên vẹn 100% nội dung các trang tài liệu khổ A4 cuộn liên tục.
   - Đặt lớp khung viền trong suốt (Transparent Boxes) lên biểu đồ/sơ đồ — không chèn nhãn che khuất ảnh gốc.
   - Cho phép chấm điểm tự do trên bản đồ/hình ảnh; giữ nguyên sạch sẽ các đoạn văn bản thường.
2. **Tầng 2 — Phân tích Bố cục & Phân loại Biểu đồ bằng VLM (`app/core/layout_analyzer.py`):**
   - Sử dụng trực tiếp VLM (Open-Vocabulary Grounding) để định vị tọa độ `[ymin, xmin, ymax, xmax]` và phân loại chi tiết loại biểu đồ (Bar, Line, Pie, Combo, Flowchart, Org Chart, Map...).
   - Áp dụng bộ lọc âm tính để không gán nhầm hộp lên các đoạn văn bản thuần túy.
3. **Tầng 3 — Định vị Cục bộ (`app/core/visual_grounding.py`):**
   - Cắt vùng ảnh cục bộ (Local Patch) theo đúng Box được chọn hoặc cửa sổ quanh tọa độ điểm click `(x, y)`.
4. **Tầng 4 — Trích xuất Cấu trúc & Liên kết Ngữ cảnh (`app/core/visual_grounding.py`):**
   - Kết hợp ảnh cục bộ với toàn văn tài liệu (Full Document Context) để trích xuất bảng số liệu Markdown (Chart-to-Table), diễn giải quy trình và trích dẫn chính xác điều khoản văn bản liên quan.
5. **Tầng 5 — Lưu trữ & Truy xuất Phiên tài liệu (`app/api/routes.py`):**
   - Lưu cache ảnh trang, văn bản trích xuất bằng PyMuPDF và metadata của từng thành phần để phục vụ tương tác và hỏi đáp mở rộng.
