# Hệ thống Phân loại Biểu đồ & Hình ảnh trong Văn bản (Chart & Visual Taxonomy)

Tài liệu hệ thống hóa các dạng thành phần trực quan thường xuất hiện trong văn bản hành chính, báo cáo thống kê và tài liệu khoa học kỹ thuật (tham khảo chuẩn **ChartQA**, **ChartX**, **DocLayNet**).

---

## 1. Nhóm A — Biểu đồ Định lượng (Statistical / Data Charts)

Đặc trưng: Có trục tọa độ, đơn vị đo, chú giải và biểu diễn giá trị số liệu.

| Nhãn hệ thống (`label`) | Tên tiếng Anh | Tên tiếng Việt | Kiểu tương tác | Đầu ra trích xuất chính |
| :--- | :--- | :--- | :--- | :--- |
| `bar_chart` | Bar Chart *(Vertical / Horizontal / Grouped / Stacked)* | Biểu đồ cột / thanh ngang | Box | Bảng số liệu Markdown + so sánh giá trị lớn nhất/nhỏ nhất |
| `line_chart` | Line Chart | Biểu đồ đường | Box | Bảng chuỗi thời gian + phân tích xu hướng tăng/giảm |
| `pie_chart` | Pie / Donut Chart | Biểu đồ tròn / vòng khuyên | Box | Bảng cơ cấu tỷ trọng (%) theo từng thành phần |
| `combo_chart` | Combo Chart *(Bar + Line)* | Biểu đồ kết hợp 2 trục | Box | Bảng đa chỉ tiêu (số lượng & tỷ lệ %) |
| `area_chart` | Area Chart | Biểu đồ miền | Box | Bảng chuỗi tích lũy theo thời gian |
| `scatter_plot` | Scatter / Bubble Plot | Biểu đồ phân tán / bong bóng | Box | Nhận xét tương quan giữa các biến |
| `radar_chart` | Radar / Spider Chart | Biểu đồ mạng nhện | Box | Bảng điểm đa tiêu chí |

---

## 2. Nhóm B — Sơ đồ Cấu trúc & Hình ảnh Phi định lượng (Diagrams & Visuals)

Đặc trưng: Biểu diễn luồng nghiệp vụ, quan hệ phân cấp hoặc thông tin không gian — xuất hiện rất nhiều trong văn bản hành chính.

| Nhãn hệ thống (`label`) | Tên tiếng Anh | Tên tiếng Việt | Kiểu tương tác | Đầu ra trích xuất chính |
| :--- | :--- | :--- | :--- | :--- |
| `diagram_step` | Flowchart / Process Diagram | Lưu đồ / Sơ đồ quy trình | Box từng bước | Giải thích thao tác bước + trích dẫn điều khoản văn bản |
| `org_chart` | Organizational Chart | Sơ đồ cơ cấu tổ chức | Box từng nút | Phân cấp chức năng, nhiệm vụ đơn vị |
| `map` | Administrative / Choropleth Map | Bản đồ hành chính / bản đồ số liệu | Ấn điểm tự do | Định vị vùng địa lý & giải thích chỉ tiêu tại điểm chọn |
| `image` / `seal` | Photo / Illustration / Official Seal | Hình ảnh minh họa, logo, con dấu | Ấn điểm tự do | Mô tả ngữ nghĩa cục bộ & thông tin xác thực |

---

## 3. Chiến lược Ánh xạ Kiểu Tương tác (Interaction Mapping)

- **Biểu đồ & Sơ đồ cấu trúc (`type = "box"`):** Tách thành khung viền trong suốt để người dùng bấm chọn chính xác từng thành phần mà không bị che nội dung gốc.
- **Bản đồ & Hình ảnh tự do (`type = "freeform"`):** Cho phép chấm điểm tự do `(x, y)` để phóng to cục bộ và giải thích chi tiết tại điểm bấm.
- **Văn bản thuần túy:** Không đặt lớp tương tác; giữ nguyên định dạng đọc và sử dụng làm nguồn ngữ cảnh để liên kết trích dẫn sang cột tri thức bên phải.
