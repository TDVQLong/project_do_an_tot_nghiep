# Interactive Document AI — Trích xuất Thông tin từ Biểu đồ, Bản đồ & Hình ảnh trong Văn bản

Đồ án tốt nghiệp ngành **Khoa học Máy tính (KHMT K22A)** — Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU Thái Nguyên).

- **Sinh viên thực hiện:** Trần Đặng Vương Quốc Long (MSSV: `DTC235200472`)
- **Giảng viên hướng dẫn:** TS. Trần Văn Khánh (Viện Trí tuệ Nhân tạo IAI — ICTU)

---

## 1. Giới thiệu bài toán & Điểm nổi bật

Hệ thống xây dựng một **Trình đọc & Bóc tách Tài liệu Thông minh (Smart Interactive Document AI)** theo **Kiến trúc Phân tầng Lai**, sử dụng trực tiếp **mô hình Thị giác - Ngôn ngữ đa phương thức (VLM/LLM)** cho cả phát hiện bố cục (Bước 2) lẫn trích xuất – suy luận gắn ngữ cảnh (Bước 3 & 4) trên 3 loại đối tượng trực quan cốt lõi: **`chart` (Biểu đồ)**, **`map` (Bản đồ)** và **`image` (Hình ảnh / Sơ đồ)**.

### Các tính năng chính
- **Trình đọc tài liệu Full-A4 (Cột trái):** Cuộn mượt toàn bộ các trang PDF/ảnh, giữ nguyên dòng chảy ngữ cảnh.
  - **Chế độ Click Box / Điểm:** Khung viền trong suốt 100% không che nội dung gốc (bấm Box cho biểu đồ/sơ đồ; chấm điểm sóng radar đỏ cho bản đồ/hình ảnh).
  - **Chế độ Khoanh vùng tự do:** Kéo chuột chọn vùng bất kỳ (`region_box`) trên tài liệu để phân tích tức thì.
  - **Trích xuất ngữ cảnh không gian (`surrounding_context`):** Tự động ghép Caption và các đoạn văn bản lân cận dựa trên tọa độ `text_blocks` (có phát hiện & cảnh báo rõ khi PDF scan/ảnh không có text layer).
- **Bảng phân tích 4 khối trực quan (Cột phải):**
  1. **Tổng quan nội dung** (`overview`)
  2. **Cao nhất / Tốt nhất & Thấp nhất / Kém nhất** (`extremes` — Max / Min)
  3. **Lý giải "Tại sao?"** (`why_explanation`) kèm nguyên văn ngữ cảnh văn bản đã đối chiếu
  4. **Thông tin hình ảnh mang lại cho văn bản** (`value_added`) + bảng dữ liệu trích xuất Markdown
  - Hỗ trợ **câu hỏi tùy chọn** gửi kèm khi chọn vùng, nút **Phân tích lại**, hỏi đáp mở rộng, và nút **bật/tắt xem JSON gốc** phục vụ báo cáo kỹ thuật.
- **Bộ khung Thực nghiệm & Ablation Study (`experiments/`):** So sánh các mô hình VLM theo từng loại (`chart`, `map`, `image`) và đối chiếu **`with_context` vs `image_only`** với đầy đủ độ đo (Max/Min Relaxed Accuracy $\pm 5\%$, ROUGE-L, Token F1, Criteria Checklist, tùy chọn LLM-as-a-Judge) và xuất bảng CSV/JSON.

---

## 2. Cấu trúc thư mục dự án

```text
project_do_an_tot_nghiep/
├── .gitignore                 # Bỏ qua file mật (.env), ảnh/PDF và outputs tạm
├── .env.example               # Mẫu cấu hình API key & model mặc định
├── README.md                  # Tài liệu tổng quan & hướng dẫn sử dụng
├── requirements.txt           # Danh sách thư viện Python
│
├── app/                       # Mã nguồn chính của hệ thống Web & AI Pipeline
│   ├── main.py                # Khởi chạy FastAPI server & phục vụ giao diện
│   ├── config.py              # Nạp biến môi trường (.env) & cấu hình hệ thống
│   ├── api/
│   │   └── routes.py          # REST API: /upload-document, /inspect-point, /analyze-region, /ask-point
│   ├── core/
│   │   ├── pdf_processor.py   # Render PDF/ảnh, trích xuất text_blocks chuẩn hóa & kiểm tra text layer
│   │   ├── layout_analyzer.py # Bước 2: VLM phát hiện đối tượng & ghép surrounding_context
│   │   ├── visual_grounding.py# Bước 3 & 4: Cắt box/điểm/vùng khoanh chọn & phân tích gắn ngữ cảnh
│   │   ├── vlm_client.py      # Client VLM đa phương thức cho chart/map/image + safe_parse_json
│   │   └── prompts/           # Quản lý tập trung System Prompt & Prompt theo 3 loại đối tượng
│   │       ├── system_analyst.txt
│   │       ├── chart_analysis.txt
│   │       ├── map_analysis.txt
│   │       ├── image_analysis.txt
│   │       ├── layout_detection.txt
│   │       ├── chart_extraction.txt
│   │       └── context_linking.txt
│   ├── schemas/
│   │   └── models.py          # Pydantic schemas (VisualAnalysisResult, ExtremesSummary, ...)
│   └── web/
│       ├── templates/
│       │   └── index.html     # Giao diện Split-Screen 4 khối kết quả + chế độ khoanh vùng + JSON gốc
│       └── static/
│           ├── css/style.css
│           └── js/viewer.js
│
├── experiments/               # Mã nguồn thực nghiệm & đánh giá cho khóa luận
│   ├── benchmark_vlms.py      # Batch benchmark & Ablation (with_context vs image_only), xuất CSV/JSON
│   └── metrics.py             # IoU, Detection F1, Max/Min Relaxed Acc, ROUGE-L, Token F1, Checklist, Judge
│
├── docs/                      # Tài liệu đặc tả kiến trúc & phân loại biểu đồ
│   ├── architecture.md
│   └── chart_taxonomy.md
│
└── scripts/
    └── run_web.bat            # Script khởi chạy nhanh Web Demo trên Windows
```

---

## 3. Hướng dẫn cài đặt và khởi chạy Web Demo

### Bước 1: Clone repository & cài thư viện
```bash
git clone https://github.com/TDVQLong/project_do_an_tot_nghiep.git
cd project_do_an_tot_nghiep
pip install -r requirements.txt
```

### Bước 2: Cấu hình API Key
Sao chép `.env.example` thành `.env` và điền OpenRouter API key của bạn:
```bash
cp .env.example .env
```
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
DEFAULT_VLM_MODEL=google/gemini-3.5-flash-lite
```

### Bước 3: Khởi chạy server
```bash
python -m app.main
```
Mở trình duyệt tại: **http://127.0.0.1:8000**

---

## 4. Hướng dẫn chạy Thực nghiệm (Batch Benchmark & Ablation Study)

```bash
# Chạy thực nghiệm so sánh nhiều VLM theo 3 loại (chart, map, image) & đối chiếu with_context vs image_only
python -m experiments.benchmark_vlms \
  --dataset path/to/eval_dataset.json \
  --models google/gemini-3.5-flash-lite openai/gpt-4o-mini qwen/qwen3.8-flash \
  --output-dir outputs/benchmark

# Bật thêm đánh giá LLM-as-a-Judge
python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.json --use-llm-judge

# Chạy kiểm tra pipeline không gọi API thật (dry-run)
python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.json --dry-run
```

Kết quả được in bảng tổng hợp kèm mức cải thiện `Δ (with_context - image_only)` ra console và xuất vào `outputs/benchmark/` gồm: `summary_table.csv`, `summary_table.json` và `detailed_results.json`.

---

## 5. Tài liệu đặc tả
- Kiến trúc hệ thống: [docs/architecture.md](docs/architecture.md)
- Phân loại các dạng biểu đồ & sơ đồ trong văn bản: [docs/chart_taxonomy.md](docs/chart_taxonomy.md)
