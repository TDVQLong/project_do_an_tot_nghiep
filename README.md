# Interactive Document AI — Trích xuất Thông tin từ Biểu đồ, Bản đồ & Hình ảnh trong Văn bản

Đồ án tốt nghiệp ngành **Khoa học Máy tính (KHMT K22A)** — Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU Thái Nguyên).

- **Sinh viên thực hiện:** Trần Đặng Vương Quốc Long (MSSV: `DTC235200472`)
- **Giảng viên hướng dẫn:** TS. Trần Văn Khánh (Viện Trí tuệ Nhân tạo IAI — ICTU)

---

## 1. Giới thiệu bài toán & Kiến trúc 2 vai trò mô hình

Hệ thống xây dựng một **Trình đọc & Bóc tách Tài liệu Thông minh (Smart Interactive Document AI)** theo **Kiến trúc Phân tầng Lai**, tách bạch rõ **2 vai trò mô hình**:

1. **Model chính của hệ thống (1B–3B tham số, hỗ trợ fine-tune LoRA/QLoRA):** cấu hình qua `PRIMARY_VLM_MODEL` *(mặc định `Qwen/Qwen2.5-VL-3B-Instruct`, hỗ trợ đổi sang `InternVL2_5-2B`, `SmolVLM-2.2B` hoặc gắn `PRIMARY_VLM_LORA_ADAPTER` sau fine-tune)*.
2. **Model đối chứng Benchmark (Reference Upper-bound):** cấu hình riêng qua `BENCHMARK_GEMINI_MODEL` *(mặc định `gemini-2.5-flash`)* — **chỉ sử dụng trong `experiments/`** để so sánh và làm LLM-as-a-Judge, không bao giờ dùng nhầm làm mặc định cho ứng dụng chính.

### Tính năng cốt lõi
- **Full-A4 Document Viewer (Cột trái):** Hiển thị nguyên vẹn các trang PDF/ảnh cuộn liên tục, hỗ trợ ảnh inline & biểu đồ vector trong PDF.
  - **Click Box / Điểm:** Khung viền trong suốt 100% không che hình gốc; bấm Box cho biểu đồ/sơ đồ và chấm điểm sóng radar cho bản đồ/hình ảnh.
  - **Khoanh vùng tự do:** Kéo chuột chọn vùng `region_box` bất kỳ trên trang.
  - **Trích xuất `surrounding_context` nhân quả:** Tự động ghép `Caption` và các đoạn văn bản lân cận chứa từ khóa dẫn chiếu / lý giải nguyên nhân (`causal_or_reference`), kèm tọa độ `box_2d` để hover đối chiếu trực tiếp lên trang tài liệu.
- **Bảng phân tích 4 mục đồng nhất cho `chart` / `map` / `image` (Cột phải):**
  1. **Tổng quan nội dung** (`overview`) + **Chú giải / Thang đo** (`legend_and_scale`)
  2. **Cao nhất / Tốt nhất & Thấp nhất / Kém nhất** (`extremes` — Max/Min) + **Xu hướng / Phân bố không gian** (`trend_or_distribution`)
  3. **Lý giải "Tại sao?"** (`why_explanation`) + hiển thị nguyên văn `surrounding_context` đã dùng để đối chiếu
  4. **Thông tin biểu đồ / bản đồ / hình ảnh mang lại** (`value_added`) + bảng dữ liệu trích xuất Markdown
  - Hỗ trợ nhập **câu hỏi tùy chọn** (nhấn `Enter` để phân tích lại), hỏi đáp mở rộng, và nút bật/tắt **JSON gốc** (parse JSON 4 lớp có fallback chống sập API khi model sinh dư text).
- **Thực nghiệm & Chuẩn bị dữ liệu Fine-tune LoRA/QLoRA (`experiments/`):**
  - [prepare_finetune_data.py](experiments/prepare_finetune_data.py): chuyển đổi dataset mẫu sang JSONL huấn luyện chuẩn `qwen_vl` (`Qwen2.5-VL-3B`) hoặc `sharegpt` (`InternVL2.5-2B` / LLaMA-Factory), chia `train.jsonl`/`val.jsonl` phân tầng theo `chart`/`map`/`image`.
  - [benchmark_vlms.py](experiments/benchmark_vlms.py): so sánh 3 cấu hình (`small_vlm_image_only`, `small_vlm_with_context`, `gemini_flash_benchmark`) trên dataset JSON/JSONL, đo Max/Min Accuracy, Gemini Flash Judge + rule/keyword/overlap fallback, `avg_latency_ms` và xuất báo cáo vào `experiments/results/`.

---

## 2. Cấu trúc thư mục dự án

```text
project_do_an_tot_nghiep/
├── .gitignore                 # Bỏ qua .env, ảnh/PDF và experiments/results/
├── .env.example               # Mẫu cấu hình tách rõ PRIMARY_VLM_MODEL & BENCHMARK_GEMINI_MODEL
├── README.md                  # Tài liệu tổng quan & hướng dẫn sử dụng
├── requirements.txt           # Danh sách thư viện Python
│
├── app/
│   ├── main.py                # Khởi chạy FastAPI server & phục vụ giao diện
│   ├── config.py              # Nạp .env, tách cấu hình model chính (1B-3B/LoRA) và benchmark
│   ├── api/
│   │   └── routes.py          # REST API: /upload-document, /inspect-point, /analyze-region, /ask-point
│   ├── core/
│   │   ├── pdf_processor.py   # Render PDF/ảnh, tách text_blocks 0..1000, hỗ trợ inline/vector graphics
│   │   ├── layout_analyzer.py # Phát hiện vùng trực quan & trích xuất surrounding_context nhân quả
│   │   ├── visual_grounding.py# Xử lý Box/Điểm/Khoanh vùng & trả đầy đủ tọa độ vùng ảnh
│   │   ├── vlm_client.py      # Client tách vai trò primary vs benchmark + safe_parse_json 4 lớp
│   │   └── prompts/           # Prompt đồng nhất schema cho system, chart, map, image, context_linking
│   │       ├── system_analyst.txt
│   │       ├── chart_analysis.txt
│   │       ├── map_analysis.txt
│   │       ├── image_analysis.txt
│   │       ├── context_linking.txt
│   │       ├── layout_detection.txt
│   │       └── chart_extraction.txt
│   ├── schemas/
│   │   └── models.py          # Pydantic schemas (VisualAnalysisResult, ExtremesSummary, ...)
│   └── web/
│       ├── templates/index.html
│       └── static/
│           ├── css/style.css
│           └── js/viewer.js
│
├── experiments/
│   ├── prepare_finetune_data.py # Tạo train.jsonl / val.jsonl (qwen_vl & sharegpt) cho LoRA/QLoRA
│   ├── benchmark_vlms.py        # So sánh 3 cấu hình trên JSON/JSONL & xuất experiments/results/
│   └── metrics.py               # Max/Min RA@5%, ROUGE-L, Token-F1, Keyword/Rule fallback, Gemini Judge
│
├── docs/
│   ├── architecture.md
│   └── chart_taxonomy.md
│
└── scripts/
    └── run_web.bat            # Script khởi chạy nhanh Web Demo trên Windows
```

---

## 3. Cài đặt & Khởi chạy Web Demo

```bash
git clone https://github.com/TDVQLong/project_do_an_tot_nghiep.git
cd project_do_an_tot_nghiep
pip install -r requirements.txt
cp .env.example .env
```

Cấu hình `.env` cho 2 vai trò:
```env
# 1. Model chính của hệ thống (1B-3B + tùy chọn LoRA adapter)
PRIMARY_VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
PRIMARY_VLM_LORA_ADAPTER=
PRIMARY_VLM_API_URL=http://127.0.0.1:8001/v1/chat/completions

# 2. Model đối chứng Benchmark (chỉ dùng trong experiments/)
BENCHMARK_GEMINI_MODEL=gemini-2.5-flash
BENCHMARK_API_URL=https://openrouter.ai/api/v1/chat/completions
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Khởi chạy server web (từ thư mục gốc):
```bash
python -m app.main
```
Mở trình duyệt tại: **http://127.0.0.1:8000** *(hoặc nhấp đúp `scripts/run_web.bat` trên Windows)*.

---

## 4. Chuẩn bị dữ liệu Fine-tune & Chạy Benchmark 3 cấu hình

### Chuẩn bị dữ liệu LoRA / QLoRA (`train.jsonl` & `val.jsonl`)
```bash
# Định dạng Qwen2.5-VL-3B (TRL / Unsloth / MS-Swift)
python -m experiments.prepare_finetune_data \
  --input path/to/raw_dataset.jsonl \
  --output-dir experiments/results/finetune_qwen25vl \
  --format qwen_vl \
  --val-ratio 0.2 \
  --no-context-aug-ratio 0.15

# Định dạng ShareGPT (InternVL2.5-2B / LLaMA-Factory)
python -m experiments.prepare_finetune_data \
  --input path/to/raw_dataset.json \
  --output-dir experiments/results/finetune_internvl \
  --format sharegpt
```

### Đánh giá 3 cấu hình (`Small VLM no-ctx` vs `Small VLM with-ctx` vs `Gemini Flash Benchmark`)
```bash
# Chạy thực nghiệm trên dataset JSON hoặc JSONL -> xuất bảng console + experiments/results/
python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.jsonl

# Chỉ dùng rule/keyword/overlap fallback (không gọi LLM judge)
python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.jsonl --no-judge

# Chạy kiểm thử pipeline offline (không tốn API token)
python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.jsonl --dry-run
```

---

## 5. Tài liệu đặc tả
- Kiến trúc hệ thống: [docs/architecture.md](docs/architecture.md)
- Phân loại các dạng biểu đồ & sơ đồ trong văn bản: [docs/chart_taxonomy.md](docs/chart_taxonomy.md)
