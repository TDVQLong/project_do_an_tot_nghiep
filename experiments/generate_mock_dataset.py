"""Generate a clean synthetic Vietnamese mock dataset for Kaggle QLoRA smoke testing.

Creates 18 high-clarity Pillow-rendered visuals (10 charts, 4 choropleth maps, 4 diagrams/images)
paired with exact ground truth JSON and surrounding Vietnamese context, then runs
`experiments.prepare_finetune_data` to produce `train.jsonl`, `val.jsonl`, and a ready-to-upload
Kaggle dataset archive (`experiments/results/kaggle_mock_dataset.zip`).

IMPORTANT: This synthetic mock dataset is ONLY for verifying the end-to-end Kaggle QLoRA
training/serving pipeline (smoke test). Replace with real annotated data (300-400 samples)
for official thesis benchmarks and final fine-tuning.

Usage:
    python -m experiments.generate_mock_dataset
"""

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from experiments.prepare_finetune_data import prepare_finetune_dataset

DEFAULT_OUTPUT_DIR = Path("experiments/results/kaggle_mock_dataset")
DEFAULT_ZIP_PATH = Path("experiments/results/kaggle_mock_dataset.zip")

IMG_W, IMG_H = 840, 540

_FONT_CANDIDATES_REGULAR = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_CANDIDATES_BOLD = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int] = (30, 41, 59),
) -> None:
    tw, th = _text_size(draw, text, font)
    draw.text((cx - tw / 2, cy - th / 2), text, font=font, fill=fill)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        w, _ = _text_size(draw, candidate, font)
        if w <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _new_canvas(title: str, subtitle: str) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (IMG_W, IMG_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, IMG_W - 10, IMG_H - 10], outline=(203, 213, 225), width=2)
    font_title = _load_font(22, bold=True)
    font_sub = _load_font(14, bold=False)
    _draw_centered_text(draw, IMG_W / 2, 38, title, font_title, (15, 23, 42))
    _draw_centered_text(draw, IMG_W / 2, 66, subtitle, font_sub, (100, 116, 139))
    return img, draw


def render_bar_chart(
    out_path: Path,
    title: str,
    unit: str,
    labels: Sequence[str],
    values: Sequence[float],
    color: Tuple[int, int, int] = (37, 99, 235),
) -> None:
    img, draw = _new_canvas(title, f"Đơn vị: {unit}")
    font_axis = _load_font(14, bold=False)
    font_val = _load_font(15, bold=True)

    left, top, right, bottom = 95, 105, IMG_W - 55, IMG_H - 85
    max_v = max(values) * 1.18 if values else 1.0
    if max_v <= 0:
        max_v = 1.0

    # Grid & Y axis ticks
    for i in range(6):
        y = bottom - (bottom - top) * i / 5.0
        val = max_v * i / 5.0
        draw.line([(left, y), (right, y)], fill=(226, 232, 240), width=1)
        tick_str = f"{val:.1f}" if max_v < 20 else f"{int(round(val))}"
        tw, th = _text_size(draw, tick_str, font_axis)
        draw.text((left - tw - 10, y - th / 2), tick_str, font=font_axis, fill=(71, 85, 105))

    draw.line([(left, top), (left, bottom)], fill=(51, 65, 85), width=2)
    draw.line([(left, bottom), (right, bottom)], fill=(51, 65, 85), width=2)

    n = len(labels)
    slot_w = (right - left) / max(1, n)
    bar_w = min(84, slot_w * 0.56)
    hi_val = max(values)
    lo_val = min(values)

    for idx, (lbl, val) in enumerate(zip(labels, values)):
        cx = left + slot_w * (idx + 0.5)
        bar_h = (val / max_v) * (bottom - top)
        x0, x1 = cx - bar_w / 2, cx + bar_w / 2
        y0, y1 = bottom - bar_h, bottom
        bar_col = (22, 163, 74) if val == hi_val else ((220, 38, 38) if val == lo_val else color)
        draw.rectangle([x0, y0, x1, y1], fill=bar_col, outline=(15, 23, 42), width=1)

        val_text = f"{val:g}"
        _draw_centered_text(draw, cx, y0 - 14, val_text, font_val, (15, 23, 42))
        _draw_centered_text(draw, cx, bottom + 24, lbl, font_axis, (30, 41, 59))

    # Legend note
    _draw_centered_text(
        draw,
        IMG_W / 2,
        IMG_H - 28,
        "Chú thích màu: Xanh lá = Cao nhất | Đỏ = Thấp nhất | Xanh dương = Các mức trung gian",
        _load_font(12),
        (100, 116, 139),
    )
    img.save(out_path, format="PNG")


def render_line_or_area_chart(
    out_path: Path,
    title: str,
    unit: str,
    labels: Sequence[str],
    values: Sequence[float],
    fill_area: bool = False,
    line_color: Tuple[int, int, int] = (14, 116, 144),
) -> None:
    img, draw = _new_canvas(title, f"Đơn vị: {unit}")
    font_axis = _load_font(14)
    font_val = _load_font(15, bold=True)

    left, top, right, bottom = 95, 105, IMG_W - 60, IMG_H - 85
    max_v = max(values) * 1.18 if values else 1.0
    if max_v <= 0:
        max_v = 1.0

    for i in range(6):
        y = bottom - (bottom - top) * i / 5.0
        val = max_v * i / 5.0
        draw.line([(left, y), (right, y)], fill=(226, 232, 240), width=1)
        tick_str = f"{val:.1f}" if max_v < 20 else f"{int(round(val))}"
        tw, th = _text_size(draw, tick_str, font_axis)
        draw.text((left - tw - 10, y - th / 2), tick_str, font=font_axis, fill=(71, 85, 105))

    draw.line([(left, top), (left, bottom)], fill=(51, 65, 85), width=2)
    draw.line([(left, bottom), (right, bottom)], fill=(51, 65, 85), width=2)

    n = len(labels)
    step_x = (right - left - 60) / max(1, n - 1)
    pts: List[Tuple[float, float]] = []
    for idx, val in enumerate(values):
        px = left + 30 + idx * step_x
        py = bottom - (val / max_v) * (bottom - top)
        pts.append((px, py))

    if fill_area and len(pts) >= 2:
        poly = [(pts[0][0], bottom)] + pts + [(pts[-1][0], bottom)]
        draw.polygon(poly, fill=(186, 230, 253))

    if len(pts) >= 2:
        draw.line(pts, fill=line_color, width=4)

    hi_val = max(values)
    lo_val = min(values)
    for (px, py), lbl, val in zip(pts, labels, values):
        dot_col = (22, 163, 74) if val == hi_val else ((220, 38, 38) if val == lo_val else line_color)
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=dot_col, outline=(255, 255, 255), width=2)
        _draw_centered_text(draw, px, py - 18, f"{val:g}", font_val, (15, 23, 42))
        _draw_centered_text(draw, px, bottom + 24, lbl, font_axis, (30, 41, 59))

    img.save(out_path, format="PNG")


def render_pie_chart(
    out_path: Path,
    title: str,
    unit: str,
    labels: Sequence[str],
    values: Sequence[float],
) -> None:
    img, draw = _new_canvas(title, f"Tỷ trọng ({unit})")
    palette = [
        (37, 99, 235),
        (16, 185, 129),
        (245, 158, 11),
        (239, 68, 68),
        (139, 92, 246),
    ]
    cx, cy, radius = 265, 305, 165
    bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
    total = sum(values) or 1.0
    start_angle = -90.0
    font_pct = _load_font(14, bold=True)
    font_leg = _load_font(15, bold=False)

    leg_x, leg_y = 485, 175
    for idx, (lbl, val) in enumerate(zip(labels, values)):
        sweep = 360.0 * (val / total)
        end_angle = start_angle + sweep
        col = palette[idx % len(palette)]
        draw.pieslice(bbox, start=start_angle, end=end_angle, fill=col, outline=(255, 255, 255), width=2)

        mid_rad = math.radians((start_angle + end_angle) / 2.0)
        tx = cx + math.cos(mid_rad) * (radius * 0.62)
        ty = cy + math.sin(mid_rad) * (radius * 0.62)
        _draw_centered_text(draw, tx, ty, f"{val:g}%", font_pct, (255, 255, 255))

        # Legend row
        ry = leg_y + idx * 46
        draw.rectangle([leg_x, ry, leg_x + 22, ry + 22], fill=col, outline=(51, 65, 85), width=1)
        draw.text((leg_x + 32, ry + 1), f"{lbl}: {val:g}%", font=font_leg, fill=(15, 23, 42))
        start_angle = end_angle

    img.save(out_path, format="PNG")


def render_choropleth_map(
    out_path: Path,
    title: str,
    unit: str,
    regions: Sequence[Tuple[str, float]],
) -> None:
    """Render a clean 6-region stylized choropleth map with color legend."""
    img, draw = _new_canvas(title, f"Bản đồ phân bố theo khu vực ({unit})")
    font_reg = _load_font(15, bold=True)
    font_val = _load_font(16, bold=True)
    font_leg = _load_font(13)

    vals = [v for _, v in regions]
    v_min, v_max = min(vals), max(vals)
    span = max(1e-6, v_max - v_min)

    def _color_for(val: float) -> Tuple[int, int, int]:
        t = (val - v_min) / span
        # Light sky -> Deep navy/teal gradient
        r = int(219 - t * 189)
        g = int(234 - t * 145)
        b = int(254 - t * 90)
        return (max(20, r), max(50, g), max(110, b))

    # 3 cols x 2 rows stylized map polygons/tiles
    coords = [
        (75, 115, 315, 265),
        (325, 115, 565, 265),
        (575, 115, 775, 265),
        (75, 275, 315, 425),
        (325, 275, 565, 425),
        (575, 275, 775, 425),
    ]
    for (name, val), (x0, y0, x1, y1) in zip(regions, coords):
        fill = _color_for(val)
        t = (val - v_min) / span
        txt_col = (255, 255, 255) if t >= 0.48 else (15, 23, 42)
        border_col = (22, 163, 74) if val == v_max else ((220, 38, 38) if val == v_min else (71, 85, 105))
        border_w = 4 if val in (v_max, v_min) else 2
        draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=fill, outline=border_col, width=border_w)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        _draw_centered_text(draw, cx, cy - 16, name, font_reg, txt_col)
        _draw_centered_text(draw, cx, cy + 16, f"{val:g} {unit}", font_val, txt_col)

    # Legend bar
    draw.text((75, 452), "Thang màu mức độ (Thấp → Cao):", font=font_leg, fill=(51, 65, 85))
    for i in range(5):
        lx0 = 300 + i * 76
        sample_v = v_min + span * (i / 4.0)
        draw.rectangle([lx0, 448, lx0 + 70, 472], fill=_color_for(sample_v), outline=(100, 116, 139))
        _draw_centered_text(draw, lx0 + 35, 488, f"{sample_v:.0f}", _load_font(12), (51, 65, 85))
    draw.text((75, 502), "Viền xanh lá: Cao nhất | Viền đỏ: Thấp nhất", font=_load_font(12), fill=(100, 116, 139))
    img.save(out_path, format="PNG")


def render_diagram_image(
    out_path: Path,
    title: str,
    subtitle: str,
    steps: Sequence[Tuple[str, str]],
) -> None:
    """Render a clean 4-stage horizontal/2x2 process or architecture diagram."""
    img, draw = _new_canvas(title, subtitle)
    font_head = _load_font(16, bold=True)
    font_body = _load_font(13, bold=False)

    box_colors = [
        ((239, 246, 255), (37, 99, 235)),
        ((236, 253, 245), (5, 150, 105)),
        ((255, 251, 235), (217, 119, 6)),
        ((245, 243, 255), (124, 58, 237)),
    ]
    positions = [
        (65, 125, 380, 275),
        (460, 125, 775, 275),
        (460, 330, 775, 480),
        (65, 330, 380, 480),
    ]
    for idx, ((head, desc), (x0, y0, x1, y1)) in enumerate(zip(steps, positions)):
        bg, border = box_colors[idx % len(box_colors)]
        draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=bg, outline=border, width=3)
        _draw_centered_text(draw, (x0 + x1) / 2, y0 + 28, head, font_head, border)
        lines = _wrap_text(draw, desc, font_body, max_width=(x1 - x0 - 28))
        for li, line in enumerate(lines[:4]):
            _draw_centered_text(draw, (x0 + x1) / 2, y0 + 66 + li * 22, line, font_body, (30, 41, 59))

    # Arrows: 1 -> 2, 2 -> 3, 3 -> 4
    arrow_col = (51, 65, 85)
    # 1 -> 2
    draw.line([(380, 200), (454, 200)], fill=arrow_col, width=4)
    draw.polygon([(460, 200), (446, 192), (446, 208)], fill=arrow_col)
    # 2 -> 3
    draw.line([(618, 275), (618, 324)], fill=arrow_col, width=4)
    draw.polygon([(618, 330), (610, 316), (626, 316)], fill=arrow_col)
    # 3 -> 4
    draw.line([(460, 405), (386, 405)], fill=arrow_col, width=4)
    draw.polygon([(380, 405), (394, 397), (394, 413)], fill=arrow_col)

    img.save(out_path, format="PNG")


def build_mock_specs() -> List[Dict[str, Any]]:
    """Return 18 structured mock specs (10 charts, 4 maps, 4 diagrams/images)."""
    return [
        # --- 10 CHARTS ---
        {
            "id": "mock_chart_01",
            "visual_category": "chart",
            "render": ("bar", "Doanh thu theo quý năm 2025", "tỷ VNĐ", ["Quý 1", "Quý 2", "Quý 3", "Quý 4"], [110, 92, 135, 185]),
            "surrounding_context": (
                "[Caption]: Hình 1. Doanh thu theo quý năm 2025 của doanh nghiệp.\n"
                "[Đoạn lân cận]: Doanh thu Quý 4 đạt đỉnh 185 tỷ VNĐ nhờ chiến dịch khuyến mãi cuối năm và mở thêm 5 chi nhánh mới. "
                "Ngược lại, Quý 2 giảm xuống mức thấp nhất 92 tỷ VNĐ do gián đoạn chuỗi cung ứng linh kiện."
            ),
            "user_query": None,
            "ground_truth": {
                "chart_type": "Bar Chart",
                "legend_and_scale": "Trục hoành: Quý 1 đến Quý 4 năm 2025; Trục tung: Doanh thu (tỷ VNĐ).",
                "overview": "Biểu đồ cột trình bày doanh thu 4 quý năm 2025, dao động từ 92 đến 185 tỷ VNĐ.",
                "extremes": {
                    "highest_or_best": {"target": "Quý 4", "value": "185 tỷ VNĐ", "reason_or_note": "Cao nhất trong năm"},
                    "lowest_or_worst": {"target": "Quý 2", "value": "92 tỷ VNĐ", "reason_or_note": "Thấp nhất trong năm"},
                },
                "trend_and_comparison": "Doanh thu giảm nhẹ từ Quý 1 sang Quý 2 rồi tăng liên tục và đạt đỉnh vào Quý 4 (gấp đôi Quý 2).",
                "why_explanation": "Theo văn bản, Quý 4 đạt đỉnh nhờ chiến dịch khuyến mãi cuối năm và mở thêm 5 chi nhánh mới; Quý 2 thấp nhất do gián đoạn chuỗi cung ứng linh kiện.",
                "value_added": "Biểu đồ trực quan hóa biên độ chênh lệch gấp đôi giữa quý thấp nhất và cao nhất, bổ trợ cho nhận định tăng trưởng cuối năm trong văn bản.",
                "data_table_summary": [
                    {"label": "Quý 1", "value": "110 tỷ VNĐ"},
                    {"label": "Quý 2", "value": "92 tỷ VNĐ"},
                    {"label": "Quý 3", "value": "135 tỷ VNĐ"},
                    {"label": "Quý 4", "value": "185 tỷ VNĐ"},
                ],
                "why_keywords": ["khuyến mãi cuối năm", "5 chi nhánh", "gián đoạn chuỗi cung ứng"],
                "value_added_keywords": ["chênh lệch", "gấp đôi", "Quý 4", "Quý 2"],
            },
        },
        {
            "id": "mock_chart_02",
            "visual_category": "chart",
            "render": ("line", "Tốc độ tăng trưởng GDP giai đoạn 2020-2025", "%", ["2020", "2021", "2022", "2023", "2024", "2025"], [2.9, 2.6, 8.0, 5.1, 7.1, 6.8]),
            "surrounding_context": (
                "[Caption]: Biểu đồ 2. Tăng trưởng GDP Việt Nam 2020-2025.\n"
                "[Đoạn lân cận]: Năm 2021 tăng trưởng chạm đáy 2.6% do ảnh hưởng kéo dài của giãn cách xã hội phòng dịch. "
                "Năm 2022 bật tăng mạnh lên 8.0% nhờ mở cửa kinh tế và phục hồi xuất khẩu."
            ),
            "user_query": None,
            "ground_truth": {
                "chart_type": "Line Chart",
                "legend_and_scale": "Trục hoành: Năm 2020–2025; Trục tung: Tốc độ tăng trưởng GDP (%).",
                "overview": "Biểu đồ đường thể hiện diễn biến tốc độ tăng trưởng GDP giai đoạn 2020–2025.",
                "extremes": {
                    "highest_or_best": {"target": "2022", "value": "8.0%", "reason_or_note": "Mức tăng trưởng cao nhất giai đoạn"},
                    "lowest_or_worst": {"target": "2021", "value": "2.6%", "reason_or_note": "Mức tăng trưởng thấp nhất giai đoạn"},
                },
                "trend_and_comparison": "GDP duy trì thấp năm 2020–2021, bật tăng mạnh năm 2022 rồi ổn định quanh 5.1%–7.1% từ 2023 đến 2025.",
                "why_explanation": "Theo văn bản, năm 2021 thấp nhất do ảnh hưởng giãn cách xã hội phòng dịch; năm 2022 cao nhất nhờ mở cửa kinh tế và phục hồi xuất khẩu.",
                "value_added": "Thể hiện rõ nhịp phục hồi chữ V mạnh mẽ sau đại dịch giúp người đọc nắm nhanh biến động 6 năm.",
                "data_table_summary": [
                    {"label": "2020", "value": "2.9%"},
                    {"label": "2021", "value": "2.6%"},
                    {"label": "2022", "value": "8.0%"},
                    {"label": "2023", "value": "5.1%"},
                    {"label": "2024", "value": "7.1%"},
                    {"label": "2025", "value": "6.8%"},
                ],
                "why_keywords": ["giãn cách xã hội", "mở cửa kinh tế", "phục hồi xuất khẩu"],
                "value_added_keywords": ["phục hồi", "biến động", "2022", "2021"],
            },
        },
        {
            "id": "mock_chart_03",
            "visual_category": "chart",
            "render": ("pie", "Cơ cấu kim ngạch xuất khẩu theo nhóm hàng", "%", ["Điện tử", "Dệt may", "Máy móc", "Nông sản", "Thủy sản"], [38, 22, 19, 12, 9]),
            "surrounding_context": (
                "[Caption]: Hình 3. Tỷ trọng xuất khẩu theo nhóm hàng chủ lực.\n"
                "[Đoạn lân cận]: Nhóm Điện tử chiếm tỷ trọng lớn nhất (38%) nhờ thu hút mạnh dòng vốn FDI công nghệ cao. "
                "Thủy sản chỉ đạt 9% do đơn hàng từ thị trường châu Âu suy giảm."
            ),
            "user_query": None,
            "ground_truth": {
                "chart_type": "Pie Chart",
                "legend_and_scale": "Biểu đồ tròn phân chia 100% kim ngạch xuất khẩu thành 5 nhóm hàng kèm chú giải màu bên phải.",
                "overview": "Biểu đồ tròn mô tả tỷ trọng đóng góp của 5 nhóm hàng vào tổng kim ngạch xuất khẩu.",
                "extremes": {
                    "highest_or_best": {"target": "Điện tử", "value": "38%", "reason_or_note": "Chiếm tỷ trọng lớn nhất"},
                    "lowest_or_worst": {"target": "Thủy sản", "value": "9%", "reason_or_note": "Chiếm tỷ trọng nhỏ nhất"},
                },
                "trend_and_comparison": "Ba nhóm công nghiệp (Điện tử, Dệt may, Máy móc) chiếm tới 79% tổng kim ngạch, vượt trội so với Nông sản và Thủy sản (21%).",
                "why_explanation": "Văn bản nêu rõ Điện tử dẫn đầu nhờ thu hút vốn FDI công nghệ cao, còn Thủy sản thấp nhất do đơn hàng châu Âu suy giảm.",
                "value_added": "Cho thấy cấu trúc xuất khẩu nghiêng hẳn về nhóm công nghiệp chế biến, giúp định lượng rõ mức độ phụ thuộc vào Điện tử.",
                "data_table_summary": [
                    {"label": "Điện tử", "value": "38%"},
                    {"label": "Dệt may", "value": "22%"},
                    {"label": "Máy móc", "value": "19%"},
                    {"label": "Nông sản", "value": "12%"},
                    {"label": "Thủy sản", "value": "9%"},
                ],
                "why_keywords": ["FDI công nghệ cao", "đơn hàng", "châu Âu suy giảm"],
                "value_added_keywords": ["cấu trúc", "tỷ trọng", "Điện tử", "79%"],
            },
        },
        {
            "id": "mock_chart_04",
            "visual_category": "chart",
            "render": ("bar", "Điểm trung bình học kỳ các lớp KHMT", "điểm (thang 10)", ["K22A", "K22B", "K22C", "K22D", "K22E"], [8.4, 7.6, 7.1, 7.9, 6.8]),
            "surrounding_context": (
                "[Caption]: Hình 4. Kết quả điểm trung bình học kỳ I của 5 lớp ngành Khoa học Máy tính.\n"
                "[Đoạn lân cận]: Bảng tổng hợp số liệu được phòng Đào tạo công bố vào cuối học kỳ để làm cơ sở xét học bổng."
            ),
            "user_query": None,
            "ground_truth": {
                "chart_type": "Bar Chart",
                "legend_and_scale": "Trục hoành: 5 lớp K22A–K22E; Trục tung: Điểm trung bình thang 10.",
                "overview": "Biểu đồ cột so sánh điểm trung bình học kỳ I của 5 lớp KHMT khóa K22.",
                "extremes": {
                    "highest_or_best": {"target": "K22A", "value": "8.4", "reason_or_note": "Điểm trung bình cao nhất"},
                    "lowest_or_worst": {"target": "K22E", "value": "6.8", "reason_or_note": "Điểm trung bình thấp nhất"},
                },
                "trend_and_comparison": "Lớp K22A dẫn đầu với 8.4 điểm, cao hơn 1.6 điểm so với lớp thấp nhất K22E (6.8 điểm); các lớp còn lại từ 7.1 đến 7.9.",
                "why_explanation": "Văn bản không đề cập trực tiếp nguyên nhân dẫn đến sự chênh lệch điểm giữa các lớp; chỉ nêu mục đích công bố số liệu để xét học bổng.",
                "value_added": "Giúp nhanh chóng xếp hạng kết quả học tập giữa các lớp và xác định khoảng cách điểm giữa lớp cao nhất và thấp nhất.",
                "data_table_summary": [
                    {"label": "K22A", "value": "8.4"},
                    {"label": "K22B", "value": "7.6"},
                    {"label": "K22C", "value": "7.1"},
                    {"label": "K22D", "value": "7.9"},
                    {"label": "K22E", "value": "6.8"},
                ],
                "why_keywords": ["không đề cập", "không nêu"],
                "value_added_keywords": ["xếp hạng", "chênh lệch", "K22A", "K22E"],
            },
        },
        {
            "id": "mock_chart_05",
            "visual_category": "chart",
            "render": ("area", "Lượt nộp hồ sơ dịch vụ công trực tuyến năm 2025", "nghìn lượt", ["Quý 1", "Quý 2", "Quý 3", "Quý 4"], [42, 68, 95, 148]),
            "surrounding_context": (
                "[Caption]: Hình 5. Số lượt hồ sơ dịch vụ công trực tuyến theo quý.\n"
                "[Đoạn lân cận]: Từ Quý 3 sang Quý 4, lượng hồ sơ tăng vọt lên 148 nghìn lượt nhờ hoàn tất tích hợp đăng nhập một lần bằng VNeID mức 2 và chiến dịch hướng dẫn người dân tại xã phường."
            ),
            "user_query": "Vì sao Quý 4 tăng mạnh nhất?",
            "ground_truth": {
                "chart_type": "Area Chart",
                "legend_and_scale": "Trục hoành: Quý 1–4 năm 2025; Trục tung: Số lượt hồ sơ (nghìn lượt).",
                "overview": "Biểu đồ miền cho thấy số lượt nộp hồ sơ dịch vụ công trực tuyến tăng liên tục qua 4 quý năm 2025.",
                "extremes": {
                    "highest_or_best": {"target": "Quý 4", "value": "148 nghìn lượt", "reason_or_note": "Cao nhất cả năm"},
                    "lowest_or_worst": {"target": "Quý 1", "value": "42 nghìn lượt", "reason_or_note": "Thấp nhất cả năm"},
                },
                "trend_and_comparison": "Số lượt tăng đều qua từng quý và tăng gấp 3.5 lần từ Quý 1 (42 nghìn) lên Quý 4 (148 nghìn).",
                "why_explanation": "Theo văn bản, Quý 4 tăng mạnh nhất nhờ hoàn tất tích hợp đăng nhập một lần bằng VNeID mức 2 và chiến dịch hướng dẫn người dân tại xã phường.",
                "value_added": "Minh họa rõ đà tăng trưởng tích lũy mạnh mẽ của quá trình chuyển đổi số dịch vụ công trong năm.",
                "data_table_summary": [
                    {"label": "Quý 1", "value": "42 nghìn lượt"},
                    {"label": "Quý 2", "value": "68 nghìn lượt"},
                    {"label": "Quý 3", "value": "95 nghìn lượt"},
                    {"label": "Quý 4", "value": "148 nghìn lượt"},
                ],
                "user_query_answer": "Quý 4 tăng mạnh nhất lên 148 nghìn lượt nhờ hoàn tất tích hợp đăng nhập VNeID mức 2 và chiến dịch hướng dẫn người dân tại xã phường.",
                "why_keywords": ["VNeID mức 2", "hướng dẫn người dân", "đăng nhập một lần"],
                "value_added_keywords": ["tăng trưởng", "3.5 lần", "Quý 4"],
            },
        },
        {
            "id": "mock_chart_06",
            "visual_category": "chart",
            "render": ("bar", "Chi phí điện năng tháng 6 theo tòa nhà", "triệu VNĐ", ["Tòa A", "Tòa B", "Tòa C", "Tòa D", "Tòa E"], [36, 44, 64, 31, 18]),
            "surrounding_context": (
                "[Caption]: Hình 6. Chi phí điện năng tháng 6 của 5 tòa nhà trong khuôn viên.\n"
                "[Đoạn lân cận]: Tòa C tiêu thụ điện cao nhất (64 triệu VNĐ) do vận hành trung tâm dữ liệu và phòng máy chủ 24/7. "
                "Tòa E tiết kiệm nhất (18 triệu VNĐ) nhờ đã lắp đặt hệ thống điện mặt trời áp mái."
            ),
            "user_query": None,
            "ground_truth": {
                "chart_type": "Bar Chart",
                "legend_and_scale": "Trục hoành: 5 tòa nhà A–E; Trục tung: Chi phí điện năng (triệu VNĐ).",
                "overview": "Biểu đồ cột so sánh chi phí tiêu thụ điện tháng 6 của 5 tòa nhà.",
                "extremes": {
                    "highest_or_best": {"target": "Tòa C", "value": "64 triệu VNĐ", "reason_or_note": "Chi phí điện cao nhất"},
                    "lowest_or_worst": {"target": "Tòa E", "value": "18 triệu VNĐ", "reason_or_note": "Chi phí điện thấp nhất"},
                },
                "trend_and_comparison": "Tòa C tiêu thụ cao gấp 3.5 lần Tòa E; các tòa A, B, D nằm ở mức trung bình 31–44 triệu VNĐ.",
                "why_explanation": "Theo văn bản, Tòa C cao nhất do vận hành trung tâm dữ liệu 24/7; Tòa E thấp nhất nhờ lắp đặt điện mặt trời áp mái.",
                "value_added": "Làm nổi bật điểm tiêu thụ năng lượng trọng tâm và chứng minh hiệu quả tiết kiệm của điện mặt trời áp mái.",
                "data_table_summary": [
                    {"label": "Tòa A", "value": "36 triệu VNĐ"},
                    {"label": "Tòa B", "value": "44 triệu VNĐ"},
                    {"label": "Tòa C", "value": "64 triệu VNĐ"},
                    {"label": "Tòa D", "value": "31 triệu VNĐ"},
                    {"label": "Tòa E", "value": "18 triệu VNĐ"},
                ],
                "why_keywords": ["trung tâm dữ liệu", "24/7", "điện mặt trời áp mái"],
                "value_added_keywords": ["tiết kiệm", "Tòa C", "Tòa E"],
            },
        },
        {
            "id": "mock_chart_07",
            "visual_category": "chart",
            "render": ("line", "Tỷ lệ lỗi API hệ thống 6 tháng đầu năm", "%", ["T1", "T2", "T3", "T4", "T5", "T6"], [4.8, 3.9, 3.1, 2.0, 1.1, 0.6]),
            "surrounding_context": (
                "[Caption]: Biểu đồ 7. Tỷ lệ lỗi HTTP 5xx từ tháng 1 đến tháng 6.\n"
                "[Đoạn lân cận]: Tháng 1 ghi nhận tỷ lệ lỗi cao nhất 4.8% vì hệ thống chưa tối ưu bộ nhớ đệm. "
                "Sau khi triển khai cân bằng tải và tự động thử lại, tỷ lệ lỗi giảm dần xuống còn 0.6% vào tháng 6."
            ),
            "user_query": None,
            "ground_truth": {
                "chart_type": "Line Chart",
                "legend_and_scale": "Trục hoành: Tháng 1–6; Trục tung: Tỷ lệ lỗi API (%).",
                "overview": "Biểu đồ đường theo dõi tỷ lệ lỗi API hệ thống giảm liên tục từ Tháng 1 đến Tháng 6.",
                "extremes": {
                    "highest_or_best": {"target": "T1", "value": "4.8%", "reason_or_note": "Tỷ lệ lỗi cao nhất"},
                    "lowest_or_worst": {"target": "T6", "value": "0.6%", "reason_or_note": "Tỷ lệ lỗi thấp nhất (tốt nhất)"},
                },
                "trend_and_comparison": "Tỷ lệ lỗi giảm đều qua cả 6 tháng, từ 4.8% xuống 0.6% (giảm 8 lần).",
                "why_explanation": "Theo văn bản, Tháng 1 lỗi cao do chưa tối ưu bộ nhớ đệm; Tháng 6 giảm mạnh nhờ triển khai cân bằng tải và tự động thử lại.",
                "value_added": "Chứng minh trực quan hiệu quả cải thiện độ ổn định hệ thống qua từng tháng tối ưu kỹ thuật.",
                "data_table_summary": [
                    {"label": "T1", "value": "4.8%"},
                    {"label": "T2", "value": "3.9%"},
                    {"label": "T3", "value": "3.1%"},
                    {"label": "T4", "value": "2.0%"},
                    {"label": "T5", "value": "1.1%"},
                    {"label": "T6", "value": "0.6%"},
                ],
                "why_keywords": ["bộ nhớ đệm", "cân bằng tải", "tự động thử lại"],
                "value_added_keywords": ["ổn định", "giảm đều", "8 lần"],
            },
        },
        {
            "id": "mock_chart_08",
            "visual_category": "chart",
            "render": ("pie", "Cơ cấu nguồn thu ngân sách tỉnh năm 2025", "%", ["Thu nội địa", "Xuất nhập khẩu", "Thu đất đai", "Khác"], [52, 26, 15, 7]),
            "surrounding_context": (
                "[Caption]: Hình 8. Cơ cấu thu ngân sách địa phương năm 2025.\n"
                "[Đoạn lân cận]: Thu nội địa đóng vai trò trụ cột (52%) nhờ hoạt động sản xuất công nghiệp ổn định; nguồn thu khác chỉ chiếm 7%."
            ),
            "user_query": "Nguồn thu nào chiếm tỷ trọng lớn nhất và nhỏ nhất?",
            "ground_truth": {
                "chart_type": "Pie Chart",
                "legend_and_scale": "Biểu đồ tròn gồm 4 nhóm nguồn thu với tổng tỷ trọng 100%.",
                "overview": "Biểu đồ tròn phản ánh tỷ trọng 4 nguồn thu chính trong ngân sách tỉnh năm 2025.",
                "extremes": {
                    "highest_or_best": {"target": "Thu nội địa", "value": "52%", "reason_or_note": "Chiếm hơn một nửa tổng thu"},
                    "lowest_or_worst": {"target": "Khác", "value": "7%", "reason_or_note": "Tỷ trọng nhỏ nhất"},
                },
                "trend_and_comparison": "Thu nội địa (52%) lớn gấp đôi Xuất nhập khẩu (26%) và lớn hơn tổng 3 nguồn còn lại cộng lại (48%).",
                "why_explanation": "Theo văn bản, Thu nội địa đạt tỷ trọng cao nhất nhờ hoạt động sản xuất công nghiệp trên địa bàn ổn định.",
                "value_added": "Giúp đánh giá tính bền vững của ngân sách khi hơn 50% nguồn thu đến từ nội địa thay vì phụ thuộc vào đất đai.",
                "data_table_summary": [
                    {"label": "Thu nội địa", "value": "52%"},
                    {"label": "Xuất nhập khẩu", "value": "26%"},
                    {"label": "Thu đất đai", "value": "15%"},
                    {"label": "Khác", "value": "7%"},
                ],
                "user_query_answer": "Nguồn thu lớn nhất là Thu nội địa (52%) và nhỏ nhất là nhóm Khác (7%).",
                "why_keywords": ["sản xuất công nghiệp", "ổn định"],
                "value_added_keywords": ["bền vững", "nội địa", "52%"],
            },
        },
        {
            "id": "mock_chart_09",
            "visual_category": "chart",
            "render": ("bar", "Số sinh viên đăng ký 4 chuyên ngành CNTT", "sinh viên", ["Trí tuệ NT", "Kỹ thuật PM", "An toàn TT", "Mạng MT"], [320, 260, 175, 115]),
            "surrounding_context": (
                "[Caption]: Hình 9. Thống kê nguyện vọng chuyên ngành khóa mới.\n"
                "[Đoạn lân cận]: Trí tuệ nhân tạo thu hút đông nhất (320 sinh viên) do nhu cầu tuyển dụng AI và khoa học dữ liệu tăng cao; "
                "Mạng máy tính thấp nhất (115 sinh viên) vì xu hướng dịch chuyển sang hạ tầng đám mây."
            ),
            "user_query": None,
            "ground_truth": {
                "chart_type": "Bar Chart",
                "legend_and_scale": "Trục hoành: 4 chuyên ngành CNTT; Trục tung: Số lượng sinh viên đăng ký.",
                "overview": "Biểu đồ cột thống kê số sinh viên đăng ký vào 4 chuyên ngành thuộc khối CNTT.",
                "extremes": {
                    "highest_or_best": {"target": "Trí tuệ NT", "value": "320 sinh viên", "reason_or_note": "Đông sinh viên nhất"},
                    "lowest_or_worst": {"target": "Mạng MT", "value": "115 sinh viên", "reason_or_note": "Ít sinh viên nhất"},
                },
                "trend_and_comparison": "Số đăng ký giảm dần từ Trí tuệ nhân tạo (320) xuống Kỹ thuật phần mềm (260), An toàn thông tin (175) và Mạng máy tính (115).",
                "why_explanation": "Theo văn bản, Trí tuệ nhân tạo đông nhất do nhu cầu tuyển dụng AI tăng cao; Mạng máy tính thấp nhất do xu hướng chuyển dịch sang đám mây.",
                "value_added": "Hỗ trợ nhà trường phân bổ giảng viên và phòng thực hành sát với nhu cầu thực tế từng chuyên ngành.",
                "data_table_summary": [
                    {"label": "Trí tuệ NT", "value": "320"},
                    {"label": "Kỹ thuật PM", "value": "260"},
                    {"label": "An toàn TT", "value": "175"},
                    {"label": "Mạng MT", "value": "115"},
                ],
                "why_keywords": ["tuyển dụng AI", "khoa học dữ liệu", "đám mây"],
                "value_added_keywords": ["phân bổ", "nhu cầu", "Trí tuệ NT"],
            },
        },
        {
            "id": "mock_chart_10",
            "visual_category": "chart",
            "render": ("line", "Độ trễ suy luận trung bình theo cỡ mô hình VLM", "ms", ["1B", "2B", "3B", "7B", "Cloud"], [420, 680, 950, 2150, 2800]),
            "surrounding_context": "",
            "user_query": None,
            "ground_truth": {
                "chart_type": "Line Chart",
                "legend_and_scale": "Trục hoành: Cỡ mô hình VLM (1B, 2B, 3B, 7B, Cloud); Trục tung: Độ trễ suy luận trung bình (ms).",
                "overview": "Biểu đồ đường so sánh độ trễ suy luận trung bình giữa các cỡ mô hình VLM từ 1B đến Cloud.",
                "extremes": {
                    "highest_or_best": {"target": "Cloud", "value": "2800 ms", "reason_or_note": "Độ trễ cao nhất (chậm nhất)"},
                    "lowest_or_worst": {"target": "1B", "value": "420 ms", "reason_or_note": "Độ trễ thấp nhất (nhanh nhất)"},
                },
                "trend_and_comparison": "Độ trễ tăng mạnh theo kích thước mô hình: nhóm 1B–3B dưới 1000 ms, trong khi 7B (2150 ms) và Cloud (2800 ms) chậm hơn rõ rệt.",
                "why_explanation": "Văn bản không đề cập trực tiếp nguyên nhân; chỉ ghi nhận xu hướng và số liệu quan sát được trên hình ảnh.",
                "value_added": "Cho thấy lợi thế tốc độ phản hồi rõ rệt của nhóm mô hình nhỏ 1B–3B khi triển khai tương tác thời gian thực.",
                "data_table_summary": [
                    {"label": "1B", "value": "420 ms"},
                    {"label": "2B", "value": "680 ms"},
                    {"label": "3B", "value": "950 ms"},
                    {"label": "7B", "value": "2150 ms"},
                    {"label": "Cloud", "value": "2800 ms"},
                ],
                "why_keywords": ["không đề cập"],
                "value_added_keywords": ["tốc độ", "1B", "3B", "thời gian thực"],
            },
        },
        # --- 4 MAPS ---
        {
            "id": "mock_map_01",
            "visual_category": "map",
            "render": (
                "map",
                "Mật độ trạm phát sóng 5G theo 6 vùng kinh tế",
                "trạm",
                [
                    ("ĐB Sông Hồng", 78),
                    ("Trung du MNBB", 28),
                    ("Bắc Trung Bộ", 45),
                    ("Tây Nguyên", 18),
                    ("Đông Nam Bộ", 92),
                    ("ĐB Sông Cửu Long", 54),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Bản đồ 1. Phân bố mật độ trạm phát sóng 5G trên 100 km² theo 6 vùng kinh tế.\n"
                "[Đoạn lân cận]: Đông Nam Bộ dẫn đầu với 92 trạm nhờ tập trung các khu công nghiệp lớn và đô thị hóa cao quanh TP.HCM. "
                "Tây Nguyên có mật độ thấp nhất (18 trạm) do địa hình đồi núi phức tạp và dân cư phân tán."
            ),
            "user_query": None,
            "ground_truth": {
                "map_type": "Choropleth Map",
                "legend_and_scale": "Thang màu xanh từ nhạt đến đậm biểu thị mật độ trạm 5G (18 đến 92 trạm); viền xanh lá là cao nhất, viền đỏ là thấp nhất.",
                "overview": "Bản đồ thể hiện sự phân bố mật độ trạm phát sóng 5G giữa 6 vùng kinh tế.",
                "extremes": {
                    "highest_or_best": {"target": "Đông Nam Bộ", "value": "92 trạm", "reason_or_note": "Mật độ cao nhất cả nước"},
                    "lowest_or_worst": {"target": "Tây Nguyên", "value": "18 trạm", "reason_or_note": "Mật độ thấp nhất cả nước"},
                },
                "spatial_distribution": "Mật độ cao tập trung ở hai vùng đô thị - công nghiệp lớn là Đông Nam Bộ (92) và ĐB Sông Hồng (78), thấp nhất ở khu vực miền núi Tây Nguyên (18) và Trung du MNBB (28).",
                "why_explanation": "Theo văn bản, Đông Nam Bộ cao nhất nhờ tập trung khu công nghiệp và đô thị hóa cao quanh TP.HCM; Tây Nguyên thấp nhất do địa hình đồi núi và dân cư phân tán.",
                "value_added": "Trực quan hóa khoảng cách hạ tầng viễn thông giữa vùng đồng bằng đô thị và vùng miền núi để hoạch định đầu tư phủ sóng.",
                "regions_summary": [
                    {"region": "Đông Nam Bộ", "value": "92 trạm"},
                    {"region": "ĐB Sông Hồng", "value": "78 trạm"},
                    {"region": "ĐB Sông Cửu Long", "value": "54 trạm"},
                    {"region": "Bắc Trung Bộ", "value": "45 trạm"},
                    {"region": "Trung du MNBB", "value": "28 trạm"},
                    {"region": "Tây Nguyên", "value": "18 trạm"},
                ],
                "why_keywords": ["khu công nghiệp", "đô thị hóa", "địa hình đồi núi", "dân cư phân tán"],
                "value_added_keywords": ["hạ tầng", "khoảng cách", "Đông Nam Bộ", "Tây Nguyên"],
            },
        },
        {
            "id": "mock_map_02",
            "visual_category": "map",
            "render": (
                "map",
                "Tỷ lệ số hóa hồ sơ hành chính theo khu vực",
                "%",
                [
                    ("Khu vực Bắc", 84),
                    ("Khu vực Đông Bắc", 62),
                    ("Khu vực Trung", 71),
                    ("Khu vực Tây", 53),
                    ("Khu vực Nam", 89),
                    ("Khu vực Hải đảo", 46),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Bản đồ 2. Tỷ lệ số hóa hồ sơ hành chính năm 2025.\n"
                "[Đoạn lân cận]: Khu vực Nam đạt tỷ lệ cao nhất 89% nhờ hoàn thiện đồng bộ hệ thống một cửa điện tử cấp xã. "
                "Khu vực Hải đảo thấp nhất (46%) do đường truyền kết nối còn hạn chế."
            ),
            "user_query": "Khu vực nào có tỷ lệ số hóa thấp nhất và vì sao?",
            "ground_truth": {
                "map_type": "Choropleth Map",
                "legend_and_scale": "Thang màu xanh biểu thị tỷ lệ số hóa hồ sơ (%) từ 46% đến 89%.",
                "overview": "Bản đồ phân bố tỷ lệ số hóa hồ sơ hành chính trên 6 khu vực địa lý.",
                "extremes": {
                    "highest_or_best": {"target": "Khu vực Nam", "value": "89%", "reason_or_note": "Tỷ lệ số hóa cao nhất"},
                    "lowest_or_worst": {"target": "Khu vực Hải đảo", "value": "46%", "reason_or_note": "Tỷ lệ số hóa thấp nhất"},
                },
                "spatial_distribution": "Tỷ lệ cao tập trung ở Khu vực Nam (89%) và Bắc (84%), giảm dần về phía Tây (53%) và thấp nhất ở Hải đảo (46%).",
                "why_explanation": "Theo văn bản, Khu vực Nam cao nhất nhờ đồng bộ hệ thống một cửa điện tử cấp xã; Khu vực Hải đảo thấp nhất do đường truyền kết nối còn hạn chế.",
                "value_added": "Giúp cơ quan quản lý xác định ngay khu vực cần ưu tiên hỗ trợ hạ tầng đường truyền và chuyển đổi số.",
                "regions_summary": [
                    {"region": "Khu vực Nam", "value": "89%"},
                    {"region": "Khu vực Bắc", "value": "84%"},
                    {"region": "Khu vực Trung", "value": "71%"},
                    {"region": "Khu vực Đông Bắc", "value": "62%"},
                    {"region": "Khu vực Tây", "value": "53%"},
                    {"region": "Khu vực Hải đảo", "value": "46%"},
                ],
                "user_query_answer": "Khu vực Hải đảo có tỷ lệ số hóa thấp nhất (46%) do đường truyền kết nối còn hạn chế.",
                "why_keywords": ["một cửa điện tử", "đường truyền", "hạn chế"],
                "value_added_keywords": ["ưu tiên", "Hải đảo", "chuyển đổi số"],
            },
        },
        {
            "id": "mock_map_03",
            "visual_category": "map",
            "render": (
                "map",
                "Lượng mưa trung bình tháng 10 theo tiểu vùng",
                "mm",
                [
                    ("Tây Bắc", 95),
                    ("Đông Bắc", 160),
                    ("Đồng bằng Bắc", 185),
                    ("Bắc Trung Bộ", 420),
                    ("Nam Trung Bộ", 340),
                    ("Nam Bộ", 265),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Bản đồ 3. Phân bố lượng mưa trung bình tháng 10.\n"
                "[Đoạn lân cận]: Bắc Trung Bộ có lượng mưa cực đại 420 mm do chịu tác động đồng thời của bão và không khí lạnh tăng cường, "
                "trong khi Tây Bắc khô ráo nhất (95 mm) do nằm khuất gió ẩm biển Đông."
            ),
            "user_query": None,
            "ground_truth": {
                "map_type": "Choropleth Map",
                "legend_and_scale": "Thang màu từ xanh nhạt (95 mm) đến xanh đậm (420 mm) biểu thị lượng mưa trung bình tháng 10.",
                "overview": "Bản đồ khí tượng thể hiện lượng mưa trung bình tháng 10 tại 6 tiểu vùng khí hậu.",
                "extremes": {
                    "highest_or_best": {"target": "Bắc Trung Bộ", "value": "420 mm", "reason_or_note": "Lượng mưa cao nhất"},
                    "lowest_or_worst": {"target": "Tây Bắc", "value": "95 mm", "reason_or_note": "Lượng mưa thấp nhất"},
                },
                "spatial_distribution": "Mưa tập trung rất lớn ở dải ven biển miền Trung (Bắc Trung Bộ 420 mm, Nam Trung Bộ 340 mm), giảm mạnh khi đi lên phía Tây Bắc (95 mm).",
                "why_explanation": "Theo văn bản, Bắc Trung Bộ mưa lớn nhất do tác động đồng thời của bão và không khí lạnh tăng cường; Tây Bắc thấp nhất vì nằm khuất gió ẩm biển Đông.",
                "value_added": "Cảnh báo rõ vùng trọng điểm mưa lũ miền Trung so với các tiểu vùng khác trong cùng thời điểm tháng 10.",
                "regions_summary": [
                    {"region": "Bắc Trung Bộ", "value": "420 mm"},
                    {"region": "Nam Trung Bộ", "value": "340 mm"},
                    {"region": "Nam Bộ", "value": "265 mm"},
                    {"region": "Đồng bằng Bắc", "value": "185 mm"},
                    {"region": "Đông Bắc", "value": "160 mm"},
                    {"region": "Tây Bắc", "value": "95 mm"},
                ],
                "why_keywords": ["bão", "không khí lạnh", "khuất gió ẩm"],
                "value_added_keywords": ["mưa lũ", "Bắc Trung Bộ", "Tây Bắc"],
            },
        },
        {
            "id": "mock_map_04",
            "visual_category": "map",
            "render": (
                "map",
                "Chỉ số chất lượng không khí AQI theo 6 quận",
                "AQI",
                [
                    ("Quận 1", 112),
                    ("Quận 2", 86),
                    ("Quận 3", 148),
                    ("Quận 4", 95),
                    ("Quận 5", 132),
                    ("Quận 6", 64),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Bản đồ 4. Số liệu quan trắc chỉ số AQI trung bình ngày tại 6 quận nội thành."
            ),
            "user_query": None,
            "ground_truth": {
                "map_type": "Choropleth Map",
                "legend_and_scale": "Thang màu xanh thể hiện chỉ số AQI từ 64 đến 148 giữa 6 quận.",
                "overview": "Bản đồ thể hiện mức độ chỉ số chất lượng không khí AQI trung bình ngày tại 6 quận.",
                "extremes": {
                    "highest_or_best": {"target": "Quận 3", "value": "148 AQI", "reason_or_note": "Chỉ số AQI cao nhất (ô nhiễm nhất)"},
                    "lowest_or_worst": {"target": "Quận 6", "value": "64 AQI", "reason_or_note": "Chỉ số AQI thấp nhất (không khí sạch nhất)"},
                },
                "spatial_distribution": "Chỉ số AQI cao tập trung ở Quận 3 (148) và Quận 5 (132), trong khi Quận 6 (64) và Quận 2 (86) ở mức thấp hơn rõ rệt.",
                "why_explanation": "Văn bản không đề cập trực tiếp nguyên nhân dẫn đến chênh lệch chỉ số AQI giữa các quận.",
                "value_added": "Giúp người dân nhận biết ngay khu vực có chất lượng không khí kém nhất (Quận 3) và tốt nhất (Quận 6).",
                "regions_summary": [
                    {"region": "Quận 3", "value": "148 AQI"},
                    {"region": "Quận 5", "value": "132 AQI"},
                    {"region": "Quận 1", "value": "112 AQI"},
                    {"region": "Quận 4", "value": "95 AQI"},
                    {"region": "Quận 2", "value": "86 AQI"},
                    {"region": "Quận 6", "value": "64 AQI"},
                ],
                "why_keywords": ["không đề cập"],
                "value_added_keywords": ["chất lượng không khí", "Quận 3", "Quận 6"],
            },
        },
        # --- 4 IMAGES / DIAGRAMS ---
        {
            "id": "mock_image_01",
            "visual_category": "image",
            "render": (
                "diagram",
                "Quy trình nộp hồ sơ dịch vụ công trực tuyến",
                "Sơ đồ 4 bước thực hiện qua tài khoản định danh điện tử VNeID",
                [
                    ("Bước 1: Đăng nhập VNeID", "Truy cập Cổng Dịch vụ công Quốc gia và xác thực bằng VNeID mức 2."),
                    ("Bước 2: Chọn thủ tục", "Tìm kiếm dịch vụ công cần làm và điền thông tin biểu mẫu điện tử."),
                    ("Bước 3: Đính kèm hồ sơ", "Tải lên bản scan giấy tờ liên quan và ký số xác nhận nộp."),
                    ("Bước 4: Nhận kết quả", "Theo dõi tiến độ xử lý trực tuyến và nhận bản điện tử hoặc bưu chính."),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Hình 10. Sơ đồ quy trình 4 bước nộp hồ sơ dịch vụ công trực tuyến.\n"
                "[Đoạn lân cận]: Nhờ chuẩn hóa quy trình 4 bước và xác thực tự động bằng VNeID, người dân giảm thời gian đi lại và hạn chế sai sót giấy tờ."
            ),
            "user_query": None,
            "ground_truth": {
                "overview": "Sơ đồ luồng 4 bước hướng dẫn người dân nộp hồ sơ dịch vụ công trực tuyến từ đăng nhập VNeID đến nhận kết quả.",
                "key_details": [
                    "Bước 1: Đăng nhập Cổng Dịch vụ công Quốc gia bằng VNeID mức 2.",
                    "Bước 2: Tìm kiếm thủ tục và điền biểu mẫu điện tử.",
                    "Bước 3: Đính kèm bản scan giấy tờ và ký số nộp hồ sơ.",
                    "Bước 4: Theo dõi tiến độ và nhận kết quả điện tử hoặc qua bưu chính.",
                ],
                "information_conveyed": "Trình tự thao tác đầy đủ gồm 4 giai đoạn khép kín giúp người dân thực hiện thủ tục hành chính trực tuyến.",
                "value_added": "Tóm tắt quy trình hành chính dài dòng thành 4 bước trực quan dễ nhớ, giúp người đọc thực hiện đúng thứ tự và tránh bỏ sót bước.",
                "why_explanation": "Theo văn bản, quy trình được chuẩn hóa 4 bước kèm VNeID nhằm giảm thời gian đi lại và hạn chế sai sót giấy tờ cho người dân.",
                "why_keywords": ["giảm thời gian đi lại", "hạn chế sai sót", "VNeID"],
                "value_added_keywords": ["4 bước", "trực quan", "đúng thứ tự"],
            },
        },
        {
            "id": "mock_image_02",
            "visual_category": "image",
            "render": (
                "diagram",
                "Kiến trúc 4 tầng Interactive Document AI",
                "Pipeline xử lý tài liệu đa phương thức kết hợp VLM 1B-3B",
                [
                    ("Tầng 1: Tiền xử lý PDF", "Render ảnh trang và trích xuất tọa độ text_blocks bằng PyMuPDF."),
                    ("Tầng 2: Phân tích bố cục", "Phát hiện vùng biểu đồ, bản đồ, hình ảnh và gắn surrounding_context."),
                    ("Tầng 3: Visual Grounding", "Cắt vùng ảnh tương tác theo click/bbox và đối chiếu đoạn văn lân cận."),
                    ("Tầng 4: Suy luận VLM 3B", "Phân tích Max/Min, xu hướng, lý giải Tại sao và trả về JSON chuẩn."),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Hình 11. Kiến trúc 4 tầng của hệ thống Interactive Document AI.\n"
                "[Đoạn lân cận]: Việc tách riêng tầng Visual Grounding để cắt ảnh nét kết hợp ngữ cảnh giúp mô hình nhỏ 1B-3B đạt độ chính xác tiệm cận mô hình lớn."
            ),
            "user_query": "Tầng nào chịu trách nhiệm cắt ảnh và đối chiếu văn bản lân cận?",
            "ground_truth": {
                "overview": "Sơ đồ kiến trúc 4 tầng mô tả luồng dữ liệu từ tệp PDF đầu vào đến kết quả phân tích JSON của mô hình VLM 3B.",
                "key_details": [
                    "Tầng 1: Tiền xử lý PDF bằng PyMuPDF để render ảnh và lấy text_blocks.",
                    "Tầng 2: Phát hiện vùng biểu đồ/bản đồ/hình ảnh và gắn surrounding_context.",
                    "Tầng 3: Visual Grounding cắt vùng ảnh tương tác và đối chiếu đoạn văn lân cận.",
                    "Tầng 4: Suy luận đa phương thức bằng VLM 3B xuất JSON chuẩn 4 khối.",
                ],
                "information_conveyed": "Mối liên kết tuần tự giữa 4 tầng xử lý trong hệ thống trích xuất thông tin tài liệu.",
                "value_added": "Giúp người đọc nắm ngay toàn cảnh kiến trúc kỹ thuật và vai trò của từng mô-đun thay vì phải đọc mô tả rải rác nhiều trang.",
                "why_explanation": "Theo văn bản, thiết kế tách tầng Visual Grounding và gắn ngữ cảnh giúp mô hình nhỏ 1B–3B đạt độ chính xác tiệm cận mô hình lớn.",
                "user_query_answer": "Tầng 3 (Visual Grounding) chịu trách nhiệm cắt vùng ảnh tương tác và đối chiếu đoạn văn bản lân cận.",
                "why_keywords": ["Visual Grounding", "1B-3B", "tiệm cận mô hình lớn"],
                "value_added_keywords": ["kiến trúc", "4 tầng", "mô-đun"],
            },
        },
        {
            "id": "mock_image_03",
            "visual_category": "image",
            "render": (
                "diagram",
                "Quy trình Fine-tune QLoRA cho Qwen2.5-VL-3B",
                "Huấn luyện thích nghi mô hình nhỏ trên Kaggle GPU T4 16GB",
                [
                    ("1. Tập dữ liệu gán nhãn", "Ảnh biểu đồ/bản đồ kèm surrounding_context và JSON chuẩn."),
                    ("2. Chuẩn hóa JSONL", "Chạy prepare_finetune_data.py chia train/val theo nhóm."),
                    ("3. Train QLoRA 4-bit", "Nạp NF4 + fp16 trên T4, chỉ tính loss trên JSON trả lời."),
                    ("4. Xuất LoRA Adapter", "Lưu trọng số nhẹ ~100 MB để gắn vào mô hình gốc khi suy luận."),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Hình 12. Quy trình tinh chỉnh QLoRA 4-bit trên GPU T4.\n"
                "[Đoạn lân cận]: Áp dụng QLoRA 4-bit và chỉ huấn luyện khoảng 1% tham số giúp vừa khít 15 GB VRAM miễn phí trên Kaggle mà vẫn giữ được năng lực nền của mô hình."
            ),
            "user_query": None,
            "ground_truth": {
                "overview": "Sơ đồ 4 giai đoạn mô tả quy trình chuẩn bị dữ liệu và huấn luyện QLoRA 4-bit cho Qwen2.5-VL-3B trên Kaggle.",
                "key_details": [
                    "Giai đoạn 1: Chuẩn bị ảnh, ngữ cảnh và nhãn JSON chuẩn.",
                    "Giai đoạn 2: Chạy prepare_finetune_data.py để chia tập train/val.",
                    "Giai đoạn 3: Huấn luyện QLoRA 4-bit (NF4, fp16) trên GPU T4 với loss masking.",
                    "Giai đoạn 4: Xuất LoRA adapter dung lượng nhẹ (~100 MB).",
                ],
                "information_conveyed": "Lộ trình triển khai fine-tune mô hình VLM 3B từ dữ liệu thô tới tệp LoRA adapter triển khai thực tế.",
                "value_added": "Minh họa trực quan quy trình huấn luyện tiết kiệm tài nguyên, giúp dễ theo dõi đầu vào và đầu ra ở từng bước.",
                "why_explanation": "Theo văn bản, sử dụng QLoRA 4-bit và chỉ huấn luyện ~1% tham số giúp mô hình vừa khít 15 GB VRAM miễn phí của Kaggle T4.",
                "why_keywords": ["1% tham số", "15 GB VRAM", "Kaggle"],
                "value_added_keywords": ["quy trình", "QLoRA", "100 MB"],
            },
        },
        {
            "id": "mock_image_04",
            "visual_category": "image",
            "render": (
                "diagram",
                "Cơ chế Liên kết Ngữ cảnh Xung quanh",
                "Trích xuất thông tin nhân quả bổ trợ cho hình ảnh trên trang PDF",
                [
                    ("1. Vùng ảnh mục tiêu", "Tọa độ bounding box của biểu đồ hoặc bản đồ được chọn."),
                    ("2. Tìm Caption gần nhất", "Quét khối văn bản sát trên/dưới khớp mẫu Hình/Biểu đồ/Bản đồ."),
                    ("3. Ưu tiên đoạn nhân quả", "Chấm điểm cộng cho đoạn chứa từ khóa nguyên nhân, nhờ, do đó."),
                    ("4. Ghép Prompt VLM", "Đóng gói ảnh crop và surrounding_context gửi mô hình phân tích."),
                ],
            ),
            "surrounding_context": (
                "[Caption]: Hình 13. Cơ chế trích xuất surrounding_context trong layout_analyzer.py."
            ),
            "user_query": None,
            "ground_truth": {
                "overview": "Sơ đồ 4 bước giải thích cách hệ thống trích xuất caption và đoạn văn bản chứa thông tin nhân quả xung quanh hình ảnh.",
                "key_details": [
                    "Bước 1: Xác định tọa độ bounding box vùng ảnh mục tiêu.",
                    "Bước 2: Tìm caption gần nhất theo khoảng cách dọc và mẫu tiêu đề.",
                    "Bước 3: Ưu tiên các đoạn văn bản có từ khóa nhân quả hoặc dẫn chiếu hình.",
                    "Bước 4: Ghép ảnh cắt cùng surrounding_context vào prompt gửi VLM.",
                ],
                "information_conveyed": "Thuật toán lọc và ưu tiên đoạn văn bản lân cận giúp cung cấp đúng ngữ cảnh giải thích cho hình ảnh.",
                "value_added": "Làm rõ cách hệ thống tìm được lý do 'tại sao' ngay trên trang tài liệu thay vì đưa toàn bộ văn bản dài gây nhiễu cho VLM.",
                "why_explanation": "Văn bản chỉ nêu chú thích tên hình và không giải thích chi tiết thêm nguyên nhân thiết kế.",
                "why_keywords": ["chú thích", "không giải thích"],
                "value_added_keywords": ["ngữ cảnh", "nhân quả", "tránh nhiễu"],
            },
        },
    ]


def generate_mock_kaggle_package(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    zip_path: Path = DEFAULT_ZIP_PATH,
    val_ratio: float = 0.2,
    no_context_aug_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate all mock images, raw JSONL, Qwen2.5-VL train/val splits, and Kaggle upload zip."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    specs = build_mock_specs()
    raw_records: List[Dict[str, Any]] = []

    for spec in specs:
        img_rel = f"images/{spec['id']}.png"
        img_abs = output_dir / img_rel
        kind = spec["render"][0]
        if kind == "bar":
            _, title, unit, labels, values = spec["render"]
            render_bar_chart(img_abs, title, unit, labels, values)
        elif kind == "line":
            _, title, unit, labels, values = spec["render"]
            render_line_or_area_chart(img_abs, title, unit, labels, values, fill_area=False)
        elif kind == "area":
            _, title, unit, labels, values = spec["render"]
            render_line_or_area_chart(img_abs, title, unit, labels, values, fill_area=True)
        elif kind == "pie":
            _, title, unit, labels, values = spec["render"]
            render_pie_chart(img_abs, title, unit, labels, values)
        elif kind == "map":
            _, title, unit, regions = spec["render"]
            render_choropleth_map(img_abs, title, unit, regions)
        elif kind == "diagram":
            _, title, subtitle, steps = spec["render"]
            render_diagram_image(img_abs, title, subtitle, steps)
        else:
            raise ValueError(f"Unsupported render kind: {kind}")

        raw_records.append(
            {
                "id": spec["id"],
                "visual_category": spec["visual_category"],
                "image_path": img_rel,
                "surrounding_context": spec["surrounding_context"],
                "user_query": spec["user_query"],
                "ground_truth": spec["ground_truth"],
            }
        )

    raw_jsonl_path = output_dir / "raw_mock_dataset.jsonl"
    raw_jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_records) + "\n",
        encoding="utf-8",
    )

    stats = prepare_finetune_dataset(
        input_path=raw_jsonl_path,
        output_dir=output_dir,
        output_format="qwen_vl",
        val_ratio=val_ratio,
        seed=seed,
        image_root=None,  # Keep portable relative paths 'images/mock_*.png' for Kaggle
        verify_images=True,
        no_context_aug_ratio=no_context_aug_ratio,
    )

    # Package cleanly into a single Kaggle-ready zip archive
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("train.jsonl", "val.jsonl", "dataset_stats.json", "raw_mock_dataset.jsonl"):
            fpath = output_dir / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
        for img_file in sorted(images_dir.glob("*.png")):
            zf.write(img_file, arcname=f"images/{img_file.name}")

    return {
        "output_dir": str(output_dir),
        "zip_path": str(zip_path),
        "num_images": len(raw_records),
        "stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tạo bộ dữ liệu mock (18 mẫu chart/map/image) + đóng gói zip sẵn cho Kaggle QLoRA."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--no-context-aug-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = generate_mock_kaggle_package(
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        val_ratio=args.val_ratio,
        no_context_aug_ratio=args.no_context_aug_ratio,
        seed=args.seed,
    )
    print("=== MOCK KAGGLE DATASET READY ===")
    print(f"Thu muc du lieu : {result['output_dir']}")
    print(f"File ZIP Kaggle : {result['zip_path']}")
    print(f"Tong anh mock   : {result['num_images']}")
    print(f"Train records   : {result['stats']['train_count']}")
    print(f"Val records     : {result['stats']['val_count']}")


if __name__ == "__main__":
    main()
