"""Data models for document layout analysis and multimodal visual inspection."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

VisualCategory = Literal["chart", "map", "image"]

_CHART_KEYWORDS = (
    "chart",
    "bar",
    "line",
    "pie",
    "donut",
    "area",
    "scatter",
    "bubble",
    "radar",
    "combo",
    "hist",
    "plot",
    "graph",
    "heatmap",
    "treemap",
)
_MAP_KEYWORDS = ("map", "choropleth", "geo", "ban_do", "bản đồ")


def normalize_visual_category(category_or_label: Optional[str]) -> VisualCategory:
    """Map fine-grained taxonomy labels to one of the 3 core categories: chart, map, image."""
    raw = (category_or_label or "").strip().lower()
    if raw in ("chart", "map", "image"):
        return raw  # type: ignore[return-value]
    if any(kw in raw for kw in _MAP_KEYWORDS):
        return "map"
    if any(kw in raw for kw in _CHART_KEYWORDS):
        return "chart"
    return "image"


class ExtremeItem(BaseModel):
    """Represents a maximum/best or minimum/worst item observed in a chart or map."""

    target: str = Field(default="", description="Hạng mục / mốc thời gian / khu vực đạt giá trị cực trị")
    value: Optional[str] = Field(default=None, description="Giá trị cụ thể kèm đơn vị hoặc mức thang màu")
    reason_or_note: str = Field(default="", description="Ghi chú ngắn so sánh với các mục khác")


class ExtremesSummary(BaseModel):
    """Highest/best and lowest/worst comparison pair."""

    highest_or_best: Optional[ExtremeItem] = Field(
        default=None,
        description="Hạng mục/vùng có giá trị cao nhất, tốt nhất hoặc nổi bật nhất",
    )
    lowest_or_worst: Optional[ExtremeItem] = Field(
        default=None,
        description="Hạng mục/vùng có giá trị thấp nhất, kém nhất hoặc ít nổi bật nhất",
    )


class VisualAnalysisResult(BaseModel):
    """Unified multimodal VLM/LLM analysis schema aligned across chart, map, and image prompts."""

    visual_category: VisualCategory = Field(
        description="Phân loại đối tượng trực quan chuẩn: 'chart' | 'map' | 'image'",
    )
    chart_type: Optional[str] = Field(
        default=None,
        description="Tên loại biểu đồ (Bar Chart, Line Chart, Pie Chart, Area Chart, Combo Chart...)",
    )
    map_type: Optional[str] = Field(
        default=None,
        description="Loại bản đồ (Choropleth Map, Bản đồ hành chính, Bản đồ quy hoạch...)",
    )
    legend_and_scale: Optional[str] = Field(
        default=None,
        description="Trục tọa độ, đơn vị, thang màu hoặc chú giải (legend) & mức độ trên biểu đồ/bản đồ",
    )
    overview: str = Field(
        default="",
        description="Tổng quan nội dung biểu đồ, bản đồ hoặc hình ảnh/sơ đồ",
    )
    extremes: Optional[ExtremesSummary] = Field(
        default=None,
        description="Giá trị/vùng cao nhất (max/tốt nhất/nổi bật nhất) và thấp nhất (min/kém nhất/ít nổi bật nhất)",
    )
    trend_or_distribution: str = Field(
        default="",
        description="Xu hướng & so sánh chính (với chart) hoặc quy luật phân bố không gian (với map)",
    )
    why_explanation: str = Field(
        default="",
        description=(
            "Lý giải 'tại sao' dựa trên hình ảnh kết hợp ngữ cảnh văn bản xung quanh "
            "(nếu văn bản không nêu rõ nguyên nhân thì ghi rõ là văn bản không đề cập trực tiếp)"
        ),
    )
    value_added: str = Field(
        default="",
        description="Thông tin cốt lõi hình ảnh/biểu đồ/bản đồ mang lại và vai trò bổ sung cho văn bản",
    )
    key_details: List[str] = Field(
        default_factory=list,
        description="Các chi tiết, nhãn chữ, bước xử lý hoặc yếu tố nổi bật quan sát được trên hình/sơ đồ",
    )
    user_query_answer: Optional[str] = Field(
        default=None,
        description="Câu trả lời trực tiếp cho câu hỏi bổ sung của người dùng (nếu có)",
    )
    raw_or_structured: Dict[str, Any] = Field(
        default_factory=dict,
        description="Dữ liệu có cấu trúc bổ sung (data_table_summary, regions_summary, thông tin gốc hoặc parse_error fallback)",
    )


# ---------------------------------------------------------------------------
# Existing layout & point-inspection schemas (kept for backward compatibility)
# ---------------------------------------------------------------------------


class VisualElement(BaseModel):
    """A detected visual component on a document page."""

    id: str
    type: str = Field(default="box", description="'box' for charts/diagrams or 'freeform' for maps/images")
    label: str = Field(
        default="diagram_step",
        description="Fine-grained taxonomy label (bar_chart, line_chart, pie_chart, diagram_step, map, image, seal...)",
    )
    chart_type: Optional[str] = Field(
        default=None,
        description="Optional chart taxonomy subcategory (bar, line, pie, combo, area, scatter, radar, flowchart, org_chart, map)",
    )
    title: str = ""
    box_2d: List[int] = Field(default_factory=lambda: [0, 0, 0, 0], description="[ymin, xmin, ymax, xmax] in 0..1000")
    description: str = ""


class PageSummary(BaseModel):
    page_num: int
    width: int
    height: int
    text_preview: str = ""
    elements_count: int = 0
    elements: List[VisualElement] = Field(default_factory=list)


class DocumentUploadResponse(BaseModel):
    success: bool = True
    doc_id: str
    filename: str
    total_pages: int
    total_elements: int
    pages: List[PageSummary] = Field(default_factory=list)


class ContextCitation(BaseModel):
    source: str
    quote: str


class InspectionContent(BaseModel):
    title: str
    category: str = "visual_element"
    summary: str = ""
    detailed_explanation: str = ""
    table_markdown: str = ""
    context_citations: List[ContextCitation] = Field(default_factory=list)
    important_notes: str = ""
    structured_analysis: Optional[VisualAnalysisResult] = None


class ClickCoords(BaseModel):
    x: float
    y: float


class InspectPointResponse(BaseModel):
    success: bool = True
    page_num: int
    click_coords: ClickCoords
    patch_b64: str
    element: Optional[VisualElement] = None
    result: InspectionContent
