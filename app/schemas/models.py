"""Data models for document layout analysis and multimodal inspection."""

from typing import List, Optional
from pydantic import BaseModel, Field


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
