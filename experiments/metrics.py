"""Standard evaluation metrics for Visual Grounding, Chart/Map Extraction & Explanation Quality.

Supports:
- Bounding box grounding metrics: IoU, Detection Precision/Recall/F1
- Numerical & extreme extraction metrics: Relaxed Accuracy (RA@5%), Max/Min target & value accuracy
- Explanation & context grounding metrics: Token F1, ROUGE-L (pure Python LCS), Criteria Checklist
- Optional LLM-as-a-Judge rubric scoring (1..5 scale)
"""

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.vlm_client import call_vlm_json
from app.schemas.models import normalize_visual_category

_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


# ---------------------------------------------------------------------------
# 1. Grounding & Numerical Baseline Metrics (Backward-compatible)
# ---------------------------------------------------------------------------


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two boxes in [ymin, xmin, ymax, xmax] format."""
    ay1, ax1, ay2, ax2 = box_a
    by1, bx1, by2, bx2 = box_b

    inter_y1 = max(ay1, by1)
    inter_x1 = max(ax1, bx1)
    inter_y2 = min(ay2, by2)
    inter_x2 = min(ax2, bx2)

    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_area = inter_h * inter_w

    area_a = max(0.0, ay2 - ay1) * max(0.0, ax2 - ax1)
    area_b = max(0.0, by2 - by1) * max(0.0, bx2 - bx1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def evaluate_detection_f1(
    pred_boxes: List[Sequence[float]],
    gt_boxes: List[Sequence[float]],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute Precision, Recall, F1, and Mean IoU at a given IoU threshold."""
    if not pred_boxes and not gt_boxes:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "mean_iou": 1.0}
    if not pred_boxes or not gt_boxes:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_iou": 0.0}

    matched_gt = set()
    matched_ious: List[float] = []

    for pred in pred_boxes:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            matched_ious.append(best_iou)

    tp = len(matched_gt)
    precision = tp / len(pred_boxes)
    recall = tp / len(gt_boxes)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
    }


def relaxed_accuracy(
    predictions: Sequence[Tuple[float, float]],
    tolerance: float = 0.05,
) -> float:
    """Compute ChartQA Relaxed Accuracy (within +/-5% relative error)."""
    if not predictions:
        return 0.0
    correct = 0
    for pred_val, gt_val in predictions:
        if gt_val == 0:
            is_match = abs(pred_val - gt_val) <= 1e-6
        else:
            is_match = abs(pred_val - gt_val) / abs(gt_val) <= tolerance
        if is_match:
            correct += 1
    return round(correct / len(predictions), 4)


# ---------------------------------------------------------------------------
# 2. Text Normalization, Extremes (Max/Min) & Similarity Metrics
# ---------------------------------------------------------------------------


def _normalize_text(text: Optional[str], strip_accents: bool = False) -> str:
    raw = str(text or "").strip().lower()
    raw = unicodedata.normalize("NFC", raw)
    if strip_accents:
        raw = "".join(
            ch for ch in unicodedata.normalize("NFD", raw) if unicodedata.category(ch) != "Mn"
        ).replace("đ", "d")
    return " ".join(_WORD_RE.findall(raw))


def _tokenize(text: Optional[str]) -> List[str]:
    norm = _normalize_text(text, strip_accents=False)
    return norm.split() if norm else []


def extract_numeric_value(text: Optional[str]) -> Optional[float]:
    """Extract the primary numeric value from strings like '94.5%', '1,250 tỷ', '4.375 người/km2'."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    raw = str(text).strip()
    match = _NUM_RE.search(raw)
    if not match:
        return None
    num_str = match.group(0)
    # Handle thousands separators vs decimal separators
    if "," in num_str and "." not in num_str:
        parts = num_str.split(",")
        if len(parts) == 2 and len(parts[1]) == 3 and len(parts[0].lstrip("+-")) <= 3:
            num_str = num_str.replace(",", "")
        else:
            num_str = num_str.replace(",", ".")
    elif "." in num_str and "," not in num_str:
        parts = num_str.split(".")
        if len(parts) == 2 and len(parts[1]) == 3 and len(parts[0].lstrip("+-")) <= 3:
            num_str = num_str.replace(".", "")
    else:
        num_str = num_str.replace(",", "")
    try:
        return float(num_str)
    except ValueError:
        return None


def relaxed_number_match(
    pred_text: Optional[str],
    gt_text: Optional[str],
    tolerance: float = 0.05,
) -> bool:
    """Compare two value strings numerically (ChartQA +/-5%) with text fallback."""
    pred_num = extract_numeric_value(pred_text)
    gt_num = extract_numeric_value(gt_text)
    if pred_num is not None and gt_num is not None:
        if gt_num == 0:
            return abs(pred_num - gt_num) <= 1e-6
        return abs(pred_num - gt_num) / abs(gt_num) <= tolerance

    p_norm = _normalize_text(pred_text, strip_accents=True)
    g_norm = _normalize_text(gt_text, strip_accents=True)
    return bool(p_norm and g_norm and (p_norm == g_norm or g_norm in p_norm or p_norm in g_norm))


def target_text_match(pred_target: Optional[str], gt_target: Optional[str]) -> bool:
    """Check whether predicted max/min target matches ground-truth target."""
    p_norm = _normalize_text(pred_target, strip_accents=True)
    g_norm = _normalize_text(gt_target, strip_accents=True)
    if not p_norm or not g_norm:
        return False
    if p_norm == g_norm or g_norm in p_norm or p_norm in g_norm:
        return True
    return compute_token_f1(p_norm, g_norm) >= 0.6


def compute_token_f1(pred_text: Optional[str], ref_text: Optional[str]) -> float:
    """Compute unigram Token F1 score between prediction and reference text."""
    pred_tokens = _tokenize(pred_text)
    ref_tokens = _tokenize(ref_text)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def compute_rouge_l(pred_text: Optional[str], ref_text: Optional[str]) -> float:
    """Compute ROUGE-L F1 score using dynamic-programming LCS (no external dependencies)."""
    pred_tokens = _tokenize(pred_text)
    ref_tokens = _tokenize(ref_text)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    m, n = len(pred_tokens), len(ref_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        p_tok = pred_tokens[i - 1]
        for j in range(1, n + 1):
            if p_tok == ref_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr

    lcs = prev[n]
    if lcs == 0:
        return 0.0
    precision = lcs / m
    recall = lcs / n
    return round(2 * precision * recall / (precision + recall), 4)


# ---------------------------------------------------------------------------
# 3. Multimodal Extremes, Criteria Checklist & Optional LLM-as-a-Judge
# ---------------------------------------------------------------------------


def evaluate_extremes(
    analysis_dict: Dict[str, Any],
    gt_dict: Optional[Dict[str, Any]],
    tolerance: float = 0.05,
) -> Dict[str, Optional[float]]:
    """Evaluate max/min target & numerical value accuracy against sample ground truth."""
    gt = gt_dict or {}
    extremes = analysis_dict.get("extremes") or {}
    hi = extremes.get("highest_or_best") or {}
    lo = extremes.get("lowest_or_worst") or {}

    checks: Dict[str, Optional[float]] = {
        "max_target_acc": None,
        "max_value_acc": None,
        "min_target_acc": None,
        "min_value_acc": None,
        "extremes_score": None,
    }

    if gt.get("max_target") is not None:
        checks["max_target_acc"] = 1.0 if target_text_match(hi.get("target"), gt.get("max_target")) else 0.0
    if gt.get("max_value") is not None:
        checks["max_value_acc"] = (
            1.0 if relaxed_number_match(hi.get("value"), gt.get("max_value"), tolerance) else 0.0
        )
    if gt.get("min_target") is not None:
        checks["min_target_acc"] = 1.0 if target_text_match(lo.get("target"), gt.get("min_target")) else 0.0
    if gt.get("min_value") is not None:
        checks["min_value_acc"] = (
            1.0 if relaxed_number_match(lo.get("value"), gt.get("min_value"), tolerance) else 0.0
        )

    scored_vals = [v for k, v in checks.items() if k != "extremes_score" and v is not None]
    if scored_vals:
        checks["extremes_score"] = round(sum(scored_vals) / len(scored_vals), 4)
    return checks


def evaluate_checklist(
    analysis_dict: Dict[str, Any],
    visual_category: str,
) -> Dict[str, Any]:
    """Score structural & semantic completeness checklist for thesis reporting."""
    cat = normalize_visual_category(visual_category)
    extra = analysis_dict.get("raw_or_structured") or {}
    json_valid = not bool(extra.get("parse_error"))

    overview = str(analysis_dict.get("overview") or "").strip()
    why_exp = str(analysis_dict.get("why_explanation") or "").strip()
    val_added = str(analysis_dict.get("value_added") or "").strip()

    extremes = analysis_dict.get("extremes") or {}
    hi = extremes.get("highest_or_best") or {}
    lo = extremes.get("lowest_or_worst") or {}

    has_overview = len(overview) >= 15
    has_why = len(why_exp) >= 15
    has_value_added = len(val_added) >= 15

    if cat in ("chart", "map"):
        has_extremes: Optional[bool] = bool(hi.get("target") and lo.get("target"))
    else:
        has_extremes = None

    criteria_flags: List[bool] = [json_valid, has_overview, has_why, has_value_added]
    if has_extremes is not None:
        criteria_flags.append(has_extremes)

    checklist_score = round(sum(1.0 for flag in criteria_flags if flag) / len(criteria_flags), 4)

    return {
        "json_valid": 1.0 if json_valid else 0.0,
        "has_overview": 1.0 if has_overview else 0.0,
        "has_extremes": (1.0 if has_extremes else 0.0) if has_extremes is not None else None,
        "has_why_explanation": 1.0 if has_why else 0.0,
        "has_value_added": 1.0 if has_value_added else 0.0,
        "checklist_score": checklist_score,
    }


def evaluate_with_llm_judge(
    analysis_dict: Dict[str, Any],
    gt_dict: Dict[str, Any],
    surrounding_context: str,
    judge_model: str,
    api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Optional LLM-as-a-Judge scoring (1..5) for factual accuracy, why grounding & value added."""
    prompt = (
        "Bạn là giám khảo chấm điểm chất lượng phân tích tài liệu đa phương thức.\n"
        "Hãy so sánh KẾT QUẢ MÔ HÌNH với GROUND TRUTH và NGỮ CẢNH VĂN BẢN, chấm theo thang 1-5.\n\n"
        f"NGỮ CẢNH VĂN BẢN:\n{surrounding_context or '(Không cung cấp ngữ cảnh)'}\n\n"
        f"GROUND TRUTH:\n{gt_dict}\n\n"
        f"KẾT QUẢ MÔ HÌNH:\n{analysis_dict}\n\n"
        "Trả về DUY NHẤT JSON hợp lệ:\n"
        '{"factual_score": 1..5, "why_grounding_score": 1..5, "value_added_score": 1..5, '
        '"overall_judge_score": 1.0..5.0, "brief_comment": "nhận xét 1 câu"}'
    )
    try:
        res = call_vlm_json(
            prompt=prompt,
            images_b64=None,
            model_name=judge_model,
            api_key=api_key,
            temperature=0.0,
            allow_fallback=True,
        )
        if isinstance(res, dict) and not res.get("parse_error"):
            return res
    except Exception as exc:
        print(f"[!] LLM-as-a-Judge failed: {exc}")
    return None


def evaluate_sample(
    analysis_dict: Dict[str, Any],
    gt_dict: Optional[Dict[str, Any]],
    visual_category: str,
    surrounding_context: str = "",
    use_llm_judge: bool = False,
    judge_model: str = "google/gemini-3.5-flash-lite",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute complete metric bundle for a single sample prediction."""
    gt = gt_dict or {}
    extremes_metrics = evaluate_extremes(analysis_dict, gt)
    checklist_metrics = evaluate_checklist(analysis_dict, visual_category)

    why_ref = gt.get("why_reference")
    val_ref = gt.get("value_added_reference")
    overview_ref = gt.get("overview_reference")

    why_rouge_l = compute_rouge_l(analysis_dict.get("why_explanation"), why_ref) if why_ref else None
    why_token_f1 = compute_token_f1(analysis_dict.get("why_explanation"), why_ref) if why_ref else None
    value_rouge_l = compute_rouge_l(analysis_dict.get("value_added"), val_ref) if val_ref else None
    overview_rouge_l = compute_rouge_l(analysis_dict.get("overview"), overview_ref) if overview_ref else None

    judge_scores = None
    if use_llm_judge:
        judge_scores = evaluate_with_llm_judge(
            analysis_dict=analysis_dict,
            gt_dict=gt,
            surrounding_context=surrounding_context,
            judge_model=judge_model,
            api_key=api_key,
        )

    return {
        **checklist_metrics,
        **extremes_metrics,
        "why_rouge_l": why_rouge_l,
        "why_token_f1": why_token_f1,
        "value_added_rouge_l": value_rouge_l,
        "overview_rouge_l": overview_rouge_l,
        "judge_overall": judge_scores.get("overall_judge_score") if isinstance(judge_scores, dict) else None,
        "judge_detail": judge_scores,
    }


def _avg(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def aggregate_benchmark_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-sample records by (model, visual_category, context_mode) plus ALL rollups."""
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)

    for rec in records:
        model = rec["model"]
        cat = rec["visual_category"]
        mode = rec["context_mode"]
        grouped[(model, cat, mode)].append(rec)
        grouped[(model, "ALL", mode)].append(rec)

    summary_rows: List[Dict[str, Any]] = []
    cat_order = {"chart": 0, "map": 1, "image": 2, "ALL": 3}
    mode_order = {"image_only": 0, "with_context": 1}

    sorted_keys = sorted(
        grouped.keys(),
        key=lambda k: (k[0], cat_order.get(k[1], 99), mode_order.get(k[2], 99)),
    )

    for model, cat, mode in sorted_keys:
        items = grouped[(model, cat, mode)]
        metrics_list = [it["metrics"] for it in items]
        summary_rows.append(
            {
                "model": model,
                "visual_category": cat,
                "context_mode": mode,
                "num_samples": len(items),
                "json_valid_rate": _avg([m.get("json_valid") for m in metrics_list]),
                "extremes_acc": _avg([m.get("extremes_score") for m in metrics_list]),
                "max_target_acc": _avg([m.get("max_target_acc") for m in metrics_list]),
                "max_value_acc": _avg([m.get("max_value_acc") for m in metrics_list]),
                "min_target_acc": _avg([m.get("min_target_acc") for m in metrics_list]),
                "min_value_acc": _avg([m.get("min_value_acc") for m in metrics_list]),
                "why_rouge_l": _avg([m.get("why_rouge_l") for m in metrics_list]),
                "why_token_f1": _avg([m.get("why_token_f1") for m in metrics_list]),
                "value_added_rouge_l": _avg([m.get("value_added_rouge_l") for m in metrics_list]),
                "checklist_score": _avg([m.get("checklist_score") for m in metrics_list]),
                "judge_overall": _avg([m.get("judge_overall") for m in metrics_list]),
                "avg_latency_s": _avg([it.get("latency_s") for it in items]),
            }
        )

    return summary_rows
