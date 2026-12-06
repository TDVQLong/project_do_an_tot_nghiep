"""Evaluation metrics for Visual Grounding, Max/Min Extraction & Context-Grounded Explanations.

Supports:
- Bounding box grounding metrics: IoU, Detection Precision/Recall/F1
- Numerical & extreme extraction metrics: Relaxed Accuracy (RA@5%), Max/Min target & value accuracy
- Explanation ("why") & value-added quality:
  * Primary (optional): Gemini Flash LLM-as-a-Judge (1..5 rubric)
  * Automatic fallback: Rule + Keyword coverage + Token-F1 + ROUGE-L overlap
- Latency aggregation in milliseconds (`latency_ms`, `avg_latency_ms`)
"""

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.config import BENCHMARK_GEMINI_MODEL
from app.core.vlm_client import call_vlm_json
from app.schemas.models import normalize_visual_category

_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

_VI_STOPWORDS = {
    "va", "cua", "cac", "cho", "la", "trong", "tren", "duoi", "voi", "tu", "den",
    "tai", "theo", "nay", "do", "khi", "nhu", "duoc", "co", "khong", "mot", "nhung",
    "de", "ve", "sau", "truoc", "nhieu", "it", "hon", "nhat", "rat", "cung", "da",
    "dang", "se", "thi", "ma", "bi", "ra", "vao", "len", "xuong", "the", "of", "and",
    "in", "to", "for", "is", "are", "with", "on", "by", "as", "an", "a",
}

_CAUSAL_SIGNAL_RE = re.compile(
    r"\b(do|nho|boi vi|vi|nguyen nhan|ly do|dan den|tac dong|trien khai|ap dung|"
    r"tang|giam|chinh sach|van ban khong de cap truc tiep|khong neu ro)\b",
    re.IGNORECASE,
)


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
# 2. Text Normalization, Extremes (Max/Min), Keywords & Overlap Metrics
# ---------------------------------------------------------------------------


def _normalize_text(text: Optional[str], strip_accents: bool = False) -> str:
    raw = str(text or "").strip().lower()
    raw = unicodedata.normalize("NFC", raw)
    if strip_accents:
        raw = "".join(
            ch for ch in unicodedata.normalize("NFD", raw) if unicodedata.category(ch) != "Mn"
        ).replace("đ", "d")
    return " ".join(_WORD_RE.findall(raw))


def _tokenize(text: Optional[str], strip_accents: bool = False) -> List[str]:
    norm = _normalize_text(text, strip_accents=strip_accents)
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
    pred_tokens = _tokenize(pred_text, strip_accents=True)
    ref_tokens = _tokenize(ref_text, strip_accents=True)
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
    pred_tokens = _tokenize(pred_text, strip_accents=True)
    ref_tokens = _tokenize(ref_text, strip_accents=True)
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


def compute_keyword_coverage(
    pred_text: Optional[str],
    keywords: Optional[Sequence[str]] = None,
    reference_text: Optional[str] = None,
) -> Optional[float]:
    """Measure fraction of expected key terms found in predicted explanation (accent-insensitive)."""
    pred_norm = _normalize_text(pred_text, strip_accents=True)
    if keywords:
        kw_list = [_normalize_text(kw, strip_accents=True) for kw in keywords if str(kw).strip()]
    elif reference_text:
        tokens = [
            tok for tok in _tokenize(reference_text, strip_accents=True)
            if len(tok) >= 3 and tok not in _VI_STOPWORDS
        ]
        # Deduplicate preserving order
        kw_list = list(dict.fromkeys(tokens))
    else:
        return None

    if not kw_list:
        return None
    if not pred_norm:
        return 0.0

    hits = sum(1 for kw in kw_list if kw in pred_norm)
    return round(hits / len(kw_list), 4)


def compute_rule_explanation_score(
    pred_text: Optional[str],
    reference_text: Optional[str] = None,
    keywords: Optional[Sequence[str]] = None,
    check_causal_signal: bool = True,
) -> float:
    """Rule + keyword + overlap fallback score in [0.0, 1.0] for 'why' or 'value_added' quality."""
    cleaned = str(pred_text or "").strip()
    if len(cleaned) < 10:
        return 0.0

    pred_ascii = _normalize_text(cleaned, strip_accents=True)
    # Rule baseline: non-empty informative text (+ causal/grounding signal if requested)
    rule_score = 0.5
    if len(cleaned) >= 25:
        rule_score += 0.25
    if not check_causal_signal or bool(_CAUSAL_SIGNAL_RE.search(pred_ascii)):
        rule_score += 0.25

    kw_cov = compute_keyword_coverage(cleaned, keywords=keywords, reference_text=reference_text)
    if reference_text:
        rl = compute_rouge_l(cleaned, reference_text)
        tf1 = compute_token_f1(cleaned, reference_text)
        overlap = 0.5 * rl + 0.5 * tf1
        if kw_cov is not None:
            return round(0.45 * overlap + 0.35 * kw_cov + 0.20 * rule_score, 4)
        return round(0.75 * overlap + 0.25 * rule_score, 4)

    if kw_cov is not None:
        return round(0.65 * kw_cov + 0.35 * rule_score, 4)
    return round(rule_score, 4)


# ---------------------------------------------------------------------------
# 3. Multimodal Extremes, Criteria Checklist & Gemini Flash LLM-as-a-Judge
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
    judge_model: str = BENCHMARK_GEMINI_MODEL,
    api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Gemini Flash LLM-as-a-Judge scoring (1..5) for factual accuracy, why grounding & value added."""
    prompt = (
        "Bạn là giám khảo chấm điểm chất lượng phân tích tài liệu đa phương thức.\n"
        "Hãy so sánh KẾT QUẢ MÔ HÌNH với GROUND TRUTH và NGỮ CẢNH VĂN BẢN, chấm theo thang 1 đến 5.\n\n"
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
            role="benchmark",
        )
        if isinstance(res, dict) and not res.get("parse_error"):
            return res
    except Exception as exc:
        print(f"[!] Gemini LLM-as-a-Judge fallback triggered: {exc}")
    return None


def evaluate_sample(
    analysis_dict: Dict[str, Any],
    gt_dict: Optional[Dict[str, Any]],
    visual_category: str,
    surrounding_context: str = "",
    use_llm_judge: bool = False,
    judge_model: str = BENCHMARK_GEMINI_MODEL,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute complete metric bundle for a single sample prediction (with automatic rule fallback)."""
    gt = gt_dict or {}
    extremes_metrics = evaluate_extremes(analysis_dict, gt)
    checklist_metrics = evaluate_checklist(analysis_dict, visual_category)

    why_text = analysis_dict.get("why_explanation")
    val_text = analysis_dict.get("value_added")
    overview_text = analysis_dict.get("overview")

    why_ref = gt.get("why_reference")
    why_kws = gt.get("why_keywords")
    val_ref = gt.get("value_added_reference")
    val_kws = gt.get("value_added_keywords")
    overview_ref = gt.get("overview_reference")

    why_rouge_l = compute_rouge_l(why_text, why_ref) if why_ref else None
    why_token_f1 = compute_token_f1(why_text, why_ref) if why_ref else None
    why_kw_cov = compute_keyword_coverage(why_text, keywords=why_kws, reference_text=why_ref)
    value_rouge_l = compute_rouge_l(val_text, val_ref) if val_ref else None
    value_kw_cov = compute_keyword_coverage(val_text, keywords=val_kws, reference_text=val_ref)
    overview_rouge_l = compute_rouge_l(overview_text, overview_ref) if overview_ref else None

    why_rule_score = compute_rule_explanation_score(
        why_text, reference_text=why_ref, keywords=why_kws, check_causal_signal=True
    )
    value_added_rule_score = compute_rule_explanation_score(
        val_text, reference_text=val_ref, keywords=val_kws, check_causal_signal=False
    )
    rule_quality_combined = round(0.55 * why_rule_score + 0.45 * value_added_rule_score, 4)

    judge_scores = None
    if use_llm_judge:
        judge_scores = evaluate_with_llm_judge(
            analysis_dict=analysis_dict,
            gt_dict=gt,
            surrounding_context=surrounding_context,
            judge_model=judge_model,
            api_key=api_key,
        )

    judge_overall: Optional[float] = None
    if isinstance(judge_scores, dict) and judge_scores.get("overall_judge_score") is not None:
        try:
            judge_overall = float(judge_scores["overall_judge_score"])
        except (TypeError, ValueError):
            judge_overall = None

    if judge_overall is not None:
        explanation_quality_score = round(max(0.0, min(1.0, judge_overall / 5.0)), 4)
        quality_eval_source = "gemini_judge"
    else:
        explanation_quality_score = rule_quality_combined
        quality_eval_source = "rule_overlap_fallback"

    return {
        **checklist_metrics,
        **extremes_metrics,
        "why_rouge_l": why_rouge_l,
        "why_token_f1": why_token_f1,
        "why_keyword_cov": why_kw_cov,
        "why_rule_score": why_rule_score,
        "value_added_rouge_l": value_rouge_l,
        "value_added_keyword_cov": value_kw_cov,
        "value_added_rule_score": value_added_rule_score,
        "overview_rouge_l": overview_rouge_l,
        "explanation_quality_score": explanation_quality_score,
        "quality_eval_source": quality_eval_source,
        "judge_overall": judge_overall,
        "judge_detail": judge_scores,
    }


def _avg(values: Sequence[Optional[float]], digits: int = 4) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), digits)


def aggregate_benchmark_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-sample records by (config_name, visual_category) plus ALL rollups."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    config_order: Dict[str, int] = {}

    for rec in records:
        cfg = rec.get("config_name") or f"{rec['model']}__{rec['context_mode']}"
        if cfg not in config_order:
            config_order[cfg] = len(config_order)
        cat = rec["visual_category"]
        grouped[(cfg, cat)].append(rec)
        grouped[(cfg, "ALL")].append(rec)

    summary_rows: List[Dict[str, Any]] = []
    cat_order = {"chart": 0, "map": 1, "image": 2, "ALL": 3}

    sorted_keys = sorted(
        grouped.keys(),
        key=lambda k: (config_order.get(k[0], 999), cat_order.get(k[1], 99)),
    )

    for cfg, cat in sorted_keys:
        items = grouped[(cfg, cat)]
        sample0 = items[0]
        metrics_list = [it["metrics"] for it in items]
        latencies_ms = [
            it.get("latency_ms") if it.get("latency_ms") is not None else (it.get("latency_s", 0.0) * 1000.0)
            for it in items
        ]

        summary_rows.append(
            {
                "config_name": cfg,
                "model": sample0["model"],
                "model_role": sample0.get("model_role", "primary"),
                "context_mode": sample0["context_mode"],
                "visual_category": cat,
                "num_samples": len(items),
                "json_valid_rate": _avg([m.get("json_valid") for m in metrics_list]),
                "extremes_acc": _avg([m.get("extremes_score") for m in metrics_list]),
                "max_target_acc": _avg([m.get("max_target_acc") for m in metrics_list]),
                "max_value_acc": _avg([m.get("max_value_acc") for m in metrics_list]),
                "min_target_acc": _avg([m.get("min_target_acc") for m in metrics_list]),
                "min_value_acc": _avg([m.get("min_value_acc") for m in metrics_list]),
                "why_rule_score": _avg([m.get("why_rule_score") for m in metrics_list]),
                "why_rouge_l": _avg([m.get("why_rouge_l") for m in metrics_list]),
                "why_token_f1": _avg([m.get("why_token_f1") for m in metrics_list]),
                "why_keyword_cov": _avg([m.get("why_keyword_cov") for m in metrics_list]),
                "value_added_rule_score": _avg([m.get("value_added_rule_score") for m in metrics_list]),
                "value_added_rouge_l": _avg([m.get("value_added_rouge_l") for m in metrics_list]),
                "explanation_quality_score": _avg([m.get("explanation_quality_score") for m in metrics_list]),
                "checklist_score": _avg([m.get("checklist_score") for m in metrics_list]),
                "judge_overall": _avg([m.get("judge_overall") for m in metrics_list], digits=2),
                "avg_latency_ms": _avg(latencies_ms, digits=1),
            }
        )

    return summary_rows
