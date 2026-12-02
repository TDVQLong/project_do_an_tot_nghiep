"""Standard evaluation metrics for Visual Grounding & Chart Extraction.

- IoU (Intersection over Union) for Bounding Box grounding (Layer 2 & 3)
- Relaxed Accuracy (RA@5%) for numerical chart value extraction (ChartQA standard)
"""

from typing import Dict, List, Sequence, Tuple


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
    if not pred_boxes:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_iou": 0.0}
    if not gt_boxes:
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
