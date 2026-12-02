"""CLI benchmark script comparing VLMs on Layer 2 Layout & Chart Grounding.

Usage:
    python -m experiments.benchmark_vlms --image path/to/page.png --gt path/to/gt.json
"""

import argparse
import base64
import json
import time
from pathlib import Path
from typing import List

from app.core.layout_analyzer import detect_page_layout
from experiments.metrics import evaluate_detection_f1

DEFAULT_MODELS: List[str] = [
    "google/gemini-2.5-flash",
    "openai/gpt-4o-mini",
    "qwen/qwen2.5-vl-72b-instruct",
]


def run_benchmark(image_path: Path, gt_path: Path, models: List[str]) -> None:
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    gt_items = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_boxes = [item["box_2d"] for item in gt_items]

    print(f"\nBenchmarking {len(models)} VLMs on: {image_path.name} ({len(gt_boxes)} GT boxes)")
    print("-" * 72)

    for model in models:
        t0 = time.perf_counter()
        preds = detect_page_layout(image_b64=image_b64, page_num=1, model_name=model)
        elapsed = time.perf_counter() - t0

        pred_boxes = [p.get("box_2d", [0, 0, 0, 0]) for p in preds]
        scores = evaluate_detection_f1(pred_boxes, gt_boxes, iou_threshold=0.5)
        print(
            f"{model:35s} | Boxes={len(pred_boxes):2d} | "
            f"F1@0.5={scores['f1']:.3f} | mIoU={scores['mean_iou']:.3f} | "
            f"Latency={elapsed:.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VLMs for Document Layout Grounding")
    parser.add_argument("--image", required=True, type=Path, help="Path to document page PNG/JPG")
    parser.add_argument("--gt", required=True, type=Path, help="Path to ground-truth JSON boxes")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="List of OpenRouter model IDs")
    args = parser.parse_args()
    run_benchmark(args.image, args.gt, args.models)


if __name__ == "__main__":
    main()
