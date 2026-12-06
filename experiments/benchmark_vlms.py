"""Batch VLM Benchmark & Ablation Study (with_context vs image_only) across chart, map, and image.

Usage examples:
1) Batch multimodal evaluation (with_context vs image_only) + export CSV/JSON:
   python -m experiments.benchmark_vlms \
       --dataset path/to/eval_dataset.json \
       --models google/gemini-2.5-flash openai/gpt-4o-mini \
       --output-dir outputs/benchmark

2) Dry-run verification without calling live OpenRouter API:
   python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.json --dry-run

3) Backward-compatible Layer 2 layout grounding benchmark on a single page:
   python -m experiments.benchmark_vlms --image path/to/page.png --gt path/to/gt.json

Expected eval_dataset.json item format:
[
  {
    "id": "chart_01",
    "visual_category": "chart",
    "image_path": "relative_or_abs/path/to/chart.png",
    "surrounding_context": "Caption + nearby document paragraphs...",
    "user_query": "Optional focus question or null",
    "ground_truth": {
      "max_target": "Quý 4",
      "max_value": "94%",
      "min_target": "Quý 1",
      "min_value": "61%",
      "why_reference": "Do triển khai VNeID...",
      "value_added_reference": "Cho thấy xu hướng tăng trưởng theo quý."
    }
  }
]
"""

import argparse
import base64
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.layout_analyzer import detect_page_layout
from app.core.vlm_client import analyze_visual_element
from app.schemas.models import normalize_visual_category
from experiments.metrics import (
    aggregate_benchmark_records,
    evaluate_detection_f1,
    evaluate_sample,
)

DEFAULT_MODELS: List[str] = [
    "google/gemini-3.5-flash-lite",
    "openai/gpt-4o-mini",
    "qwen/qwen3.8-flash",
]

CSV_COLUMNS: List[str] = [
    "model",
    "visual_category",
    "context_mode",
    "num_samples",
    "json_valid_rate",
    "extremes_acc",
    "max_target_acc",
    "max_value_acc",
    "min_target_acc",
    "min_value_acc",
    "why_rouge_l",
    "why_token_f1",
    "value_added_rouge_l",
    "checklist_score",
    "judge_overall",
    "avg_latency_s",
]


def _dump_model(model_obj: Any) -> Dict[str, Any]:
    if hasattr(model_obj, "model_dump"):
        return model_obj.model_dump()
    if hasattr(model_obj, "dict"):
        return model_obj.dict()
    return dict(model_obj)


def _fmt_metric(val: Optional[float], as_pct: bool = False) -> str:
    if val is None:
        return "   -  "
    if as_pct:
        return f"{val * 100:5.1f}%"
    return f"{val:6.3f}"


def _mock_dry_run_analysis(
    sample: Dict[str, Any],
    visual_category: str,
    context_mode: str,
) -> Dict[str, Any]:
    """Deterministic mock response for offline pipeline verification (--dry-run)."""
    gt = sample.get("ground_truth") or {}
    has_ctx = context_mode == "with_context"
    extremes = None
    if visual_category in ("chart", "map"):
        extremes = {
            "highest_or_best": {
                "target": gt.get("max_target") or "Mục cao nhất",
                "value": gt.get("max_value") or "100",
                "reason_or_note": "Cao nhất trong tập mẫu",
            },
            "lowest_or_worst": {
                "target": gt.get("min_target") or "Mục thấp nhất",
                "value": gt.get("min_value") or "10",
                "reason_or_note": "Thấp nhất trong tập mẫu",
            },
        }
    return {
        "visual_category": visual_category,
        "overview": gt.get("overview_reference") or f"Tổng quan đối tượng {visual_category} ({sample.get('id')}).",
        "extremes": extremes,
        "why_explanation": (
            gt.get("why_reference") or "Giải thích dựa trên ngữ cảnh văn bản đi kèm."
            if has_ctx
            else "Văn bản không đề cập trực tiếp; chỉ quan sát dữ liệu trên ảnh."
        ),
        "value_added": gt.get("value_added_reference")
        or f"Trực quan hóa thông tin cốt lõi của {visual_category} cho văn bản.",
        "user_query_answer": "Trả lời câu hỏi bổ sung." if sample.get("user_query") else None,
        "raw_or_structured": {"dry_run": True},
    }


def _resolve_sample_image_b64(sample: Dict[str, Any], dataset_dir: Path) -> str:
    if sample.get("image_b64"):
        return str(sample["image_b64"])
    raw_path = sample.get("image_path")
    if not raw_path:
        raise ValueError(f"Mẫu '{sample.get('id')}' thiếu image_path hoặc image_b64.")
    path = Path(raw_path)
    if not path.is_absolute():
        path = dataset_dir / path
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh cho mẫu '{sample.get('id')}': {path}")
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def print_summary_table(summary_rows: List[Dict[str, Any]]) -> None:
    """Print formatted benchmark comparison table (with_context vs image_only) to console."""
    header = (
        f"{'Model':30s} | {'Cat':5s} | {'Mode':12s} | {'N':>3s} | "
        f"{'JSON%':>6s} | {'MaxMin':>6s} | {'WhyRL':>6s} | {'WhyF1':>6s} | "
        f"{'Chk%':>6s} | {'Time(s)':>7s}"
    )
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("BẢNG TỔNG HỢP THỰC NGHIỆM VLM: PHÂN LOẠI ĐỐI TƯỢNG & ABLATION (WITH_CONTEXT vs IMAGE_ONLY)")
    print("=" * len(header))
    print(header)
    print(sep)

    for row in summary_rows:
        model_short = row["model"] if len(row["model"]) <= 30 else row["model"][:27] + "..."
        latency_str = f"{row['avg_latency_s']:7.2f}" if row["avg_latency_s"] is not None else "    -  "
        print(
            f"{model_short:30s} | {row['visual_category']:5s} | {row['context_mode']:12s} | "
            f"{row['num_samples']:3d} | "
            f"{_fmt_metric(row['json_valid_rate'], as_pct=True):>6s} | "
            f"{_fmt_metric(row['extremes_acc'], as_pct=True):>6s} | "
            f"{_fmt_metric(row['why_rouge_l']):>6s} | "
            f"{_fmt_metric(row['why_token_f1']):>6s} | "
            f"{_fmt_metric(row['checklist_score'], as_pct=True):>6s} | "
            f"{latency_str:>7s}"
        )

    # Print Ablation Gain summary per model on ALL
    print(sep)
    by_model_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in summary_rows:
        if row["visual_category"] == "ALL":
            by_model_all.setdefault(row["model"], {})[row["context_mode"]] = row

    has_delta = False
    for model, modes in by_model_all.items():
        if "with_context" in modes and "image_only" in modes:
            if not has_delta:
                print("MỨC CẢI THIỆN KHI BỔ SUNG NGỮ CẢNH VĂN BẢN (Δ = with_context - image_only trên ALL):")
                has_delta = True
            wc, io = modes["with_context"], modes["image_only"]
            parts = []
            for label, key in (
                ("Why ROUGE-L", "why_rouge_l"),
                ("Why Token-F1", "why_token_f1"),
                ("Max/Min Acc", "extremes_acc"),
                ("Checklist", "checklist_score"),
            ):
                if wc.get(key) is not None and io.get(key) is not None:
                    delta = wc[key] - io[key]
                    sign = "+" if delta >= 0 else ""
                    parts.append(f"{label}: {sign}{delta * 100:.1f}%")
            print(f"  • {model}: " + (", ".join(parts) if parts else "Chưa đủ ground truth để tính Δ"))
    print("=" * len(header) + "\n")


def export_benchmark_outputs(
    output_dir: Path,
    detailed_records: List[Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
) -> Dict[str, Path]:
    """Write detailed JSON, summary JSON, and summary CSV reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed_path = output_dir / "detailed_results.json"
    summary_json_path = output_dir / "summary_table.json"
    summary_csv_path = output_dir / "summary_table.csv"

    detailed_path.write_text(
        json.dumps(detailed_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_json_path.write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with summary_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({col: row.get(col) for col in CSV_COLUMNS})

    return {
        "detailed_json": detailed_path,
        "summary_json": summary_json_path,
        "summary_csv": summary_csv_path,
    }


def run_batch_multimodal_benchmark(
    dataset_path: Path,
    models: List[str],
    output_dir: Path,
    categories: Optional[List[str]] = None,
    ablation: str = "both",
    use_llm_judge: bool = False,
    judge_model: str = "google/gemini-3.5-flash-lite",
    api_key: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run batch evaluation across models, categories (chart/map/image), and context modes."""
    raw_samples = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError(f"Tệp dataset '{dataset_path}' phải là mảng JSON không rỗng.")

    allowed_cats = {normalize_visual_category(c) for c in categories} if categories else {"chart", "map", "image"}
    samples = [
        s for s in raw_samples if normalize_visual_category(s.get("visual_category")) in allowed_cats
    ]
    if not samples:
        raise ValueError(f"Không có mẫu nào khớp danh sách loại đối tượng: {sorted(allowed_cats)}")

    if ablation == "both":
        context_modes = ["image_only", "with_context"]
    elif ablation in ("with_context", "image_only"):
        context_modes = [ablation]
    else:
        raise ValueError("Tham số --ablation phải là 'both', 'with_context', hoặc 'image_only'.")

    dataset_dir = dataset_path.parent
    detailed_records: List[Dict[str, Any]] = []

    print(
        f"\n[*] Bắt đầu Batch Benchmark: {len(samples)} mẫu x {len(models)} model x "
        f"{len(context_modes)} chế độ ({', '.join(context_modes)})"
        + (" [DRY-RUN]" if dry_run else "")
    )

    for model in models:
        for sample in samples:
            sample_id = str(sample.get("id") or "unknown")
            v_cat = normalize_visual_category(sample.get("visual_category"))
            gt = sample.get("ground_truth") or {}
            user_query = sample.get("user_query")
            image_b64 = "" if dry_run else _resolve_sample_image_b64(sample, dataset_dir)

            for ctx_mode in context_modes:
                surrounding_ctx = (
                    str(sample.get("surrounding_context") or "").strip()
                    if ctx_mode == "with_context"
                    else ""
                )

                t0 = time.perf_counter()
                error_msg = None
                if dry_run:
                    analysis_dict = _mock_dry_run_analysis(sample, v_cat, ctx_mode)
                else:
                    try:
                        analysis_obj = analyze_visual_element(
                            image_b64=image_b64,
                            visual_category=v_cat,
                            surrounding_context=surrounding_ctx,
                            user_query=user_query,
                            model_name=model,
                            api_key=api_key,
                        )
                        analysis_dict = _dump_model(analysis_obj)
                    except Exception as exc:
                        error_msg = str(exc)
                        analysis_dict = {
                            "visual_category": v_cat,
                            "overview": "",
                            "extremes": None,
                            "why_explanation": "",
                            "value_added": "",
                            "user_query_answer": None,
                            "raw_or_structured": {"parse_error": True, "error": error_msg},
                        }
                latency = round(time.perf_counter() - t0, 3)

                sample_metrics = evaluate_sample(
                    analysis_dict=analysis_dict,
                    gt_dict=gt,
                    visual_category=v_cat,
                    surrounding_context=surrounding_ctx,
                    use_llm_judge=(use_llm_judge and not dry_run and error_msg is None),
                    judge_model=judge_model,
                    api_key=api_key,
                )

                detailed_records.append(
                    {
                        "sample_id": sample_id,
                        "model": model,
                        "visual_category": v_cat,
                        "context_mode": ctx_mode,
                        "latency_s": latency,
                        "error": error_msg,
                        "metrics": sample_metrics,
                        "prediction": analysis_dict,
                        "ground_truth": gt,
                    }
                )

    summary_rows = aggregate_benchmark_records(detailed_records)
    output_files = export_benchmark_outputs(output_dir, detailed_records, summary_rows)
    print_summary_table(summary_rows)

    print("[+] Đã xuất báo cáo thực nghiệm:")
    for key, path in output_files.items():
        print(f"    - {key}: {path}")

    return {
        "summary_rows": summary_rows,
        "detailed_records": detailed_records,
        "output_files": {k: str(v) for k, v in output_files.items()},
    }


def run_benchmark(image_path: Path, gt_path: Path, models: List[str]) -> None:
    """Backward-compatible single-page Layer 2 bounding-box grounding benchmark."""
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
    parser = argparse.ArgumentParser(
        description="Benchmark VLMs across chart/map/image with ablation (with_context vs image_only)"
    )
    parser.add_argument("--dataset", type=Path, help="Path to batch evaluation dataset JSON")
    parser.add_argument("--image", type=Path, help="(Legacy layout mode) Path to single document page image")
    parser.add_argument("--gt", type=Path, help="(Legacy layout mode) Path to single page ground-truth boxes JSON")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="OpenRouter VLM model IDs")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["chart", "map", "image"],
        help="Filter visual categories: chart map image",
    )
    parser.add_argument(
        "--ablation",
        choices=["both", "with_context", "image_only"],
        default="both",
        help="Compare with_context vs image_only (default: both)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/benchmark"),
        help="Output directory for CSV/JSON benchmark reports",
    )
    parser.add_argument("--use-llm-judge", action="store_true", help="Enable optional LLM-as-a-Judge scoring")
    parser.add_argument("--judge-model", default="google/gemini-3.5-flash-lite", help="Judge model ID")
    parser.add_argument("--api-key", default=None, help="Optional OpenRouter API key override")
    parser.add_argument("--dry-run", action="store_true", help="Run pipeline verification with deterministic mocks")
    args = parser.parse_args()

    if args.dataset:
        run_batch_multimodal_benchmark(
            dataset_path=args.dataset,
            models=args.models,
            output_dir=args.output_dir,
            categories=args.categories,
            ablation=args.ablation,
            use_llm_judge=args.use_llm_judge,
            judge_model=args.judge_model,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
    elif args.image and args.gt:
        run_benchmark(args.image, args.gt, args.models)
    else:
        parser.error("Cần truyền --dataset <eval_dataset.json> HOẶC cặp (--image & --gt).")


if __name__ == "__main__":
    main()
