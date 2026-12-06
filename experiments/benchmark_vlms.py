"""Batch VLM Benchmark & 3-Configuration Ablation Study across chart, map, and image.

Compares 3 core thesis configurations on a JSON or JSONL evaluation dataset:
  1. small_vlm_image_only   : Small VLM (1B-3B, PRIMARY_VLM_MODEL) WITHOUT text context
  2. small_vlm_with_context : Small VLM (1B-3B, PRIMARY_VLM_MODEL) WITH surrounding_context
  3. gemini_flash_benchmark : Gemini Flash (BENCHMARK_GEMINI_MODEL) reference upper-bound
  (Optional 4th config when --small-lora-adapter is passed: small_vlm_lora_with_context)

Outputs:
  - Formatted comparison table & delta summary printed to console
  - experiments/results/detailed_results.json
  - experiments/results/summary_table.json
  - experiments/results/summary_table.csv (UTF-8 BOM, Excel-ready)

Usage examples:
  python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.jsonl
  python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.json --use-llm-judge
  python -m experiments.benchmark_vlms --dataset path/to/eval_dataset.json --dry-run
  python -m experiments.benchmark_vlms --image path/to/page.png --gt path/to/gt.json
"""

import argparse
import base64
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import (
    BENCHMARK_API_KEY,
    BENCHMARK_GEMINI_MODEL,
    OPENROUTER_API_KEY,
    PRIMARY_VLM_LORA_ADAPTER,
    PRIMARY_VLM_MODEL,
)
from app.core.layout_analyzer import detect_page_layout
from app.core.vlm_client import analyze_visual_element, analyze_visual_element_benchmark
from app.schemas.models import normalize_visual_category
from experiments.metrics import (
    aggregate_benchmark_records,
    evaluate_detection_f1,
    evaluate_sample,
)

DEFAULT_MODELS: List[str] = [
    PRIMARY_VLM_MODEL,
    BENCHMARK_GEMINI_MODEL,
]

DEFAULT_OUTPUT_DIR = Path("experiments/results")

CSV_COLUMNS: List[str] = [
    "config_name",
    "model",
    "model_role",
    "context_mode",
    "visual_category",
    "num_samples",
    "json_valid_rate",
    "extremes_acc",
    "max_target_acc",
    "max_value_acc",
    "min_target_acc",
    "min_value_acc",
    "why_rule_score",
    "why_rouge_l",
    "why_token_f1",
    "why_keyword_cov",
    "value_added_rule_score",
    "value_added_rouge_l",
    "explanation_quality_score",
    "checklist_score",
    "judge_overall",
    "avg_latency_ms",
]

_BENCHMARK_MODEL_HINTS = ("gemini", "gpt-4", "gpt-5", "claude")


def _infer_model_role(model_name: str, benchmark_model: str = BENCHMARK_GEMINI_MODEL) -> str:
    """Route reference large models to the benchmark client and 1B-3B/LoRA models to the primary client."""
    lowered = (model_name or "").strip().lower()
    if lowered == (benchmark_model or "").strip().lower():
        return "benchmark"
    if any(hint in lowered for hint in _BENCHMARK_MODEL_HINTS):
        return "benchmark"
    return "primary"


def _has_benchmark_judge_key(explicit_key: Optional[str] = None) -> bool:
    key = (explicit_key or "").strip() or BENCHMARK_API_KEY or OPENROUTER_API_KEY
    return bool(key and key != "your_openrouter_api_key_here")


def _dump_model(model_obj: Any) -> Dict[str, Any]:
    if hasattr(model_obj, "model_dump"):
        return model_obj.model_dump()
    if hasattr(model_obj, "dict"):
        return model_obj.dict()
    return dict(model_obj)


def _fmt_metric(val: Optional[float], as_pct: bool = False, digits: int = 3) -> str:
    if val is None:
        return "   -  "
    if as_pct:
        return f"{val * 100:5.1f}%"
    return f"{val:6.{digits}f}"


def load_eval_dataset(dataset_path: Path) -> List[Dict[str, Any]]:
    """Load evaluation samples from either a JSON array (.json) or JSON Lines (.jsonl) file."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dataset: {dataset_path}")

    raw_text = dataset_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Tệp dataset '{dataset_path}' bị rỗng.")

    if dataset_path.suffix.lower() == ".jsonl":
        items: List[Dict[str, Any]] = []
        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi cú pháp JSONL tại dòng {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Dòng {line_no} trong '{dataset_path}' phải là JSON object.")
            items.append(obj)
        return items

    parsed = json.loads(raw_text)
    if isinstance(parsed, dict) and isinstance(parsed.get("samples"), list):
        return parsed["samples"]
    if not isinstance(parsed, list):
        raise ValueError(f"Tệp dataset '{dataset_path}' phải là mảng JSON hoặc tệp .jsonl.")
    return parsed


def build_default_configurations(
    small_model: str = PRIMARY_VLM_MODEL,
    benchmark_model: str = BENCHMARK_GEMINI_MODEL,
    small_lora_adapter: Optional[str] = PRIMARY_VLM_LORA_ADAPTER,
    include_benchmark_no_context: bool = False,
) -> List[Dict[str, Any]]:
    """Build the 3 core thesis benchmark configurations (+ optional LoRA config)."""
    configs: List[Dict[str, Any]] = [
        {
            "config_name": "small_vlm_image_only",
            "model": small_model,
            "model_role": "primary",
            "context_mode": "image_only",
            "lora_adapter": None,
        },
        {
            "config_name": "small_vlm_with_context",
            "model": small_model,
            "model_role": "primary",
            "context_mode": "with_context",
            "lora_adapter": None,
        },
    ]

    if small_lora_adapter and small_lora_adapter.strip():
        configs.append(
            {
                "config_name": "small_vlm_lora_with_context",
                "model": small_model,
                "model_role": "primary",
                "context_mode": "with_context",
                "lora_adapter": small_lora_adapter.strip(),
            }
        )

    if include_benchmark_no_context:
        configs.append(
            {
                "config_name": "gemini_flash_image_only",
                "model": benchmark_model,
                "model_role": "benchmark",
                "context_mode": "image_only",
                "lora_adapter": None,
            }
        )

    configs.append(
        {
            "config_name": "gemini_flash_benchmark",
            "model": benchmark_model,
            "model_role": "benchmark",
            "context_mode": "with_context",
            "lora_adapter": None,
        }
    )
    return configs


def _mock_dry_run_analysis(
    sample: Dict[str, Any],
    visual_category: str,
    config_name: str,
    context_mode: str,
) -> Dict[str, Any]:
    """Deterministic mock response simulating realistic 3-config performance for --dry-run."""
    gt = sample.get("ground_truth") or {}
    has_ctx = context_mode == "with_context"
    is_benchmark = "gemini" in config_name or "benchmark" in config_name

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

    if not has_ctx:
        why_text = "Văn bản không đề cập trực tiếp nguyên nhân; chỉ quan sát chênh lệch trên ảnh."
    elif is_benchmark:
        why_text = gt.get("why_reference") or "Giải thích đầy đủ nguyên nhân dựa trên ngữ cảnh văn bản."
    else:
        # Small VLM with context captures main cause closely
        ref = str(gt.get("why_reference") or "").strip()
        why_text = ref if ref else "Giải thích nguyên nhân bám sát ngữ cảnh văn bản."

    return {
        "visual_category": visual_category,
        "overview": gt.get("overview_reference") or f"Tổng quan {visual_category} cho mẫu {sample.get('id')}.",
        "extremes": extremes,
        "why_explanation": why_text,
        "value_added": gt.get("value_added_reference")
        or f"Trực quan hóa thông tin cốt lõi của {visual_category} bổ sung cho văn bản.",
        "user_query_answer": "Trả lời câu hỏi bổ sung." if (sample.get("user_query") or sample.get("question")) else None,
        "raw_or_structured": {"dry_run": True, "config_name": config_name},
    }


def _resolve_sample_image_b64(sample: Dict[str, Any], dataset_dir: Path) -> str:
    if sample.get("image_b64"):
        return str(sample["image_b64"])
    raw_path = sample.get("image_path") or sample.get("image")
    if not raw_path:
        raise ValueError(f"Mẫu '{sample.get('id')}' thiếu image_path hoặc image_b64.")
    path = Path(raw_path)
    if not path.is_absolute():
        path = dataset_dir / path
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh cho mẫu '{sample.get('id')}': {path}")
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def print_summary_table(summary_rows: List[Dict[str, Any]]) -> None:
    """Print formatted 3-configuration comparison table (including latency_ms) to console."""
    header = (
        f"{'Config':26s} | {'Cat':5s} | {'N':>3s} | "
        f"{'JSON%':>6s} | {'MaxMin':>6s} | {'WhyScr':>6s} | {'ValScr':>6s} | "
        f"{'Qual':>6s} | {'Judge':>5s} | {'Lat(ms)':>8s}"
    )
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("BẢNG TỔNG HỢP THỰC NGHIỆM: SMALL VLM (NO-CTX vs WITH-CTX) vs GEMINI FLASH BENCHMARK")
    print("=" * len(header))
    print(header)
    print(sep)

    for row in summary_rows:
        cfg_short = row["config_name"] if len(row["config_name"]) <= 26 else row["config_name"][:23] + "..."
        judge_str = f"{row['judge_overall']:5.2f}" if row["judge_overall"] is not None else "  -  "
        lat_str = f"{row['avg_latency_ms']:8.1f}" if row["avg_latency_ms"] is not None else "    -   "
        print(
            f"{cfg_short:26s} | {row['visual_category']:5s} | {row['num_samples']:3d} | "
            f"{_fmt_metric(row['json_valid_rate'], as_pct=True):>6s} | "
            f"{_fmt_metric(row['extremes_acc'], as_pct=True):>6s} | "
            f"{_fmt_metric(row['why_rule_score']):>6s} | "
            f"{_fmt_metric(row['value_added_rule_score']):>6s} | "
            f"{_fmt_metric(row['explanation_quality_score']):>6s} | "
            f"{judge_str:>5s} | "
            f"{lat_str:>8s}"
        )

    # Highlight core 3-configuration comparisons on ALL
    all_by_cfg = {row["config_name"]: row for row in summary_rows if row["visual_category"] == "ALL"}
    if "small_vlm_image_only" in all_by_cfg and "small_vlm_with_context" in all_by_cfg:
        print(sep)
        s_no = all_by_cfg["small_vlm_image_only"]
        s_ctx = all_by_cfg["small_vlm_with_context"]
        d_why = (s_ctx["why_rule_score"] or 0.0) - (s_no["why_rule_score"] or 0.0)
        d_qual = (s_ctx["explanation_quality_score"] or 0.0) - (s_no["explanation_quality_score"] or 0.0)
        print(
            f"  [Ablation Small VLM] with_context vs image_only (ALL): "
            f"Δ WhyScore = {d_why:+.3f}, Δ QualScore = {d_qual:+.3f}"
        )
    if "small_vlm_with_context" in all_by_cfg and "gemini_flash_benchmark" in all_by_cfg:
        s_ctx = all_by_cfg["small_vlm_with_context"]
        gem = all_by_cfg["gemini_flash_benchmark"]
        gap_qual = (s_ctx["explanation_quality_score"] or 0.0) - (gem["explanation_quality_score"] or 0.0)
        gap_mm = (s_ctx["extremes_acc"] or 0.0) - (gem["extremes_acc"] or 0.0)
        print(
            f"  [vs Benchmark] small_vlm_with_context vs gemini_flash_benchmark (ALL): "
            f"Δ Max/Min = {gap_mm * 100:+.1f}%, Δ QualScore = {gap_qual:+.3f}, "
            f"Latency = {s_ctx['avg_latency_ms']:.1f}ms vs {gem['avg_latency_ms']:.1f}ms"
        )
    print("=" * len(header) + "\n")


def export_benchmark_outputs(
    output_dir: Path,
    detailed_records: List[Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
) -> Dict[str, Path]:
    """Write detailed JSON, summary JSON, and summary CSV reports into experiments/results/."""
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
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    small_model: str = PRIMARY_VLM_MODEL,
    benchmark_model: str = BENCHMARK_GEMINI_MODEL,
    small_lora_adapter: Optional[str] = PRIMARY_VLM_LORA_ADAPTER,
    models: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    ablation: str = "default3",
    use_llm_judge: Optional[bool] = None,
    judge_model: str = BENCHMARK_GEMINI_MODEL,
    api_key: Optional[str] = None,
    benchmark_api_key: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run batch evaluation on JSON/JSONL dataset comparing 3 core configurations (or custom list)."""
    raw_samples = load_eval_dataset(dataset_path)
    if not raw_samples:
        raise ValueError(f"Tệp dataset '{dataset_path}' không có mẫu nào.")

    allowed_cats = {normalize_visual_category(c) for c in categories} if categories else {"chart", "map", "image"}
    samples = [
        s for s in raw_samples if normalize_visual_category(s.get("visual_category")) in allowed_cats
    ]
    if not samples:
        raise ValueError(f"Không có mẫu nào khớp danh sách loại đối tượng: {sorted(allowed_cats)}")

    # Build execution configurations
    if models:
        # Custom model override mode (backward-compatible with --models)
        modes = ["image_only", "with_context"] if ablation in ("both", "default3") else [ablation]
        configs: List[Dict[str, Any]] = []
        for m in models:
            role = _infer_model_role(m, benchmark_model)
            for cm in modes:
                short = m.split("/")[-1][:14]
                configs.append(
                    {
                        "config_name": f"{short}_{cm}",
                        "model": m,
                        "model_role": role,
                        "context_mode": cm,
                        "lora_adapter": small_lora_adapter if role == "primary" else None,
                    }
                )
    else:
        configs = build_default_configurations(
            small_model=small_model,
            benchmark_model=benchmark_model,
            small_lora_adapter=small_lora_adapter,
            include_benchmark_no_context=(ablation == "all4"),
        )

    # Auto-enable Gemini Flash judge if explicitly requested, or if configured & not dry_run
    if use_llm_judge is None:
        effective_judge = (not dry_run) and _has_benchmark_judge_key(benchmark_api_key or api_key)
    else:
        effective_judge = bool(use_llm_judge) and (not dry_run)

    dataset_dir = dataset_path.parent
    detailed_records: List[Dict[str, Any]] = []

    print(
        f"\n[*] Bắt đầu Batch Benchmark: {len(samples)} mẫu x {len(configs)} cấu hình "
        f"({', '.join(c['config_name'] for c in configs)}) | "
        f"Judge={'Gemini Flash' if effective_judge else 'Rule/Keyword/Overlap Fallback'}"
        + (" [DRY-RUN]" if dry_run else "")
    )

    for cfg in configs:
        cfg_name = cfg["config_name"]
        model = cfg["model"]
        model_role = cfg["model_role"]
        ctx_mode = cfg["context_mode"]
        lora_adapter = cfg.get("lora_adapter")

        for sample in samples:
            sample_id = str(sample.get("id") or "unknown")
            v_cat = normalize_visual_category(sample.get("visual_category"))
            gt = sample.get("ground_truth") or {}
            user_query = sample.get("user_query") or sample.get("question")
            image_b64 = "" if dry_run else _resolve_sample_image_b64(sample, dataset_dir)
            surrounding_ctx = (
                str(sample.get("surrounding_context") or "").strip()
                if ctx_mode == "with_context"
                else ""
            )

            t0 = time.perf_counter()
            error_msg = None
            if dry_run:
                analysis_dict = _mock_dry_run_analysis(sample, v_cat, cfg_name, ctx_mode)
            else:
                try:
                    if model_role == "benchmark":
                        analysis_obj = analyze_visual_element_benchmark(
                            image_b64=image_b64,
                            visual_category=v_cat,
                            surrounding_context=surrounding_ctx,
                            user_query=user_query,
                            model_name=model,
                            api_key=benchmark_api_key or api_key,
                        )
                    else:
                        analysis_obj = analyze_visual_element(
                            image_b64=image_b64,
                            visual_category=v_cat,
                            surrounding_context=surrounding_ctx,
                            user_query=user_query,
                            model_name=model,
                            api_key=api_key,
                            role="primary",
                            lora_adapter=lora_adapter,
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
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            sample_metrics = evaluate_sample(
                analysis_dict=analysis_dict,
                gt_dict=gt,
                visual_category=v_cat,
                surrounding_context=surrounding_ctx,
                use_llm_judge=(effective_judge and error_msg is None),
                judge_model=judge_model,
                api_key=benchmark_api_key or api_key,
            )

            detailed_records.append(
                {
                    "sample_id": sample_id,
                    "config_name": cfg_name,
                    "model": model,
                    "model_role": model_role,
                    "lora_adapter": lora_adapter,
                    "visual_category": v_cat,
                    "context_mode": ctx_mode,
                    "latency_ms": latency_ms,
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred_boxes = [p.get("box_2d", [0, 0, 0, 0]) for p in preds]
        scores = evaluate_detection_f1(pred_boxes, gt_boxes, iou_threshold=0.5)
        print(
            f"{model:35s} | Boxes={len(pred_boxes):2d} | "
            f"F1@0.5={scores['f1']:.3f} | mIoU={scores['mean_iou']:.3f} | "
            f"Latency={elapsed_ms:.1f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Small VLM (no-context vs with-context) vs Gemini Flash benchmark on JSON/JSONL dataset"
    )
    parser.add_argument("--dataset", type=Path, help="Path to JSON or JSONL evaluation dataset")
    parser.add_argument("--image", type=Path, help="(Legacy layout mode) Path to single document page image")
    parser.add_argument("--gt", type=Path, help="(Legacy layout mode) Path to single page ground-truth boxes JSON")
    parser.add_argument(
        "--small-model",
        default=PRIMARY_VLM_MODEL,
        help="Primary 1B-3B VLM model ID (default: PRIMARY_VLM_MODEL)",
    )
    parser.add_argument(
        "--small-lora-adapter",
        default=PRIMARY_VLM_LORA_ADAPTER,
        help="Optional fine-tuned LoRA adapter path/name for an extra comparison config",
    )
    parser.add_argument(
        "--benchmark-model",
        default=BENCHMARK_GEMINI_MODEL,
        help="Reference Gemini Flash benchmark model ID (default: BENCHMARK_GEMINI_MODEL)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional custom list of models (overrides default 3-config setup)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["chart", "map", "image"],
        help="Filter visual categories: chart map image",
    )
    parser.add_argument(
        "--ablation",
        choices=["default3", "all4", "both", "with_context", "image_only"],
        default="default3",
        help="default3: Small(no-ctx), Small(with-ctx), Gemini(bench); all4 adds Gemini(no-ctx)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for JSON/CSV reports (default: experiments/results)",
    )
    judge_group = parser.add_mutually_exclusive_group()
    judge_group.add_argument("--use-llm-judge", action="store_true", help="Force enable Gemini Flash judge")
    judge_group.add_argument("--no-judge", action="store_true", help="Disable LLM judge; use rule/keyword/overlap fallback")
    parser.add_argument("--judge-model", default=BENCHMARK_GEMINI_MODEL, help="Gemini judge model ID")
    parser.add_argument("--api-key", default=None, help="Optional API key override for primary model")
    parser.add_argument("--benchmark-api-key", default=None, help="Optional API key override for benchmark/judge model")
    parser.add_argument("--dry-run", action="store_true", help="Run offline pipeline verification with deterministic mocks")
    args = parser.parse_args()

    if args.use_llm_judge:
        judge_flag: Optional[bool] = True
    elif args.no_judge:
        judge_flag = False
    else:
        judge_flag = None

    if args.dataset:
        run_batch_multimodal_benchmark(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            small_model=args.small_model,
            benchmark_model=args.benchmark_model,
            small_lora_adapter=args.small_lora_adapter,
            models=args.models,
            categories=args.categories,
            ablation=args.ablation,
            use_llm_judge=judge_flag,
            judge_model=args.judge_model,
            api_key=args.api_key,
            benchmark_api_key=args.benchmark_api_key,
            dry_run=args.dry_run,
        )
    elif args.image and args.gt:
        run_benchmark(args.image, args.gt, args.models or DEFAULT_MODELS)
    else:
        parser.error("Cần truyền --dataset <eval_dataset.json|jsonl> HOẶC cặp (--image & --gt).")


if __name__ == "__main__":
    main()
