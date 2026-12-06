"""Prepare multimodal instruction fine-tuning data (JSONL) for 1B-3B VLMs (LoRA / QLoRA).

Converts raw annotated samples (image + surrounding_context + optional user_query + ground_truth)
into exact prompt/schema-aligned train.jsonl and val.jsonl splits ready for:
- Qwen2.5-VL-3B-Instruct (format: 'qwen_vl' — OpenAI/TRL/Unsloth/MS-Swift messages schema)
- InternVL2.5-2B / LLaMA-Factory (format: 'sharegpt' — images + conversations schema)

Reuses the exact system & category prompts from `app/core/prompts/` and validates assistant JSON
targets against `app.schemas.models.VisualAnalysisResult` so train & inference stay 100% aligned.

Usage examples:
  # Default Qwen2.5-VL-3B format with 80/20 stratified train/val split
  python -m experiments.prepare_finetune_data \
      --input path/to/raw_dataset.jsonl \
      --output-dir experiments/results/finetune_qwen25vl \
      --format qwen_vl \
      --val-ratio 0.2

  # ShareGPT format for InternVL2.5-2B / LLaMA-Factory + 15% anti-hallucination no-context aug
  python -m experiments.prepare_finetune_data \
      --input path/to/raw_dataset.json \
      --output-dir experiments/results/finetune_internvl \
      --format sharegpt \
      --no-context-aug-ratio 0.15
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.vlm_client import build_visual_analysis_prompt, load_system_prompt
from app.schemas.models import (
    ExtremeItem,
    ExtremesSummary,
    VisualAnalysisResult,
    VisualCategory,
    normalize_visual_category,
)

DEFAULT_OUTPUT_DIR = Path("experiments/results/finetune_data")

NO_CONTEXT_WHY_TEXT = (
    "Văn bản không đề cập trực tiếp nguyên nhân; chỉ ghi nhận xu hướng và số liệu quan sát được trên hình ảnh."
)


def load_raw_samples(input_path: Path) -> List[Dict[str, Any]]:
    """Load raw annotated samples from either a JSON array (.json) or JSON Lines (.jsonl) file."""
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu đầu vào: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Tệp dữ liệu '{input_path}' bị rỗng.")

    if input_path.suffix.lower() == ".jsonl":
        items: List[Dict[str, Any]] = []
        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi JSONL dòng {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Dòng {line_no} phải là JSON object.")
            items.append(obj)
        return items

    parsed = json.loads(raw_text)
    if isinstance(parsed, dict) and isinstance(parsed.get("samples"), list):
        return parsed["samples"]
    if not isinstance(parsed, list):
        raise ValueError(f"Tệp '{input_path}' phải là mảng JSON hoặc .jsonl.")
    return parsed


def _build_assistant_target_json(
    sample: Dict[str, Any],
    category: VisualCategory,
    drop_context: bool = False,
) -> Dict[str, Any]:
    """Normalize sample ground_truth into the exact category JSON schema expected by our prompts."""
    gt: Dict[str, Any] = sample.get("ground_truth") or {}
    if not isinstance(gt, dict):
        raise ValueError(f"Mẫu '{sample.get('id')}' có ground_truth không phải dict.")

    # Resolve extremes from either nested 'extremes' or flat benchmark keys (max_target/min_target)
    raw_ext = gt.get("extremes") or gt.get("extremes_and_ranking")
    highest: Optional[ExtremeItem] = None
    lowest: Optional[ExtremeItem] = None

    if isinstance(raw_ext, dict):
        hi_raw = raw_ext.get("highest_or_best") or raw_ext.get("max")
        lo_raw = raw_ext.get("lowest_or_worst") or raw_ext.get("min")
        if isinstance(hi_raw, dict) and hi_raw.get("target"):
            highest = ExtremeItem(
                target=str(hi_raw.get("target", "")).strip(),
                value=None if hi_raw.get("value") is None else str(hi_raw.get("value")).strip(),
                reason_or_note=str(hi_raw.get("reason_or_note") or "").strip(),
            )
        if isinstance(lo_raw, dict) and lo_raw.get("target"):
            lowest = ExtremeItem(
                target=str(lo_raw.get("target", "")).strip(),
                value=None if lo_raw.get("value") is None else str(lo_raw.get("value")).strip(),
                reason_or_note=str(lo_raw.get("reason_or_note") or "").strip(),
            )

    if highest is None and gt.get("max_target") is not None:
        highest = ExtremeItem(
            target=str(gt["max_target"]).strip(),
            value=None if gt.get("max_value") is None else str(gt["max_value"]).strip(),
            reason_or_note=str(gt.get("max_note") or "Đạt giá trị cao nhất / nổi bật nhất trong hình.").strip(),
        )
    if lowest is None and gt.get("min_target") is not None:
        lowest = ExtremeItem(
            target=str(gt["min_target"]).strip(),
            value=None if gt.get("min_value") is None else str(gt["min_value"]).strip(),
            reason_or_note=str(gt.get("min_note") or "Đạt giá trị thấp nhất / ít nổi bật nhất trong hình.").strip(),
        )

    extremes_obj = ExtremesSummary(highest_or_best=highest, lowest_or_worst=lowest) if (highest or lowest) else None

    overview = str(
        gt.get("overview")
        or gt.get("overview_reference")
        or gt.get("depicted_content")
        or f"Phân tích thành phần {category} trong tài liệu."
    ).strip()

    why_explanation = (
        NO_CONTEXT_WHY_TEXT
        if drop_context
        else str(
            gt.get("why_explanation")
            or gt.get("why_reference")
            or gt.get("why_or_context_note")
            or NO_CONTEXT_WHY_TEXT
        ).strip()
    )

    value_added = str(
        gt.get("value_added")
        or gt.get("value_added_reference")
        or gt.get("value_added_to_text")
        or gt.get("role_in_document")
        or "Trực quan hóa dữ liệu và bổ sung ngữ cảnh cho nội dung văn bản."
    ).strip()

    user_query = sample.get("user_query") or sample.get("question")
    user_query_answer = gt.get("user_query_answer")
    if not user_query:
        user_query_answer = None
    elif user_query_answer is not None:
        user_query_answer = str(user_query_answer).strip() or None

    raw_details = gt.get("key_details")
    key_details = (
        [str(x).strip() for x in raw_details if str(x).strip()]
        if isinstance(raw_details, list)
        else []
    )

    # Validate via Pydantic VisualAnalysisResult to guarantee schema integrity
    validated = VisualAnalysisResult(
        visual_category=category,
        chart_type=gt.get("chart_type"),
        map_type=gt.get("map_type"),
        legend_and_scale=gt.get("legend_and_scale"),
        overview=overview,
        extremes=extremes_obj,
        trend_or_distribution=str(
            gt.get("trend_or_distribution")
            or gt.get("trend_and_comparison")
            or gt.get("spatial_distribution")
            or ""
        ).strip(),
        why_explanation=why_explanation,
        value_added=value_added,
        key_details=key_details,
        user_query_answer=user_query_answer,
        raw_or_structured={},
    )

    ext_dict = None
    if validated.extremes:
        ext_dict = {
            "highest_or_best": (
                {
                    "target": validated.extremes.highest_or_best.target,
                    "value": validated.extremes.highest_or_best.value,
                    "reason_or_note": validated.extremes.highest_or_best.reason_or_note,
                }
                if validated.extremes.highest_or_best
                else None
            ),
            "lowest_or_worst": (
                {
                    "target": validated.extremes.lowest_or_worst.target,
                    "value": validated.extremes.lowest_or_worst.value,
                    "reason_or_note": validated.extremes.lowest_or_worst.reason_or_note,
                }
                if validated.extremes.lowest_or_worst
                else None
            ),
        }

    # Emit exact prompt-aligned JSON structure for each visual category
    if category == "chart":
        return {
            "visual_category": "chart",
            "chart_type": validated.chart_type or "Chart",
            "legend_and_scale": validated.legend_and_scale or "Đọc trực tiếp từ trục tọa độ và chú giải trên biểu đồ.",
            "overview": validated.overview,
            "extremes": ext_dict,
            "trend_and_comparison": validated.trend_or_distribution or "So sánh sự chênh lệch giữa các hạng mục.",
            "why_explanation": validated.why_explanation,
            "value_added": validated.value_added,
            "data_table_summary": gt.get("data_table_summary") or [],
            "user_query_answer": validated.user_query_answer,
        }

    if category == "map":
        return {
            "visual_category": "map",
            "map_type": validated.map_type or "Map",
            "legend_and_scale": validated.legend_and_scale or "Đọc theo thang màu và ký hiệu chú giải trên bản đồ.",
            "overview": validated.overview,
            "extremes": ext_dict,
            "spatial_distribution": validated.trend_or_distribution or "Thể hiện phân bố không gian theo từng vùng.",
            "why_explanation": validated.why_explanation,
            "value_added": validated.value_added,
            "regions_summary": gt.get("regions_summary") or [],
            "user_query_answer": validated.user_query_answer,
        }

    return {
        "visual_category": "image",
        "overview": validated.overview,
        "key_details": validated.key_details,
        "information_conveyed": str(gt.get("information_conveyed") or validated.overview).strip(),
        "value_added": validated.value_added,
        "why_explanation": validated.why_explanation,
        "user_query_answer": validated.user_query_answer,
    }


def _resolve_image_ref(
    sample: Dict[str, Any],
    input_dir: Path,
    image_root: Optional[Path],
    verify_images: bool,
) -> Optional[str]:
    raw_img = str(sample.get("image_path") or sample.get("image") or "").strip()
    if not raw_img:
        return None
    img_path = Path(raw_img)
    if not img_path.is_absolute():
        base = image_root if image_root is not None else input_dir
        resolved = (base / img_path).resolve()
    else:
        resolved = img_path

    if verify_images and not resolved.exists():
        return None

    # Keep portable POSIX-style string path when relative, or resolved POSIX string
    if image_root is not None:
        return resolved.as_posix()
    return raw_img.replace("\\", "/")


def format_training_record(
    sample: Dict[str, Any],
    image_ref: str,
    output_format: str,
    system_prompt: str,
    drop_context: bool = False,
) -> Dict[str, Any]:
    """Format a single sample into Qwen2.5-VL messages or ShareGPT/InternVL format."""
    category = normalize_visual_category(sample.get("visual_category"))
    surrounding_ctx = "" if drop_context else str(sample.get("surrounding_context") or "").strip()
    user_query = sample.get("user_query") or sample.get("question")

    _, user_prompt = build_visual_analysis_prompt(
        visual_category=category,
        surrounding_context=surrounding_ctx,
        user_query=user_query,
    )
    target_json = _build_assistant_target_json(sample, category=category, drop_context=drop_context)
    assistant_text = json.dumps(target_json, ensure_ascii=False)

    sample_id = str(sample.get("id") or "sample")
    if drop_context:
        sample_id = f"{sample_id}__no_ctx"

    if output_format == "sharegpt":
        return {
            "id": sample_id,
            "visual_category": category,
            "has_context": not drop_context and bool(surrounding_ctx),
            "images": [image_ref],
            "conversations": [
                {"from": "system", "value": system_prompt},
                {"from": "human", "value": f"<image>\n{user_prompt}"},
                {"from": "gpt", "value": assistant_text},
            ],
        }

    # Default: 'qwen_vl' (compatible with Qwen2.5-VL-3B via TRL, Unsloth, MS-Swift, LLaMA-Factory)
    return {
        "id": sample_id,
        "visual_category": category,
        "has_context": not drop_context and bool(surrounding_ctx),
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_ref},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {"role": "assistant", "content": assistant_text},
        ],
    }


def stratified_train_val_split(
    records: List[Dict[str, Any]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split records into train and val stratified by visual_category (chart/map/image)."""
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio phải nằm trong khoảng [0.0, 1.0).")
    if val_ratio == 0.0:
        return list(records), []

    rng = random.Random(seed)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cat[rec["visual_category"]].append(rec)

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []

    for cat in sorted(by_cat.keys()):
        group = list(by_cat[cat])
        rng.shuffle(group)
        if len(group) == 1:
            train_records.extend(group)
            continue
        n_val = max(1, int(round(len(group) * val_ratio)))
        n_val = min(n_val, len(group) - 1)
        val_records.extend(group[:n_val])
        train_records.extend(group[n_val:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def prepare_finetune_dataset(
    input_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    output_format: str = "qwen_vl",
    val_ratio: float = 0.2,
    seed: int = 42,
    image_root: Optional[Path] = None,
    verify_images: bool = False,
    no_context_aug_ratio: float = 0.0,
) -> Dict[str, Any]:
    """Convert raw annotated dataset into train.jsonl, val.jsonl, and dataset_stats.json."""
    if output_format not in ("qwen_vl", "sharegpt"):
        raise ValueError("output_format phải là 'qwen_vl' hoặc 'sharegpt'.")
    if not (0.0 <= no_context_aug_ratio <= 1.0):
        raise ValueError("no_context_aug_ratio phải nằm trong khoảng [0.0, 1.0].")

    raw_samples = load_raw_samples(input_path)
    system_prompt = load_system_prompt()
    input_dir = input_path.parent

    valid_base_pairs: List[Tuple[Dict[str, Any], str]] = []
    skipped_missing_images: List[str] = []

    for sample in raw_samples:
        img_ref = _resolve_image_ref(sample, input_dir, image_root, verify_images)
        if img_ref is None:
            skipped_missing_images.append(str(sample.get("id") or "unknown"))
            continue
        valid_base_pairs.append((sample, img_ref))

    if not valid_base_pairs:
        raise ValueError("Không có mẫu hợp lệ nào để chuyển đổi (kiểm tra đường dẫn ảnh hoặc dữ liệu đầu vào).")

    # Split base samples FIRST so augmented no-context copies never leak across train/val!
    base_records = [
        format_training_record(sample, img_ref, output_format, system_prompt, drop_context=False)
        for sample, img_ref in valid_base_pairs
    ]
    sample_lookup = {
        str(sample.get("id") or "sample"): (sample, img_ref)
        for sample, img_ref in valid_base_pairs
    }

    train_records, val_records = stratified_train_val_split(base_records, val_ratio=val_ratio, seed=seed)

    # Optional anti-hallucination augmentation ONLY on the training split (prevents train/val leakage)
    aug_count = 0
    if no_context_aug_ratio > 0.0 and train_records:
        rng = random.Random(seed + 101)
        candidates = [r for r in train_records if r.get("has_context")]
        n_aug = max(1, int(round(len(candidates) * no_context_aug_ratio))) if candidates else 0
        chosen = rng.sample(candidates, k=min(n_aug, len(candidates)))
        for rec in chosen:
            pair = sample_lookup.get(rec["id"])
            if not pair:
                continue
            sample, img_ref = pair
            train_records.append(
                format_training_record(sample, img_ref, output_format, system_prompt, drop_context=True)
            )
            aug_count += 1
        rng.shuffle(train_records)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    stats_path = output_dir / "dataset_stats.json"

    _write_jsonl(train_path, train_records)
    _write_jsonl(val_path, val_records)

    stats = {
        "input_path": str(input_path),
        "output_format": output_format,
        "seed": seed,
        "val_ratio": val_ratio,
        "total_input_samples": len(raw_samples),
        "skipped_missing_images": len(skipped_missing_images),
        "train_count": len(train_records),
        "train_no_context_aug_added": aug_count,
        "val_count": len(val_records),
        "train_by_category": dict(Counter(r["visual_category"] for r in train_records)),
        "val_by_category": dict(Counter(r["visual_category"] for r in val_records)),
        "files": {
            "train_jsonl": str(train_path),
            "val_jsonl": str(val_path),
            "stats_json": str(stats_path),
        },
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"CHUẨN BỊ DỮ LIỆU FINE-TUNE LORA/QLORA ({output_format.upper()})")
    print("=" * 72)
    print(f"  • Tổng mẫu hợp lệ : {len(valid_base_pairs)} (bỏ qua thiếu ảnh: {len(skipped_missing_images)})")
    print(f"  • Tập Train       : {len(train_records)} mẫu {stats['train_by_category']} (gồm +{aug_count} mẫu no-context aug)")
    print(f"  • Tập Val         : {len(val_records)} mẫu {stats['val_by_category']}")
    print(f"  • Đầu ra          : {train_path} | {val_path}")
    print("=" * 72 + "\n")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert annotated chart/map/image dataset into LoRA/QLoRA instruction JSONL (train/val)"
    )
    parser.add_argument("--input", required=True, type=Path, help="Input dataset (.json or .jsonl)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for train.jsonl, val.jsonl, dataset_stats.json",
    )
    parser.add_argument(
        "--format",
        choices=["qwen_vl", "sharegpt"],
        default="qwen_vl",
        help="qwen_vl (Qwen2.5-VL-3B via TRL/Unsloth) or sharegpt (InternVL2.5-2B / LLaMA-Factory)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional root directory to resolve relative image paths")
    parser.add_argument("--verify-images", action="store_true", help="Skip samples whose image file does not exist")
    parser.add_argument(
        "--no-context-aug-ratio",
        type=float,
        default=0.0,
        help="Optional ratio (0..1) of train samples duplicated without context to teach anti-hallucination",
    )
    args = parser.parse_args()

    prepare_finetune_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        output_format=args.format,
        val_ratio=args.val_ratio,
        seed=args.seed,
        image_root=args.image_root,
        verify_images=args.verify_images,
        no_context_aug_ratio=args.no_context_aug_ratio,
    )


if __name__ == "__main__":
    main()
