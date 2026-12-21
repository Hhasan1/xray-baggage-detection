"""Prepare, validate, and split OPIXray into stratified train/val/test sets in YOLO format.

Supports both:
  1. Pre-converted YOLO archive structure (images/train2020, labels/train2020, images/val2020, labels/val2020)
  2. Raw OPIXray format ([image_name, category, x1, y1, x2, y2] annotation txt files)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import (
    CLASS_ALIASES,
    CLASS_NAME_TO_ID,
    CLASS_NAMES,
    DATA_YAML_PATH,
    RAW_DATA_DIR,
    YOLO_DATA_DIR,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sanitize_yolo_label_lines(label_path: Path) -> tuple[list[str], list[int], int]:
    """Validate and clamp YOLO label lines. Returns (valid_lines, class_ids, skipped_boxes)."""
    valid_lines: list[str] = []
    class_ids: list[int] = []
    skipped = 0

    if not label_path.exists():
        return valid_lines, class_ids, skipped

    for raw_line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
        except ValueError:
            skipped += 1
            continue

        if cls_id < 0 or cls_id >= len(CLASS_NAMES):
            skipped += 1
            continue

        # Clamp box inside [0, 1]
        x1 = max(0.0, min(1.0, xc - bw / 2.0))
        y1 = max(0.0, min(1.0, yc - bh / 2.0))
        x2 = max(0.0, min(1.0, xc + bw / 2.0))
        y2 = max(0.0, min(1.0, yc + bh / 2.0))

        new_w = x2 - x1
        new_h = y2 - y1
        if new_w <= 1e-4 or new_h <= 1e-4:
            skipped += 1
            continue

        new_xc = (x1 + x2) / 2.0
        new_yc = (y1 + y2) / 2.0
        valid_lines.append(f"{cls_id} {new_xc:.6f} {new_yc:.6f} {new_w:.6f} {new_h:.6f}")
        class_ids.append(cls_id)

    return valid_lines, class_ids, skipped


def convert_raw_annotation_to_yolo(ann_path: Path, img_path: Path) -> tuple[list[str], list[int], int]:
    """Convert raw OPIXray annotation ([image_name, category, x1, y1, x2, y2]) to YOLO lines."""
    valid_lines: list[str] = []
    class_ids: list[int] = []
    skipped = 0

    if not ann_path.exists():
        return valid_lines, class_ids, skipped

    with Image.open(img_path) as im:
        img_w, img_h = im.size

    for raw_line in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 6:
            continue
        raw_cat = parts[1].strip().lower()
        canonical = CLASS_ALIASES.get(raw_cat)
        if canonical is None:
            skipped += 1
            continue
        cls_id = CLASS_NAME_TO_ID[canonical]
        try:
            x1, y1, x2, y2 = [float(v) for v in parts[2:6]]
        except ValueError:
            skipped += 1
            continue

        x1 = max(0.0, min(float(img_w), x1))
        y1 = max(0.0, min(float(img_h), y1))
        x2 = max(0.0, min(float(img_w), x2))
        y2 = max(0.0, min(float(img_h), y2))
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        if bw <= 1e-4 or bh <= 1e-4:
            skipped += 1
            continue

        xc = ((x1 + x2) / 2.0) / img_w
        yc = ((y1 + y2) / 2.0) / img_h
        valid_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        class_ids.append(cls_id)

    return valid_lines, class_ids, skipped


def collect_pairs(img_dir: Path, lbl_dir: Path, raw_mode: bool = False) -> list[dict]:
    pairs: list[dict] = []
    skipped_boxes_total = 0
    missing_labels = 0

    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels += 1
            continue

        if raw_mode:
            lines, cls_ids, skipped = convert_raw_annotation_to_yolo(lbl_path, img_path)
        else:
            lines, cls_ids, skipped = sanitize_yolo_label_lines(lbl_path)
        skipped_boxes_total += skipped

        primary_cls = cls_ids[0] if cls_ids else -1
        pairs.append(
            {
                "img_path": img_path,
                "lines": lines,
                "class_ids": cls_ids,
                "primary_class": primary_cls,
            }
        )

    print(
        f"[INFO] Collected {len(pairs)} images from {img_dir.name} "
        f"(missing_labels={missing_labels}, skipped_invalid_boxes={skipped_boxes_total})"
    )
    return pairs


def write_split(split_name: str, items: list[dict], out_root: Path) -> dict:
    img_out_dir = out_root / "images" / split_name
    lbl_out_dir = out_root / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    cls_counter: Counter[str] = Counter()
    total_boxes = 0
    empty_images = 0

    for item in items:
        src_img: Path = item["img_path"]
        dst_img = img_out_dir / src_img.name
        dst_lbl = lbl_out_dir / f"{src_img.stem}.txt"

        link_or_copy(src_img, dst_img)
        dst_lbl.write_text("\n".join(item["lines"]) + ("\n" if item["lines"] else ""), encoding="utf-8")

        if not item["class_ids"]:
            empty_images += 1
        for cid in item["class_ids"]:
            cls_counter[CLASS_NAMES[cid]] += 1
            total_boxes += 1

    return {
        "images": len(items),
        "boxes": total_boxes,
        "empty_images": empty_images,
        "class_counts": {name: cls_counter.get(name, 0) for name in CLASS_NAMES},
    }


def detect_source_root(extracted_dir: Path) -> tuple[Path, Path, Path, Path, bool]:
    """Auto-detect either OPIXray_Yolo structure or raw OPIXray structure."""
    yolo_candidate = extracted_dir / "OPIXray_Yolo"
    if (yolo_candidate / "images" / "train2020").exists():
        return (
            yolo_candidate / "images" / "train2020",
            yolo_candidate / "labels" / "train2020",
            yolo_candidate / "images" / "val2020",
            yolo_candidate / "labels" / "val2020",
            False,
        )

    # Search for raw OPIXray train_image / train_annotation layout
    for train_img in extracted_dir.rglob("train_image"):
        parent = train_img.parent.parent
        train_ann = train_img.parent / "train_annotation"
        test_img = parent / "test" / "test_image"
        test_ann = parent / "test" / "test_annotation"
        if train_ann.exists() and test_img.exists() and test_ann.exists():
            return train_img, train_ann, test_img, test_ann, True

    raise FileNotFoundError(
        f"Could not locate OPIXray train/test directories under {extracted_dir}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare OPIXray dataset in YOLO train/val/test format.")
    parser.add_argument("--extracted-dir", type=Path, default=RAW_DATA_DIR / "extracted", help="Extracted dataset directory.")
    parser.add_argument("--output-dir", type=Path, default=YOLO_DATA_DIR, help="Output YOLO dataset directory.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of official train set reserved for validation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified train/val split.")
    args = parser.parse_args()

    train_img_dir, train_lbl_dir, test_img_dir, test_lbl_dir, raw_mode = detect_source_root(args.extracted_dir)
    print(f"[INFO] Detected source format: {'Raw OPIXray -> YOLO conversion' if raw_mode else 'Pre-converted OPIXray YOLO (validating & splitting)'}")

    train_all = collect_pairs(train_img_dir, train_lbl_dir, raw_mode=raw_mode)
    test_items = collect_pairs(test_img_dir, test_lbl_dir, raw_mode=raw_mode)

    stratify_labels = [item["primary_class"] for item in train_all]
    train_items, val_items = train_test_split(
        train_all,
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=stratify_labels,
    )

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "source_format": "raw_opixray" if raw_mode else "opixray_yolo",
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "classes": CLASS_NAMES,
        "splits": {
            "train": write_split("train", train_items, args.output_dir),
            "val": write_split("val", val_items, args.output_dir),
            "test": write_split("test", test_items, args.output_dir),
        },
    }

    data_yaml = {
        "path": str(args.output_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }

    DATA_YAML_PATH.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    summary_path = args.output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== DATASET PREPARATION SUMMARY ===")
    for split_name, stats in summary["splits"].items():
        print(f"  {split_name.upper():5s}: {stats['images']:5d} images | {stats['boxes']:5d} boxes | {stats['class_counts']}")
    print(f"[INFO] data.yaml written to: {DATA_YAML_PATH}")
    print(f"[INFO] dataset_summary.json written to: {summary_path}")


if __name__ == "__main__":
    main()
