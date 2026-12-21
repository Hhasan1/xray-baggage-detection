"""Evaluate the trained YOLO model on the OPIXray test split and export metrics & sample predictions."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from src.config import BEST_WEIGHTS_PATH, CLASS_LABELS_TR, CLASS_NAMES, DATA_YAML_PATH, REPORTS_DIR, RUNS_DIR, YOLO_DATA_DIR
from src.inference import load_yolo_model, run_detection


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO model on OPIXray test split.")
    parser.add_argument("--weights", type=Path, default=BEST_WEIGHTS_PATH, help="Path to best.pt weights.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size.")
    parser.add_argument("--batch", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or 'cpu'.")
    parser.add_argument("--samples", type=int, default=12, help="Number of sample test predictions to save.")
    args = parser.parse_args()

    import torch

    if not args.weights.exists():
        raise FileNotFoundError(f"Model weights not found at {args.weights}. Run scripts/train.py first.")
    if not DATA_YAML_PATH.exists():
        raise FileNotFoundError(f"Dataset YAML not found at {DATA_YAML_PATH}.")

    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        device = "cpu"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model = load_yolo_model(args.weights)

    print(f"[INFO] Evaluating {args.weights} on '{args.split}' split...")
    metrics = model.val(
        data=str(DATA_YAML_PATH),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(RUNS_DIR / "eval"),
        name=f"opixray_{args.split}",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class = []
    ap_class_indices = list(metrics.box.ap_class_index) if hasattr(metrics.box, "ap_class_index") else []
    for idx_pos, cls_id in enumerate(ap_class_indices):
        cls_id = int(cls_id)
        cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
        p_c, r_c, ap50_c, ap_c = metrics.box.class_result(idx_pos)
        f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        per_class.append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "class_label_tr": CLASS_LABELS_TR.get(cls_name, cls_name),
                "precision": round(float(p_c), 4),
                "recall": round(float(r_c), 4),
                "f1": round(float(f1_c), 4),
                "mAP50": round(float(ap50_c), 4),
                "mAP50_95": round(float(ap_c), 4),
            }
        )

    summary = {
        "split": args.split,
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "overall": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
        },
        "speed_ms": {k: round(float(v), 2) for k, v in metrics.speed.items()} if hasattr(metrics, "speed") else {},
        "per_class": per_class,
    }

    metrics_json = REPORTS_DIR / f"{args.split}_metrics.json"
    metrics_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = REPORTS_DIR / f"{args.split}_metrics_per_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_id", "class_name", "class_label_tr", "precision", "recall", "f1", "mAP50", "mAP50_95"],
        )
        writer.writeheader()
        writer.writerows(per_class)

    # Copy evaluation plots to reports/
    save_dir = Path(metrics.save_dir)
    for fname in [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "BoxPR_curve.png",
        "F1_curve.png",
        "BoxF1_curve.png",
        "P_curve.png",
        "BoxP_curve.png",
        "R_curve.png",
        "BoxR_curve.png",
    ]:
        src_file = save_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, REPORTS_DIR / f"{args.split}_{fname}")

    # Generate annotated sample predictions for presentation & Streamlit gallery
    split_img_dir = YOLO_DATA_DIR / "images" / args.split
    sample_out_dir = REPORTS_DIR / "sample_predictions"
    sample_out_dir.mkdir(parents=True, exist_ok=True)
    if split_img_dir.exists() and args.samples > 0:
        all_imgs = sorted([p for p in split_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        rng = random.Random(42)
        chosen = rng.sample(all_imgs, min(args.samples, len(all_imgs)))
        for img_path in chosen:
            img = Image.open(img_path).convert("RGB")
            annotated, _, _ = run_detection(model, img, conf=0.25, iou=0.45, imgsz=args.imgsz)
            annotated.save(sample_out_dir / f"pred_{img_path.name}")

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary["overall"], indent=2))
    print(f"[INFO] Detailed metrics saved to: {metrics_json}")


if __name__ == "__main__":
    main()
