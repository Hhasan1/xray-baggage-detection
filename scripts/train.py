"""Train a YOLO object detection model on the prepared OPIXray dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_WEIGHTS_PATH, DATA_YAML_PATH, REPORTS_DIR, RUNS_DIR, WEIGHTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO model on OPIXray.")
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Pretrained YOLO weights (e.g., yolo11s.pt, yolov8s.pt).")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (16 fits comfortably on RTX 4060 8GB).")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or 'cpu'.")
    parser.add_argument("--name", type=str, default="opixray_yolo11s", help="Run experiment name.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    if not DATA_YAML_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_YAML_PATH} not found. Run scripts/prepare_opixray.py first."
        )

    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU.")
        device = "cpu"
    else:
        print(f"[INFO] Training on GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    results = model.train(
        data=str(DATA_YAML_PATH),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=str(RUNS_DIR / "detect"),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        amp=True,
        plots=True,
        save=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    trained_best = save_dir / "weights" / "best.pt"
    if trained_best.exists():
        shutil.copy2(trained_best, BEST_WEIGHTS_PATH)
        print(f"[INFO] Saved best model weights to: {BEST_WEIGHTS_PATH}")

    # Copy key training artifacts into reports/ for the Streamlit dashboard
    for fname in [
        "results.png",
        "results.csv",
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
        "labels.jpg",
    ]:
        src_file = save_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, REPORTS_DIR / f"train_{fname}")

    meta = {
        "base_model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "run_dir": str(save_dir),
        "best_weights": str(BEST_WEIGHTS_PATH),
    }
    (REPORTS_DIR / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[INFO] Training complete and artifacts copied to reports/.")


if __name__ == "__main__":
    main()
