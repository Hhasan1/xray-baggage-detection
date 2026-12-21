"""Reusable inference and annotated visualization utilities for X-Ray object detection."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.config import CLASS_COLORS_RGB, CLASS_LABELS_TR, CLASS_NAMES


@dataclass
class DetectionItem:
    index: int
    class_id: int
    class_name: str
    class_label_tr: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    cx: int
    cy: int
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_yolo_model(weights_path: str | Path):
    from ultralytics import YOLO

    return YOLO(str(weights_path))


def run_detection(
    model: Any,
    image: Image.Image | np.ndarray,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
) -> tuple[Image.Image, list[DetectionItem], float]:
    """Run YOLO inference on a PIL/numpy RGB image and return annotated PIL image, detections, and latency (ms)."""
    if isinstance(image, Image.Image):
        rgb = np.array(image.convert("RGB"))
    else:
        rgb = image.copy()

    # Ultralytics expects BGR channel order for NumPy array inputs (OpenCV convention).
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    t0 = time.perf_counter()
    results = model.predict(source=bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result = results[0]
    names_map = result.names if hasattr(result, "names") else {i: n for i, n in enumerate(CLASS_NAMES)}

    detections: list[DetectionItem] = []
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy_arr = result.boxes.xyxy.cpu().numpy()
        conf_arr = result.boxes.conf.cpu().numpy()
        cls_arr = result.boxes.cls.cpu().numpy().astype(int)

        # Sort by confidence descending for clean presentation
        order = np.argsort(-conf_arr)
        for rank, i in enumerate(order, start=1):
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy_arr[i]]
            cls_id = int(cls_arr[i])
            cls_name = str(names_map.get(cls_id, f"class_{cls_id}"))
            cls_tr = CLASS_LABELS_TR.get(cls_name, cls_name)
            score = float(conf_arr[i])
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            cx = x1 + w // 2
            cy = y1 + h // 2
            detections.append(
                DetectionItem(
                    index=rank,
                    class_id=cls_id,
                    class_name=cls_name,
                    class_label_tr=cls_tr,
                    confidence=score,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    cx=cx,
                    cy=cy,
                    width=w,
                    height=h,
                )
            )

    annotated_rgb = draw_detections(rgb, detections)
    return Image.fromarray(annotated_rgb), detections, elapsed_ms


def draw_detections(rgb_image: np.ndarray, detections: list[DetectionItem]) -> np.ndarray:
    """Draw high-contrast bounding boxes with class labels and confidence scores."""
    canvas = rgb_image.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.5, min(1.0, min(h, w) / 750.0))

    for det in detections:
        color = CLASS_COLORS_RGB.get(det.class_name, (239, 68, 68))
        cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), color, thickness)

        label = f"#{det.index} {det.class_name} {det.confidence * 100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))

        y_top = max(0, det.y1 - th - baseline - 6)
        y_bottom = y_top + th + baseline + 6
        x_right = min(w - 1, det.x1 + tw + 8)

        cv2.rectangle(canvas, (det.x1, y_top), (x_right, y_bottom), color, -1)
        cv2.putText(
            canvas,
            label,
            (det.x1 + 4, y_bottom - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas
