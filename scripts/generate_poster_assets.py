"""Generate publication-grade assets (300 DPI plots, operating-point CM, sample detections, QR, logo) for the A1 poster."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qrcode
import requests
from PIL import Image

from src.config import BEST_WEIGHTS_PATH, CLASS_COLORS_RGB, CLASS_NAMES, REPORTS_DIR, YOLO_DATA_DIR
from src.inference import load_yolo_model, run_detection

POSTER_DIR = PROJECT_ROOT / "poster"
ASSETS_DIR = POSTER_DIR / "assets"

SHORT_TR = {
    "Folding_Knife": "Katlanabilir\nBıçak",
    "Straight_Knife": "Düz\nBıçak",
    "Scissor": "Makas",
    "Utility_Knife": "Maket\nBıçağı",
    "Multi-tool_Knife": "Çok Amaçlı\nÇakı",
}

SHORT_TR_ONE_LINE = {
    "Folding_Knife": "Katlanabilir Bıçak",
    "Straight_Knife": "Düz Bıçak",
    "Scissor": "Makas",
    "Utility_Knife": "Maket Bıçağı",
    "Multi-tool_Knife": "Çok Amaçlı Çakı",
}


def try_download_baibu_logo() -> bool:
    """Download official BAIBU emblem PNG if available."""
    out = ASSETS_DIR / "baibu_logo.png"
    if out.exists() and out.stat().st_size > 5000:
        return True

    urls = [
        "https://upload.wikimedia.org/wikipedia/tr/thumb/0/00/Bolu_Abant_%C4%B0zzet_Baysal_%C3%9Cniversitesi_logosu.png/400px-Bolu_Abant_%C4%B0zzet_Baysal_%C3%9Cniversitesi_logosu.png",
        "https://upload.wikimedia.org/wikipedia/tr/0/00/Bolu_Abant_%C4%B0zzet_Baysal_%C3%9Cniversitesi_logosu.png",
        "https://www.ibu.edu.tr/images/logo.png",
        "https://cdn.ibu.edu.tr/images/logo/ibu-logo-tr.png",
    ]
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AcademicPosterGenerator/1.0)"}
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200 and len(r.content) > 5000 and r.content[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1"):
                out.write_bytes(r.content)
                print(f"[INFO] Downloaded BAIBU logo from: {url}")
                return True
        except Exception:
            pass
    print("[WARN] Could not download BAIBU logo automatically; will use vector crest fallback.")
    return False


def generate_qr() -> None:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=12,
        border=2,
    )
    qr.add_data("https://github.com/OPIXray-author/OPIXray")
    qr.make(fit=True)
    img = qr.make_image(fill_color="#132a4a", back_color="white")
    img.save(ASSETS_DIR / "qr_opixray.png")
    print("[INFO] Saved QR code.")


def generate_training_curves() -> dict:
    df = pd.read_csv(REPORTS_DIR / "train_results.csv")
    df.columns = [c.strip() for c in df.columns]

    epochs = df["epoch"].values
    train_loss = df["train/box_loss"].values + df["train/cls_loss"].values
    val_loss = df["val/box_loss"].values + df["val/cls_loss"].values
    map50 = df["metrics/mAP50(B)"].values * 100.0
    map50_95 = df["metrics/mAP50-95(B)"].values * 100.0

    best_idx = int(np.argmax(map50))
    best_epoch = int(epochs[best_idx])
    best_map50 = float(map50[best_idx])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Losses
    ax1.plot(epochs, train_loss, color="#1b365d", linewidth=2.5, label="Eğitim Kaybı (Box+Cls)")
    ax1.plot(epochs, val_loss, color="#0d7a65", linewidth=2.5, label="Doğrulama Kaybı")
    ax1.axvline(best_epoch, color="#d97706", linestyle="--", linewidth=1.5, alpha=0.9, label=f"En İyi Epoch ({best_epoch})")
    ax1.set_title("Eğitim ve Doğrulama Kayıp Eğrisi", fontsize=12, fontweight="bold", color="#132a4a", pad=9)
    ax1.set_xlabel("Epoch", fontsize=10.5, color="#334155")
    ax1.set_ylabel("Toplam Kayıp (Box + Cls)", fontsize=10.5, color="#334155")
    ax1.grid(True, linestyle=":", color="#e2e8f0", linewidth=1.0)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.0, loc="upper right")
    ax1.tick_params(labelsize=9.5, colors="#475569")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: mAP progression
    ax2.plot(epochs, map50, color="#0d7a65", linewidth=2.7, label="mAP@50 (%)")
    ax2.plot(epochs, map50_95, color="#1b365d", linewidth=2.3, linestyle="-.", label="mAP@50-95 (%)")
    ax2.axvline(best_epoch, color="#d97706", linestyle="--", linewidth=1.5, alpha=0.9)
    ax2.scatter([best_epoch], [best_map50], color="#d97706", s=46, zorder=5)
    ax2.annotate(
        f"%{best_map50:.1f}",
        xy=(best_epoch, best_map50),
        xytext=(best_epoch - 12, best_map50 - 13),
        fontsize=9.8,
        fontweight="bold",
        color="#b45309",
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3),
    )
    ax2.set_title("Doğrulama Başarımı (mAP Gelişimi)", fontsize=12, fontweight="bold", color="#132a4a", pad=9)
    ax2.set_xlabel("Epoch", fontsize=10.5, color="#334155")
    ax2.set_ylabel("mAP (%)", fontsize=10.5, color="#334155")
    ax2.set_ylim(10, 100)
    ax2.grid(True, linestyle=":", color="#e2e8f0", linewidth=1.0)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.0, loc="lower right")
    ax2.tick_params(labelsize=9.5, colors="#475569")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.2)
    fig.savefig(ASSETS_DIR / "fig_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved training curves (best epoch={best_epoch}, val mAP50={best_map50:.2f}%).")
    return {"best_epoch": best_epoch, "best_val_map50": round(best_map50, 2)}


def generate_class_metrics_chart() -> None:
    metrics = json.loads((REPORTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    per_class = sorted(metrics["per_class"], key=lambda x: x["mAP50"], reverse=True)
    overall_map50 = metrics["overall"]["mAP50"] * 100.0

    labels = [SHORT_TR_ONE_LINE[c["class_name"]] for c in per_class]
    map50_vals = [c["mAP50"] * 100.0 for c in per_class]
    prec_vals = [c["precision"] * 100.0 for c in per_class]
    rec_vals = [c["recall"] * 100.0 for c in per_class]

    y = np.arange(len(labels))
    h = 0.25

    fig, ax = plt.subplots(figsize=(9.6, 4.0), dpi=300)
    fig.patch.set_facecolor("white")

    b1 = ax.barh(y - h, map50_vals, height=h, color="#0d7a65", label="mAP@50 (%)")
    b2 = ax.barh(y, prec_vals, height=h, color="#1b365d", label="Kesinlik / Precision (%)")
    b3 = ax.barh(y + h, rec_vals, height=h, color="#64748b", label="Duyarlılık / Recall (%)")

    ax.axvline(overall_map50, color="#d97706", linestyle="--", linewidth=1.6, label=f"Genel mAP@50 (%{overall_map50:.2f})")

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 0.9, bar.get_y() + bar.get_height() / 2, f"%{w:.1f}", va="center", fontsize=9.4, fontweight="bold", color="#0d7a65")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.4, fontweight="bold", color="#1e293b")
    ax.invert_yaxis()
    ax.set_xlim(0, 109)
    ax.set_xlabel("Başarım (%)", fontsize=10.4, color="#334155")
    ax.set_title("Resmî Test Setinde Sınıf Bazlı Performans (1.776 Görüntü / 1.780 Nesne)", fontsize=12, fontweight="bold", color="#132a4a", pad=26)
    ax.grid(True, axis="x", linestyle=":", color="#e2e8f0", linewidth=1.0)
    ax.legend(
        frameon=False,
        fontsize=9.1,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=4,
    )
    ax.tick_params(axis="x", labelsize=9.5, colors="#475569")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.0)
    fig.savefig(ASSETS_DIR / "fig_class_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[INFO] Saved class metrics chart.")


def compute_operating_point_cm_and_samples(conf_thresh: float = 0.25, iou_match: float = 0.45) -> dict:
    """Compute exact operating-point confusion matrix (rows=True, cols=Pred, last=Background) and select best sample images."""
    model = load_yolo_model(BEST_WEIGHTS_PATH)
    test_img_dir = YOLO_DATA_DIR / "images" / "test"
    test_lbl_dir = YOLO_DATA_DIR / "labels" / "test"

    # Matrix: rows = true (0..4, 5=Background FP), cols = pred (0..4, 5=Missed FN)
    nc = len(CLASS_NAMES)
    cm = np.zeros((nc + 1, nc + 1), dtype=int)

    candidates_by_class: dict[str, list[tuple[float, Path, list]]] = {c: [] for c in CLASS_NAMES}
    multi_obj_candidates: list[tuple[float, Path, list]] = []

    test_imgs = sorted([p for p in test_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    def box_iou(b1: np.ndarray, b2: np.ndarray) -> float:
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    # Batch inference using paths directly (Ultralytics handles BGR/RGB internally for file paths)
    batch_size = 32
    for start in range(0, len(test_imgs), batch_size):
        batch_paths = test_imgs[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in batch_paths],
            conf=conf_thresh,
            iou=0.45,
            imgsz=640,
            device="0",
            verbose=False,
        )
        for img_path, res in zip(batch_paths, results):
            h, w = res.orig_shape
            # Read GT boxes
            lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
            gt_boxes = []
            gt_cls = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cid = int(float(parts[0]))
                        xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                        x1 = (xc - bw / 2) * w
                        y1 = (yc - bh / 2) * h
                        x2 = (xc + bw / 2) * w
                        y2 = (yc + bh / 2) * h
                        gt_boxes.append(np.array([x1, y1, x2, y2]))
                        gt_cls.append(cid)

            pred_boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0, 4))
            pred_cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None and len(res.boxes) > 0 else np.empty((0,), dtype=int)
            pred_conf = res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0,))

            matched_gt = set()
            matched_pred = set()

            # Greedy IoU matching sorted by IoU descending
            pairs = []
            for gi, gb in enumerate(gt_boxes):
                for pi, pb in enumerate(pred_boxes):
                    iou_val = box_iou(gb, pb)
                    if iou_val >= iou_match:
                        pairs.append((iou_val, gi, pi))
            pairs.sort(reverse=True)
            for _, gi, pi in pairs:
                if gi not in matched_gt and pi not in matched_pred:
                    matched_gt.add(gi)
                    matched_pred.add(pi)
                    cm[gt_cls[gi], pred_cls[pi]] += 1

            for gi in range(len(gt_boxes)):
                if gi not in matched_gt:
                    cm[gt_cls[gi], nc] += 1  # Missed (FN)
            for pi in range(len(pred_boxes)):
                if pi not in matched_pred:
                    cm[nc, pred_cls[pi]] += 1  # Background FP

            # Collect great sample images for the poster
            if len(gt_boxes) >= 2 and len(matched_gt) == len(gt_boxes) and len(pred_boxes) == len(gt_boxes):
                if all(gt_cls[gi] == pred_cls[pi] for _, gi, pi in pairs if gi in matched_gt and pi in matched_pred):
                    multi_obj_candidates.append((float(np.mean(pred_conf)), img_path, list(zip(pred_cls.tolist(), pred_conf.tolist()))))
            elif len(gt_boxes) == 1 and len(pred_boxes) == 1 and len(matched_gt) == 1 and gt_cls[0] == pred_cls[0]:
                cname = CLASS_NAMES[gt_cls[0]]
                candidates_by_class[cname].append((float(pred_conf[0]), img_path, [(int(pred_cls[0]), float(pred_conf[0]))]))

    total_gt = int(cm[:nc, :].sum())
    total_correct = int(np.trace(cm[:nc, :nc]))
    total_missed = int(cm[:nc, nc].sum())
    total_fp = int(cm[nc, :nc].sum())

    # Select 4 diverse visual examples: Multi-object (if found), Scissor, Multi-tool_Knife, Folding_Knife (or Straight_Knife)
    chosen_samples = []
    if multi_obj_candidates:
        multi_obj_candidates.sort(key=lambda x: -x[0])
        chosen_samples.append(("multi", multi_obj_candidates[0]))

    for cname in ["Scissor", "Multi-tool_Knife", "Folding_Knife", "Utility_Knife", "Straight_Knife"]:
        if len(chosen_samples) >= 4:
            break
        cands = sorted(candidates_by_class[cname], key=lambda x: -x[0])
        if cands:
            # Pick a high-confidence one (~92-97%) with good visual clarity
            pick = cands[min(3, len(cands) - 1)]
            chosen_samples.append((cname, pick))

    sample_meta = []
    for idx, (tag, (score, img_path, dets_info)) in enumerate(chosen_samples, start=1):
        pil_img = Image.open(img_path).convert("RGB")
        annotated, detections, _ = run_detection(model, pil_img, conf=conf_thresh, iou=0.45)

        # Smart crop around detections (extra right padding so top label badges never clip)
        arr = np.array(annotated)
        h, w = arr.shape[:2]
        if detections:
            bx1 = min(d.x1 for d in detections)
            by1 = min(d.y1 for d in detections)
            bx2 = max(d.x2 for d in detections)
            by2 = max(d.y2 for d in detections)
            pad_left = max(180, int((bx2 - bx1) * 0.9))
            pad_right = max(340, int((bx2 - bx1) * 1.4))
            pad_y = max(150, int((by2 - by1) * 1.0))
            cx1 = max(0, bx1 - pad_left)
            cy1 = max(0, by1 - pad_y)
            cx2 = min(w, bx2 + pad_right)
            cy2 = min(h, by2 + pad_y)
            # Enforce ~4:3 aspect ratio for neat poster cards
            cw, ch = cx2 - cx1, cy2 - cy1
            target_ratio = 4.0 / 3.0
            if cw / max(1, ch) > target_ratio:
                need_h = int(cw / target_ratio)
                diff = (need_h - ch) // 2
                cy1 = max(0, cy1 - diff)
                cy2 = min(h, cy2 + diff)
            else:
                need_w = int(ch * target_ratio)
                diff = (need_w - cw) // 2
                cx1 = max(0, cx1 - diff)
                cx2 = min(w, cx2 + diff)
            cropped = Image.fromarray(arr[cy1:cy2, cx1:cx2])
        else:
            cropped = annotated

        out_name = f"sample_{idx}.jpg"
        cropped.save(ASSETS_DIR / out_name, quality=95)
        sample_meta.append(
            {
                "file": out_name,
                "source_image": img_path.name,
                "tag": tag,
                "count": len(detections),
                "labels": [SHORT_TR_ONE_LINE.get(d.class_name, d.class_name) for d in detections],
                "confs": [round(d.confidence * 100, 1) for d in detections],
            }
        )

    cm_payload = {
        "conf_thresh": conf_thresh,
        "iou_match": iou_match,
        "classes": CLASS_NAMES,
        "classes_tr": [SHORT_TR_ONE_LINE[c] for c in CLASS_NAMES],
        "matrix": cm.tolist(),
        "total_gt": total_gt,
        "total_correct": total_correct,
        "total_missed": total_missed,
        "total_fp": total_fp,
        "samples": sample_meta,
    }
    (ASSETS_DIR / "poster_stats.json").write_text(json.dumps(cm_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Operating-point CM (@conf={conf_thresh}): {total_correct}/{total_gt} correct ({total_correct/total_gt*100:.2f}%), missed={total_missed}, bg_fp={total_fp}")
    print("[INFO] Matrix (rows=True 0..4 + BG_FP, cols=Pred 0..4 + Missed):")
    print(cm)
    print("[INFO] Chosen sample detections:", sample_meta)
    return cm_payload


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    has_logo = try_download_baibu_logo()
    generate_qr()
    train_info = generate_training_curves()
    generate_class_metrics_chart()
    cm_info = compute_operating_point_cm_and_samples(conf_thresh=0.25, iou_match=0.45)
    summary = {"has_baibu_logo": has_logo, **train_info, "total_correct_at_025": cm_info["total_correct"], "total_gt": cm_info["total_gt"]}
    print("\n=== POSTER ASSETS READY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
