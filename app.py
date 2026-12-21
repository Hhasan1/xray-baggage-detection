"""Streamlit GUI for X-Ray Baggage Prohibited Item Detection Prototype."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    BEST_WEIGHTS_PATH,
    CLASS_COLORS_RGB,
    CLASS_LABELS_TR,
    CLASS_NAMES,
    REPORTS_DIR,
    YOLO_DATA_DIR,
)
from src.inference import load_yolo_model, run_detection

st.set_page_config(
    page_title="X-Ray Bagaj Nesne Tespit Sistemi",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .disclaimer-box {
        background-color: #fff8e6;
        border-left: 4px solid #f59e0b;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        color: #78350f;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model(weights_path: str):
    return load_yolo_model(weights_path)


def list_sample_test_images(limit: int = 24) -> list[Path]:
    test_dir = YOLO_DATA_DIR / "images" / "test"
    if not test_dir.exists():
        return []
    imgs = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        return []
    step = max(1, len(imgs) // limit)
    return imgs[::step][:limit]


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def find_report_image(*candidates: str) -> Path | None:
    for name in candidates:
        p = REPORTS_DIR / name
        if p.exists():
            return p
    return None


# Header
st.title("🛡️ X-Ray Bagaj Nesne Tespit Sistemi")
st.caption("OPIXray Veri Seti & YOLO Tabanlı Yasaklı Kesici Nesne Tespit Prototipi")

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Önemli Uyarı (Araştırma Prototipi):</strong> Bu uygulama yalnızca akademik/araştırma amaçlı bir prototiptir.
        Güvenlik taramasında tek başına karar verici değildir ve gerçek bir X-Ray güvenlik tarama sisteminin yerini almaz.
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Tespit Ayarları")

    model_exists = BEST_WEIGHTS_PATH.exists()
    if model_exists:
        st.success(f"Model hazır: `{BEST_WEIGHTS_PATH.name}`")
    else:
        st.warning("Eğitilmiş `weights/best.pt` henüz bulunamadı. Model eğitimi tamamlandığında otomatik yüklenecektir.")

    conf_threshold = st.slider(
        "Güven Eşiği (Confidence Threshold)",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Bu skorun altındaki tahminler gizlenir.",
    )
    iou_threshold = st.slider(
        "NMS IoU Eşiği",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Çakışan kutuları filtrelemek için kullanılır.",
    )

    st.divider()
    st.subheader("🎨 Sınıf Renk Kodları")
    for cls_name in CLASS_NAMES:
        r, g, b = CLASS_COLORS_RGB[cls_name]
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px;'>"
            f"<span style='display:inline-block;width:14px;height:14px;border-radius:3px;background:rgb({r},{g},{b});'></span>"
            f"<span style='font-size:0.88rem;'>{CLASS_LABELS_TR[cls_name]}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

tab_detect, tab_metrics, tab_about = st.tabs(
    ["🔍 X-Ray Görüntü Analizi", "📊 Performans Metrikleri", "📘 Proje & Veri Seti"]
)

# --- TAB 1: DETECTION ---
with tab_detect:
    source_mode = st.radio(
        "Görüntü Kaynağı Seçin",
        options=["Bilgisayardan X-Ray Görüntüsü Yükle", "Test Veri Setinden Hazır Örnek Seç"],
        horizontal=True,
    )

    input_image: Image.Image | None = None
    image_name = "xray_image.jpg"

    if source_mode == "Bilgisayardan X-Ray Görüntüsü Yükle":
        uploaded = st.file_uploader(
            "Bir X-Ray bagaj görüntüsü yükleyin (JPG, PNG, BMP)",
            type=["jpg", "jpeg", "png", "bmp"],
        )
        if uploaded is not None:
            input_image = Image.open(uploaded).convert("RGB")
            image_name = uploaded.name
    else:
        samples = list_sample_test_images(limit=30)
        if not samples:
            st.info("Test görüntüleri henüz hazır değil (`data/opixray_yolo/images/test`).")
        else:
            selected_sample = st.selectbox(
                "OPIXray Test Örneği",
                options=samples,
                format_func=lambda p: p.name,
            )
            if selected_sample is not None:
                input_image = Image.open(selected_sample).convert("RGB")
                image_name = selected_sample.name

    if input_image is not None:
        if not model_exists:
            st.error("Tespit çalıştırmak için önce model eğitiminin tamamlanması gerekiyor (`weights/best.pt`).")
            st.image(input_image, caption=f"Yüklenen Görüntü: {image_name}", width="stretch")
        else:
            model = get_model(str(BEST_WEIGHTS_PATH))
            annotated_img, detections, elapsed_ms = run_detection(
                model=model,
                image=input_image,
                conf=conf_threshold,
                iou=iou_threshold,
            )

            # Summary KPIs
            total_count = len(detections)
            unique_classes = len({d.class_name for d in detections})
            top_conf = max((d.confidence for d in detections), default=0.0)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Tespit Edilen Toplam Nesne", f"{total_count}")
            k2.metric("Farklı Sınıf Sayısı", f"{unique_classes}")
            k3.metric("En Yüksek Güven Skoru", f"%{top_conf * 100:.1f}" if total_count > 0 else "-")
            k4.metric("Analiz Süresi", f"{elapsed_ms:.1f} ms")

            col_orig, col_det = st.columns(2)
            with col_orig:
                st.subheader("Orijinal X-Ray Görüntüsü")
                st.image(input_image, caption=f"{image_name} ({input_image.width}×{input_image.height} px)", width="stretch")
            with col_det:
                st.subheader("Tespit Sonucu (Bounding Box)")
                st.image(annotated_img, caption=f"Tespit edilen nesne: {total_count}", width="stretch")

            st.subheader("📋 Tespit Edilen Nesne Detayları")
            if total_count == 0:
                st.info("Seçili güven eşiğinin üzerinde yasaklı kesici nesne tespit edilmedi. Eşiği düşürerek tekrar deneyebilirsiniz.")
            else:
                rows = [
                    {
                        "No": d.index,
                        "Sınıf": d.class_label_tr,
                        "Kod": d.class_name,
                        "Güven Skoru (%)": round(d.confidence * 100, 2),
                        "Konum [x1, y1, x2, y2]": f"[{d.x1}, {d.y1}, {d.x2}, {d.y2}]",
                        "Merkez (cx, cy)": f"({d.cx}, {d.cy})",
                        "Kutu Boyutu (G×Y)": f"{d.width}×{d.height} px",
                    }
                    for d in detections
                ]
                df_det = pd.DataFrame(rows)
                st.dataframe(df_det, width="stretch", hide_index=True)

                # Class breakdown
                class_counts = df_det["Sınıf"].value_counts().reset_index()
                class_counts.columns = ["Sınıf", "Adet"]
                st.caption("Sınıf Bazlı Dağılım")
                st.dataframe(class_counts, width="stretch", hide_index=True)

            # Downloads
            dcol1, dcol2 = st.columns(2)
            buf = io.BytesIO()
            annotated_img.save(buf, format="PNG")
            dcol1.download_button(
                label="⬇️ İşaretlenmiş Görüntüyü İndir (PNG)",
                data=buf.getvalue(),
                file_name=f"detected_{Path(image_name).stem}.png",
                mime="image/png",
                width="stretch",
            )

            report_payload = {
                "image": image_name,
                "image_size": {"width": input_image.width, "height": input_image.height},
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "inference_ms": round(elapsed_ms, 2),
                "total_objects": total_count,
                "detections": [d.to_dict() for d in detections],
            }
            dcol2.download_button(
                label="⬇️ Analiz Raporunu İndir (JSON)",
                data=json.dumps(report_payload, indent=2, ensure_ascii=False),
                file_name=f"report_{Path(image_name).stem}.json",
                mime="application/json",
                width="stretch",
            )
    else:
        st.info("Analiz başlatmak için yukarıdan bir X-Ray görüntüsü yükleyin veya hazır bir test örneği seçin.")

# --- TAB 2: PERFORMANCE METRICS ---
with tab_metrics:
    test_metrics = load_json_if_exists(REPORTS_DIR / "test_metrics.json")
    train_meta = load_json_if_exists(REPORTS_DIR / "train_meta.json")

    if not test_metrics:
        st.info("Test metrikleri henüz oluşturulmadı. Değerlendirme script'i (`scripts/evaluate.py`) çalıştırıldığında burada görüntülenecektir.")
    else:
        overall = test_metrics["overall"]
        st.subheader("🎯 Test Seti Genel Performans Metrikleri (OPIXray Official Test)")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("mAP@50", f"%{overall['mAP50'] * 100:.2f}")
        m2.metric("mAP@50-95", f"%{overall['mAP50_95'] * 100:.2f}")
        m3.metric("Precision", f"%{overall['precision'] * 100:.2f}")
        m4.metric("Recall", f"%{overall['recall'] * 100:.2f}")
        m5.metric("F1 Skoru", f"%{overall['f1'] * 100:.2f}")

        if train_meta:
            st.caption(
                f"Model: `{train_meta.get('base_model')}` | Epoch: `{train_meta.get('epochs')}` | "
                f"Görüntü Boyutu: `{train_meta.get('imgsz')}px` | Donanım: `{train_meta.get('gpu_name')}`"
            )

        st.subheader("📑 Sınıf Bazlı Performans Tablosu")
        per_class_df = pd.DataFrame(test_metrics["per_class"])
        if not per_class_df.empty:
            display_df = per_class_df[["class_label_tr", "precision", "recall", "f1", "mAP50", "mAP50_95"]].copy()
            display_df.columns = ["Sınıf", "Precision", "Recall", "F1", "mAP@50", "mAP@50-95"]
            for col in ["Precision", "Recall", "F1", "mAP@50", "mAP@50-95"]:
                display_df[col] = (display_df[col] * 100).round(2).astype(str) + "%"
            st.dataframe(display_df, width="stretch", hide_index=True)

            chart_df = per_class_df.set_index("class_name")[["precision", "recall", "mAP50"]] * 100
            st.bar_chart(chart_df)

        st.subheader("📈 Eğitim & Değerlendirme Grafikleri")
        g1, g2 = st.columns(2)
        cm_img = find_report_image("test_confusion_matrix_normalized.png", "test_confusion_matrix.png")
        pr_img = find_report_image("test_BoxPR_curve.png", "test_PR_curve.png")
        f1_img = find_report_image("test_BoxF1_curve.png", "test_F1_curve.png")
        res_img = find_report_image("train_results.png")

        if cm_img:
            g1.image(str(cm_img), caption="Test Confusion Matrix (Normalized)", width="stretch")
        if pr_img:
            g2.image(str(pr_img), caption="Precision-Recall (PR) Eğrisi", width="stretch")

        g3, g4 = st.columns(2)
        if f1_img:
            g3.image(str(f1_img), caption="F1-Confidence Eğrisi", width="stretch")
        if res_img:
            g4.image(str(res_img), caption="Eğitim Süreci Kayıp & Metrik Eğrileri", width="stretch")

# --- TAB 3: PROJECT & DATASET ---
with tab_about:
    st.subheader("Proje Kapsamı")
    scope_rows = [
        ("X-Ray görüntüsü yükleme", "Dahil"),
        ("Birden fazla nesne tespiti", "Dahil"),
        ("Nesne sınıfını belirleme", "Dahil"),
        ("Bounding Box çizimi", "Dahil"),
        ("Güven skoru, konum ve toplam nesne sayısı gösterme", "Dahil"),
        ("Model eğitimi (OPIXray üzerinde fine-tuning)", "Dahil"),
        ("Performans metrikleri (mAP, Precision, Recall, Confusion Matrix)", "Dahil"),
        ("Web Arayüzü (GUI)", "Dahil"),
        ("Video analizi", "Hariç"),
        ("Gerçek zamanlı X-Ray cihazı bağlantısı", "Hariç"),
        ("Nesne segmentasyonu", "Hariç"),
    ]
    st.dataframe(pd.DataFrame(scope_rows, columns=["Özellik", "Durum"]), width="stretch", hide_index=True)

    dataset_summary = load_json_if_exists(YOLO_DATA_DIR / "dataset_summary.json")
    if dataset_summary:
        st.subheader("OPIXray Veri Seti İstatistikleri (YOLO Formatı)")
        s1, s2, s3 = st.columns(3)
        s1.metric("Eğitim (Train)", dataset_summary["splits"]["train"]["images"])
        s2.metric("Doğrulama (Val)", dataset_summary["splits"]["val"]["images"])
        s3.metric("Test (Official)", dataset_summary["splits"]["test"]["images"])

        dist_rows = []
        for cls_name in CLASS_NAMES:
            dist_rows.append(
                {
                    "Sınıf": CLASS_LABELS_TR[cls_name],
                    "Train Kutu": dataset_summary["splits"]["train"]["class_counts"].get(cls_name, 0),
                    "Val Kutu": dataset_summary["splits"]["val"]["class_counts"].get(cls_name, 0),
                    "Test Kutu": dataset_summary["splits"]["test"]["class_counts"].get(cls_name, 0),
                }
            )
        st.dataframe(pd.DataFrame(dist_rows), width="stretch", hide_index=True)
