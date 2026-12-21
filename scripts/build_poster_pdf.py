"""Build a print-ready A1 portrait (594mm x 841mm) academic poster HTML and render to vector PDF + preview PNG."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POSTER_DIR = PROJECT_ROOT / "poster"
ASSETS_DIR = POSTER_DIR / "assets"
REPORTS_DIR = PROJECT_ROOT / "reports"
YOLO_DATA_DIR = PROJECT_ROOT / "data" / "opixray_yolo"


def img_to_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_confusion_matrix_html(stats: dict) -> str:
    cm = stats["matrix"]
    short_cols = ["Katlan.", "Düz", "Makas", "Maket", "Ç.Amaçlı", "Kaçırılan"]
    short_rows = ["Katlanabilir", "Düz Bıçak", "Makas", "Maket B.", "Ç. Amaçlı", "Arka Plan*"]

    header_cells = "".join(f"<th>{c}</th>" for c in short_cols)
    rows_html = []
    for r_idx, r_name in enumerate(short_rows):
        cells = [f"<td class='cm-row-lbl'>{r_name}</td>"]
        for c_idx in range(6):
            val = cm[r_idx][c_idx]
            if r_idx == 5 and c_idx == 5:
                cells.append("<td class='cm-empty'>—</td>")
            elif r_idx < 5 and r_idx == c_idx:
                cells.append(f"<td class='cm-diag'>{val}</td>")
            elif r_idx < 5 and c_idx < 5 and val >= 20:
                cells.append(f"<td class='cm-warn'>{val}</td>")
            elif r_idx == 5 or c_idx == 5:
                cls = "cm-bg-hi" if val >= 25 else "cm-bg"
                cells.append(f"<td class='{cls}'>{val}</td>")
            else:
                cls = "cm-err" if val > 0 else "cm-zero"
                cells.append(f"<td class='{cls}'>{val}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    return f"""
    <table class="cm-table">
      <thead>
        <tr>
          <th class="cm-corner">Gerçek \\ Tahmin</th>
          {header_cells}
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
    """


def build_html() -> Path:
    stats = json.loads((ASSETS_DIR / "poster_stats.json").read_text(encoding="utf-8"))
    ds_summary = json.loads((YOLO_DATA_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    test_metrics = json.loads((REPORTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))

    logo_uri = img_to_data_uri(ASSETS_DIR / "baibu_logo.png")
    qr_uri = img_to_data_uri(ASSETS_DIR / "qr_opixray.png")
    fig_class_uri = img_to_data_uri(ASSETS_DIR / "fig_class_metrics.png")
    fig_train_uri = img_to_data_uri(ASSETS_DIR / "fig_training_curves.png")

    sample_cards_html = []
    sample_titles = [
        ("Çoklu Tespit (2× Katlanabilir)", "Güven: %70,8 ve %69,1"),
        ("Makas (Scissor)", "Güven: %77,4"),
        ("Çok Amaçlı Çakı", "Güven: %72,9"),
        ("Katlanabilir Bıçak", "Güven: %75,0"),
    ]
    for idx, sample in enumerate(stats["samples"][:4]):
        uri = img_to_data_uri(ASSETS_DIR / sample["file"])
        title, sub = sample_titles[idx]
        sample_cards_html.append(
            f"""
            <div class="sample-card">
              <div class="sample-img-wrap">
                <img src="{uri}" alt="{title}" />
              </div>
              <div class="sample-meta">
                <div class="sample-title">{title}</div>
                <div class="sample-sub">{sub} · <span class="mono">{sample['source_image']}</span></div>
              </div>
            </div>
            """
        )

    tr_map = {
        "Folding_Knife": "Katlanabilir Bıçak",
        "Straight_Knife": "Düz Bıçak",
        "Scissor": "Makas",
        "Utility_Knife": "Maket Bıçağı",
        "Multi-tool_Knife": "Çok Amaçlı Çakı",
    }
    ds_rows = []
    for cname in ["Folding_Knife", "Straight_Knife", "Scissor", "Utility_Knife", "Multi-tool_Knife"]:
        tr_c = ds_summary["splits"]["train"]["class_counts"][cname]
        va_c = ds_summary["splits"]["val"]["class_counts"][cname]
        te_c = ds_summary["splits"]["test"]["class_counts"][cname]
        ds_rows.append(
            f"<tr><td>{tr_map[cname]}</td><td>{tr_c:,}</td><td>{va_c:,}</td><td>{te_c:,}</td></tr>".replace(",", ".")
        )

    # Per-class test summary table rows (sorted by mAP50 desc)
    per_class_sorted = sorted(test_metrics["per_class"], key=lambda x: x["mAP50"], reverse=True)
    perf_rows = []
    for row in per_class_sorted:
        name = tr_map.get(row["class_name"], row["class_name"])
        p_s = f"%{row['precision']*100:.1f}".replace(".", ",")
        r_s = f"%{row['recall']*100:.1f}".replace(".", ",")
        f1_s = f"%{row['f1']*100:.1f}".replace(".", ",")
        m50_s = f"%{row['mAP50']*100:.1f}".replace(".", ",")
        m95_s = f"%{row['mAP50_95']*100:.1f}".replace(".", ",")
        perf_rows.append(
            f"<tr><td>{name}</td><td>{p_s}</td><td>{r_s}</td><td>{f1_s}</td><td class='hi-cell'>{m50_s}</td><td>{m95_s}</td></tr>"
        )

    cm_html = build_confusion_matrix_html(stats)

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>X-Ray Bagaj Görüntülerinde Yasaklı Nesne Tespiti — A1 Poster</title>
<style>
  @page {{
    size: 594mm 841mm;
    margin: 0;
  }}

  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  html, body {{
    width: 594mm;
    height: 841mm;
    overflow: hidden;
    background: #ffffff;
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    color: #1e293b;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  .poster {{
    width: 594mm;
    height: 841mm;
    display: flex;
    flex-direction: column;
    background: #ffffff;
  }}

  /* ===== HEADER ===== */
  .header {{
    padding: 19mm 22mm 11mm 22mm;
    display: flex;
    align-items: center;
    gap: 13mm;
    border-bottom: 3.4mm solid #132a4a;
    position: relative;
  }}
  .header::after {{
    content: "";
    position: absolute;
    left: 22mm;
    bottom: -3.4mm;
    width: 155mm;
    height: 3.4mm;
    background: #0d7a65;
  }}

  .logo-box {{
    width: 46mm;
    height: 46mm;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .logo-box img {{
    width: 46mm;
    height: 46mm;
    object-fit: contain;
  }}

  .header-center {{
    flex: 1;
  }}
  .brand-tag {{
    font-size: 18pt;
    font-weight: 800;
    color: #0d7a65;
    letter-spacing: 0.3pt;
    margin-bottom: 2.5mm;
  }}
  .main-title {{
    font-size: 37pt;
    font-weight: 800;
    color: #132a4a;
    line-height: 1.1;
    letter-spacing: -0.4pt;
    margin-bottom: 4.5mm;
  }}
  .author-name {{
    font-size: 19.5pt;
    font-weight: 700;
    color: #0f172a;
  }}
  .author-dept {{
    font-size: 15pt;
    font-weight: 500;
    color: #475569;
    margin-left: 5mm;
  }}
  .header-right {{
    text-align: right;
    flex-shrink: 0;
  }}
  .uni-name {{
    font-size: 16.5pt;
    font-weight: 700;
    color: #132a4a;
    margin-bottom: 4.5mm;
  }}
  .course-tag {{
    font-size: 13.5pt;
    font-weight: 800;
    color: #0d7a65;
    letter-spacing: 1.1pt;
    text-transform: uppercase;
  }}

  /* ===== 3-COLUMN BODY ===== */
  .body-grid {{
    flex: 1;
    display: grid;
    grid-template-columns: 155mm 220mm 155mm;
    gap: 10mm;
    padding: 13mm 22mm 12mm 22mm;
    overflow: hidden;
  }}

  .col {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8mm;
    min-height: 0;
  }}

  /* Section blocks */
  .section {{
    display: flex;
    flex-direction: column;
  }}
  .sec-header {{
    background: #132a4a;
    color: #ffffff;
    border-radius: 3mm;
    padding: 3.8mm 5.5mm;
    display: flex;
    align-items: center;
    gap: 4.2mm;
    margin-bottom: 5mm;
  }}
  .sec-header.teal {{
    background: #0d7a65;
  }}
  .sec-num {{
    width: 9.2mm;
    height: 9.2mm;
    border-radius: 50%;
    background: #ffffff;
    color: #132a4a;
    font-size: 14.5pt;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .sec-header.teal .sec-num {{
    color: #0d7a65;
  }}
  .sec-title {{
    font-size: 18pt;
    font-weight: 700;
    letter-spacing: 0.2pt;
  }}

  .sec-body {{
    font-size: 14pt;
    line-height: 1.52;
    color: #1e293b;
  }}
  .sec-body p {{
    margin-bottom: 3.8mm;
  }}
  .sec-body p:last-child {{
    margin-bottom: 0;
  }}
  .sec-body strong {{
    color: #0f172a;
    font-weight: 700;
  }}

  .subhead {{
    font-size: 14.8pt;
    font-weight: 800;
    color: #132a4a;
    margin-top: 2mm;
    margin-bottom: 3mm;
  }}

  /* Disclaimer note */
  .proto-note {{
    background: #fffbeb;
    border-left: 2.2mm solid #d97706;
    padding: 3.8mm 5mm;
    border-radius: 0 2.5mm 2.5mm 0;
    font-size: 12.2pt;
    line-height: 1.44;
    color: #78350f;
    margin-top: 3mm;
  }}

  /* Scope pills */
  .scope-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3mm;
    margin-top: 4mm;
  }}
  .scope-box {{
    background: #f8fafc;
    border: 0.5mm solid #e2e8f0;
    border-radius: 2.5mm;
    padding: 3.5mm 4.2mm;
    font-size: 12pt;
    line-height: 1.42;
  }}
  .scope-box.inc {{
    border-top: 1.6mm solid #0d7a65;
  }}
  .scope-box.exc {{
    border-top: 1.6mm solid #94a3b8;
  }}
  .scope-box h4 {{
    font-size: 12.4pt;
    font-weight: 800;
    margin-bottom: 1.8mm;
    color: #132a4a;
  }}

  /* Tables */
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.4pt;
    margin-top: 2mm;
    margin-bottom: 2.5mm;
  }}
  .data-table th {{
    background: #f1f5f9;
    color: #132a4a;
    font-weight: 800;
    text-align: right;
    padding: 2.8mm 3.2mm;
    border-bottom: 0.8mm solid #132a4a;
  }}
  .data-table th:first-child {{
    text-align: left;
  }}
  .data-table td {{
    padding: 2.5mm 3.2mm;
    border-bottom: 0.35mm solid #e2e8f0;
    text-align: right;
    color: #334155;
  }}
  .data-table td:first-child {{
    text-align: left;
    font-weight: 600;
    color: #0f172a;
  }}
  .data-table td.hi-cell {{
    font-weight: 800;
    color: #0d7a65;
  }}
  .data-table tr.total-row td {{
    font-weight: 800;
    color: #0d7a65;
    border-top: 0.7mm solid #0d7a65;
    border-bottom: 0.7mm solid #0d7a65;
    background: #f0fdf9;
  }}

  .caption {{
    font-size: 11.2pt;
    color: #475569;
    line-height: 1.4;
    margin-top: 2mm;
  }}

  /* Pipeline diagram box */
  .pipeline-box {{
    background: #f8fafc;
    border: 0.5mm solid #cbd5e1;
    border-radius: 3mm;
    padding: 4.5mm 4.5mm;
    margin: 4mm 0;
  }}

  /* Spec list */
  .spec-list {{
    list-style: none;
    margin-top: 2.2mm;
  }}
  .spec-list li {{
    position: relative;
    padding-left: 5.5mm;
    margin-bottom: 3mm;
    font-size: 12.8pt;
    line-height: 1.46;
  }}
  .spec-list li::before {{
    content: "";
    position: absolute;
    left: 0;
    top: 2.9mm;
    width: 2.6mm;
    height: 2.6mm;
    border-radius: 50%;
    background: #0d7a65;
  }}

  /* GUI mini-flow card at bottom of Column 1 */
  .gui-card {{
    margin-top: 2mm;
    background: #f8fafc;
    border: 0.6mm solid #cbd5e1;
    border-top: 2mm solid #132a4a;
    border-radius: 3mm;
    padding: 5mm 5.2mm;
  }}
  .gui-card-title {{
    font-size: 13.6pt;
    font-weight: 800;
    color: #132a4a;
    margin-bottom: 3.5mm;
  }}
  .gui-steps {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 2.5mm;
  }}
  .gui-step {{
    background: #ffffff;
    border: 0.45mm solid #cbd5e1;
    border-radius: 2.2mm;
    padding: 2.8mm 2mm;
    text-align: center;
  }}
  .gui-step-num {{
    width: 7mm;
    height: 7mm;
    border-radius: 50%;
    background: #0d7a65;
    color: #ffffff;
    font-size: 11pt;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 1.5mm;
  }}
  .gui-step-txt {{
    font-size: 10.2pt;
    font-weight: 700;
    color: #1e293b;
    line-height: 1.25;
  }}

  /* ===== CENTER COLUMN: BULGULAR ===== */
  .hero-strip {{
    display: grid;
    grid-template-columns: 1.38fr 1fr 1fr 1fr;
    gap: 3.5mm;
    margin-bottom: 5.5mm;
  }}
  .hero-main {{
    background: #f0fdf9;
    border: 0.6mm solid #99f6e4;
    border-left: 2.8mm solid #0d7a65;
    border-radius: 3mm;
    padding: 4.2mm 4.8mm;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .hero-big {{
    font-size: 23.5pt;
    font-weight: 900;
    color: #0d7a65;
    line-height: 1.08;
    white-space: nowrap;
  }}
  .hero-sub {{
    font-size: 11pt;
    font-weight: 600;
    color: #1e293b;
    margin-top: 1.8mm;
    line-height: 1.32;
  }}
  .kpi-card {{
    background: #f8fafc;
    border: 0.5mm solid #cbd5e1;
    border-top: 2mm solid #132a4a;
    border-radius: 3mm;
    padding: 4mm 3.2mm;
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .kpi-card.accent {{
    border-top-color: #0d7a65;
    background: #f0fdf9;
  }}
  .kpi-val {{
    font-size: 24.5pt;
    font-weight: 900;
    color: #132a4a;
    line-height: 1.08;
  }}
  .kpi-card.accent .kpi-val {{
    color: #0d7a65;
  }}
  .kpi-lbl {{
    font-size: 11.8pt;
    font-weight: 700;
    color: #334155;
    margin-top: 1.6mm;
  }}
  .kpi-note {{
    font-size: 10.2pt;
    color: #64748b;
    margin-top: 0.8mm;
  }}

  .fig-card {{
    background: #ffffff;
    border: 0.5mm solid #e2e8f0;
    border-radius: 3mm;
    padding: 3.8mm 4.2mm 3.2mm 4.2mm;
    margin-bottom: 5.5mm;
  }}
  .fig-card img {{
    width: 100%;
    height: auto;
    display: block;
  }}

  /* Confusion Matrix */
  .cm-wrap {{
    background: #ffffff;
    border: 0.5mm solid #e2e8f0;
    border-radius: 3mm;
    padding: 4.2mm 4.8mm;
    margin-bottom: 5.5mm;
  }}
  .cm-title-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 3mm;
  }}
  .cm-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 1.5mm;
    font-size: 12.2pt;
    text-align: center;
  }}
  .cm-table th {{
    font-size: 11pt;
    font-weight: 800;
    color: #132a4a;
    padding: 2mm 1.5mm;
    background: #f1f5f9;
    border-radius: 1.5mm;
  }}
  .cm-corner {{
    text-align: left !important;
    padding-left: 2.5mm !important;
  }}
  .cm-row-lbl {{
    text-align: left;
    font-weight: 700;
    color: #132a4a;
    padding: 2.6mm 2.8mm;
    background: #f8fafc;
    border-radius: 1.5mm;
    font-size: 11.4pt;
    white-space: nowrap;
  }}
  .cm-diag {{
    background: #0d7a65;
    color: #ffffff;
    font-weight: 800;
    border-radius: 1.5mm;
    padding: 2.6mm 1.5mm;
  }}
  .cm-warn {{
    background: #fde68a;
    color: #92400e;
    font-weight: 800;
    border-radius: 1.5mm;
    padding: 2.6mm 1.5mm;
  }}
  .cm-err {{
    background: #f1f5f9;
    color: #334155;
    font-weight: 600;
    border-radius: 1.5mm;
    padding: 2.6mm 1.5mm;
  }}
  .cm-zero {{
    background: #f8fafc;
    color: #94a3b8;
    border-radius: 1.5mm;
    padding: 2.6mm 1.5mm;
  }}
  .cm-bg {{
    background: #eef2f6;
    color: #475569;
    font-weight: 600;
    border-radius: 1.5mm;
    padding: 2.6mm 1.5mm;
  }}
  .cm-bg-hi {{
    background: #e2e8f0;
    color: #1e293b;
    font-weight: 700;
    border-radius: 1.5mm;
    padding: 2.6mm 1.5mm;
  }}
  .cm-empty {{
    background: #f8fafc;
    color: #cbd5e1;
    border-radius: 1.5mm;
  }}

  .perf-table-wrap {{
    background: #ffffff;
    border: 0.5mm solid #e2e8f0;
    border-radius: 3mm;
    padding: 4mm 4.8mm;
    margin-bottom: 5.5mm;
  }}

  /* Summary callout banner */
  .callout-banner {{
    background: linear-gradient(135deg, #0d7a65 0%, #134e4a 100%);
    color: #ffffff;
    border-radius: 3.5mm;
    padding: 6mm 7.5mm;
    margin-top: auto;
  }}
  .callout-eyebrow {{
    font-size: 11.4pt;
    font-weight: 700;
    letter-spacing: 1.3pt;
    text-transform: uppercase;
    color: #a7f3d0;
    margin-bottom: 1.8mm;
  }}
  .callout-headline {{
    font-size: 26pt;
    font-weight: 900;
    line-height: 1.12;
    margin-bottom: 2.2mm;
  }}
  .callout-text {{
    font-size: 12.8pt;
    line-height: 1.45;
    color: #ecfdf5;
  }}

  /* ===== RIGHT COLUMN: SAMPLES & QR ===== */
  .conclusion-box {{
    background: #f0fdf9;
    border: 0.5mm solid #99f6e4;
    border-left: 2.5mm solid #0d7a65;
    border-radius: 2.8mm;
    padding: 4.2mm 4.8mm;
    margin-bottom: 3.5mm;
  }}
  .conclusion-lead {{
    font-size: 14.5pt;
    font-weight: 800;
    color: #0d7a65;
    line-height: 1.34;
    margin-bottom: 2.2mm;
  }}

  .samples-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3.8mm;
  }}
  .sample-card {{
    background: #ffffff;
    border: 0.55mm solid #cbd5e1;
    border-radius: 2.8mm;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .sample-img-wrap {{
    width: 100%;
    aspect-ratio: 4 / 3;
    background: #ffffff;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    border-bottom: 0.4mm solid #e2e8f0;
  }}
  .sample-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .sample-meta {{
    padding: 2.6mm 3mm;
    background: #f8fafc;
  }}
  .sample-title {{
    font-size: 11.2pt;
    font-weight: 800;
    color: #132a4a;
    line-height: 1.25;
  }}
  .sample-sub {{
    font-size: 10.2pt;
    font-weight: 700;
    color: #0d7a65;
    margin-top: 1mm;
  }}
  .mono {{
    font-family: Consolas, "Courier New", monospace;
    color: #64748b;
    font-weight: 500;
  }}

  .ref-list {{
    font-size: 11.8pt;
    line-height: 1.48;
    color: #334155;
  }}
  .ref-list p {{
    margin-bottom: 3mm;
  }}

  .qr-box {{
    margin-top: 4mm;
    padding: 4.8mm 5.2mm;
    background: #f8fafc;
    border: 0.55mm solid #cbd5e1;
    border-left: 2.4mm solid #132a4a;
    border-radius: 3mm;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 5mm;
  }}
  .qr-text h4 {{
    font-size: 14.5pt;
    font-weight: 800;
    color: #132a4a;
    margin-bottom: 1.8mm;
  }}
  .qr-text p {{
    font-size: 11.8pt;
    line-height: 1.42;
    color: #475569;
  }}
  .qr-url {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 10.6pt;
    color: #0d7a65;
    font-weight: 700;
    margin-top: 2mm;
    display: block;
  }}
  .qr-img {{
    width: 34mm;
    height: 34mm;
    border: 0.5mm solid #cbd5e1;
    border-radius: 2.5mm;
    padding: 1.5mm;
    background: #ffffff;
    flex-shrink: 0;
  }}
  .qr-img img {{
    width: 100%;
    height: 100%;
    display: block;
  }}

  /* ===== FOOTER ===== */
  .footer {{
    height: 18mm;
    background: #132a4a;
    color: #e2e8f0;
    padding: 0 22mm;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13pt;
    font-weight: 600;
  }}
  .footer strong {{
    color: #ffffff;
  }}
  .footer .sep {{
    color: #5eead4;
    margin: 0 3.5mm;
  }}
</style>
</head>
<body>
<div class="poster">

  <!-- HEADER -->
  <header class="header">
    <div class="logo-box">
      <img src="{logo_uri}" alt="BAİBÜ Logo" />
    </div>
    <div class="header-center">
      <div class="brand-tag">OPIXray + YOLO11s · Akıllı Bagaj Tarama Prototipi</div>
      <h1 class="main-title">X-Ray Bagaj Görüntülerinde Yasaklı Nesne Tespiti</h1>
      <div>
        <span class="author-name">Hasan KILIÇ</span>
        <span class="author-dept">Bilgisayar Mühendisliği Bölümü</span>
      </div>
    </div>
    <div class="header-right">
      <div class="uni-name">Bolu Abant İzzet Baysal Üniversitesi</div>
      <div class="course-tag">YAPAY SİNİR AĞLARI / NESNE TESPİTİ</div>
    </div>
  </header>

  <!-- 3-COLUMN BODY -->
  <main class="body-grid">

    <!-- COLUMN 1: GİRİŞ, AMAÇ, YÖNTEM, GUI AKIŞI -->
    <div class="col">
      <section class="section">
        <div class="sec-header">
          <span class="sec-num">1</span>
          <span class="sec-title">Giriş</span>
        </div>
        <div class="sec-body">
          <p>
            Havalimanı ve kritik tesis girişlerindeki X-Ray güvenlik taramalarında bagaj içindeki nesneler
            çoğu zaman üst üste binmekte (<strong>örtüşme / occlusion</strong>), farklı açılarda konumlanmakta ve
            karmaşık arka plan dokuları içinde gizlenmektedir.
          </p>
          <p>
            Yoğun yolcu akışında insan gözüyle sürekli tarama yapmak operatör yorgunluğuna yol açarak yasaklı
            kesici nesnelerin gözden kaçma riskini artırır. Derin öğrenme tabanlı nesne tespit modelleri,
            operatörlere hızlı ve tutarlı bir <strong>karar destek katmanı</strong> sunabilir.
          </p>
          <div class="proto-note">
            <strong>Araştırma Prototipi Notu:</strong> Bu sistem akademik bir araştırma prototipidir; güvenlik
            taramasında tek başına karar veren veya gerçek X-Ray cihazının yerini alan bir ürün değildir.
          </div>
        </div>
      </section>

      <section class="section">
        <div class="sec-header teal">
          <span class="sec-num">2</span>
          <span class="sec-title">Amaç ve Kapsam</span>
        </div>
        <div class="sec-body">
          <p>
            Yüklenen X-Ray bagaj görüntüsündeki birden fazla yasaklı kesici nesneyi otomatik tespit ederek
            <strong>Bounding Box</strong> çizen; her nesne için <strong>sınıf</strong>, <strong>konum</strong>,
            <strong>güven skoru</strong> ve <strong>toplam nesne sayısını</strong> gösteren uçtan uca bir prototip
            geliştirmek.
          </p>
          <div class="scope-grid">
            <div class="scope-box inc">
              <h4>✓ Kapsam Dahili</h4>
              Görüntü yükleme, çoklu tespit, sınıf &amp; kutu çizimi, güven skoru, model eğitimi, test metrikleri, Streamlit GUI.
            </div>
            <div class="scope-box exc">
              <h4>✕ Kapsam Harici</h4>
              Video analizi, gerçek zamanlı X-Ray cihaz bağlantısı ve piksel düzeyinde nesne segmentasyonu.
            </div>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="sec-header">
          <span class="sec-num">3</span>
          <span class="sec-title">Yöntem</span>
        </div>
        <div class="sec-body">
          <div class="subhead">OPIXray Veri Kümesi ve Ayrım [1]</div>
          <p>
            Havalimanı uzmanlarınca etiketlenmiş <strong>8.885 X-Ray görüntüsü</strong> ve 5 kesici sınıfı
            kullanıldı. Resmî 7.109 eğitim verisi sınıf dengeli (%85/%15) bölünürken, <strong>1.776 resmî test
            görüntüsü</strong> eğitime hiç dahil edilmedi.
          </p>
          <table class="data-table">
            <thead>
              <tr>
                <th>Sınıf (Kesici Türü)</th>
                <th>Eğitim</th>
                <th>Doğr.</th>
                <th>Test</th>
              </tr>
            </thead>
            <tbody>
              {''.join(ds_rows)}
              <tr class="total-row">
                <td>Toplam Kutu (8.885 grt.)</td>
                <td>6.069</td>
                <td>1.070</td>
                <td>1.780</td>
              </tr>
            </tbody>
          </table>
          <div class="caption">
            Görüntü dağılımı: 6.042 eğitim, 1.067 doğrulama, 1.776 test. Eksik veya bozuk etiket sayısı: 0.
          </div>

          <div class="subhead" style="margin-top: 4.5mm;">Tespit Mimarisi ve Uygulama Akışı</div>
          <div class="pipeline-box">
            <svg viewBox="0 0 430 152" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;">
              <defs>
                <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d7a65"/>
                </marker>
              </defs>
              <rect x="4" y="8" width="124" height="52" rx="8" fill="#eef2ff" stroke="#132a4a" stroke-width="1.8"/>
              <text x="66" y="30" text-anchor="middle" font-size="12" font-weight="800" fill="#132a4a">X-Ray Görüntü</text>
              <text x="66" y="48" text-anchor="middle" font-size="10.2" fill="#475569">640×640 · BGR giriş</text>

              <line x1="128" y1="34" x2="152" y2="34" stroke="#0d7a65" stroke-width="2.2" marker-end="url(#arr)"/>

              <rect x="155" y="8" width="128" height="52" rx="8" fill="#132a4a"/>
              <text x="219" y="30" text-anchor="middle" font-size="12" font-weight="800" fill="#ffffff">YOLO11s Omurga</text>
              <text x="219" y="48" text-anchor="middle" font-size="10" fill="#cbd5e1">C3k2 · SPPF · C2PSA</text>

              <line x1="283" y1="34" x2="305" y2="34" stroke="#0d7a65" stroke-width="2.2" marker-end="url(#arr)"/>

              <rect x="308" y="8" width="118" height="52" rx="8" fill="#f0fdf9" stroke="#0d7a65" stroke-width="1.8"/>
              <text x="367" y="30" text-anchor="middle" font-size="12" font-weight="800" fill="#0d7a65">FPN / PAN Boyun</text>
              <text x="367" y="48" text-anchor="middle" font-size="10" fill="#334155">Çok ölçekli öznitelik</text>

              <path d="M 367 60 L 367 77 L 110 77 L 110 91" fill="none" stroke="#0d7a65" stroke-width="2.2" marker-end="url(#arr)"/>

              <rect x="14" y="94" width="192" height="50" rx="8" fill="#0d7a65"/>
              <text x="110" y="115" text-anchor="middle" font-size="12" font-weight="800" fill="#ffffff">Tespit Başlığı + NMS</text>
              <text x="110" y="133" text-anchor="middle" font-size="10" fill="#d1fae5">5 Sınıf · [x1,y1,x2,y2] · Güven</text>

              <line x1="206" y1="119" x2="232" y2="119" stroke="#0d7a65" stroke-width="2.2" marker-end="url(#arr)"/>

              <rect x="235" y="94" width="184" height="50" rx="8" fill="#ffffff" stroke="#132a4a" stroke-width="1.8"/>
              <text x="327" y="115" text-anchor="middle" font-size="12" font-weight="800" fill="#132a4a">Streamlit Web Arayüzü</text>
              <text x="327" y="133" text-anchor="middle" font-size="10" fill="#475569">Kutu çizimi · Tablo · PNG/JSON</text>
            </svg>
          </div>

          <div class="subhead">Model Eğitimi ve Hiperparametreler</div>
          <ul class="spec-list">
            <li><strong>Mimari:</strong> Ön-eğitimli <strong>YOLO11s</strong> (9,41 M parametre, 21,4 GFLOPs) [2] ile ince ayar (fine-tuning).</li>
            <li><strong>Donanım:</strong> NVIDIA RTX 4060 GPU (8 GB VRAM), PyTorch 2.14 + CUDA 12.6, FP16 karma duyarlılık (AMP).</li>
            <li><strong>Eğitim Planı:</strong> 40 epoch, 640×640 giriş, batch=16, erken durdurma (patience=15). En iyi model <strong>34. epoch</strong>'ta (%90,88 doğrulama mAP@50) kaydedildi.</li>
          </ul>
        </div>
      </section>

      <div class="gui-card">
        <div class="gui-card-title">Streamlit Web Arayüzü (GUI) Kullanım Akışı</div>
        <div class="gui-steps">
          <div class="gui-step">
            <div class="gui-step-num">1</div>
            <div class="gui-step-txt">X-Ray Görüntü Yükle / Seç</div>
          </div>
          <div class="gui-step">
            <div class="gui-step-num">2</div>
            <div class="gui-step-txt">Güven &amp; IoU Eşiği Ayarla</div>
          </div>
          <div class="gui-step">
            <div class="gui-step-num">3</div>
            <div class="gui-step-txt">Kutu, Konum &amp; Skor Tablosu</div>
          </div>
          <div class="gui-step">
            <div class="gui-step-num">4</div>
            <div class="gui-step-txt">PNG &amp; JSON Rapor İndir</div>
          </div>
        </div>
      </div>
    </div>

    <!-- COLUMN 2: BULGULAR (WIDE) -->
    <div class="col">
      <section class="section" style="flex: 1;">
        <div class="sec-header">
          <span class="sec-num">4</span>
          <span class="sec-title">Bulgular</span>
        </div>

        <!-- Hero KPI Strip -->
        <div class="hero-strip">
          <div class="hero-main">
            <div class="hero-big">1.624 / 1.780</div>
            <div class="hero-sub">nesne doğru konumlandırılıp sınıflandırıldı (%91,24 · conf=0,25)</div>
          </div>
          <div class="kpi-card accent">
            <div class="kpi-val">%89,68</div>
            <div class="kpi-lbl">Test mAP@50</div>
            <div class="kpi-note">mAP@50-95: %41,49</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">%88,25</div>
            <div class="kpi-lbl">Kesinlik (P)</div>
            <div class="kpi-note">Duyarlılık (R): %85,83</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">%87,03</div>
            <div class="kpi-lbl">F1 Skoru</div>
            <div class="kpi-note">Hız: 4,6 ms / grt.</div>
          </div>
        </div>

        <!-- Figure 1 -->
        <div class="fig-card">
          <img src="{fig_class_uri}" alt="Sınıf bazlı test başarımı" />
          <div class="caption">
            <strong>Şekil 1.</strong> Resmî OPIXray test setinde (1.776 görüntü) sınıf bazlı mAP@50, Kesinlik ve Duyarlılık skorları.
            Makas (%98,9) ve Çok Amaçlı Çakı (%95,0) en yüksek başarıma ulaşırken, Düz Bıçak (%78,2) en zorlayıcı sınıf olmuştur.
          </div>
        </div>

        <!-- Figure 2 -->
        <div class="fig-card">
          <img src="{fig_train_uri}" alt="Eğitim ve doğrulama eğrileri" />
          <div class="caption">
            <strong>Şekil 2.</strong> 40 epoch boyunca eğitim/doğrulama kayıp düşüşü (solda) ve doğrulama mAP gelişimi (sağda).
            Model aşırı öğrenme göstermeden kararlı yakınsamış, en iyi ağırlıklar 34. epoch'ta (%90,88 mAP@50) saklanmıştır.
          </div>
        </div>

        <!-- Confusion Matrix -->
        <div class="cm-wrap">
          <div class="cm-title-row">
            <div class="subhead" style="margin: 0;">Karışıklık Matrisi (Resmî Test Seti · conf=0,25, IoU ≥ 0,45)</div>
            <div style="font-size: 10.8pt; color: #64748b; font-weight: 700;">1.780 nesne · 97 arka plan yanlışı</div>
          </div>
          {cm_html}
          <div class="caption" style="margin-top: 2.2mm;">
            Yeşil hücreler doğru tespitleri, turuncu hücre en sık sınıf karışmasını (<strong>28 adet</strong> Düz Bıçak → Maket Bıçağı)
            gösterir. *Arka Plan satırı hatalı pozitifleri (FP), Kaçırılan sütunu yakalanamayan nesneleri (FN) belirtir.
          </div>
        </div>

        <!-- Table 1: Detailed per-class metrics -->
        <div class="perf-table-wrap">
          <div class="subhead" style="margin: 0 0 2mm 0;">Tablo 1. Resmî OPIXray Test Seti Sınıf Bazlı Performans Özeti</div>
          <table class="data-table" style="margin: 0;">
            <thead>
              <tr>
                <th>Sınıf</th>
                <th>Kesinlik</th>
                <th>Duyarlılık</th>
                <th>F1</th>
                <th>mAP@50</th>
                <th>mAP@50-95</th>
              </tr>
            </thead>
            <tbody>
              {''.join(perf_rows)}
              <tr class="total-row">
                <td>Genel Ortalama (1.776 grt.)</td>
                <td>%88,3</td>
                <td>%85,8</td>
                <td>%87,0</td>
                <td>%89,7</td>
                <td>%41,5</td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- Bottom Emerald Callout -->
        <div class="callout-banner">
          <div class="callout-eyebrow">RESMÎ OPIXRAY TEST SETİNDE ANA BULGU</div>
          <div class="callout-headline">%89,68 mAP@50 · 4,6 ms Çıkarım Süresi</div>
          <div class="callout-text">
            Eğitimde hiç görülmemiş 1.776 havalimanı X-Ray görüntüsünde YOLO11s; Makas sınıfında %98,9, Çok Amaçlı Çakıda
            %95,0 ve Katlanabilir Bıçakta %91,5 mAP@50 başarımı elde ederek gerçek zamanlı hızda (~217 FPS) güvenilir karar desteği sunmuştur.
          </div>
        </div>
      </section>
    </div>

    <!-- COLUMN 3: TARTIŞMA, SONUÇ, ÖRNEK TAHMİNLER, KAYNAKLAR + QR -->
    <div class="col">
      <section class="section">
        <div class="sec-header">
          <span class="sec-num">5</span>
          <span class="sec-title">Tartışma</span>
        </div>
        <div class="sec-body">
          <p>
            <strong>Geometrik Ayrıştırıcılık:</strong> Makas (365/368 doğru, <strong>0 sınıf karışması</strong>) ve Çok Amaçlı Çakı
            (408/430 doğru), X-Ray'de belirgin metal silüetleri sayesinde yoğun bagaj örtüşmesinde dahi yüksek kararlılıkla tespit edildi.
          </p>
          <p>
            <strong>Hata Analizi:</strong> En sık hata Düz Bıçak ile Maket Bıçağı arasında oluştu (28 örnek; tüm 51 sınıf-içi hatanın
            <strong>%54,9'u</strong>). Bu durumun iki nedeni vardır: (i) ince düz bıçakların X-Ray'de maket bıçağı ağzına görsel
            benzerliği, (ii) Düz Bıçak sınıfının eğitim setinde diğer sınıfların yaklaşık yarısı kadar örneğe (687) sahip olması.
          </p>
          <p>
            <strong>Kanal Tutarlılığı:</strong> X-Ray sahte-renk haritasında metal nesneler mavi, organik maddeler turuncu kodlanır.
            Çıkarımda BGR/RGB kanal sırasının korunması, metal nesne tespit başarımı için kritik bulunmuştur.
          </p>
        </div>
      </section>

      <section class="section">
        <div class="sec-header teal">
          <span class="sec-num">6</span>
          <span class="sec-title">Sonuç</span>
        </div>
        <div class="sec-body">
          <div class="conclusion-box">
            <div class="conclusion-lead">
              OPIXray test setinde %89,68 mAP@50, %87,03 F1 skoru ve 4,6 ms hızla uçtan uca çalışan prototip geliştirildi.
            </div>
            <p style="font-size: 12.4pt; margin: 0;">
              Streamlit arayüzü; görüntü yükleme, güven eşiği ayarı, Bounding Box çizimi, konum/skor tablosu, toplam nesne
              sayısı ve PNG/JSON rapor dışa aktarımını tek ekranda sunar.
            </p>
          </div>
          <p style="font-size: 12.6pt;">
            <strong>Gelecek Çalışmalar:</strong> Düz Bıçak için sınıf ağırlıklı veri artırma, daha yüksek giriş çözünürlüğü (960 px)
            ve SIXray / PIDray veri kümeleriyle çapraz alan genelleme testleri planlanmaktadır.
          </p>
        </div>
      </section>

      <section class="section">
        <div class="sec-header">
          <span class="sec-num">7</span>
          <span class="sec-title">Örnek Tahminler</span>
        </div>
        <div class="samples-grid">
          {''.join(sample_cards_html)}
        </div>
        <div class="caption">
          Resmî OPIXray test setinden gerçek model çıktıları (conf=0,25). Sol üstte tek bagajda çoklu nesne tespiti görülmektedir.
        </div>
      </section>

      <section class="section">
        <div class="sec-header">
          <span class="sec-num">8</span>
          <span class="sec-title">Kaynaklar</span>
        </div>
        <div class="ref-list">
          <p><strong>[1]</strong> Wei, Y., Tao, R., Wu, Z., Ma, Y., Zhang, L. ve Liu, X. (2020). Occluded Prohibited Items Detection: An X-ray Security Inspection Benchmark and De-occlusion Attention Module (OPIXray). <em>ACM Multimedia</em>, s. 138–146.</p>
          <p><strong>[2]</strong> Jocher, G. ve Qiu, J. (2024). Ultralytics YOLO11. <em>github.com/ultralytics/ultralytics</em></p>
          <p><strong>[3]</strong> Paszke, A. vd. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. <em>NeurIPS</em>.</p>
        </div>
      </section>

      <div class="qr-box">
        <div class="qr-text">
          <h4>OPIXray Veri Seti</h4>
          <p>Resmî veri kümesi ve makale kaynak sayfası için QR kodunu okutun.</p>
          <span class="qr-url">github.com/OPIXray-author/OPIXray</span>
        </div>
        <div class="qr-img">
          <img src="{qr_uri}" alt="OPIXray QR Kodu" />
        </div>
      </div>
    </div>

  </main>

  <!-- FOOTER -->
  <footer class="footer">
    <div><strong>X-Ray Bagaj Nesne Tespit Sistemi</strong><span class="sep">/</span>Yapay Sinir Ağları Projesi</div>
    <div>PyTorch · Ultralytics YOLO11s · OpenCV · Streamlit<span class="sep">•</span>Veri Seti: [1] OPIXray</div>
  </footer>

</div>
</body>
</html>
"""
    html_path = POSTER_DIR / "XRay_Nesne_Tespiti_A1_Poster.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"[INFO] HTML poster written to: {html_path}")
    return html_path


def render_pdf_and_preview(html_path: Path) -> tuple[Path, Path]:
    pdf_path = POSTER_DIR / "XRay_Nesne_Tespiti_A1_Poster.pdf"
    preview_path = POSTER_DIR / "poster_preview.png"

    browser = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not browser.exists():
        browser = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

    file_url = html_path.resolve().as_uri()

    cmd_pdf = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        file_url,
    ]
    res = subprocess.run(cmd_pdf, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"PDF rendering failed: {res.stderr}")
    print(f"[INFO] Vector A1 PDF rendered: {pdf_path} ({pdf_path.stat().st_size / 1e6:.2f} MB)")

    cmd_png = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--window-size=2245,3179",
        f"--screenshot={preview_path}",
        file_url,
    ]
    subprocess.run(cmd_png, capture_output=True, text=True, timeout=60)
    if preview_path.exists():
        print(f"[INFO] Preview PNG rendered: {preview_path}")

    return pdf_path, preview_path


def main() -> None:
    POSTER_DIR.mkdir(parents=True, exist_ok=True)
    html_path = build_html()
    render_pdf_and_preview(html_path)


if __name__ == "__main__":
    main()
