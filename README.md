# X-Ray Bagaj Nesne Tespit Sistemi (OPIXray + YOLO)

X-Ray cihazlarından elde edilen bagaj görüntülerindeki yasaklı kesici nesneleri yapay zekâ (YOLO) ile otomatik olarak tespit eden, sınıflandıran, sınırlayıcı kutu (Bounding Box), konum, güven skoru ve toplam nesne sayısını görselleştiren araştırma prototipidir.

> **Önemli Not:** Bu proje bir araştırma prototipidir. Güvenlik taramasında tek başına karar veren veya gerçek güvenlik sisteminin yerini alan bir ürün değildir.

---

## Proje Kapsamı

| Özellik | Durum |
|---|---|
| X-Ray görüntüsü yükleme | Dahil |
| Birden fazla nesne tespiti | Dahil |
| Nesne sınıfını belirleme | Dahil |
| Bounding Box çizimi | Dahil |
| Güven skoru, konum ve toplam nesne sayısı gösterme | Dahil |
| Model eğitimi (OPIXray fine-tuning) | Dahil |
| Performans metrikleri (mAP@50, mAP@50-95, Precision, Recall, F1, Confusion Matrix) | Dahil |
| Web Arayüzü (Streamlit GUI) | Dahil |
| Video analizi | Hariç |
| Gerçek zamanlı X-Ray cihazı bağlantısı | Hariç |
| Nesne segmentasyonu | Hariç |

---

## Veri Seti: OPIXray

- **Kaynak:** [OPIXray GitHub Deposu](https://github.com/OPIXray-author/OPIXray)
- **Toplam:** 8.885 X-Ray bagaj görüntüsü (7.019 eğitim + 1.776 test)
- **Sınıflar (5 kesici kategori):**
  1. `Folding_Knife` — Katlanabilir Bıçak
  2. `Straight_Knife` — Düz Bıçak
  3. `Scissor` — Makas
  4. `Utility_Knife` — Maket Bıçağı
  5. `Multi-tool_Knife` — Çok Amaçlı Çakı

---

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu (Windows + NVIDIA GPU)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Veri Setini İndirme ve YOLO Formatına Hazırlama

```powershell
python scripts/download_opixray.py
python scripts/prepare_opixray.py
```

### 3. Model Eğitimi

```powershell
python scripts/train.py --model yolo11s.pt --epochs 40 --imgsz 640 --batch 16
```

### 4. Test Seti Değerlendirmesi ve Metrik Üretimi

```powershell
python scripts/evaluate.py --split test
```

### 5. Web Arayüzünü (GUI) Başlatma

```powershell
streamlit run app.py
```

---

## Klasör Yapısı

```text
xray-baggage-detection/
├── app.py                   # Streamlit web arayüzü (GUI)
├── requirements.txt         # Python bağımlılıkları
├── src/
│   ├── config.py            # Sınıf tanımları, renkler ve sabit yollar
│   └── inference.py         # YOLO tahmin ve Bounding Box çizim motoru
├── scripts/
│   ├── download_opixray.py  # OPIXray indirme ve arşiv açma
│   ├── prepare_opixray.py   # Format doğrulama/dönüştürme ve train/val/test ayrımı
│   ├── train.py             # GPU üzerinde YOLO model eğitimi
│   └── evaluate.py          # Test metrikleri, grafikler ve örnek tahminler
├── data/                    # Ham ve YOLO formatlı veri seti
├── weights/                 # En iyi eğitilmiş model ağırlıkları (best.pt)
└── reports/                 # Performans metrikleri (JSON/CSV) ve grafikler
```
