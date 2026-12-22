# TermalHDR (HDR-IRNet)

14/16-bit ham LWIR termal görüntülerden (FLIR ADAS v2) kamera ISP'si (`8bit_jpg`) veya sabit doğrusal 8-bit sıkıştırma (`8bit_minmax`) yerine, uçtan-uca türevlenebilir bir HDR ön-katmanıyla doğrudan nesne tespiti (Faster R-CNN ResNet-50 FPN v2) yapan deneysel araştırma deposu.

Bu depo, projenin **tam kaynak kodunu**, tüm **YAML konfigürasyonlarını**, **Colab eğitim defterlerini**, **13-model literatür değerlendirme sonuçlarını** ve **eleştirel metodolojik denetim (adil Ep 50 kıyası + video sekans sızıntısı denetimi)** çıktılarını şeffaf biçimde tek yerde sunar.

> **Şeffaflık Notu (Okumadan Önce Bilinmesi Gereken 2 Kritik Kısıt):**
> 1. **Veri Bölünmesi / Sekans Sızıntısı:** Yerel FLIR ADAS v2 kopyasında `images_thermal_val` bulunmadığından `images_thermal_train` (`133` video sekansı, `9,767` eşlenik kare) `torch.randperm(seed=42)` ile rastgele `%85 / %15` (`8,302 / 1,465`) bölünmüştür. Doğrulama setindeki `117/117` sekans eğitim setiyle çakışmaktadır (`results/fair_ep50_and_split_audit.md`).
> 2. **Checkpoint / Ep 50 Asimetrisi:** İlk 13-model tablosunda `8bit_jpg` yalnızca `best.pt` (`mAP@0.5`), `v6_0_lrp` ise Ep 50 (`best_lrp.pt`) ve `v5_2_2_cd` `+8ep cooldown` ile değerlendirilmiştir. Aşağıdaki **Bölüm 3.2** ve [`results/fair_ep50_and_split_audit.md`](results/fair_ep50_and_split_audit.md) içinde `8bit_jpg_ep50` (`baselines_50ep/8bit_jpg_last.pt`) ile **birebir adil Ep 50 vs Ep 50** kıyası ayrıca sunulmuştur.

---

## 1. Depo Haritası

```text
TermalHDR/
├── src/termalhdr/
│   ├── data/
│   │   ├── tiff_io.py                  # 14/16-bit LWIR TIFF okuyucu (8-bit kırpmayı reddeder)
│   │   ├── flir_adas.py                # FLIR ADAS v2 PyTorch Dataset (16bit, 8bit_jpg, 8bit_minmax)
│   │   └── synthetic_flir.py           # 14-bit sentetik HDR test üreteci
│   ├── models/
│   │   ├── hdr_layer.py                # LearnableHDRLayer (v4/v5 + SpatialHDRUNet) & LearnableYChromaHDR (v6.0, 30 param)
│   │   └── detector.py                 # Baseline8BitDetector & HDRIRNetDetector (Faster R-CNN ResNet-50 FPN v2)
│   └── eval/
│       └── metrics.py                  # COCO mAP, LRP (moLRP/uLRP@0.50), Confusion Matrix, Gradient Check
├── scripts/
│   ├── train_compare.py                # Ortak split, CosineLR, atomik --resume, LRP loglama, eğitim motoru
│   ├── eval_high_dr.py                 # 7 dinamik aralık diliminde değerlendirme
│   ├── eval_literature_final.py        # 13+ model COCO, LRP, TIDE, Caltech/KAIST MR⁻², Paired Bootstrap (B=1,000)
│   ├── generate_visual_gallery.py      # Nitel görsel galeri üreteci
│   ├── preview_dr_bypass_rgb.py        # Y-Chroma / Soft-Ironbow görsel ön-doğrulama
│   └── hdr_inspector_app.py / .html    # TermalHDR Live Studio (interaktif 16-bit inceleyici)
├── configs/                            # v4.0 → v6.0 tüm YAML deney konfigürasyonları
├── notebooks/                          # Colab A100/L4 eğitim notebook'ları
├── tests/test_hdr_pipeline.py          # 16-bit okuma, forward/backward, gradyan akışı testleri
├── docs/
│   └── 08_TermalHDR_Teknik_Ozet_ve_Sayisal_Sonuclar.md
└── results/
    ├── fair_ep50_and_split_audit.md    # Adil Ep 50 kıyası + video sekans sızıntısı raporu
    ├── per_class_and_main6.md          # Ana 6 sınıf ve 8-sınıf bazlı F1 tabloları
    ├── learned_hdr_parameters.json     # v5.1 → v6.0 öğrenilen fiziksel parametreler
    ├── final_literature_eval/          # 13 model CSV, MD, tam JSON (1.6 MB), run.log ve fig1..fig5.png
    ├── training_logs/                  # Epoch-bazlı eğitim CSV'leri (8bit_jpg, 8bit_minmax, v4..v6)
    ├── split_audit/val_dr_stats.csv    # 1,465 doğrulama karesinin dosya adı ve 16-bit DR istatistikleri
    └── figures/                        # Diagnostik ve görsel karşılaştırma grafikleri
```

---

## 2. Mimari Gelişim Özeti (Baseline vs HDR-IRNet `v4 → v6.0`)

Tüm modeller ortak `Faster R-CNN ResNet-50 FPN v2` dedektörü (`trainable_backbone_layers=5`, `640×800`, `43.29M` parametre) üzerinde aynı `train=8,302 / val=1,465` bölünmesiyle eğitilmiştir.

| Model | Ön-Katman Mimarisi | Ön-Katman Param | Eğitim | Değerlendirilen Ağırlık |
| :--- | :--- | ---: | :--- | :--- |
| `8bit_jpg` / `8bit_jpg_ep50` | FLIR kamera kapalı-kutu ISP 8-bit JPG (ön-katman yok) | `0` | 50 ep | `best.pt` / `last.pt` (Ep 50) |
| `8bit_minmax` | 14/16-bit kare-bazlı doğrusal min-max → 8-bit | `0` | 50 ep | `best.pt` |
| `v4_0` | `LearnableHDRLayer`: `γ-CDF` + çok ölçekli FP32 DDE + 8 spektral kanal + highlight/log + `10→3` | `~490` | 50 ep | `best.pt` |
| `v4_1`, `v4_2`, `v5_0` | Bandpass Gauss + RGB korelasyon cezası (`v4_1/v4_2`) ve tam ölçek `SpatialHDRUNet` (`v5_0`, `788K`) | `490`–`788K` | 10/50 ep *(ara faz)* | `best.pt` |
| `v5_1` | `v4_2` + 1/2 ölçek depthwise-separable `SpatialHDRUNet` (`ch=16`, FP16) | `27,722` | 50 ep | `best.pt` (Ep 34) |
| `v5_2_s1` / `v5_2` | `v5_1` + `Plateau Floor` + `Gain-Only DR-Gate` (`+3` skaler param): S1 donuk `+6 ep`, S2 ince ayar `+6 ep` | `27,725` | `v5_1` üzerine `+12 ep` | `best.pt` |
| `v5_2_2` / `v5_2_2_cd` | `v5_2` mimarisi sıfırdan `50→65 ep` (`v5_2_2`) ve son ağırlık üzerine `+8 ep` cooldown (`v5_2_2_cd`) | `27,725` | 50→65 ep / `+8 ep` | `best.pt` (Ep 28 / +Ep 7) |
| `v6_0` / `v6_0_lrp` | `LearnableYChromaHDR`: Plateau `γ-CDF` + çok ölçekli DDE + `DR-Gate` + `highlight_tail` (`Y`) + öğrenilebilir 6-ankrajlı Soft-Ironbow `(Cr, Cb)` (`SpatialHDRUNet` ve 8-bant yok) | **`30`** | 50 ep | `best.pt` (Ep 32) / `best_lrp.pt` (Ep 50) |

---

## 3. Ana Sayısal Bulgular

### 3.1. Adil Ep 50 vs Ep 50 Kıyaslaması (Checkpoint Asimetrisi Giderilmiş)

Detaylı bootstrap ve 5-dilim tablosu: [`results/fair_ep50_and_split_audit.md`](results/fair_ep50_and_split_audit.md)

| Dilim | Model | `mAP@0.5` | `mAP@.5:.95` | `moLRP` (↑) | `μLRP@0.50` (↑) | `person MR⁻²` (↓) | `FP@0.50` (↓) | `ΔμLRP` vs `jpg_ep50` (`p`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **`all_val`** (`1,465`) | `8bit_jpg_ep50` | **76.96** | 47.01 | 40.90 | 42.52 | 36.84% | 4,382 | *ref* |
| | `v6_0_lrp` *(30 param)* | 76.75 | **47.08** | 41.09 | 42.37 | **35.53%** | 4,455 | `-0.152` (`p=0.304`) |
| | `v5_2_2_cd` *(27.7K)* | 76.41 | 46.82 | **41.45** | **42.62** | 36.51% | **4,243** | `+0.093` (`p=0.536`) |
| **`robust_hdr_top20`** (`293`) | `8bit_jpg_ep50` | 76.55 | 48.06 | 43.04 | 42.86 | 34.78% | 676 | *ref* |
| | `v6_0_lrp` *(30 param)* | 76.13 | 47.56 | 42.10 | **43.46** | **32.25%** | 662 | `+0.596` (`p=0.130`) |
| | `v5_2_2_cd` *(27.7K)* | **79.93** | **50.22** | **45.13** | 43.35 | 35.50% | **647** | `+0.488` (`p=0.236`) |
| **`normal_dr_bottom50`** (`733`) | `8bit_jpg_ep50` | **73.61** | **44.57** | **39.31** | 42.09 | 35.38% | 2,224 | *ref* |
| | `v6_0_lrp` | 73.12 | 44.29 | 39.09 | 41.93 | **34.18%** | 2,261 | `-0.154` (`p=0.430`) |
| | `v5_2_2_cd` | 72.74 | 43.82 | 39.03 | **42.15** | 35.12% | **2,186** | `+0.066` (`p=0.814`) |
| **`hotspot_top10`** (`147`) | `8bit_jpg_ep50` | **76.47** | 46.50 | 41.13 | **42.08** | 41.59% | **509** | *ref* |
| | `v6_0_lrp` | 74.89 | **46.66** | 41.32 | 41.10 | 40.46% | 566 | `-1.016` (`p=0.024`) |
| | `v5_2_2_cd` | 75.07 | 45.55 | **41.38** | 41.53 | **40.10%** | 514 | `-0.585` (`p=0.168`) |

### 3.2. `best.pt` (mAP@0.5) Seçimiyle 13-Model Özeti

Tam 13-model, 7-dilim, TIDE, COCO-Scale ve Bootstrap tabloları:
- [`results/final_literature_eval/final_literature_summary.md`](results/final_literature_eval/final_literature_summary.md)
- [`results/final_literature_eval/final_literature_summary.csv`](results/final_literature_eval/final_literature_summary.csv)
- [`results/per_class_and_main6.md`](results/per_class_and_main6.md)
- [`docs/08_TermalHDR_Teknik_Ozet_ve_Sayisal_Sonuclar.md`](docs/08_TermalHDR_Teknik_Ozet_ve_Sayisal_Sonuclar.md)

### 3.3. Donanım Gecikmesi (`GTX 1660 Ti 6 GB`, FP32, `512×640`)

| Model | Ön-Katman Param | Ön-Katman Süresi | Uçtan-Uca (`16-bit → Tespit`) | A100 Eğitim (`bs=8`) |
| :--- | ---: | :---: | :---: | :---: |
| `8bit_jpg` | `0` | `—` | `133.57 ms` (`7.49 FPS`) | `~7.2 dk/ep` |
| `v5_1` | `27,722` | `14.47 ms` (`69.1 FPS`) | `148.49 ms` (`6.73 FPS`) | `~7.2 dk/ep` |
| `v5_2_2` / `v5_2_2_cd` | `27,725` | `15.23 ms` (`65.7 FPS`) | `~149 ms` (`~6.7 FPS`) | `~7.6 dk/ep` |
| `v6_0` / `v6_0_lrp` | `30` | `8.47 ms` (`118.1 FPS`) | `~142 ms` (`~7.0 FPS`) | `~6.1 dk/ep` |

---

## 4. Temel Grafikler ve Nitel Diagnostikler

### 7 Dinamik Aralık Diliminde LRP / VRU Karşılaştırması (13 Model)
![LRP 7 Slices](results/final_literature_eval/fig1_lrp_vru_7slices.png)

### TIDE Hata Ayrıştırması & ADAS Yaya/VRU `MR⁻²` Eğrileri
![TIDE](results/final_literature_eval/fig2_tide_error_breakdown.png)
![ADAS LAMR](results/final_literature_eval/fig3_vru_fppi_missrate.png)

### `v6.0 Y-Chroma+` Öğrenilen Soft-Ironbow Palet Eğrisi ve 16-bit Çıktı
![v60 Diagnostics](results/figures/v60_diagnostics.png)

### Dar / Geçiş / Yüksek DR ve Hotspot Sahne Karşılaştırması
![DR Visual Comparison](results/figures/y_chroma_rgb_comparison.jpg)

---

## 5. Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt

# 1) Birim testleri (14/16-bit okuma, forward/backward, gradyan akışı)
pytest tests/test_hdr_pipeline.py -v

# 2) Eğitim (örnek: v6.0 Y-Chroma+)
python scripts/train_compare.py \
  --config configs/v60_ychroma_resnet50.yaml \
  --root data/FLIR_ADAS_v2 \
  --variants hdr_irnet --epochs 50 --batch-size 8 --eval-every-epoch --resume

# 3) 13-model literatür değerlendirmesi
python scripts/eval_literature_final.py --data-root data/FLIR_ADAS_v2 --batch-size 4
```

> **Not:** FLIR ADAS v2 ham veri seti (`data/FLIR_ADAS_v2/`) ve `.pt` model ağırlıkları boyut ve lisans nedeniyle GitHub deposuna dahil edilmemiştir.
