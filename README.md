# TermalHDR (HDR-IRNet)

14/16-bit ham LWIR termal görüntülerden (**Teledyne FLIR ADAS v2**), kapalı-kutu kamera ISP'sine (`8bit_jpg`) veya sabit doğrusal sıkıştırmaya (`8bit_minmax`) ihtiyaç duymadan, uçtan-uca öğrenilebilir hafif HDR ön-katmanlarıyla (**`v6.1 Y-ChromaFast` — `29` parametre** ve **`v5.2.2.1 SpatialHDRUNet` — `28,212` toplam / `27,722` U-Net parametre**) doğrudan nesne tespiti (`Faster R-CNN ResNet-50 FPN v2`, **ImageNet pretrained ResNet-50 omurgası**, FPN/RPN/ROI sıfırdan) yapan açık kaynaklı araştırma deposu.

Bu depo; **tam kaynak kodunu**, **tüm YAML konfigürasyonlarını**, **Colab A100/L4 eğitim defterlerini**, **Faz 1 metodolojik denetimini (`fair_ep50_and_split_audit.md`)**, **kapatılan 5 teknik hatanın regresyon testlerini** ve **Faz 2 resmi sızıntısız FLIR ADAS v2 (`%0` video sızıntısı) 50-epoch eğitim sonuçlarını** eksiksiz ve şeffaf biçimde sunar.

---

## Araştırma Süreci ve Metodolojik Şeffaflık Özeti

Projede bilimsel dürüstlük gereği iki fazlı geliştirme geçmişinin tamamı depoda korunmuştur:

1. **Faz 1 (İlk 13-Model Keşif Fazı & Hakem Denetimi — [`results/fair_ep50_and_split_audit.md`](results/fair_ep50_and_split_audit.md)):**
   - Yerel arşivde yalnızca `images_thermal_train` bulunduğundan ilk deneyler `seed=42` rastgele kare bölünmesiyle (`8,302 / 1,465`) yürütülmüştü.
   - Bağımsız kod ve metodoloji denetimi sonucunda: **(a)** rastgele kare bölünmesinde `117/117` video sekansı sızıntısı olduğu (`~77.7% mAP@0.5` skorlarının bu yüzden şiştiği), **(b)** `best.pt` vs `Ep 50` seçim asimetrisinin `μLRP@0.50`'yi tek başına `+2.16` puan kaydırdığı ve **(c)** kodda 5 somut teknik hata (`metrics.py` `0.25/0.50` LRP eşik karışması, `v6.0` ölü `31×31` blok + yıkıcı `y_sharp` son-germesi + dar parametre sınırları, çift çarpılmış palet regularization `0.02×0.01`) bulunduğu doğrulandı.
2. **Faz 2 (Güncel Ana Sonuçlar — Resmi Sızıntısız Teledyne FLIR ADAS v2 + `v6.1` Düzeltmeleri — [`results/official_val_50ep/official_clean_val_results.md`](results/official_val_50ep/official_clean_val_results.md)):**
   - Kod hatalarının tamamı düzeltilip birim testleriyle (`tests/test_hdr_pipeline.py`) kilitlendi.
   - Teledyne FLIR resmi `images_thermal_val` (`1,144` ortak kare [`19` boş GT karesi dahil `skip_empty=False`; eğitim içi dolu-kare takibinde `1,125` kare], `17` ayrık video) ve `video_thermal_test` (`3,749` ham kare / `2,151` doğrulanmış gerçek `uint16` kare, `8` / `6` ayrık video) setleri CRC32 doğrulamasıyla indirildi (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).
   - Tüm modeller sızıntısız resmi bölünmede **birebir aynı 50-epoch protokolü ve simetrik checkpoint seçim kurallarıyla** sıfırdan eğitildi.

---

## 1. Faz 2: Resmi Sızıntısız FLIR ADAS v2 (`%0` Video Sızıntısı) Sonuçları

- **Eğitim Kümesi (`images_thermal_train`):** `9,767` ortak (`16bit ∩ 8bit_jpg`) dolu kare (`10,742` toplam COCO karesi), **`133` video**
- **Doğrulama Kümesi (`images_thermal_val`):** Eğitim içi epoch takibinde `1,125` dolu ortak kare (`16,524` GT kutu, 8 sınıf); tam değerlendirmede (`skip_empty=False`) `1,144` ortak kare (`19` boş kare dahil), **`17` video** (`train ∩ val = 0`)
- **Bağımsız Final Test (`video_thermal_test`):** Ham `3,749` kareden (`8` video), test öncesi `require_high_bit=True` denetimiyle **`uint8` (`0–255`) paketlenmiş `2` video (`1,598` kare, `%42.6`) elenerek** doğrulanan **`2,151` gerçek `uint16` kare** (`256` boş GT karesi dahil `skip_empty=False`), **`6` video**, **`evaluated_classes=5`** (`bike/motor/bus` GT=0; test VRU = `person`) — ön-kayıt (`pre-final-test-v3`) ve final test çıktıları (`results/official_literature_eval_test/`) tamamlanıp dondurulmuştur.
- **Ortak Dedektör ve Omurga:** `Faster R-CNN ResNet-50 FPN v2` (`weights=None, weights_backbone="DEFAULT"` → **ImageNet pretrained ResNet-50 backbone**; FPN, RPN ve ROI Head katmanları sıfırdan eğitilmiştir, COCO pretrained değildir)
- **Hedef Sınıflar (8):** `person`, `bike`, `car`, `motor`, `bus`, `truck`, `light`, `sign` *(Ana 6 sınıf: `light`, `sign` hariç; VRU: `person`, `bike`, `motor`)*

### 1.1. Simetrik Checkpoint Seçim Kurallarına Göre 50-Epoch Karşılaştırma (`images_thermal_val`)

Detaylı rapor ve epoch CSV kayıtları: [`results/official_val_50ep/official_clean_val_results.md`](results/official_val_50ep/official_clean_val_results.md)

| Simetrik Seçim Kuralı | Model | Ön-Katman Param | Ep | `mAP@0.5` (%) | `mAP@.5:.95` (%) | `Macro F1` (%) | `moLRP` (↑) | `uLRP@0.50` (↑) | `VRU uLRP` (↑) | `FP@0.50` (↓) |
| :--- | :--- | ---: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **Best `mAP@0.5`** (`*_best.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | 21 | 61.80 | 36.74 | 53.42 | **30.92** | 36.81 | 34.23 | **4,728** |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 20 | 62.42 | 36.46 | **55.53** | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `28,212` | 18 | 61.86 | 36.88 | 52.42 | 30.17 | 36.21 | **34.87** | 5,149 |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 20 | **63.07**¹ | **36.99**¹ | 53.43 | 30.62 | **36.95** | 34.56 | 4,793 |
| **Best `mAP@.5:.95`** *(log satırı; ayrı `.pt` yok)*² | `8bit_jpg_1` *(FLIR ISP)* | `0` | 26 | 61.47 | 37.13 | 54.85 | 30.76 | 36.90 | 35.82 | 4,799 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 20 | 62.42 | 36.46 | 55.53 | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `28,212` | 35 | 60.61 | 37.04 | **56.97** | 30.95 | **38.00** | **36.10** | **4,148** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 32 | **62.77** | **38.36**² | 56.91 | **31.72** | 37.95 | 35.51 | 4,295 |
| **Best `moLRP`** (`*_best_molrp.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | 38 | 59.52 | 36.11 | **57.54** | 31.10 | **38.52** | **36.56** | **3,674** |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 34 | 62.07 | 36.41 | 57.53 | 31.41 | 37.33 | 35.65 | 4,221 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `28,212` | 35 | 60.61 | 37.04 | 56.97 | 30.95 | 38.00 | 36.10 | 4,148 |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 26 | **62.19** | **37.72** | 56.43 | **32.12** | 37.07 | 36.29 | 4,835 |
| **Best `uLRP@0.50`** (`*_best_lrp.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | 46 | 58.63 | 35.65 | 58.50 | 30.63 | 38.61 | 36.81 | 3,387 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 47 | 59.62 | 35.47 | 58.88 | 30.57 | 38.34 | 35.96 | 3,281 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `28,212` | 45 | 58.94 | 36.31 | 57.66 | 30.82 | 39.03 | **37.24** | **3,201** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 42 | **60.98** | **37.10** | **60.95** | **31.35** | **39.21** | 37.12 | 3,303 |
| **Ep 50 (`*_last.pt`, Son Epoch)** | `8bit_jpg_1` *(FLIR ISP)* | `0` | 50 | 59.09 | 35.45 | 58.25 | 30.43 | 38.56 | 36.71 | 3,395 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 50 | 59.44 | 35.22 | 59.21 | 30.77 | 38.27 | 35.78 | 3,358 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `28,212` | 50 | 58.34 | 35.91 | 57.48 | 30.66 | 38.84 | 36.82 | **3,225** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 50 | **60.53** | **36.88** | **60.97** | **31.43** | **38.91** | **36.85** | 3,405 |
| **Ep 41–50 Ortalaması** *(10-epoch kararlılık)* | `8bit_jpg_1` *(FLIR ISP)* | `0` | 41–50 | 59.01 | 35.63 | 58.33 | 30.53 | 38.46 | 36.63 | 3,478 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 41–50 | 59.73 | 35.47 | 58.84 | 30.65 | 38.07 | 35.70 | 3,514 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `28,212` | 41–50 | 58.91 | 36.11 | 57.68 | 30.63 | 38.78 | 36.87 | **3,365** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 41–50 | **60.73** | **37.00** | **60.56** | **31.39** | **38.86** | 36.79 | 3,522 |

> *¹ `L4 ↔ A100` Yuvarlama Dipnotu:* `v6_1` eğitimi Ep 1–38 arasında Colab L4 (`epoch_metrics_v6_1.csv` Ep 20 anlık ölçümü: `63.06% / 36.96%`, `FP=4,790`), Ep 39–50 devamı (`--resume`) ve eğitim sonu `hdr_irnet_best.pt` yeniden-değerlendirmesi Colab A100 (`63.07% / 36.99%`, `FP=4,793`) üzerinde koşulduğundan FP16/TF32 kaynaklı `0.01` puanlık fark şeffafça belirtilmiştir.  
> *² Ep 32 Tek-Epoch Notu:* Eğitim sırasında ayrı `*_best_map95.pt` kaydedilmemektedir (`Best mAP@.5:.95` satırı CSV log zirvesidir ve Ep 31→32→33'te `37.41 → 38.36 → 37.40` tek-epoch sıçramasıdır). Tek-epoch gürültüsünden arındırılmış asıl kararlılık kanıtı **Ep 41–50 son 10-epoch ortalamasıdır** (`v6_1`: **`60.73% / 37.00%`** vs rakipler `58.91–59.73% / 35.47–36.11%`).

> **4-Model Resmi Doğrulama (`val`) Özeti:** 5 seçim kuralı × 4 çekirdek metriğin (`mAP@0.5`, `mAP@.5:.95`, `moLRP`, `uLRP@0.50`) **`17/20` hücresinde** **29 parametreli `v6_1`** liderdir (`Ep 50` ve `Best uLRP@0.50` kurallarında **`4/4`** tam liderlik). `v6_1`'de `palette_max_delta = 0.0035` (<1 gri seviye) ve 3 sınır parametresi (`span_floor_dn = 2486.7 / 2500`, `dr_gate_tau_dn = 150.9 / 150`, `chroma_narrow = 0.2572 / 0.25`, `dr_gate_alpha = 0.517`) dikkate alındığında aktif iç parametre sayısı pratikte ~8–11'dir.

### 1.2. Bağımsız Final Test Sonuçları (`video_thermal_test`: `2,151` Gerçek `uint16` Kare, `6` Video, `5` Aktif Sınıf)

Detaylı çıktılar: [`results/official_literature_eval_test/final_literature_summary.md`](results/official_literature_eval_test/final_literature_summary.md) · Ön-kayıt: [`docs/12_Preregistration_Final_Test.md`](docs/12_Preregistration_Final_Test.md)

| Model (`Ep 50`, `last.pt`) | Ek Param | `mAP@0.5` (%) | `mAP@.5:.95` (%) | `moLRP` (↑) | `μLRP@0.50` (↑) | `person MR⁻²` (↓) | `FP@0.50` (↓) | `robust_hdr_top20` `mAP@.5:.95` | `high_dr_top20` `mAP@.5:.95` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `8bit_jpg_1_ep50` | `0` | 38.40 | 23.98 | 22.30 | 26.23 | **21.59%** | **3,490** | 22.52 | 9.96 |
| `8bit_minmax_1_ep50` | `0` | 39.93 | 24.80 | 22.88 | 26.82 | 22.21% | 3,673 | **25.34** | **15.68** |
| `v5_2_2_1_ep50` | `28,212` | **40.87** | **25.83** | **24.07** | 27.31 | 23.76% | 4,128 | 24.80 | 13.10 |
| `v6_1_ep50` | `29` | 38.84 | 25.07 | 23.02 | **27.78** | 23.78% | 3,633 | 21.76 | 8.78 |

- **Ön-Kayıtlı Birincil Hipotez (`v6_1_ep50 − 8bit_jpg_1_ep50`, `mAP@0.5:0.95`):** `Δ = +1.084` (`25.069` vs `23.985`), video-kümeli `%95 CI = [-0.308, +10.571]`, havuzlanmış eşleştirilmiş küme tam permütasyon `p = 0.2188` *(ağırlıksız video-düzeyi sign-flip `p = 0.46875`)*, bireysel video kazanımı **`3/6`** (kazanç 2 videoda yoğunlaşmıştır: `4FRn`, `vbrS`), LOVO **`6/6` pozitif** (`[+0.426, +2.880]`) → **`inconclusive_CI_includes_0`**.
- **Dürüst Kısıtlar:** `v5_2_2_1_ep50` genel `mAP@0.5` (`40.87%`), `mAP@.5:.95` (`25.83%`) ve `moLRP` (`24.07`) lideridir; `8bit_minmax_1_ep50` (0 parametre) genel `mAP@0.5`'te `v6_1`'in önünde (`39.93%` vs `38.84%`) ve `robust_hdr_top20` / `high_dr_top20` dilimlerinde birinci sıradadır; `v6_1_frozen_init` ve `8bit_clahe` koşuları hesaplama bütçesi kısıtı nedeniyle tamamlanmamıştır; tüm Faz 2 koşuları tek tohum (`seed=42`) ve `n=6` gerçek `uint16` test videosu ile sınırlıdır.

### 1.3. `v6.1 Y-ChromaFast` Resmi Val Diagnostik Çıktısı (`29` Öğrenilen Parametre)
![v6.1 Official Diagnostics](results/official_val_50ep/v61_official_diagnostics.png)

---

## 2. Depo Haritası

```text
TermalHDR/
├── LICENSE                                         # MIT Lisansı (+ Teledyne FLIR veri seti bildirimi)
├── requirements.txt
├── src/termalhdr/
│   ├── data/
│   │   ├── tiff_io.py                              # 14/16-bit LWIR TIFF okuyucu (8-bit kırpmayı reddeder)
│   │   ├── flir_adas.py                            # FLIR ADAS v2 Dataset (train / val / video_thermal_test)
│   │   └── synthetic_flir.py                       # 14-bit sentetik HDR test üreteci
│   ├── models/
│   │   ├── hdr_layer.py                            # LearnableHDRLayer (v4/v5), LearnableYChromaHDR (v6.0) & LearnableYChromaHDRv61 (v6.1, 29p)
│   │   └── detector.py                             # Baseline8BitDetector & HDRIRNetDetector (Faster R-CNN R50 FPN v2 / YOLO)
│   └── eval/
│       └── metrics.py                              # 101-noktalı COCO-stili AP (maskeli GT), LRP (moLRP & uLRP@0.50), Confusion Matrix
├── scripts/
│   ├── train_compare.py                            # Resmi val + sequence-disjoint split, split_manifest.json, best_molrp.pt, --resume
│   ├── eval_high_dr.py                             # 7 dinamik aralık diliminde değerlendirme (skip_empty=False, SHA256 cache)
│   ├── eval_literature_final.py                    # COCO-stili AP, LRP, TIDE-benzeri ΔAP, FLIR-uyarlı MR⁻², 8-Video LOVO & Blok/Video Bootstrap
│   ├── generate_visual_gallery.py                  # Nitel görsel galeri ve palet/S-eğrisi üreteci
│   ├── benchmark_hdr_latency.py                    # Tekrarlanabilir GTX 1660 Ti (FP32, B=1) gecikme ve parametre sayım betiği
│   ├── preview_dr_bypass_rgb.py                    # Y-Chroma / Soft-Ironbow görsel ön-doğrulama
│   └── hdr_inspector_app.py / .html                # TermalHDR Live Studio (interaktif 16-bit inceleyici)
├── configs/
│   ├── v61_ychroma_resnet50.yaml                   # Faz 2 fizik-esinli: v6.1 Y-ChromaFast (29 param, ImageNet pretrained R50)
│   ├── v522_resnet50.yaml                          # Faz 2 çok-bantlı/uzamsal: v5.2.2.1 SpatialHDRUNet (28,212 toplam / 27,722 U-Net param, ImageNet pretrained R50)
│   └── v4*.yaml .. v60_ychroma_resnet50.yaml       # Faz 1 tarihsel deney konfigürasyonları
├── notebooks/
│   ├── TermalHDR_Colab_v61_CleanOfficial_A100.ipynb # Faz 2 resmi sızıntısız 4-model × 50-epoch Colab defteri
│   └── TermalHDR_Colab_*.ipynb                     # Faz 1 arşiv defterleri
├── tests/test_hdr_pipeline.py                      # 16-bit okuma, v6.1 gradyan/dar-DR, LRP@0.50 ve sequence-disjoint regresyon testleri
├── docs/
│   ├── 08_TermalHDR_Teknik_Ozet_ve_Sayisal_Sonuclar.md
│   ├── 10_TermalHDR_v61_Temiz_Split_AI_Danisma_Paketi.md
│   ├── 11_TermalHDR_Final_Test_Oncesi_AI_Danisma_Paketi.md
│   └── 12_Preregistration_Final_Test.md            # Dondurulmuş ön-kayıt protokolü (pre-final-test-v3)
└── results/
    ├── official_literature_eval_test/              # BAĞIMSIZ FİNAL TEST: 2,151 gerçek uint16 kare, 6 video, bootstrap & fig1..fig5
    ├── official_literature_eval_val/               # RESMİ VAL PROVASI: 1,144 kare, 17 video, fig1..fig5
    ├── official_val_50ep/                          # FAZ 2: Resmi sızıntısız FLIR ADAS v2 sonuçları, 50-ep CSV'ler ve diagnostikler
    │   ├── official_clean_val_results.md
    │   ├── epoch_metrics_{8bit_jpg_1,8bit_minmax_1,v5_2_2_1,v6_1}.csv
    │   ├── v61_official_diagnostics.png
    │   └── confusion_matrix_{8bit_jpg_1,8bit_minmax_1,v5_2_2_1,v6_1}.png
    ├── learned_hdr_parameters.json                 # v5.1 → v6.0 → v6.1 (resmi) öğrenilen tüm fiziksel parametreler
    ├── latency_benchmark_gtx1660ti.log             # Tekrarlanabilir GTX 1660 Ti parametre sayımı (28,212/29) ve gecikme logu
    ├── fair_ep50_and_split_audit.md                # FAZ 1 DENETİMİ: Adil Ep 50 kıyası + 117/117 video sızıntısı kanıtı
    ├── per_class_and_main6.md                      # Faz 1 sınıf bazlı tablolar
    ├── final_literature_eval/                      # Faz 1 13-model CSV, MD, JSON ve fig1..fig5.png
    ├── training_logs/                              # Faz 1 epoch CSV'leri
    └── figures/                                    # Mimari ve nitel görsel karşılaştırmalar
```

---

## 3. Mimari Evrim ve Ön-Katman Gecikmesi (`GTX 1660 Ti 6 GB`, FP32, `B=1`, `512×640`)

Tekrarlanabilir ön-katman ölçümü (`scripts/benchmark_hdr_latency.py` → [`results/latency_benchmark_gtx1660ti.log`](results/latency_benchmark_gtx1660ti.log)): NVIDIA GTX 1660 Ti (6 GB VRAM), PyTorch `2.14.1+cu126`, FP32, `B=1`, `512×640`, **sentetik 14-bit termal dağılım** girdisi, `30` ısınma + `100` ölçüm iterasyonu, CUDA Event senkronizasyonu.

| Model | Ön-Katman Mimarisi | Ön-Katman Param | Ön-Katman Fwd (`B=1`, ort. / med.) | Ön-Katman Fwd+Bwd (`B=1`, ort. / med.) | Ön-Katman Hız (`B=1`) |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `8bit_jpg_1` | FLIR kapalı-kutu kamera ISP 8-bit JPG (ön-katman yok) | `0` | `—` | `—` | `—` |
| `8bit_minmax_1` | Kare-bazlı doğrusal 16→8 bit min-max | `0` | `<0.5 ms` *(tahmini)* | `—` | `—` |
| `v5.2.2.1` | `LearnableHDRLayer`: Plateau `γ-CDF` + DDE + `DR-Gate` + 8 Gauss bandı + highlight/log + `SpatialHDRUNet` (`ch=16`, DW-Sep, 1/2 ölçek) | `28,212` *(U-Net: `27,722` + `490`)* | `16.38 ms` / `15.76 ms` | `52.65 ms` / `49.76 ms` | `61.1 FPS` |
| `v6.0` *(Faz 1)* | `LearnableYChromaHDR`: Plateau `γ-CDF` + DDE + `31×31` yerel kontrast + `y_sharp` + 6-ankraj Soft-Ironbow `(Cr,Cb)` | `30` | `11.21 ms` / `11.69 ms` | `28.16 ms` / `24.74 ms` | `89.2 FPS` |
| **`v6.1` *(Faz 2, 29p)*** | **`LearnableYChromaHDRv61`:** Vektörize `scatter_add_` Plateau `γ-CDF` (kimlik-koruyucu `DR-Gate` karışımlı) + `4×4` strided quantile + çok-ölçekli DDE + çift-hedefli `highlight_tail` (`Y` & `Cr,Cb`) + 6-ankraj Soft-Ironbow | **`29`** | **`6.33 ms`** / **`6.31 ms`** *(`-43.5%` vs v6.0)* | **`19.84 ms`** / **`18.87 ms`** *(`-29.5%` vs v6.0)* | **`157.9 FPS`** |

> **Tam Sistem Çıkarımı & Donanım Ayrımı:** Yerel GTX 1660 Ti yalnızca kod doğrulama, yukarıdaki izole ön-katman gecikme ölçümü ve Live Studio için kullanılmıştır (Faz 1 ön-denemesinde tek-kare `B=1` FP32 tam Faster R-CNN `8bit_jpg` baseline'ı GTX 1660 Ti üzerinde `133.57 ms` / `7.49 FPS` olarak gözlenmiştir). Faz 2'deki tüm 50-epoch model eğitimleri ve 2,151 karelik bağımsız test tam-sistem çıkarımları (`Faster R-CNN ResNet-50 FPN v2`, `512×640`, `batch_size=8`, AMP) **Google Colab GPU (NVIDIA L4/A100)** üzerinde gerçekleştirilmiş ve **`18.6–20.8 FPS`** (`v6_1`: `~20.1 FPS`) hızında tamamlanmıştır.

---

## 4. Kurulum, Test ve Yeniden Üretim

```bash
pip install -r requirements.txt

# 1) Tüm birim ve regresyon testlerini çalıştır (16-bit okuma, v6.1 gradyan/dar-DR, LRP@0.50, sequence-disjoint split)
pytest tests/test_hdr_pipeline.py -v

# 2) Faz 2: Resmi sızıntısız FLIR ADAS v2 üzerinde v6.1 Y-ChromaFast 50-epoch eğitimi
python scripts/train_compare.py \
  --config configs/v61_ychroma_resnet50.yaml \
  --root data/FLIR_ADAS_v2 \
  --variants hdr_irnet --epochs 50 --batch-size 8 --eval-every-epoch --resume \
  --out outputs/run_v6_1_official_50ep

# 3) Faz 2: Resmi val (1,144 kare, 17 video) değerlendirmesi
# Not: --drive-out argümanı model klasörlerini (baselines_1_official_50ep/, run_v6_1_official_50ep/, run_v5_2_2_1_clean_50ep/)
# barındıran üst dizini göstermelidir (Colab Google Drive'da: --drive-out "/content/drive/MyDrive/TermalHDR_Colab_Outputs").
# Eğitimde üretilen split_manifest.json ile train ∩ val = 0, train ∩ test = 0, val ∩ test = 0 ve checkpoint SHA256 doğrulanır.
python scripts/eval_literature_final.py \
  --data-root data/FLIR_ADAS_v2 \
  --drive-out outputs \
  --registry official \
  --eval-split val \
  --sequence-bootstrap \
  --out-dir results/official_literature_eval_val

# 4) Ön-kayıtlı tek seferlik bağımsız final sınavı (video_thermal_test: 2,151 gerçek uint16 kare, 6 video; --only-high-bit; birincil last.pt + ikincil best_molrp.pt)
python scripts/eval_literature_final.py \
  --data-root data/FLIR_ADAS_v2 \
  --drive-out "/content/drive/MyDrive/TermalHDR_Colab_Outputs" \
  --registry official \
  --models 8bit_jpg_1_ep50,8bit_minmax_1_ep50,v5_2_2_1_ep50,v6_1_ep50,8bit_jpg_1_molrp,8bit_minmax_1_molrp,v5_2_2_1_molrp,v6_1_molrp \
  --eval-split test \
  --only-high-bit \
  --sequence-bootstrap \
  --out-dir results/official_literature_eval_test
```

---

## 5. Faz 1 Arşivi (Tarihsel 13-Model Keşif Fazı ve Metodolojik Denetim)

Resmi `images_thermal_val` indirilmeden önce `images_thermal_train` içi rastgele `%85/%15` (`8,302 / 1,465`, `117/117` video çakışmalı) bölünmede elde edilen tüm tarihsel çıktılar bilimsel izlenebilirlik için olduğu gibi korunmuştur:

- Metodolojik denetim (Adil `Ep 50` kıyası & sekans sızıntısı kanıtı): [`results/fair_ep50_and_split_audit.md`](results/fair_ep50_and_split_audit.md)
- 13-model 7-dilim literatür özeti: [`results/final_literature_eval/final_literature_summary.md`](results/final_literature_eval/final_literature_summary.md) ve [`final_literature_summary.csv`](results/final_literature_eval/final_literature_summary.csv)
- Sınıf bazlı ve Ana-6 tabloları: [`results/per_class_and_main6.md`](results/per_class_and_main6.md)
- Faz 1 teknik özet: [`docs/08_TermalHDR_Teknik_Ozet_ve_Sayisal_Sonuclar.md`](docs/08_TermalHDR_Teknik_Ozet_ve_Sayisal_Sonuclar.md)

> **Veri Seti ve Ağırlık Notu:** FLIR ADAS v2 ham veri seti (`data/FLIR_ADAS_v2/`) ve `.pt` model ağırlıkları (`~173 MB`/model) boyut ve Teledyne FLIR lisans koşulları nedeniyle GitHub deposuna dahil edilmemiştir; öğrenilen tüm HDR ön-katman ağırlıkları [`results/learned_hdr_parameters.json`](results/learned_hdr_parameters.json) içinde açık olarak paylaşılmıştır.
