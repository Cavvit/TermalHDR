# TermalHDR — Faz 2: Resmi Sızıntısız FLIR ADAS v2 (`%0` Video Sızıntısı) 50-Epoch Sonuçları ve Kod Denetimi

**Güncelleme:** `2026-12-26`  
**Veri Bölünmesi:** Resmi Teledyne FLIR ADAS v2 (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`)  
**Ortak Dedektör:** `Faster R-CNN ResNet-50 FPN v2` (`trainable_backbone_layers=5`, `640×800`, `batch_size=8`, `CosineAnnealingLR`, `warmup=2 ep`, `50 epoch`, `AMP`, `lr_detector=2e-4`)

---

## 1. Veri Bölünmesi Doğrulaması (`%0` Sekans Çakışması)

Faz 1 denetiminde (`results/fair_ep50_and_split_audit.md`) `images_thermal_train` üzerindeki rastgele kare bölünmesinin (`seed=42`) `117/117` video sekansı çakışması yarattığı ve `mAP@0.5` skorlarını `~77.7%` bandına şişirdiği tespit edildikten sonra, resmi Teledyne FLIR ADAS v2 doğrulama ve test setleri CRC32 doğrulamasıyla indirilerek tüm deneyler sıfırdan kurulmuştur:

| Bölünme | Resmi FLIR Klasörü | Toplam COCO Karesi | Ortak `16bit ∩ 8bit_jpg` (Dolu GT) | Video Sekansı | Sekans Çakışması | Rolü |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| **Train** | `images_thermal_train` | `10,742` | **`9,767`** | **`133`** | `0` | Model eğitimi |
| **Val** | `images_thermal_val` | `1,144` | **`1,125`** (`16,524` GT kutu) | **`17`** | `train ∩ val = 0` | Epoch takibi ve model seçimi |
| **Test** | `video_thermal_test` | `3,749` | **`3,749`** | **`8`** | `train ∩ test = 0`, `val ∩ test = 0` | Eğitimde hiç dokunulmayan final sınavı |

> **Literatür Bağlamı:** Resmi sızıntısız çok-sınıflı FLIR ADAS v2 (yalnızca termal) literatüründe standart YOLOv8/v11 tabanları `~57.5–58.0%`, Faster R-CNN R50 (`8bit_jpg`) `~60–61.8%`, özel çok-ölçekli SOTA mimariler (`Fs2PA`, 2026) `~64.0–68.3% mAP@0.5` bandındadır. *(Eski 3-sınıflı `FLIR-aligned` `~75–79.6%` çalışmaları yalnızca `person/car/bike` kullandığından 8-sınıflı resmi v2 ile doğrudan kıyaslanamaz.)*

---

## 2. 3-AI Hakem Denetimi Sonrası Doğrulanan ve Kapatılan 5 Teknik Bug

1. **`evaluate_detector()` Yanlış LRP Sabit Eşik Bug'ı (`src/termalhdr/eval/metrics.py`):**  
   Eski kodda `evaluate_detector()` varsayılan `conf_threshold=0.25` değerini `compute_lrp_metrics(..., fixed_conf=conf_threshold)` çağrısına iletiyor, fakat çıktıyı `"uLRP_Score@0.50"` ve `"FP@0.50"` olarak etiketliyordu.  
   **Çözüm:** `lrp_conf_threshold: float = 0.50` parametresi ayrıldı (`lrp_fixed_conf=0.50` loglanıyor) ve eşikten bağımsız **`*_best_molrp.pt`** checkpoint kaydı eklendi (`tests/test_hdr_pipeline.py::test_evaluate_detector_lrp_uses_050_not_025`).
2. **`v6.0` Ölü `31×31` Blok, Sınıra Dayanan Parametreler ve Yıkıcı `y_sharp` Son-Germesi (`src/termalhdr/models/hdr_layer.py`):**  
   `v6.0` eğitiminde `local_contrast_gain=0.0237` (ölü blok), `span_floor_dn=1497.9/1500` (tavan), `detail_gain=0.4468/0.45` (tavan), `dr_gate_tau_dn=265.7/250` (taban) olduğu ve çıkıştan hemen önceki `y_sharp` `[P0.5, P99.5]` germesinin dar-DR karelerdeki `span_floor` sakinleştirmesini geri bozup `>P99.5` sıcak hedefleri yeniden kırptığı doğrulandı.  
   **Çözüm (`LearnableYChromaHDRv61`, `29` parametre):**
   - Ölü `31×31` blok ve yıkıcı `y_sharp` son-germesi kaldırıldı.
   - Kimlik-koruyucu DR-Gate karışımı (`(1 - mod_scale) * x_lin + mod_scale * cdf_mapped`) eklendi; `highlight_tail` hem parlaklık (`Y`) hem renk (`Cr, Cb`) kaynağına bağlandı.
   - Parametre sınırları genişletildi (`span_floor ∈ [100, 2500]`, `dr_gate_tau ∈ [150, 2500]`, `detail_gain ∈ [0, 0.65]`, `chroma_narrow ∈ [0.25, 1.00]`, `chroma_high ∈ [0.45, 1.15]`).
   - Python batch döngülü `torch.histc` yerine vektörize `scatter_add_` + `gather` histogram/CDF ve `4×4` alt-örneklemeli quantile getirildi → GTX 1660 Ti üzerinde `9.08 ms` fwd / `29.18 ms` fwd+bwd (`v6.0`) değerinden **`5.73 ms` fwd / `17.84 ms` fwd+bwd** (`~%38–39` hızlanma) seviyesine indi.
3. **Çift Çarpılmış Palet Regularization (`scripts/train_compare.py`):**  
   `LearnableYChromaHDR.regularization_loss()` zaten `palette_reg_weight=0.02` ile çarpılmışken `_train_one_epoch` içinde tekrar `0.01 *` ile çarpılması (`0.0002`) `reg_loss_is_prescaled = True` bayrağıyla düzeltildi.
4. **Sekans-Ayrık (Sequence-Disjoint) Bölme Yedek Koruması (`scripts/train_compare.py`, `scripts/eval_high_dr.py`):**  
   Resmi `images_thermal_val` bulunmayan ortamlarda bile kare-bazlı sızıntıyı önleyen `split_ids_by_sequence(..., overlap==0 assert)` ve `split_manifest.json` kaydı eklendi.
5. **Resmi `val` / `test` ve Video-Küme Bootstrap Desteği (`scripts/eval_high_dr.py`, `scripts/eval_literature_final.py`):**  
   `--eval-split {auto,val,test,train_holdout}`, `--registry {legacy,official,all}` ve video sekansı bazlı küme örneklemesi yapan `--sequence-bootstrap` eklendi.

---

## 3. Resmi `images_thermal_val` (`1,125` Kare, `17` Video, 8 Sınıf) Simetrik 50-Epoch Kıyaslaması

Aşağıdaki tabloda **tamamlanan 4 modelin tamamı** (`8bit_jpg_1`, `8bit_minmax_1`, `v5_2_2_1`, `v6_1`) **5 farklı simetrik kontrol noktası kuralının tamamında** birebir aynı metriklerle karşılaştırılmıştır.

### 3.1. Simetrik Checkpoint Seçim Kurallarına Göre Ana Sonuçlar (`8` Sınıf)

| Seçim Kuralı | Model | Ön-Katman Param | Seçilen Ep | `mAP@0.5` (%) | `mAP@.5:.95` (%) | `Macro F1@0.25` (%) | `moLRP` (↑) | `uLRP@0.50` (↑) | `VRU uLRP@0.50` (↑) | `FP@0.50` (↓) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **1) Best `mAP@0.5`** (`*_best.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 21 | 61.80 | 36.74 | 53.42 | 30.92 | 36.81 | 34.23 | **4,728** |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 20 | 62.42 | 36.46 | **55.53** | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 18 | 61.86 | 36.88 | 52.42 | 30.17 | 36.21 | **34.87** | 5,149 |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 20 | **63.07** | **36.99** | 53.43 | 30.62 | **36.95** | 34.56 | 4,793 |
| **2) Best `mAP@.5:.95`** | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 26 | 61.47 | 37.13 | 54.85 | 30.76 | 36.90 | 35.82 | 4,799 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 20 | 62.42 | 36.46 | 55.53 | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 35 | 60.61 | 37.04 | **56.97** | 30.95 | **38.00** | **36.10** | **4,148** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 32 | **62.77** | **38.36** | 56.91 | **31.72** | 37.95 | 35.51 | 4,295 |
| **3) Best `moLRP`** (`*_best_molrp.pt`, eşiksiz) | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 38 | 59.52 | 36.11 | **57.54** | 31.10 | **38.52** | **36.56** | **3,674** |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 34 | 62.07 | 36.41 | 57.53 | 31.41 | 37.33 | 35.65 | 4,221 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 35 | 60.61 | 37.04 | 56.97 | 30.95 | 38.00 | 36.10 | 4,148 |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 26 | **62.19** | **37.72** | 56.43 | **32.12** | 37.07 | 36.29 | 4,835 |
| **4) Best `uLRP@0.50`** (`*_best_lrp.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 46 | 58.63 | 35.65 | 58.50 | 30.63 | 38.61 | 36.81 | 3,387 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 47 | 59.62 | 35.47 | 58.88 | 30.57 | 38.34 | 35.96 | 3,281 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 45 | 58.94 | 36.31 | 57.66 | 30.82 | 39.03 | **37.24** | **3,201** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 42 | **60.98** | **37.10** | **60.95** | **31.35** | **39.21** | 37.12 | 3,303 |
| **5) Ep 50 (`*_last.pt`, tam simetrik son epoch)** | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 50 | 59.09 | 35.45 | 58.25 | 30.43 | 38.56 | 36.71 | 3,395 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 50 | 59.44 | 35.22 | 59.21 | 30.77 | 38.27 | 35.78 | 3,358 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 50 | 58.34 | 35.91 | 57.48 | 30.66 | 38.84 | 36.82 | **3,225** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 50 | **60.53** | **36.88** | **60.97** | **31.43** | **38.91** | **36.85** | 3,405 |

**Temel Gözlemler:**
- **5/5 Seçim Kuralında Tutarlı Genel Liderlik (`v6_1`):** Yalnızca **`29`** öğrenilebilir ön-katman parametresine sahip `v6_1` (kapalı-kutu kamera ISP'sine ihtiyaç duymadan doğrudan 14/16-bit TIFF verisinden), `8bit_jpg_1` kamera ISP tabanını ve `~950×` daha büyük `v5_2_2_1` (`27,725` param) modelini;
  - En yüksek `mAP@0.5` seçiminde `8bit_jpg_1`'e karşı **`+1.27`**, `v5_2_2_1`'e karşı **`+1.21` puan** (`63.07%` vs `61.80% / 61.86%`),
  - En yüksek `mAP@.5:.95` seçiminde `8bit_jpg_1`'e karşı **`+1.23`**, `v5_2_2_1`'e karşı **`+1.32`**, `8bit_minmax_1`'e karşı **`+1.90` puan** (`38.36%`),
  - Eşikten bağımsız en yüksek `moLRP` seçiminde `8bit_jpg_1`'e karşı **`+1.02`**, `v5_2_2_1`'e karşı **`+1.17` puan** (`32.12`),
  - En yüksek `uLRP@0.50` seçiminde **`39.21`** ile tüm rakiplerinin önünde,
  - Birebir simetrik `Ep 50 vs Ep 50` sonunda `8bit_jpg_1`'e karşı **`+1.44 mAP@0.5`**, **`+1.43 mAP@.5:.95`**, **`+2.72 Macro F1`**, **`+1.00 moLRP`**; `v5_2_2_1`'e karşı **`+2.19 mAP@0.5`** ve **`+3.49 Macro F1`** geride bırakmaktadır.
- **Parametre Verimliliği vs Aşırı Uyum (`v6_1` 29p vs `v5_2_2_1` 27.7Kp):** `v5_2_2_1` en düşük eğitim kaybına (`Ep 50 loss = 0.2917`) ulaşmasına rağmen Ep 50 doğrulama `mAP@0.5` skorunda (`58.34%`) en düşük seviyeye gerilemiştir. Buna karşılık `v5_2_2_1` düşük yanlış alarm (`FP@0.50 = 3,201 / 3,225`), yüksek `person` F1 (`71.57%`) ve `Best uLRP@0.50` VRU (`37.24`) noktalarında güçlü bir niş profil sergilemektedir. Sızıntısız resmi bölünmede **29 parametreli fizik-tabanlı `v6_1`**, `SpatialHDRUNet`'li `27.7K` parametreli `v5_2_2_1`'den daha güçlü genelleme ve `~2.6×` daha hızlı ön-katman gecikmesi (`5.73 ms` vs `15.23 ms`) sunmaktadır.
- **Eğitim Dinamiği (Erken `mAP` Zirvesi vs Geç Güven Kalibrasyonu):** Sızıntısız 17-videoluk doğrulama setinde 4 modelin tamamında sıralama tabanlı `mAP@0.5` zirvesi `Ep 18–21` civarında oluşmakta, `Ep 35–50` arasında CosineLR soğumasıyla sabit eşikli `FP@0.50` `~4,800–5,150 → ~3,200–3,400` seviyesine düşerek `uLRP@0.50` ve `Macro F1` yükselmektedir. Eşikten bağımsız `best_molrp.pt` (`Ep 26–38`) iki rejim arasındaki en dengeli çalışma noktasını vermektedir.

---

### 3.2. Sınıf Bazlı (`8` Sınıf) ve Ana 6 Sınıf (`light`, `sign` Hariç) Sonuçları (`*_best.pt`, `conf=0.25`)

| Sınıf / Grup | GT Kutu (`val`) | `8bit_jpg_1` F1 (%) | `8bit_minmax_1` F1 (%) | `v5_2_2_1` F1 (%) | `v6_1` F1 (%) | `v6_1` Precision / Recall (%) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`person`** *(VRU)* | `4,470` | 70.46 | 71.06 | **71.57** | 71.31 | `62.60 / 82.84` |
| **`bike`** *(VRU)* | `170` | 46.39 | **46.70** | 43.00 | 43.55 | `33.13 / 63.53` *(Recall en yüksek)* |
| **`car`** | `7,133` | **76.36** | 75.31 | 75.69 | 75.36 | `66.52 / 86.92` |
| **`motor`** *(VRU)* | `55` | 52.70 | **57.14** | 48.32 | 49.03 | `38.00 / 69.09` |
| **`bus`** | `179` | 43.71 | 50.99 | 52.85 | **53.46** | `45.49 / 64.80` (`+9.75` F1 vs JPG) |
| **`truck`** *(nadir sınıf)* | `46` | 17.50 | **27.40** | 17.49 | 15.15 | `9.87 / 32.61` |
| **`light`** | `2,000` | **61.88** | 61.43 | 56.21 | 61.74 | `56.58 / 67.95` |
| **`sign`** | `2,471` | **58.31** | 54.20 | 53.80 | 57.85 | `51.91 / 65.32` |
| **Ana 6 Sınıf (`mAP@0.5`)** | `12,053` | 61.77 | 62.91 | 62.04 | **62.99** | — |
| **Ana 6 Sınıf (`mAP@.5:.95`)** | `12,053` | 37.81 | 38.20 | **38.35** | 38.23 | — |

---

## 4. `v6.1` Öğrenilen Fiziksel Parametrelerin Analizi (`v6.0` vs `v6.1`)

Tam JSON kaydı: [`results/learned_hdr_parameters.json`](../learned_hdr_parameters.json)

| Parametre | İzinli Aralık (`v6.1`) | `v6.0` (Eski) | `v6.1` (`best`, Ep 20) | `v6.1` (`best_molrp`, Ep 26) | `v6.1` (`last`, Ep 50) | Fiziksel Yorum / Teknik Not |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `gamma` | `[0.15, 0.95]` | `0.3832` | `0.4229` | `0.4232` | `0.4258` | İç optimum; histogram sıkıştırması kararlı |
| `detail_gain` | `[0.00, 0.65]` | `0.4468` *(0.45 tavanı)* | `0.3435` | `0.3316` | `0.3214` | **Tavan doyumu çözüldü:** iç optimumda (`~0.33`) dengelendi |
| `noise_floor_ratio` | `[0.01, 0.15]` | `0.0246` | `0.0198` | `0.0188` | `0.0186` | İç optimum; ince termal kenarları korur |
| `dde_weights` (`3×3, 5×5`) | `Δ² (softmax)` | `[0.722, 0.278]` | `[0.711, 0.289]` | `[0.725, 0.276]` | `[0.715, 0.285]` | `%72` ince `3×3` + `%28` orta `5×5` detay |
| `highlight_gain` | `[0.00, 0.30]` | `0.0868` | `0.0540` | `0.0519` | `0.0504` | İç optimum; `>P99` sıcak hedefleri doyurmadan hem `Y` hem `(Cr,Cb)`'ye taşır |
| `chroma_high` | `[0.45, 1.15]` | `1.0052` | `0.9577` | `0.9463` | `0.9495` | İç optimum; yüksek DR'de tam Soft-Ironbow renk kontrastı |
| `palette_max_delta` | `≤ 0.12` | `0.0825` *(reg 100× zayıftı)* | `0.0094` | `0.0042` | `0.0035` | `reg_loss_is_prescaled` düzeltmesiyle palet monoton ve pürüzsüz kaldı |
| `chroma_narrow` | `[0.25, 1.00]` | `0.4130` *(0.35 tabanı)* | `0.2668` | `0.2609` | `0.2572` | Alt sınıra yakın: dedektör düşük DR'de yapay rengi bastırıp griye yaklaşmayı tercih ediyor |
| `span_floor_dn` | `[100, 2500]` | `1497.9` *(1500 tavanı)* | `2452.6` | `2473.8` | `2486.7` | Üst sınıra yakın (`~2474 DN`): arka plan gürültü patlamasını güçlü biçimde bastırıyor |
| `dr_gate_tau_dn` | `[150, 2500]` | `265.7` *(250 tabanı)* | `159.9` | `153.2` | `150.9` | Alt sınıra yakın (`~153 DN`): `gamma-CDF` dalını çoğu FLIR sahnesinde erken devreye alıyor |
| `dr_gate_alpha` | `[0.40, 2.50]` | `0.545` | `0.521` | `0.510` | `0.517` | Yumuşak geçiş eğimi (`0.51`), sahneler arası titremeyi önlüyor |

---

## 5. Kapanış Adımı (Final Sınavı)

1. **4 Temiz Modelin Tamamı (50/50 Epoch) Tamamlandı:** `8bit_jpg_1`, `8bit_minmax_1`, `v5_2_2_1` (`27,725` param) ve `v6_1` (`29` param) resmi sızıntısız `images_thermal_val` üzerinde 50 epoch tamamlanmıştır.
2. **Bağımsız Final Sınavı (`video_thermal_test`, `3,749` kare, `8` video):** Eğitim ve hiperparametre seçiminde hiç dokunulmamış `video_thermal_test` üzerinde ön-kayıtlı **`best_molrp.pt` + `last.pt`** protokolüyle 7-dilim + TIDE + `person MR⁻²` + 8-video kırılımı + blok/sekans bootstrap değerlendirmesi koşulacaktır (`scripts/eval_literature_final.py --registry official --eval-split test --sequence-bootstrap`).
