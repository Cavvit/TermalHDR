# TermalHDR (HDR-IRNet v6.1) — Tam Kod, Konfigürasyon ve Sızıntısız Resmi FLIR ADAS v2 Sonuç Paketi (Tek Dosya AI Danışma Sürümü)

- **Tarih:** `2026-12-26`
- **Public GitHub Deposu:** `https://github.com/Cavvit/TermalHDR`
- **Bu Dosyanın Amacı:** GitHub bağlantısına doğrudan erişemeyen yapay zeka modellerine (Claude, ChatGPT, Gemini vb.) ve teknik danışmanlara projenin **güncel tam çekirdek kaynak kodunu**, **YAML konfigürasyonlarını**, **birim testlerini**, **öğrenilen fiziksel ön-katman parametrelerini** ve **%0 video sızıntılı resmi Teledyne FLIR ADAS v2 50-epoch sonuçlarının tamamını (epoch-bazlı CSV dahil)** hiçbir kırpma olmadan tek bir `.md` dosyasında sunmak.

---

## YAPAY ZEKA DANIŞMAN / HAKEM İÇİN ÖZET BAĞLAM VE İNCELEME ODAKLARI

1. **Önceki Denetimlerden Bu Sürüme Ne Değişti?**
   - **1. Tur Denetim (`09_TermalHDR_AI_Tam_Inceleme_Paketi.md`):** Yerel `images_thermal_train` üzerinden yapılan `seed=42` rastgele kare bölünmesinde **`117/117` video sekansı sızıntısı** olduğu, `best.pt` vs `Ep 50` seçim asimetrisinin `uLRP@0.50` farkını şişirdiği ve kodda **5 teknik bug** (`metrics.py` `0.25` vs `0.50` LRP eşik karışması, `v6.0` ölü `31x31` yerel kontrast bloğu, yıkıcı `y_sharp` `[P0.5, P99.5]` son-germesi, sınıra dayanan parametreler ve `0.02 * 0.01` çift çarpılmış palet regülarizasyonu) doğrulanıp düzeltildi; resmi Teledyne FLIR `images_thermal_val` (`17` ayrık video) ve `video_thermal_test` (`3,749` kare, `8` ayrık video) indirildi (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).
   - **2. Tur Final Test Öncesi Denetim (Bu Güncelleme):** Bağımsız `video_thermal_test` koşulmadan önce değerlendirme motorunda tespit edilen tüm pürüzler kapatılıp yeni regresyon testleriyle (`tests/test_hdr_pipeline.py`) kilitlendi: **(a)** `total_gt == 0` sınıflarda `score >= fixed_conf` yanlış alarmların `micro_fp` ve `vru_fp`'ye eklenmesi, **(b)** tüm değerlendirme fonksiyonlarının (`compute_map_metrics`, `compute_lrp_metrics`, `compute_lamr_fppi`, `compute_coco_scale_ap`, `compute_tide_metrics`, `_per_frame_lrp_counts`) COCO standardı maskeli GT eşleştirmesinde (`ious_masked = np.where(matched, -1.0, ious)`) birleştirilmesi, **(c)** değerlendirmede `skip_empty=False` varsayılanı + `--eval-split test` için `3,749` kare (`3,493` dolu + `256` boş yol karesi) ve `8` video bütünlük doğrulaması + `split/ckpt_sha256/skip_empty` önbellek kilidi, **(d)** `per_video_summary.csv`, `leave-one-video-out` (LOVO), video-düzeyi `exact sign-flip`, DR dilimi video dağılımı ve `n=8` video-kümeli + `~125` kare zaman-bloklu bootstrap (`<2` kümede sessiz frame düşüşü engelli).
   - **Omurga ve Metrik İsimlendirmesi Düzeltmesi:** Tüm modeller `detector.py` içinde `weights=None, weights_backbone="DEFAULT"` ile **ImageNet pretrained ResNet-50 backbone** (FPN/RPN/ROI Head sıfırdan; COCO pretrained değil) kullanır. Metrikler dürüst kapsamlarıyla **101-noktalı COCO-stili AP**, **LRP**, **TIDE-benzeri (FP-Suppression ΔAP)** ve **FLIR-uyarlı MR⁻² (ignore/reasonable alt kümesiz)** olarak adlandırılmıştır.

2. **Yeni Sızıntısız Resmi `images_thermal_val` (`17` Video; Eğitim İçi `1,125` Dolu Kare, Tam Set `1,144` Kare) Üzerinde 50-Epoch Durumu:**
   - **`8bit_jpg_1` (FLIR Kamera ISP, `0` ön-katman param — 50/50 Tamamlandı):** Best `mAP@0.5 = 61.80%` (Ep 21), Best `moLRP = 31.10` (Ep 38, `uLRP@0.50 = 38.52`, `FP = 3,674`), Best `uLRP@0.50 = 38.61` (Ep 46), Ep 50 `mAP@0.5 = 59.09% / 35.45% / F1 = 58.25% / uLRP@0.50 = 38.56`, **Ep 41–50 ort: `59.01% / 35.63%`**.
   - **`8bit_minmax_1` (16→8 Doğrusal Min-Max, `0` ön-katman param — 50/50 Tamamlandı):** Best `mAP@0.5 = 62.42%` (Ep 20), Best `moLRP = 31.41` (Ep 34), Best `uLRP@0.50 = 38.34` (Ep 47), Ep 50 `mAP@0.5 = 59.44% / 35.22% / F1 = 59.21% / uLRP@0.50 = 38.27`, **Ep 41–50 ort: `59.73% / 35.47%`**.
   - **`v6_1` (`LearnableYChromaHDRv61`, `29` nominal / `~8–11` aktif iç param — 50/50 Tamamlandı, `17/20` HÜCREDE LİDER):** Best **`mAP@0.5 = 63.07%`** *(L4 Ep 20 CSV: `63.06% / 36.96%`, A100 yeniden-değerlendirme: `63.07% / 36.99%`)*, Best **`moLRP = 32.12`** (Ep 26; soğuma öncesi erken epoch olduğundan `uLRP@0.50 = 37.07` ve `FP = 4,835` ile bu 2 hücrede 4. sırada), Best **`uLRP@0.50 = 39.21` / `VRU uLRP = 37.12`** (Ep 42, `4/4` lider), Ep 50 **`60.53% / 36.88% / F1 = 60.97% / moLRP = 31.43 / uLRP@0.50 = 38.91 / VRU = 36.85`** (`4/4` lider), **Ep 41–50 son 10-epoch ortalaması: `60.73% / 37.00%`** *(Not: Ep 32 `38.36% mAP@.5:.95` yalnızca CSV log zirvesidir, ayrı `*_best_map95.pt` yoktur; kararlılık kanıtı Ep 41–50 ortalamasıdır)*.
   - **`v5_2_2_1` (`LearnableHDRLayer` 8-bant + `SpatialHDRUNet`, `27,725` ön-katman param — 50/50 Tamamlandı):** Best `mAP@0.5 = 61.86%` (Ep 18, `FP = 5,149`), Best `moLRP = 30.95` (Ep 35), Best `uLRP@0.50 = 39.03 / VRU = 37.24 / FP = 3,201` (Ep 45), Ep 50 `58.34% / 35.91% / F1 = 57.48% / uLRP@0.50 = 38.84 / FP = 3,225`, **Ep 41–50 ort: `58.91% / 36.11%`**. *(Dürüst yorum: Ep 18'deki `person F1 = 71.57%` / Ana-6 `38.35%` ile Ep 45/50'deki düşük `FP` farklı checkpoint'lerden gelmektedir; `0.12–0.26` puanlık farklar gürültü bandındadır ve düşük FP daha düşük Recall `59.97%` vs `62.32%` pahasına oluşmaktadır.)*
   - **`video_thermal_test` (`3,749` kare, `8` video):** Eğitimde ve hiperparametre seçiminde hiç dokunulmadı; ön-kayıtlı **birincil `last.pt` (Ep 50) + ikincil eşiksiz `best_molrp.pt`** protokolüyle tek seferlik final sınavına hazır.

3. **Kısıtlar, Fiziksel Analiz ve Final Test Protokolü Özeti:**
   - **`v6.1` Kısıtlar & Fiziksel Analiz:** Ep 50'de `palette_max_delta = 0.0035` (`<1` 8-bit gri seviye; Soft-Ironbow paleti başlangıç eğrisine kenetli) ve 3 skaler parametre sınırda (`span_floor_dn = 2486.7/2500`, `dr_gate_tau_dn = 150.9/150`, `chroma_narrow = 0.2572/0.25`) olduğundan kazanım pratikte **~8–11 aktif iç serbestlik derecesinden** (`gamma`, `detail_gain`, `noise_floor_ratio`, `dde_weights`, `highlight_gain`, `chroma_high`, `dr_gate_alpha`) gelmektedir; `DN` birimli eşikler sensör kazanç ölçeğine bağımlıdır.
   - **Donmuş Final `video_thermal_test` (`3,749` kare, `8` video) Protokolü:** Birincil kıyas `last.pt` (Ep 50), ikincil eşiksiz kıyas `best_molrp.pt` (`best.pt` koşulmaz); `skip_empty=False`, checkpoint `SHA256`, `per_video_summary.csv`, `leave-one-video-out` (LOVO), video-düzeyi `exact sign-flip` ve `n=8` video-kümeli + `~125` kare zaman-bloklu bootstrap raporlanır.

---

## DOSYA: `README.md`

# TermalHDR (HDR-IRNet)

14/16-bit ham LWIR termal görüntülerden (**Teledyne FLIR ADAS v2**), kapalı-kutu kamera ISP'sine (`8bit_jpg`) veya sabit doğrusal sıkıştırmaya (`8bit_minmax`) ihtiyaç duymadan, uçtan-uca öğrenilebilir hafif HDR ön-katmanlarıyla (**`v6.1 Y-ChromaFast` — `29` parametre** ve **`v5.2.2.1 SpatialHDRUNet` — `27.7K` parametre**) doğrudan nesne tespiti (`Faster R-CNN ResNet-50 FPN v2`, **ImageNet pretrained ResNet-50 omurgası**, FPN/RPN/ROI sıfırdan) yapan açık kaynaklı araştırma deposu.

Bu depo; **tam kaynak kodunu**, **tüm YAML konfigürasyonlarını**, **Colab A100/L4 eğitim defterlerini**, **Faz 1 metodolojik denetimini (`fair_ep50_and_split_audit.md`)**, **kapatılan 5 teknik hatanın regresyon testlerini** ve **Faz 2 resmi sızıntısız FLIR ADAS v2 (`%0` video sızıntısı) 50-epoch eğitim sonuçlarını** eksiksiz ve şeffaf biçimde sunar.

---

## Araştırma Süreci ve Metodolojik Şeffaflık Özeti

Projede bilimsel dürüstlük gereği iki fazlı geliştirme geçmişinin tamamı depoda korunmuştur:

1. **Faz 1 (İlk 13-Model Keşif Fazı & Hakem Denetimi — [`results/fair_ep50_and_split_audit.md`](results/fair_ep50_and_split_audit.md)):**
   - Yerel arşivde yalnızca `images_thermal_train` bulunduğundan ilk deneyler `seed=42` rastgele kare bölünmesiyle (`8,302 / 1,465`) yürütülmüştü.
   - Bağımsız kod ve metodoloji denetimi sonucunda: **(a)** rastgele kare bölünmesinde `117/117` video sekansı sızıntısı olduğu (`~77.7% mAP@0.5` skorlarının bu yüzden şiştiği), **(b)** `best.pt` vs `Ep 50` seçim asimetrisinin `μLRP@0.50`'yi tek başına `+2.16` puan kaydırdığı ve **(c)** kodda 5 somut teknik hata (`metrics.py` `0.25/0.50` LRP eşik karışması, `v6.0` ölü `31×31` blok + yıkıcı `y_sharp` son-germesi + dar parametre sınırları, çift çarpılmış palet regularization `0.02×0.01`) bulunduğu doğrulandı.
2. **Faz 2 (Güncel Ana Sonuçlar — Resmi Sızıntısız Teledyne FLIR ADAS v2 + `v6.1` Düzeltmeleri — [`results/official_val_50ep/official_clean_val_results.md`](results/official_val_50ep/official_clean_val_results.md)):**
   - Kod hatalarının tamamı düzeltilip birim testleriyle (`tests/test_hdr_pipeline.py`) kilitlendi.
   - Teledyne FLIR resmi `images_thermal_val` (`1,125` ortak kare, `17` ayrık video) ve `video_thermal_test` (`3,749` kare, `8` ayrık video) setleri CRC32 doğrulamasıyla indirildi (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).
   - Tüm modeller sızıntısız resmi bölünmede **birebir aynı 50-epoch protokolü ve simetrik checkpoint seçim kurallarıyla** sıfırdan eğitildi.

---

## 1. Faz 2: Resmi Sızıntısız FLIR ADAS v2 (`%0` Video Sızıntısı) Sonuçları

- **Eğitim Kümesi (`images_thermal_train`):** `9,767` ortak (`16bit ∩ 8bit_jpg`) dolu kare (`10,742` toplam COCO karesi), **`133` video**
- **Doğrulama Kümesi (`images_thermal_val`):** Eğitim içi epoch takibinde `1,125` dolu ortak kare (`16,524` GT kutu, 8 sınıf); tam değerlendirmede (`skip_empty=False`) `1,144` ortak kare (`19` boş kare dahil), **`17` video** (`train ∩ val = 0`)
- **Bağımsız Final Test (`video_thermal_test`):** `3,749` ortak kare (`3,493` dolu + `256` boş yol karesi, `skip_empty=False`), **`8` video** (`train ∩ test = 0`, `val ∩ test = 0` — 4 temiz model tamamlandı, ön-kayıtlı `last.pt` + `best_molrp.pt` protokolüyle tek seferlik final değerlendirmeye hazır)
- **Ortak Dedektör ve Omurga:** `Faster R-CNN ResNet-50 FPN v2` (`weights=None, weights_backbone="DEFAULT"` → **ImageNet pretrained ResNet-50 backbone**; FPN, RPN ve ROI Head katmanları sıfırdan eğitilmiştir, COCO pretrained değildir)
- **Hedef Sınıflar (8):** `person`, `bike`, `car`, `motor`, `bus`, `truck`, `light`, `sign` *(Ana 6 sınıf: `light`, `sign` hariç; VRU: `person`, `bike`, `motor`)*

### 1.1. Simetrik Checkpoint Seçim Kurallarına Göre 50-Epoch Karşılaştırma (`images_thermal_val`)

Detaylı rapor ve epoch CSV kayıtları: [`results/official_val_50ep/official_clean_val_results.md`](results/official_val_50ep/official_clean_val_results.md)

| Simetrik Seçim Kuralı | Model | Ön-Katman Param | Ep | `mAP@0.5` (%) | `mAP@.5:.95` (%) | `Macro F1` (%) | `moLRP` (↑) | `uLRP@0.50` (↑) | `VRU uLRP` (↑) | `FP@0.50` (↓) |
| :--- | :--- | ---: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **Best `mAP@0.5`** (`*_best.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | 21 | 61.80 | 36.74 | 53.42 | **30.92** | 36.81 | 34.23 | **4,728** |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 20 | 62.42 | 36.46 | **55.53** | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | 18 | 61.86 | 36.88 | 52.42 | 30.17 | 36.21 | **34.87** | 5,149 |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 20 | **63.07**¹ | **36.99**¹ | 53.43 | 30.62 | **36.95** | 34.56 | 4,793 |
| **Best `mAP@.5:.95`** *(log satırı; ayrı `.pt` yok)*² | `8bit_jpg_1` *(FLIR ISP)* | `0` | 26 | 61.47 | 37.13 | 54.85 | 30.76 | 36.90 | 35.82 | 4,799 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 20 | 62.42 | 36.46 | 55.53 | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | 35 | 60.61 | 37.04 | **56.97** | 30.95 | **38.00** | **36.10** | **4,148** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 32 | **62.77** | **38.36**² | 56.91 | **31.72** | 37.95 | 35.51 | 4,295 |
| **Best `moLRP`** (`*_best_molrp.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | 38 | 59.52 | 36.11 | **57.54** | 31.10 | **38.52** | **36.56** | **3,674** |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 34 | 62.07 | 36.41 | 57.53 | 31.41 | 37.33 | 35.65 | 4,221 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | 35 | 60.61 | 37.04 | 56.97 | 30.95 | 38.00 | 36.10 | 4,148 |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 26 | **62.19** | **37.72** | 56.43 | **32.12** | 37.07 | 36.29 | 4,835 |
| **Best `uLRP@0.50`** (`*_best_lrp.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | 46 | 58.63 | 35.65 | 58.50 | 30.63 | 38.61 | 36.81 | 3,387 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 47 | 59.62 | 35.47 | 58.88 | 30.57 | 38.34 | 35.96 | 3,281 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | 45 | 58.94 | 36.31 | 57.66 | 30.82 | 39.03 | **37.24** | **3,201** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 42 | **60.98** | **37.10** | **60.95** | **31.35** | **39.21** | 37.12 | 3,303 |
| **Ep 50 (`*_last.pt`, Son Epoch)** | `8bit_jpg_1` *(FLIR ISP)* | `0` | 50 | 59.09 | 35.45 | 58.25 | 30.43 | 38.56 | 36.71 | 3,395 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 50 | 59.44 | 35.22 | 59.21 | 30.77 | 38.27 | 35.78 | 3,358 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | 50 | 58.34 | 35.91 | 57.48 | 30.66 | 38.84 | 36.82 | **3,225** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 50 | **60.53** | **36.88** | **60.97** | **31.43** | **38.91** | **36.85** | 3,405 |
| **Ep 41–50 Ortalaması** *(10-epoch kararlılık)* | `8bit_jpg_1` *(FLIR ISP)* | `0` | 41–50 | 59.01 | 35.63 | 58.33 | 30.53 | 38.46 | 36.63 | 3,478 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | 41–50 | 59.73 | 35.47 | 58.84 | 30.65 | 38.07 | 35.70 | 3,514 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | 41–50 | 58.91 | 36.11 | 57.68 | 30.63 | 38.78 | 36.87 | **3,365** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | 41–50 | **60.73** | **37.00** | **60.56** | **31.39** | **38.86** | 36.79 | 3,522 |

> *¹ `L4 ↔ A100` Yuvarlama Dipnotu:* `v6_1` eğitimi Ep 1–38 arasında Colab L4 (`epoch_metrics_v6_1.csv` Ep 20 anlık ölçümü: `63.06% / 36.96%`, `FP=4,790`), Ep 39–50 devamı (`--resume`) ve eğitim sonu `hdr_irnet_best.pt` yeniden-değerlendirmesi Colab A100 (`63.07% / 36.99%`, `FP=4,793`) üzerinde koşulduğundan FP16/TF32 kaynaklı `0.01` puanlık fark şeffafça belirtilmiştir.  
> *² Ep 32 Tek-Epoch Notu:* Eğitim sırasında ayrı `*_best_map95.pt` kaydedilmemektedir (`Best mAP@.5:.95` satırı CSV log zirvesidir ve Ep 31→32→33'te `37.41 → 38.36 → 37.40` tek-epoch sıçramasıdır). Tek-epoch gürültüsünden arındırılmış asıl kararlılık kanıtı **Ep 41–50 son 10-epoch ortalamasıdır** (`v6_1`: **`60.73% / 37.00%`** vs rakipler `58.91–59.73% / 35.47–36.11%`).

> **4-Model Dürüst Özeti:** 5 seçim kuralı × 4 çekirdek metriğin (`mAP@0.5`, `mAP@.5:.95`, `moLRP`, `uLRP@0.50`) **`17/20` hücresinde** **29 parametreli `v6_1`** liderdir (`Ep 50` ve `Best uLRP@0.50` kurallarında **`4/4`** tam liderlik; `Best moLRP` kuralında ise Ep 26 henüz CosineLR soğuma fazı öncesinde seçildiğinden eşiksiz metriklerde 1. iken sabit eşikli `uLRP@0.50 = 37.07` ve `FP@0.50 = 4,835` hücrelerinde 4. sıradadır). `27,725` parametreli `v5_2_2_1` modelinin düşük Ep 45/50 `FP@0.50` (`3,201 / 3,225`) değerleri daha düşük Recall (`59.97%` vs `v6_1` `62.32%`) ve daha düşük `mAP@0.5` (`58.34%` vs `60.53%`) pahasına gelmekte; `person` F1 (`71.57%` vs `71.31%`) veya Ana-6 `mAP@.5:.95` (`38.35%` vs `38.23%`) gibi `0.12–0.26` puanlık farklar ise yüksek yanlış alarmlı (`FP=5,149`) erken `best.pt` (Ep 18) kontrol noktasından geldiğinden doğrulama gürültü bandındadır. `v6_1`'de `palette_max_delta = 0.0035` (<1 gri seviye) ve 3 sınır parametresi (`span_floor_dn`, `dr_gate_tau_dn`, `chroma_narrow`) dikkate alındığında kazanım pratikte **~8–11 aktif iç fiziksel parametreden** gelmektedir. Sıradaki adım 4 modelin `video_thermal_test` (`3,749` kare, `8` video) üzerinde ön-kayıtlı **`last.pt` (birincil) + `best_molrp.pt` (ikincil eşiksiz)** protokolüyle tek seferlik final değerlendirmesidir.

### 1.2. `v6.1 Y-ChromaFast` Resmi Val Diagnostik Çıktısı (`29` Öğrenilen Parametre)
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
│   ├── preview_dr_bypass_rgb.py                    # Y-Chroma / Soft-Ironbow görsel ön-doğrulama
│   └── hdr_inspector_app.py / .html                # TermalHDR Live Studio (interaktif 16-bit inceleyici)
├── configs/
│   ├── v61_ychroma_resnet50.yaml                   # Güncel Faz 2 lideri: v6.1 Y-ChromaFast (29 param, ImageNet pretrained R50)
│   ├── v522_resnet50.yaml                          # Güncel Faz 2 çok-bantlı/uzamsal: v5.2.2.1 SpatialHDRUNet (27.7K param, ImageNet pretrained R50)
│   └── v4*.yaml .. v60_ychroma_resnet50.yaml       # Faz 1 tarihsel deney konfigürasyonları
├── notebooks/
│   ├── TermalHDR_Colab_v61_CleanOfficial_A100.ipynb # Faz 2 resmi sızıntısız 4-model × 50-epoch Colab defteri
│   └── TermalHDR_Colab_*.ipynb                     # Faz 1 arşiv defterleri
├── tests/test_hdr_pipeline.py                      # 16-bit okuma, v6.1 gradyan/dar-DR, LRP@0.50 ve sequence-disjoint regresyon testleri
├── docs/
│   ├── 08_TermalHDR_Teknik_Ozet_ve_Sayisal_Sonuclar.md
│   └── 10_TermalHDR_v61_Temiz_Split_AI_Danisma_Paketi.md # Tek dosyada tüm kod + config + resmi 50-ep sonuçlar (offline AI inceleme paketi)
└── results/
    ├── official_val_50ep/                          # FAZ 2: Resmi sızıntısız FLIR ADAS v2 sonuçları, 50-ep CSV'ler ve diagnostikler
    │   ├── official_clean_val_results.md
    │   ├── epoch_metrics_{8bit_jpg_1,8bit_minmax_1,v5_2_2_1,v6_1}.csv
    │   ├── v61_official_diagnostics.png
    │   └── confusion_matrix_{8bit_jpg_1,8bit_minmax_1,v5_2_2_1,v6_1}.png
    ├── learned_hdr_parameters.json                 # v5.1 → v6.0 → v6.1 (resmi) öğrenilen tüm fiziksel parametreler
    ├── fair_ep50_and_split_audit.md                # FAZ 1 DENETİMİ: Adil Ep 50 kıyası + 117/117 video sızıntısı kanıtı
    ├── per_class_and_main6.md                      # Faz 1 sınıf bazlı tablolar
    ├── final_literature_eval/                      # Faz 1 13-model CSV, MD, JSON ve fig1..fig5.png
    ├── training_logs/                              # Faz 1 epoch CSV'leri
    └── figures/                                    # Mimari ve nitel görsel karşılaştırmalar
```

---

## 3. Mimari Evrim ve Ön-Katman Gecikmesi (`GTX 1660 Ti 6 GB`, FP32, `512×640`)

| Model | Ön-Katman Mimarisi | Ön-Katman Param | Ön-Katman Fwd (`B=1`) | Ön-Katman Fwd+Bwd | Uçtan-Uca (`16-bit → Tespit`) |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `8bit_jpg_1` | FLIR kapalı-kutu kamera ISP 8-bit JPG (ön-katman yok) | `0` | `—` | `—` | `133.57 ms` (`7.49 FPS`) |
| `8bit_minmax_1` | Kare-bazlı doğrusal 16→8 bit min-max | `0` | `<0.5 ms` | `—` | `~134 ms` (`~7.46 FPS`) |
| `v5.1` / `v5.2.2.1` | `LearnableHDRLayer`: Plateau `γ-CDF` + DDE + `DR-Gate` + 8 Gauss bandı + highlight/log + `SpatialHDRUNet` (`ch=16`, DW-Sep, 1/2 ölçek) | `27,722`–`27,725` | `14.47–15.23 ms` | `~41 ms` | `~148.5 ms` (`~6.73 FPS`) |
| `v6.0` *(Faz 1)* | `LearnableYChromaHDR`: Plateau `γ-CDF` + DDE + `31×31` yerel kontrast + `y_sharp` + 6-ankraj Soft-Ironbow `(Cr,Cb)` | `30` | `8.47–9.08 ms` | `29.18 ms` | `~142 ms` (`~7.04 FPS`) |
| **`v6.1` *(Faz 2 Lideri)*** | **`LearnableYChromaHDRv61`:** Vektörize `scatter_add_` Plateau `γ-CDF` (kimlik-koruyucu `DR-Gate` karışımlı) + `4×4` strided quantile + çok-ölçekli DDE + çift-hedefli `highlight_tail` (`Y` & `Cr,Cb`) + 6-ankraj Soft-Ironbow | **`29`** | **`5.73 ms`** *(`174.5 FPS`)* | **`17.84 ms`** *(`-38.9%`)* | **`~139 ms`** *(`~7.18 FPS`)* |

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

# 3) Faz 2: Resmi val (1,144 kare, 17 video) veya bağımsız video_thermal_test (3,749 kare, 8 video) değerlendirmesi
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

# 4) Ön-kayıtlı tek seferlik bağımsız final sınavı (video_thermal_test: 3,749 kare, 8 video; birincil last.pt + ikincil best_molrp.pt)
python scripts/eval_literature_final.py \
  --data-root data/FLIR_ADAS_v2 \
  --drive-out "/content/drive/MyDrive/TermalHDR_Colab_Outputs" \
  --registry official \
  --models 8bit_jpg_1_ep50,8bit_minmax_1_ep50,v5_2_2_1_ep50,v6_1_ep50,8bit_jpg_1_molrp,8bit_minmax_1_molrp,v5_2_2_1_molrp,v6_1_molrp \
  --eval-split test \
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

---

## DOSYA: `results/official_val_50ep/official_clean_val_results.md`

# TermalHDR — Faz 2: Resmi Sızıntısız FLIR ADAS v2 (`%0` Video Sızıntısı) 50-Epoch Sonuçları ve Kod Denetimi

**Güncelleme:** `2026-12-26`  
**Veri Bölünmesi:** Resmi Teledyne FLIR ADAS v2 (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` — `split_manifest.json` ile kayıtlı)  
**Ortak Dedektör:** `Faster R-CNN ResNet-50 FPN v2` (`weights=None, weights_backbone="DEFAULT"` → **ImageNet pretrained ResNet-50 backbone**, FPN/RPN/ROI Head sıfırdan; `trainable_backbone_layers=5`, `640×800`, `batch_size=8`, `CosineAnnealingLR`, `warmup=2 ep`, `50 epoch`, `AMP`, `lr_detector=2e-4`)  
**Metrik Tanımları:** **101-noktalı COCO-stili AP** (`pycocotools` uyumlu maskeli GT eşleştirmeli), **LRP** (Oksuz et al., TPAMI 2021), **TIDE-benzeri (FP-Suppression ΔAP)** ve **FLIR-uyarlı MR⁻²** (`[10⁻², 10⁰]` FPPI, FLIR'de occlusion/ignore alt kümesi bulunmadığından tüm GT kutuları üzerinden).

---

## 1. Veri Bölünmesi Doğrulaması (`%0` Sekans Çakışması)

Faz 1 denetiminde (`results/fair_ep50_and_split_audit.md`) `images_thermal_train` üzerindeki rastgele kare bölünmesinin (`seed=42`) `117/117` video sekansı çakışması yarattığı ve `mAP@0.5` skorlarını `~77.7%` bandına şişirdiği tespit edildikten sonra, resmi Teledyne FLIR ADAS v2 doğrulama ve test setleri CRC32 doğrulamasıyla indirilerek tüm deneyler sıfırdan kurulmuştur:

| Bölünme | Resmi FLIR Klasörü | Toplam COCO Karesi (`skip_empty=False`) | Dolu GT Karesi (`skip_empty=True`) | Video Sekansı | Sekans Çakışması | Rolü |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| **Train** | `images_thermal_train` | `10,742` | **`9,767`** | **`133`** | `0` | Model eğitimi |
| **Val** | `images_thermal_val` | **`1,144`** (`19` boş kare) | **`1,125`** (`16,524` GT kutu) | **`17`** | `train ∩ val = 0` | Epoch takibi (`1,125`) & tam doğrulama (`1,144`) |
| **Test** | `video_thermal_test` | **`3,749`** (`256` boş yol karesi) | `3,493` | **`8`** | `train ∩ test = 0`, `val ∩ test = 0` | Eğitimde hiç dokunulmayan final sınavı (`skip_empty=False` zorunlu) |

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
| **1) Best `mAP@0.5`** (`*_best.pt`) | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 21 | 61.80 | 36.74 | 53.42 | **30.92** | 36.81 | 34.23 | **4,728** |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 20 | 62.42 | 36.46 | **55.53** | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 18 | 61.86 | 36.88 | 52.42 | 30.17 | 36.21 | **34.87** | 5,149 |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 20 | **63.07**¹ | **36.99**¹ | 53.43 | 30.62 | **36.95** | 34.56 | 4,793 |
| **2) Best `mAP@.5:.95`** *(log satırı; `.pt` yok)*² | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 26 | 61.47 | 37.13 | 54.85 | 30.76 | 36.90 | 35.82 | 4,799 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 20 | 62.42 | 36.46 | 55.53 | 30.50 | 36.01 | 34.15 | 4,922 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 35 | 60.61 | 37.04 | **56.97** | 30.95 | **38.00** | **36.10** | **4,148** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 32 | **62.77** | **38.36**² | 56.91 | **31.72** | 37.95 | 35.51 | 4,295 |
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
| **6) Ep 41–50 Ortalaması** *(10-epoch kararlılık)* | `8bit_jpg_1` *(FLIR ISP)* | `0` | Ep 41–50 | 59.01 | 35.63 | 58.33 | 30.53 | 38.46 | 36.63 | 3,478 |
| | `8bit_minmax_1` *(16→8 Lin)* | `0` | Ep 41–50 | 59.73 | 35.47 | 58.84 | 30.65 | 38.07 | 35.70 | 3,514 |
| | `v5_2_2_1` *(8-Bant+UNet)* | `27,725` | Ep 41–50 | 58.91 | 36.11 | 57.68 | 30.63 | 38.78 | 36.87 | **3,365** |
| | **`v6_1` (`Y-ChromaFast`)** | **`29`** | Ep 41–50 | **60.73** | **37.00** | **60.56** | **31.39** | **38.86** | 36.79 | 3,522 |

> *¹ `L4 ↔ A100` Yuvarlama Dipnotu:* `v6_1` eğitimi Ep 1–38 arasında Colab L4 GPU'da (`epoch_metrics_v6_1.csv` Ep 20 satırı: `63.06% / 36.96% / F1=53.46% / moLRP=30.59 / FP=4,790`), Ep 39–50 devamı (`--resume`) ve eğitim sonu `hdr_irnet_best.pt` tam yeniden-değerlendirmesi Colab A100 GPU'da (`63.07% / 36.99% / F1=53.43% / moLRP=30.62 / FP=4,793`) koşulduğundan FP16/TF32 donanım yuvarlamasından kaynaklanan `0.01` puanlık fark şeffafça dipnotlanmıştır.  
> *² Ep 32 Kayıtsız Zirve Notu:* Eğitim motoru `*_best.pt`, `*_best_molrp.pt`, `*_best_lrp.pt` ve `*_last.pt` ağırlıklarını kaydetmekte, ayrı bir `*_best_map95.pt` kaydetmemektedir. `v6_1` Ep 32'deki `38.36% mAP@.5:.95` değeri tek-epoch sıçramasıdır (`Ep 31: 37.41% → Ep 32: 38.36% → Ep 33: 37.40%`); bu nedenle birincil kararlılık göstergesi olarak **Ep 41–50 son 10-epoch ortalaması (`60.73% / 37.00%` vs rakipler `58.91–59.73% / 35.47–36.11%`)** esas alınmalıdır.

**Temel Gözlemler:**
- **17/20 Hücrede Genel Liderlik ve Son 10-Epoch Kararlılığı (`v6_1`):** Yalnızca **`29`** öğrenilebilir ön-katman parametresine sahip `v6_1`, 5 seçim kuralı × 4 çekirdek metriğin (`mAP@0.5`, `mAP@.5:.95`, `moLRP`, `uLRP@0.50`) **`17/20` hücresinde** liderdir:
  - Tam simetrik **`Ep 50 vs Ep 50`** ve **`Best uLRP@0.50`** kurallarının her ikisinde **`4/4` çekirdek metrikte** 1. sıradadır (`Ep 50`'de `8bit_jpg_1`'e karşı **`+1.44 mAP@0.5`**, **`+1.43 mAP@.5:.95`**, **`+2.72 Macro F1`**, **`+1.00 moLRP`**; `v5_2_2_1`'e karşı **`+2.19 mAP@0.5`** ve **`+3.49 Macro F1`**).
  - Tek-epoch seçimi gürültüsünü bastıran **`Ep 41–50` ortalamasında** `v6_1` **`60.73% mAP@0.5`** ve **`37.00% mAP@.5:.95`** ile tüm rakiplerinin `1.00–1.82` puan (`mAP@0.5`) ve `0.89–1.53` puan (`mAP@.5:.95`) önündedir.
  - **`Best moLRP` (Ep 26) Ödünleşimi:** `v6_1` eşikten bağımsız `moLRP` (`32.12`), `mAP@0.5` (`62.19%`) ve `mAP@.5:.95` (`37.72%`) hücrelerinde 1. sırada yer alırken, Ep 26 henüz geç-epoch güven kalibrasyonu (CosineLR soğuması) öncesinde seçildiği için sabit eşikli `uLRP@0.50` (`37.07`) ve `FP@0.50` (`4,835`) açısından 4 model arasında 4. sıradadır (Ep 38'de seçilen `8bit_jpg_1` `uLRP@0.50=38.52`, `FP=3,674`).
- **Parametre Verimliliği vs Aşırı Uyum (`v6_1` 29p vs `v5_2_2_1` 27.7Kp — Dürüst Değerlendirme):** `v5_2_2_1` en düşük eğitim kaybına (`Ep 50 loss = 0.2917`) inmesine rağmen Ep 50 doğrulama `mAP@0.5` skorunda (`58.34%`) ve Ep 41–50 ortalamasında (`58.91%`) 4 model içinde sonuncudur. Farklı kontrol noktalarından cımbızlama yapılmadığında tablo nettir: `v5_2_2_1`'in `person F1 = 71.57%` ve `Ana-6 mAP@.5:.95 = 38.35%` değerleri `FP@0.50 = 5,149` (en kötü yanlış alarm) üreten erken `best.pt` (Ep 18) ağırlığından gelmekte ve `v6_1` ile arasındaki `0.12–0.26` puanlık fark doğrulama gürültüsü içinde kalmaktadır; `FP@0.50 = 3,201 / 3,225` üreten geç epochlarda (Ep 45/50) ise düşük yanlış alarm, Recall kaybı (`59.97%` vs `v6_1` `62.32%`) pahasına oluşmaktadır. Sızıntısız resmi bölünmede **29 parametreli fizik-tabanlı `v6_1`**, `27.7K` parametreli `v5_2_2_1`'den hem daha güçlü genelleme hem de `~2.6×` daha düşük ön-katman gecikmesi (`5.73 ms` vs `15.23 ms`) sunmaktadır.
- **Eğitim Dinamiği (Erken `mAP` Zirvesi vs Geç Güven Kalibrasyonu):** Sızıntısız 17-videoluk doğrulama setinde 4 modelin tamamında sıralama tabanlı `mAP@0.5` zirvesi `Ep 18–21` civarında oluşmakta, `Ep 35–50` arasında CosineLR soğumasıyla sabit eşikli `FP@0.50` `~4,800–5,150 → ~3,200–3,400` seviyesine düşerek `uLRP@0.50` ve `Macro F1` yükselmektedir.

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

### 4.1. Kısıtlar ve Fiziksel Analiz Notu
- **Etkin Serbestlik Derecesi (`29` Nominal → `~8–11` Aktif İç Parametre):** `palette_reg_weight=0.02` düzeltmesi sonrasında 18 elemanlı Soft-Ironbow palet sapması Ep 50'de `palette_max_delta = 0.0035` (`< 1/255 ≈ 0.0039`, yani **1 gri seviyenin altında**) kalarak başlangıç paletine pratikte kenetlenmiştir. Ayrıca 3 skaler parametre izinli sınır bölgelerine yaslanmıştır (`span_floor_dn = 2486.7 / 2500`, `dr_gate_tau_dn = 150.9 / 150`, `chroma_narrow = 0.2572 / 0.25`). Dolayısıyla kazanımı taşıyan asıl iç serbestlik dereceleri `gamma`, `detail_gain`, `noise_floor_ratio`, `dde_weights`, `highlight_gain`, `chroma_high` ve `dr_gate_alpha` olmak üzere **~8–11 aktif fiziksel parametredir**.
- **Sensör ve Kazanç Bağımlılığı:** `span_floor_dn` ve `dr_gate_tau_dn` doğrudan ham `DN` (Digital Number) biriminde tanımlandığından Teledyne FLIR Tau2 radyometrik kazanç ölçeğine özgüdür; farklı bit derinliği veya kazanç eğrisine sahip LWIR sensörlere geçişte yeniden kalibrasyon veya yüzdelik-tabanlı boyutsuzlama gerektirir.

---

## 5. Kapanış Adımı (Ön-Kayıtlı Donmuş Final Sınavı Protokolü)

1. **4 Temiz Modelin Tamamı (50/50 Epoch) Tamamlandı:** `8bit_jpg_1`, `8bit_minmax_1`, `v5_2_2_1` (`27,725` param) ve `v6_1` (`29` param) resmi sızıntısız `images_thermal_val` üzerinde 50 epoch tamamlanmıştır.
2. **Bağımsız Final Sınavı (`video_thermal_test`, `3,749` kare = `3,493` dolu + `256` boş yol karesi, `8` video):** Eğitim ve hiperparametre seçiminde hiç dokunulmamış `video_thermal_test` üzerinde `skip_empty=False` ve checkpoint `SHA256` doğrulamasıyla:
   - **Birincil final kıyas:** `last.pt` (Ep 50) üzerinde 8-sınıf `mAP@.5:.95`, `mAP@0.5` ve `uLRP@0.50 / FP@0.50`,
   - **İkincil final kıyas (eşiksiz):** `best_molrp.pt` üzerinde yalnızca eşiksiz metrikler (`mAP@0.5`, `mAP@.5:.95`, `moLRP`, `person/VRU FLIR-uyarlı MR⁻²`; `best.pt` final testte koşulmaz),
   - **8-Video İstatistikleri:** `per_video_summary.csv`, `leave-one-video-out` (LOVO), video-düzeyi `exact sign-flip`, 7 DR dilimi video dağılımı, TIDE-benzeri ΔAP ve `n=8` video-kümeli + `~125` kare zaman-bloklu bootstrap tek seferde koşulacaktır (`scripts/eval_literature_final.py --registry official --eval-split test --sequence-bootstrap`).

---

## DOSYA: `results/official_val_50ep/epoch_metrics_8bit_jpg_1.csv`

```csv
epoch,loss,mAP@0.5,mAP@0.5:0.95,precision,recall,f1_score,fps,epoch_time_sec,moLRP_Score,uLRP_Score@0.50,vru_uLRP_Score@0.50,FP@0.50
1,1.1438,0.332,0.1451,0.1833,0.3581,0.228,21.63,742.6,12.09,18.06,16.73,9053
2,0.9256,0.4964,0.2547,0.3282,0.5326,0.3979,21.64,736.8,21.26,27.22,26.08,6526
3,0.8113,0.5162,0.2772,0.3412,0.5465,0.408,21.63,736.3,22.77,28.77,29.49,6785
4,0.7358,0.5344,0.2954,0.2988,0.607,0.3877,21.7,733.7,24.13,30.45,27.41,6416
5,0.6883,0.5671,0.3214,0.3655,0.5931,0.4346,21.64,732.1,26.38,31.56,30.86,6896
6,0.6562,0.5807,0.3268,0.3689,0.6486,0.4576,21.75,731.9,27.16,32.79,30.51,6296
7,0.633,0.5879,0.3336,0.3883,0.6038,0.4704,21.7,729.8,27.34,32.81,29.63,6171
8,0.6112,0.6032,0.3509,0.4128,0.6528,0.493,21.61,730.9,28.99,33.59,31.95,6071
9,0.589,0.5915,0.3427,0.3742,0.6287,0.4618,21.69,729.7,27.95,33.27,32.93,6462
10,0.5746,0.603,0.3505,0.4266,0.6116,0.4998,21.64,727.6,28.28,34.33,33.85,5801
11,0.5606,0.5986,0.3454,0.4216,0.6399,0.4995,21.54,729.7,28.31,34.16,31.87,5988
12,0.5459,0.6049,0.353,0.387,0.6612,0.48,21.58,735.1,29.02,34.42,33.97,6037
13,0.5343,0.5994,0.3517,0.3901,0.6502,0.4688,21.67,732.8,28.69,34.27,32.53,6194
14,0.5227,0.6145,0.3606,0.4379,0.6437,0.5152,21.61,733.4,29.28,34.96,33.32,5588
15,0.514,0.5937,0.348,0.4224,0.6314,0.4942,21.59,732.2,29.13,35.12,32.6,5521
16,0.5026,0.6104,0.3595,0.4585,0.6235,0.5255,21.62,729.7,29.42,35.85,33.48,4930
17,0.4918,0.6154,0.3638,0.4169,0.6614,0.5058,21.65,730.5,29.75,35.19,32.28,5860
18,0.482,0.604,0.3526,0.4295,0.6642,0.5059,21.72,724.1,29.35,36.36,34.01,4794
19,0.4712,0.6105,0.358,0.4574,0.6327,0.527,21.71,723.5,29.6,35.72,34.74,5294
20,0.4634,0.6091,0.3563,0.431,0.6386,0.5055,21.61,728.4,29.22,35.66,35.01,5368
21,0.4535,0.618,0.3674,0.4566,0.6591,0.5342,21.63,728.8,30.92,36.81,34.23,4728
22,0.4456,0.6088,0.3638,0.4415,0.6446,0.52,21.6,730.0,30.18,36.16,34.61,5311
23,0.4363,0.6083,0.3599,0.4865,0.6225,0.5438,21.55,729.6,29.83,36.73,34.09,4821
24,0.4288,0.6129,0.3658,0.4717,0.6465,0.5431,21.56,729.5,30.95,36.41,35.0,4778
25,0.422,0.5974,0.3538,0.4973,0.6244,0.5494,21.57,729.6,29.95,36.9,35.54,4552
26,0.413,0.6147,0.3713,0.4964,0.6315,0.5485,21.55,730.0,30.76,36.9,35.82,4799
27,0.4059,0.6076,0.3628,0.4731,0.6473,0.5374,21.51,729.7,30.14,37.03,35.59,4496
28,0.398,0.6073,0.3648,0.5239,0.6301,0.5646,21.53,728.4,30.86,37.6,36.5,4057
29,0.3914,0.6099,0.3648,0.4874,0.6368,0.5475,21.59,728.0,30.3,36.77,35.59,4778
30,0.3823,0.6163,0.3698,0.5109,0.6338,0.5621,21.6,725.6,30.63,37.51,35.77,4100
31,0.3771,0.6124,0.3653,0.5203,0.6239,0.5642,21.63,723.9,30.47,37.46,35.66,4319
32,0.3691,0.6001,0.3631,0.4929,0.6256,0.5465,21.52,729.0,30.58,37.06,35.0,4562
33,0.3634,0.6053,0.3668,0.522,0.6337,0.5661,21.61,728.8,30.91,37.26,35.75,4483
34,0.3572,0.605,0.3627,0.5226,0.6336,0.5671,21.55,728.7,30.66,37.82,35.98,4210
35,0.3513,0.5995,0.3587,0.541,0.6215,0.574,21.57,727.4,30.63,38.15,36.29,3680
36,0.3429,0.601,0.3652,0.5329,0.627,0.5714,21.38,733.7,30.95,37.97,35.84,3991
37,0.3385,0.6071,0.3646,0.5437,0.6163,0.5735,21.46,732.5,30.92,37.82,35.58,4002
38,0.3335,0.5952,0.3611,0.5473,0.6135,0.5754,21.41,732.1,31.1,38.52,36.56,3674
39,0.3287,0.5906,0.3552,0.5363,0.5928,0.5614,21.45,732.8,30.34,38.39,36.56,3519
40,0.324,0.5988,0.3621,0.5469,0.6148,0.575,21.47,732.5,30.91,38.38,36.39,3640
41,0.319,0.5894,0.3552,0.5501,0.6082,0.5737,21.48,731.9,30.37,38.23,36.22,3617
42,0.3147,0.5947,0.3589,0.5622,0.6214,0.5851,21.47,731.7,30.79,38.41,36.6,3576
43,0.3109,0.5965,0.3589,0.5606,0.6129,0.5827,21.45,732.3,30.57,38.52,36.68,3534
44,0.3081,0.5902,0.3565,0.5673,0.6092,0.5832,21.46,732.3,30.69,38.41,36.62,3511
45,0.3049,0.5898,0.358,0.5661,0.6109,0.5837,21.44,732.6,30.65,38.38,36.57,3514
46,0.3028,0.5863,0.3565,0.5754,0.6015,0.585,21.46,731.7,30.63,38.61,36.81,3387
47,0.3026,0.5865,0.3547,0.5814,0.6034,0.5893,21.44,732.8,30.48,38.51,36.83,3367
48,0.3007,0.588,0.3554,0.5689,0.6089,0.5846,21.44,732.0,30.28,38.42,36.5,3457
49,0.2992,0.5886,0.3548,0.5688,0.6059,0.5827,21.44,732.9,30.4,38.56,36.72,3420
50,0.2978,0.5909,0.3545,0.5712,0.6017,0.5825,21.45,733.0,30.43,38.56,36.71,3395
```

---

## DOSYA: `results/official_val_50ep/epoch_metrics_8bit_minmax_1.csv`

```csv
epoch,loss,mAP@0.5,mAP@0.5:0.95,precision,recall,f1_score,fps,epoch_time_sec,moLRP_Score,uLRP_Score@0.50,vru_uLRP_Score@0.50,FP@0.50
1,1.1647,0.317,0.1328,0.2243,0.3542,0.2446,21.51,751.2,11.3,17.56,15.82,8790
2,0.9351,0.4918,0.2365,0.3084,0.5347,0.3823,21.49,745.3,19.82,26.06,22.04,7146
3,0.8182,0.5038,0.2595,0.32,0.5331,0.3906,21.45,743.6,21.36,27.42,27.01,6621
4,0.7401,0.5279,0.2794,0.3295,0.5766,0.405,21.44,741.6,22.97,30.75,27.49,5739
5,0.6955,0.552,0.3038,0.3347,0.5891,0.4143,21.46,742.9,25.1,29.01,28.57,8361
6,0.6636,0.5165,0.2886,0.3532,0.6027,0.4315,21.45,740.2,24.21,32.09,30.68,5057
7,0.6389,0.5697,0.3168,0.409,0.6103,0.4852,21.46,740.6,25.94,32.82,31.66,5185
8,0.6157,0.5718,0.3209,0.3572,0.6354,0.4438,21.47,740.0,26.39,32.6,30.21,5663
9,0.5966,0.5793,0.3311,0.3905,0.6075,0.4671,21.46,740.6,27.69,32.92,33.23,6107
10,0.5823,0.5813,0.3346,0.411,0.6155,0.4893,21.41,738.7,27.51,33.95,31.83,5175
11,0.5683,0.5774,0.3349,0.4048,0.6333,0.487,21.36,739.0,27.74,33.51,30.9,5826
12,0.5557,0.5901,0.3413,0.3994,0.6529,0.4875,21.43,739.5,28.31,34.07,32.26,5978
13,0.5418,0.5829,0.3392,0.3769,0.658,0.4616,21.46,738.4,28.17,33.47,32.12,6108
14,0.5303,0.5886,0.3427,0.4343,0.644,0.5005,21.47,736.3,28.68,34.4,32.44,5242
15,0.5195,0.589,0.3428,0.4206,0.64,0.4975,21.44,737.5,28.64,34.01,32.23,5575
16,0.5101,0.5837,0.3407,0.4292,0.6079,0.4967,21.37,738.0,27.98,35.11,33.17,5058
17,0.4998,0.6015,0.3462,0.4323,0.6308,0.5108,21.44,736.6,28.79,34.39,32.06,5637
18,0.4902,0.607,0.3525,0.429,0.6782,0.5014,21.38,736.0,29.96,35.5,33.39,5011
19,0.4806,0.5885,0.3474,0.4797,0.6277,0.5344,21.49,735.4,29.14,35.25,34.28,5029
20,0.4716,0.6242,0.3646,0.4831,0.6689,0.5553,21.4,735.7,30.5,36.01,34.15,4922
21,0.4617,0.6061,0.3587,0.4883,0.6596,0.5493,21.35,736.5,30.07,36.49,33.96,4457
22,0.4574,0.6055,0.3564,0.4147,0.6553,0.4965,21.37,738.0,29.54,34.09,33.12,5808
23,0.4454,0.6125,0.3606,0.4703,0.6477,0.5397,21.41,734.0,29.88,36.59,34.83,4548
24,0.4377,0.5863,0.3432,0.4589,0.6119,0.5167,21.36,735.3,28.88,35.85,33.18,4566
25,0.4292,0.6083,0.3571,0.5044,0.6379,0.5556,21.45,734.0,29.89,37.16,35.57,4078
26,0.4193,0.6037,0.3484,0.49,0.6308,0.5466,21.56,735.4,29.55,36.23,34.63,4459
27,0.4137,0.6058,0.3539,0.4783,0.6249,0.535,21.57,737.7,29.96,35.9,34.32,4838
28,0.4058,0.6091,0.3622,0.5263,0.6307,0.5703,21.49,737.2,30.52,36.82,34.91,4046
29,0.3967,0.6024,0.3576,0.4967,0.6355,0.5538,21.49,737.7,30.23,36.86,34.68,4177
30,0.3908,0.604,0.3605,0.4905,0.64,0.5497,21.52,736.9,30.71,36.96,34.6,4444
31,0.3828,0.5962,0.3498,0.5143,0.6289,0.5591,21.55,736.5,30.07,37.35,34.71,4140
32,0.3746,0.6036,0.3525,0.523,0.6365,0.5677,21.54,736.1,30.23,37.51,35.73,3969
33,0.3671,0.6102,0.3589,0.4903,0.6436,0.5512,21.5,737.6,30.16,36.98,34.82,4487
34,0.3598,0.6207,0.3641,0.5207,0.656,0.5753,21.55,736.8,31.41,37.33,35.65,4221
35,0.3538,0.6055,0.3581,0.5244,0.642,0.5717,21.57,736.5,30.65,37.07,35.12,4173
36,0.3482,0.5915,0.3522,0.5236,0.6132,0.5595,21.53,736.5,30.01,37.35,34.84,4045
37,0.3431,0.5993,0.3557,0.5375,0.634,0.5752,21.49,737.4,30.52,37.64,35.27,3906
38,0.3377,0.5993,0.3581,0.5306,0.6368,0.5718,21.54,736.9,30.48,37.79,35.56,3743
39,0.3317,0.6021,0.3575,0.555,0.638,0.5882,21.5,736.7,30.83,37.72,35.81,3716
40,0.3268,0.5931,0.3537,0.5415,0.6228,0.5736,21.5,737.0,30.49,37.91,35.78,3649
41,0.3226,0.602,0.3556,0.5467,0.6399,0.5818,21.56,736.7,30.64,37.74,35.28,3781
42,0.3179,0.6,0.3569,0.5602,0.6279,0.5856,21.52,736.9,30.75,38.03,35.85,3593
43,0.3145,0.5983,0.3564,0.5578,0.6278,0.5853,21.51,737.2,30.59,37.91,35.55,3614
44,0.3117,0.5969,0.3548,0.5794,0.628,0.5972,21.52,736.9,30.64,37.87,35.5,3570
45,0.3093,0.5968,0.3538,0.5625,0.6318,0.5901,21.52,735.9,30.48,38.08,35.75,3634
46,0.3058,0.5959,0.3553,0.5572,0.6265,0.5842,21.51,737.7,30.52,38.0,35.67,3516
47,0.3051,0.5962,0.3547,0.5687,0.6208,0.5888,21.52,737.3,30.57,38.34,35.96,3281
48,0.301,0.597,0.3544,0.564,0.6282,0.5881,21.51,736.3,30.71,38.24,35.97,3403
49,0.3001,0.5956,0.3531,0.57,0.6249,0.591,21.5,737.2,30.8,38.18,35.7,3389
50,0.2991,0.5944,0.3522,0.5735,0.6241,0.5921,21.51,736.0,30.77,38.27,35.78,3358
```

---

## DOSYA: `results/official_val_50ep/epoch_metrics_v6_1.csv`

```csv
epoch,loss,mAP@0.5,mAP@0.5:0.95,precision,recall,f1_score,fps,epoch_time_sec,moLRP_Score,uLRP_Score@0.50,vru_uLRP_Score@0.50,FP@0.50
1,1.1384,0.3595,0.1587,0.2572,0.3723,0.2726,21.29,781.2,13.5,19.38,18.36,7941
2,0.9131,0.494,0.2559,0.284,0.542,0.3655,21.27,778.8,21.75,26.18,24.06,8155
3,0.8002,0.5406,0.2869,0.312,0.5825,0.3898,21.37,776.0,23.89,28.48,26.72,8035
4,0.7178,0.5552,0.2945,0.3169,0.6488,0.4101,21.24,772.1,24.14,30.51,30.31,6610
5,0.6761,0.5792,0.328,0.3642,0.6208,0.4505,21.13,772.3,27.07,33.1,30.86,5781
6,0.6463,0.5883,0.3352,0.4248,0.6374,0.5036,21.27,771.8,27.8,33.55,29.96,5605
7,0.6208,0.5985,0.3358,0.3989,0.6257,0.4836,21.15,771.4,27.67,34.24,32.96,5383
8,0.6019,0.599,0.3359,0.3844,0.6224,0.4624,21.18,773.0,27.95,32.57,32.42,6813
9,0.583,0.6169,0.3512,0.383,0.6517,0.4781,21.13,771.4,28.37,33.12,33.35,6508
10,0.5669,0.6084,0.3497,0.3746,0.6477,0.4688,21.09,775.2,28.49,31.32,31.59,8478
11,0.5537,0.621,0.362,0.4407,0.6462,0.5157,21.13,772.2,29.71,34.94,34.09,5674
12,0.5381,0.6196,0.3663,0.4352,0.6517,0.517,21.26,768.1,30.09,35.58,33.68,5399
13,0.5289,0.6281,0.374,0.444,0.6642,0.5252,21.21,770.7,30.59,35.9,35.19,5298
14,0.5156,0.6245,0.3712,0.424,0.6606,0.5086,21.1,771.2,30.77,35.26,33.3,5707
15,0.5081,0.629,0.3725,0.478,0.6465,0.5439,21.15,771.4,30.85,36.47,33.76,4862
16,0.4954,0.6251,0.3733,0.4526,0.6592,0.5317,21.23,771.8,30.45,36.04,35.2,5253
17,0.4846,0.6255,0.3681,0.4357,0.6472,0.5144,21.23,769.7,30.78,36.45,35.12,5002
18,0.4774,0.6126,0.3671,0.4532,0.6326,0.5206,21.11,768.0,30.14,36.49,33.77,4899
19,0.4679,0.6201,0.3715,0.4385,0.6506,0.5179,21.19,769.6,30.85,36.38,34.56,5260
20,0.4622,0.6306,0.3696,0.4555,0.6664,0.5346,21.2,768.7,30.59,36.95,34.56,4790
21,0.4509,0.6148,0.3643,0.4565,0.6631,0.5341,21.19,769.2,30.28,35.28,34.41,6157
22,0.4432,0.6145,0.3702,0.4453,0.6537,0.5209,21.17,769.5,30.72,35.69,34.82,5839
23,0.4334,0.624,0.3743,0.4677,0.6566,0.5405,21.19,769.5,30.89,36.98,34.86,4856
24,0.4261,0.6239,0.3755,0.4896,0.6501,0.5551,21.2,768.5,30.77,36.06,35.39,5692
25,0.4185,0.6258,0.3763,0.5087,0.6592,0.5638,21.13,768.3,31.32,37.17,36.18,4803
26,0.4091,0.6219,0.3772,0.5082,0.6434,0.5643,21.22,768.4,32.12,37.07,36.29,4835
27,0.4016,0.6176,0.3727,0.5047,0.6377,0.561,21.19,765.7,31.3,37.49,35.31,4578
28,0.3966,0.6181,0.372,0.5209,0.6379,0.5713,21.13,766.8,31.17,38.08,36.28,4314
29,0.3899,0.6126,0.3683,0.5502,0.6336,0.5881,21.1,766.7,31.21,38.44,36.78,3987
30,0.3811,0.6236,0.3775,0.5404,0.6416,0.5816,21.16,767.0,31.87,38.09,36.17,4204
31,0.3753,0.6179,0.3741,0.5335,0.6342,0.575,21.2,765.3,31.18,37.81,35.27,4302
32,0.3687,0.6277,0.3836,0.5147,0.649,0.5691,21.17,765.1,31.72,37.95,35.51,4295
33,0.3622,0.6229,0.374,0.5282,0.6354,0.5745,21.19,766.9,31.03,38.2,36.25,4147
34,0.3566,0.621,0.3751,0.548,0.6508,0.5869,21.17,765.9,31.66,38.25,36.21,4121
35,0.35,0.6216,0.3785,0.57,0.6393,0.6009,21.19,765.8,31.64,38.48,36.94,4028
36,0.344,0.6208,0.3768,0.5634,0.6357,0.5949,21.17,766.0,31.7,38.78,36.38,3776
37,0.3391,0.6091,0.3727,0.5728,0.6216,0.594,21.18,765.3,31.41,38.48,36.7,3842
38,0.3332,0.6081,0.3681,0.5565,0.6247,0.5847,21.23,764.2,31.55,38.44,36.84,3775
39,0.3295,0.6066,0.3693,0.5813,0.6181,0.5977,59.15,299.8,31.59,38.65,36.68,3720
40,0.3241,0.6077,0.3692,0.5806,0.6208,0.5951,59.19,300.4,31.42,39.01,36.83,3389
41,0.3194,0.607,0.3705,0.5812,0.6257,0.6003,59.25,300.5,31.3,38.7,36.38,3689
42,0.3156,0.6098,0.371,0.5997,0.6267,0.6095,59.29,300.0,31.35,39.21,37.12,3303
43,0.3114,0.6115,0.3724,0.5859,0.6275,0.6033,59.82,300.9,31.4,38.66,36.86,3727
44,0.3075,0.6095,0.3711,0.5828,0.6246,0.5998,59.84,301.1,31.44,38.58,36.5,3696
45,0.3063,0.6085,0.3695,0.5854,0.62,0.6001,59.81,300.0,31.25,38.83,36.61,3544
46,0.3043,0.6052,0.3689,0.6019,0.6187,0.6081,59.22,299.9,31.42,38.87,36.96,3458
47,0.3035,0.605,0.3689,0.6008,0.623,0.6088,59.27,301.2,31.46,38.85,36.85,3482
48,0.3019,0.6045,0.3687,0.6051,0.6208,0.6107,59.36,300.9,31.45,39.05,36.92,3379
49,0.2995,0.607,0.3698,0.5904,0.6282,0.6061,60.16,299.8,31.44,38.92,36.88,3532
50,0.2987,0.6053,0.3688,0.6026,0.6232,0.6097,60.39,298.1,31.43,38.91,36.85,3405
```

---

## DOSYA: `results/official_val_50ep/epoch_metrics_v5_2_2_1.csv`

```csv
epoch,loss,mAP@0.5,mAP@0.5:0.95,precision,recall,f1_score,fps,epoch_time_sec,moLRP_Score,uLRP_Score@0.50,vru_uLRP_Score@0.50,FP@0.50
1,1.1502,0.3387,0.146,0.2357,0.3687,0.2583,57.12,518.1,12.4,18.28,16.21,8315
2,0.9205,0.498,0.2472,0.2654,0.559,0.3474,57.5,508.7,20.25,26.38,24.5,7874
3,0.8065,0.5155,0.2708,0.3388,0.5853,0.4015,19.55,1028.3,22.39,29.47,28.75,6170
4,0.7216,0.5504,0.2976,0.3111,0.6006,0.3975,19.43,1028.3,24.09,29.89,27.25,7815
5,0.6878,0.5661,0.3165,0.3763,0.6062,0.46,19.46,1030.2,26.51,31.69,28.46,6410
6,0.6545,0.5732,0.3175,0.3941,0.6104,0.4668,19.43,1025.6,25.82,32.95,31.99,5556
7,0.6282,0.5824,0.3267,0.3827,0.6153,0.4666,19.47,1026.6,26.66,32.82,31.55,5860
8,0.6098,0.5743,0.3312,0.3362,0.6293,0.43,19.47,1026.9,26.92,32.85,32.44,6698
9,0.5903,0.5907,0.3402,0.3788,0.6224,0.464,19.47,1026.3,27.73,33.74,33.68,6051
10,0.5757,0.588,0.3349,0.3683,0.6269,0.4596,19.44,1028.9,27.48,33.3,32.87,6660
11,0.5608,0.5893,0.3371,0.3648,0.648,0.4595,19.48,1026.7,27.61,33.99,32.34,6170
12,0.5465,0.6112,0.3601,0.4496,0.636,0.5255,19.49,1025.1,29.42,35.21,32.74,5303
13,0.5353,0.6011,0.3489,0.4436,0.6236,0.5136,19.42,1025.5,28.93,35.12,34.43,5369
14,0.5244,0.588,0.3385,0.3852,0.638,0.4691,19.44,1028.4,28.1,34.14,33.83,6330
15,0.5124,0.6004,0.354,0.4483,0.6276,0.5192,19.47,1027.9,29.65,35.29,32.32,5622
16,0.5045,0.6042,0.3536,0.4393,0.6599,0.5171,19.43,1026.3,29.16,36.2,34.23,4983
17,0.4932,0.599,0.3574,0.4521,0.6207,0.5202,19.38,1027.5,29.34,36.77,35.58,4727
18,0.4843,0.6186,0.3688,0.4534,0.6473,0.5242,19.39,1027.1,30.17,36.21,34.87,5149
19,0.4735,0.6113,0.3637,0.4614,0.64,0.5297,19.36,1026.5,29.7,36.5,34.89,4973
20,0.464,0.6043,0.3607,0.4317,0.6408,0.509,19.39,1027.2,29.8,35.65,34.96,5376
21,0.4551,0.6012,0.3618,0.4315,0.6374,0.5081,19.41,1025.6,29.9,36.35,34.73,5119
22,0.4464,0.6088,0.3661,0.4707,0.6263,0.5304,19.38,1024.0,29.97,37.63,35.74,4259
23,0.4387,0.6051,0.3599,0.463,0.6525,0.5328,19.47,1024.4,29.85,36.92,35.31,4792
24,0.43,0.5924,0.349,0.4362,0.6207,0.5099,19.44,1024.8,28.79,35.7,35.55,5556
25,0.4207,0.6091,0.3641,0.4822,0.6384,0.5452,19.47,1023.7,30.59,36.44,34.33,5176
26,0.414,0.611,0.366,0.4688,0.646,0.5376,19.45,1024.8,30.15,37.3,35.33,4636
27,0.404,0.5876,0.355,0.4727,0.622,0.5303,19.44,1023.0,30.04,37.49,35.67,4394
28,0.3991,0.6098,0.3638,0.4874,0.6509,0.5429,19.46,1023.6,30.31,37.39,35.52,4576
29,0.3902,0.6092,0.3659,0.5009,0.6492,0.5575,19.47,1023.7,30.74,37.42,35.82,4574
30,0.3834,0.6,0.3589,0.4886,0.6151,0.5412,19.47,1023.2,29.9,37.18,35.09,4588
31,0.3774,0.5959,0.3613,0.5018,0.6263,0.5513,19.43,1023.8,30.29,37.85,35.81,4136
32,0.3719,0.5978,0.3638,0.5513,0.6142,0.5725,19.46,1023.2,30.62,38.17,36.65,3869
33,0.3652,0.6015,0.3636,0.5301,0.6145,0.566,19.47,1021.4,30.51,37.6,35.88,4119
34,0.3594,0.5923,0.3629,0.5242,0.6031,0.5593,19.45,1021.9,30.48,38.43,36.24,3880
35,0.3523,0.6061,0.3704,0.5262,0.6298,0.5697,19.42,1021.6,30.95,38.0,36.1,4148
36,0.3473,0.5947,0.3623,0.5168,0.6045,0.5552,19.43,1023.1,30.2,38.07,36.4,3989
37,0.3421,0.5939,0.3631,0.5276,0.6109,0.561,19.42,1022.1,30.31,38.09,36.19,3924
38,0.3368,0.5962,0.3626,0.5443,0.6118,0.5721,19.46,1023.1,30.65,38.34,36.49,3819
39,0.3337,0.5882,0.36,0.539,0.6005,0.5635,19.47,1021.6,30.32,38.73,36.74,3480
40,0.3268,0.5918,0.3625,0.5317,0.6106,0.5628,19.43,1021.7,30.7,38.24,36.18,3828
41,0.325,0.5805,0.353,0.5627,0.5977,0.5751,19.43,1020.7,29.99,38.69,36.82,3408
42,0.32,0.5954,0.3633,0.5437,0.618,0.5731,19.45,1021.0,30.84,38.67,36.71,3519
43,0.316,0.5882,0.3613,0.5488,0.6102,0.5715,55.83,520.0,30.22,38.86,36.85,3399
44,0.3123,0.5881,0.362,0.565,0.6091,0.5803,56.21,516.6,30.55,38.94,37.03,3247
45,0.3091,0.5894,0.3631,0.5641,0.6027,0.5766,55.92,518.0,30.82,39.03,37.24,3201
46,0.3085,0.5895,0.3623,0.5632,0.6129,0.5798,56.19,516.6,30.66,38.75,36.97,3357
47,0.3054,0.5966,0.3641,0.5515,0.6187,0.5779,56.08,517.6,30.9,38.63,36.88,3545
48,0.3038,0.5893,0.3603,0.568,0.6087,0.5817,56.02,516.1,30.8,38.76,36.73,3302
49,0.3037,0.5901,0.3626,0.5529,0.6066,0.5725,55.96,516.6,30.81,38.61,36.68,3449
50,0.2917,0.5834,0.3591,0.562,0.5997,0.5748,58.04,503.5,30.66,38.84,36.82,3225
```

---

## DOSYA: `results/learned_hdr_parameters.json`

```json
{
  "v5_1": {
    "total_params": 43320237,
    "best_epoch": 34,
    "hdr_params": {
      "slopes_k": [
        12.7554,
        11.195,
        10.4166,
        10.0603,
        9.8127,
        9.977,
        9.6518,
        8.8796
      ],
      "thresholds_b": [
        0.0754,
        0.1356,
        0.2793,
        0.3992,
        0.5196,
        0.6054,
        0.6894,
        0.9051
      ],
      "residual_weight": [
        0.1859
      ],
      "gamma": [
        0.3704
      ],
      "detail_gain": [
        0.2466
      ],
      "noise_floor_ratio": [
        0.0831
      ],
      "dde_weights": [
        0.6167,
        0.3833
      ],
      "spatial_unet_params": [
        27722.0
      ],
      "spatial_mean_abs_attn": [
        0.1514
      ],
      "spatial_mean_abs_gain": [
        0.1376
      ],
      "spatial_mean_abs_offset": [
        0.1175
      ]
    }
  },
  "v5_2": {
    "total_params": 43320240,
    "best_epoch": 6,
    "hdr_params": {
      "slopes_k": [
        13.0113,
        11.2882,
        10.8265,
        10.197,
        9.4971,
        9.8691,
        9.6936,
        8.4697
      ],
      "thresholds_b": [
        0.0751,
        0.1464,
        0.2651,
        0.3764,
        0.5064,
        0.5838,
        0.6593,
        0.8838
      ],
      "residual_weight": [
        0.4005
      ],
      "gamma": [
        0.3824
      ],
      "detail_gain": [
        0.3156
      ],
      "noise_floor_ratio": [
        0.063
      ],
      "dde_weights": [
        0.609,
        0.391
      ],
      "spatial_unet_params": [
        27722.0
      ],
      "spatial_mean_abs_attn": [
        0.0909
      ],
      "spatial_mean_abs_gain": [
        0.1245
      ],
      "spatial_mean_abs_offset": [
        0.0669
      ],
      "v52_span_floor_dn": [
        405.9
      ],
      "v52_dr_gate_tau_dn": [
        315.9
      ],
      "v52_dr_gate_alpha": [
        0.427
      ]
    }
  },
  "v5_2_2": {
    "total_params": 43320240,
    "best_epoch": 28,
    "hdr_params": {
      "slopes_k": [
        12.6532,
        12.563,
        10.9616,
        9.6819,
        9.3265,
        9.1798,
        8.8938,
        9.3897
      ],
      "thresholds_b": [
        0.0747,
        0.1737,
        0.2724,
        0.3749,
        0.5656,
        0.64,
        0.6906,
        0.9239
      ],
      "residual_weight": [
        0.5047
      ],
      "gamma": [
        0.4049
      ],
      "detail_gain": [
        0.3365
      ],
      "noise_floor_ratio": [
        0.0495
      ],
      "dde_weights": [
        0.7697,
        0.2303
      ],
      "spatial_unet_params": [
        27722.0
      ],
      "spatial_mean_abs_attn": [
        0.0996
      ],
      "spatial_mean_abs_gain": [
        0.1257
      ],
      "spatial_mean_abs_offset": [
        0.0512
      ],
      "v52_span_floor_dn": [
        577.0
      ],
      "v52_dr_gate_tau_dn": [
        440.9
      ],
      "v52_dr_gate_alpha": [
        0.692
      ]
    }
  },
  "v5_2_2_cd": {
    "total_params": 43320240,
    "best_epoch": 7,
    "hdr_params": {
      "slopes_k": [
        12.7412,
        12.6082,
        10.947,
        9.6532,
        9.2668,
        9.1345,
        8.8787,
        9.3608
      ],
      "thresholds_b": [
        0.0746,
        0.1686,
        0.2702,
        0.3635,
        0.5601,
        0.6358,
        0.6898,
        0.9237
      ],
      "residual_weight": [
        0.4602
      ],
      "gamma": [
        0.4024
      ],
      "detail_gain": [
        0.328
      ],
      "noise_floor_ratio": [
        0.0497
      ],
      "dde_weights": [
        0.7728,
        0.2272
      ],
      "spatial_unet_params": [
        27722.0
      ],
      "spatial_mean_abs_attn": [
        0.1016
      ],
      "spatial_mean_abs_gain": [
        0.1231
      ],
      "spatial_mean_abs_offset": [
        0.0541
      ],
      "v52_span_floor_dn": [
        576.4
      ],
      "v52_dr_gate_tau_dn": [
        429.1
      ],
      "v52_dr_gate_alpha": [
        0.685
      ]
    }
  },
  "v6_0": {
    "total_params": 43292058,
    "best_epoch": 32,
    "hdr_params": {
      "hdr_arch": [
        6.0
      ],
      "gamma": [
        0.3832
      ],
      "span_floor_dn": [
        1497.9
      ],
      "dr_gate_tau_dn": [
        265.7
      ],
      "dr_gate_alpha": [
        0.545
      ],
      "detail_gain": [
        0.4468
      ],
      "noise_floor_ratio": [
        0.0246
      ],
      "dde_weights": [
        0.7224,
        0.2776
      ],
      "local_contrast_gain": [
        0.0237
      ],
      "highlight_gain": [
        0.0868
      ],
      "chroma_narrow": [
        0.413
      ],
      "chroma_high": [
        1.0052
      ],
      "palette_max_delta": [
        0.0825
      ]
    }
  },
  "v6_1_official_best": {
    "split": "official_val_1125_0pct_leakage",
    "total_params": 43292057,
    "frontend_params": 29,
    "selected_by": "mAP@0.5",
    "epoch": 20,
    "hdr_params": {
      "hdr_arch": [
        6.1
      ],
      "gamma": [
        0.4229
      ],
      "span_floor_dn": [
        2452.6
      ],
      "dr_gate_tau_dn": [
        159.9
      ],
      "dr_gate_alpha": [
        0.521
      ],
      "detail_gain": [
        0.3435
      ],
      "noise_floor_ratio": [
        0.0198
      ],
      "dde_weights": [
        0.7112,
        0.2888
      ],
      "highlight_gain": [
        0.054
      ],
      "chroma_narrow": [
        0.2668
      ],
      "chroma_high": [
        0.9577
      ],
      "palette_max_delta": [
        0.0094
      ],
      "palette_anchors_rgb": [
        [
          0.0534,
          0.0306,
          0.1066
        ],
        [
          0.2434,
          0.1074,
          0.2799
        ],
        [
          0.5166,
          0.2221,
          0.2599
        ],
        [
          0.7756,
          0.4209,
          0.2241
        ],
        [
          0.9447,
          0.7202,
          0.3347
        ],
        [
          0.9895,
          0.9618,
          0.8786
        ]
      ]
    }
  },
  "v6_1_official_best_molrp": {
    "split": "official_val_1125_0pct_leakage",
    "total_params": 43292057,
    "frontend_params": 29,
    "selected_by": "moLRP_Score",
    "epoch": 26,
    "hdr_params": {
      "hdr_arch": [
        6.1
      ],
      "gamma": [
        0.4232
      ],
      "span_floor_dn": [
        2473.8
      ],
      "dr_gate_tau_dn": [
        153.2
      ],
      "dr_gate_alpha": [
        0.51
      ],
      "detail_gain": [
        0.3316
      ],
      "noise_floor_ratio": [
        0.0188
      ],
      "dde_weights": [
        0.7245,
        0.2755
      ],
      "highlight_gain": [
        0.0519
      ],
      "chroma_narrow": [
        0.2609
      ],
      "chroma_high": [
        0.9463
      ],
      "palette_max_delta": [
        0.0042
      ],
      "palette_anchors_rgb": [
        [
          0.0489,
          0.0399,
          0.1011
        ],
        [
          0.2427,
          0.11,
          0.2773
        ],
        [
          0.5207,
          0.2161,
          0.2642
        ],
        [
          0.7759,
          0.4225,
          0.2216
        ],
        [
          0.9416,
          0.7215,
          0.3376
        ],
        [
          0.99,
          0.9611,
          0.8791
        ]
      ]
    }
  },
  "v6_1_official_best_lrp": {
    "split": "official_val_1125_0pct_leakage",
    "total_params": 43292057,
    "frontend_params": 29,
    "selected_by": "uLRP_Score@0.50",
    "epoch": 42,
    "hdr_params": {
      "hdr_arch": [
        6.1
      ],
      "gamma": [
        0.4255
      ],
      "span_floor_dn": [
        2486.3
      ],
      "dr_gate_tau_dn": [
        151.0
      ],
      "dr_gate_alpha": [
        0.517
      ],
      "detail_gain": [
        0.3224
      ],
      "noise_floor_ratio": [
        0.0186
      ],
      "dde_weights": [
        0.7127,
        0.2873
      ],
      "highlight_gain": [
        0.0505
      ],
      "chroma_narrow": [
        0.2573
      ],
      "chroma_high": [
        0.9493
      ],
      "palette_max_delta": [
        0.0043
      ],
      "palette_anchors_rgb": [
        [
          0.0492,
          0.039,
          0.1015
        ],
        [
          0.2417,
          0.1103,
          0.2782
        ],
        [
          0.5223,
          0.2157,
          0.2622
        ],
        [
          0.776,
          0.4218,
          0.2222
        ],
        [
          0.9411,
          0.7206,
          0.3385
        ],
        [
          0.9901,
          0.9614,
          0.8786
        ]
      ]
    }
  },
  "v6_1_official_last": {
    "split": "official_val_1125_0pct_leakage",
    "total_params": 43292057,
    "frontend_params": 29,
    "selected_by": "Epoch 50 (Last)",
    "epoch": 50,
    "hdr_params": {
      "hdr_arch": [
        6.1
      ],
      "gamma": [
        0.4258
      ],
      "span_floor_dn": [
        2486.7
      ],
      "dr_gate_tau_dn": [
        150.9
      ],
      "dr_gate_alpha": [
        0.517
      ],
      "detail_gain": [
        0.3214
      ],
      "noise_floor_ratio": [
        0.0186
      ],
      "dde_weights": [
        0.7154,
        0.2846
      ],
      "highlight_gain": [
        0.0504
      ],
      "chroma_narrow": [
        0.2572
      ],
      "chroma_high": [
        0.9495
      ],
      "palette_max_delta": [
        0.0035
      ],
      "palette_anchors_rgb": [
        [
          0.0503,
          0.0393,
          0.1004
        ],
        [
          0.2408,
          0.1102,
          0.2791
        ],
        [
          0.5216,
          0.2167,
          0.2617
        ],
        [
          0.7765,
          0.422,
          0.2214
        ],
        [
          0.9417,
          0.7195,
          0.339
        ],
        [
          0.9904,
          0.9615,
          0.8781
        ]
      ]
    }
  }
}
```

---

## DOSYA: `results/fair_ep50_and_split_audit.md`

# Metodolojik Denetim: Elma-Elma Ep 50 Kıyaslaması ve Veri Bölünmesi (Sequence Leakage) Analizi

**Tarih:** `2026-12-22`  
**Amaç:** İlk değerlendirme raporunda (`results/final_literature_eval/final_literature_summary.md`) tespit edilen iki kritik metodolojik soruyu doğrudan mevcut kontrol noktaları ve veri seti üzerinde sayısal olarak denetlemek:

1. **Checkpoint / Cooldown Asimetrisi:** `8bit_jpg` temel modeli `best.pt` (`mAP@0.5` seçimi) iken, `v6_0_lrp` 50. epoch (`best_lrp.pt`) ve `v5_2_2_cd` `+8 ep cooldown` ağırlığıyla değerlendirilmişti. Aynı eğitim rejimindeki `8bit_jpg_ep50` (`baselines_50ep/8bit_jpg_last.pt`, Ep 50) doğrudan değerlendirilerek elma-elma kıyas yapıldı.
2. **Video Sekans Sızıntısı (Data Leakage):** `images_thermal_train` üzerinden yapılan `seed=42` deterministik `%85/%15` bölünmesinin video sekans bazlı mı yoksa kare bazlı mı olduğu doğrudan `coco.json` dosya adlarıyla doğrulandı.

---

## 1. Elma-Elma Kıyaslama (`8bit_jpg_ep50` vs `v6_0_lrp` vs `v5_2_2_cd`)

Aynı 1,465 doğrulama karesi, aynı değerlendirme motoru (`scripts/eval_literature_final.py`, `score_threshold=0.05`, `B=1,000` paired bootstrap).

| Dilim | Model | `mAP@0.5` | `mAP@.5:.95` | `moLRP` (↑) | `μLRP@0.50` (↑) | `VRU μLRP` (↑) | `person MR⁻²` (↓) | `FP@0.50` (↓) | `FN@0.50` (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `all_val` (`1,465`) | `8bit_jpg` *(best mAP)* | **77.75** | **47.15** | 40.33 | 40.37 | 39.23 | 36.96% | 5,896 | **4,375** |
| | `8bit_jpg_ep50` *(Ep 50 last)* | 76.96 | 47.01 | 40.90 | 42.52 | 41.23 | 36.84% | 4,382 | 4,622 |
| | `v6_0_lrp` *(Ep 50, 30p)* | 76.75 | 47.08 | 41.09 | 42.37 | 40.99 | **35.53%** | 4,455 | 4,645 |
| | `v5_2_2_cd` *(+8ep, 27.7K)* | 76.41 | 46.82 | **41.45** | **42.62** | **41.47** | 36.51% | **4,243** | 4,669 |
| `normal_dr_bottom50` (`733`) | `8bit_jpg` *(best mAP)* | **75.34** | **45.17** | 38.78 | 40.09 | 40.05 | 35.15% | 2,949 | **2,349** |
| | `8bit_jpg_ep50` *(Ep 50 last)* | 73.61 | 44.57 | **39.31** | 42.09 | 41.95 | 35.38% | 2,224 | 2,468 |
| | `v6_0_lrp` *(Ep 50, 30p)* | 73.12 | 44.29 | 39.09 | 41.93 | 41.64 | **34.18%** | 2,261 | 2,477 |
| | `v5_2_2_cd` *(+8ep, 27.7K)* | 72.74 | 43.82 | 39.03 | **42.15** | **42.09** | 35.12% | **2,186** | 2,476 |
| `robust_hdr_top20` (`293`) | `8bit_jpg` *(best mAP)* | 77.80 | 48.68 | 41.78 | 40.77 | 37.48 | 34.50% | 927 | **589** |
| | `8bit_jpg_ep50` *(Ep 50 last)* | 76.55 | 48.06 | 43.04 | 42.86 | 39.10 | 34.78% | 676 | 657 |
| | `v6_0_lrp` *(Ep 50, 30p)* | 76.13 | 47.56 | 42.10 | **43.46** | **39.68** | **32.25%** | 662 | 641 |
| | `v5_2_2_cd` *(+8ep, 27.7K)* | **79.93** | **50.22** | **45.13** | 43.35 | 39.53 | 35.50% | **647** | 659 |
| `high_dr_top20` (`293`) | `8bit_jpg` *(best mAP)* | 80.92 | 50.68 | 44.84 | 41.59 | 40.09 | 38.35% | 1,219 | **871** |
| | `8bit_jpg_ep50` *(Ep 50 last)* | **81.22** | 51.41 | **46.13** | **44.03** | **42.08** | 38.60% | 874 | 917 |
| | `v6_0_lrp` *(Ep 50, 30p)* | 80.75 | **51.81** | 45.68 | 43.59 | 41.55 | **37.88%** | 909 | 924 |
| | `v5_2_2_cd` *(+8ep, 27.7K)* | 80.80 | 51.43 | 45.88 | 44.00 | 42.00 | 38.12% | **839** | 929 |
| `hotspot_top10` (`147`) | `8bit_jpg` *(best mAP)* | **77.13** | 46.68 | 40.86 | 39.84 | 40.21 | 42.21% | 700 | **460** |
| | `8bit_jpg_ep50` *(Ep 50 last)* | 76.47 | 46.50 | 41.13 | **42.08** | **42.04** | 41.59% | **509** | 488 |
| | `v6_0_lrp` *(Ep 50, 30p)* | 74.89 | **46.66** | 41.32 | 41.10 | 40.81 | 40.46% | 566 | 506 |
| | `v5_2_2_cd` *(+8ep, 27.7K)* | 75.07 | 45.55 | **41.38** | 41.53 | 41.96 | **40.10%** | 514 | 492 |

### Eşleştirilmiş Bootstrap (`B = 1,000`, `%95 CI`, Referans: `8bit_jpg_ep50`)

| Karşılaştırma | Dilim | `ΔμLRP@0.50` `[95% CI]` | `p`-değeri | `p < 0.05` |
| :--- | :--- | :---: | :---: | :---: |
| `8bit_jpg_ep50` vs `8bit_jpg` *(Ep50 etkisi)* | `all_val` | `+2.162 [+1.938, +2.399]` | `0.0000` | Evet |
| `8bit_jpg_ep50` vs `8bit_jpg` *(Ep50 etkisi)* | `robust_hdr_top20` | `+2.096 [+1.444, +2.788]` | `0.0000` | Evet |
| `v6_0_lrp` vs `8bit_jpg_ep50` | `all_val` | `-0.152 [-0.467, +0.146]` | `0.3040` | Hayır |
| `v6_0_lrp` vs `8bit_jpg_ep50` | `normal_dr_bottom50` | `-0.154 [-0.570, +0.239]` | `0.4300` | Hayır |
| `v6_0_lrp` vs `8bit_jpg_ep50` | `robust_hdr_top20` | `+0.596 [-0.155, +1.400]` | `0.1300` | Hayır |
| `v6_0_lrp` vs `8bit_jpg_ep50` | `high_dr_top20` | `-0.459 [-1.053, +0.191]` | `0.1640` | Hayır |
| `v6_0_lrp` vs `8bit_jpg_ep50` | `hotspot_top10` | `-1.016 [-1.952, -0.163]` | `0.0240` | Evet *(8bit lehine)* |
| `v5_2_2_cd` vs `8bit_jpg_ep50` | `all_val` | `+0.093 [-0.221, +0.389]` | `0.5360` | Hayır |
| `v5_2_2_cd` vs `8bit_jpg_ep50` | `normal_dr_bottom50` | `+0.066 [-0.328, +0.445]` | `0.8140` | Hayır |
| `v5_2_2_cd` vs `8bit_jpg_ep50` | `robust_hdr_top20` | `+0.488 [-0.363, +1.328]` | `0.2360` | Hayır |
| `v5_2_2_cd` vs `8bit_jpg_ep50` | `high_dr_top20` | `-0.047 [-0.747, +0.649]` | `0.9140` | Hayır |
| `v5_2_2_cd` vs `8bit_jpg_ep50` | `hotspot_top10` | `-0.585 [-1.433, +0.247]` | `0.1680` | Hayır |

### Bu Denetimden Çıkan Somut Sonuç
1. `8bit_jpg` tek başına `best.pt → Ep 50` yapıldığında `μLRP@0.50` `+2.16` puan yükselir ve `FP@0.50` `5,896 → 4,382` düşer (karşılığında `FN@0.50` `4,375 → 4,622` artar). Dolayısıyla önceki `v5_2_2_cd` / `v6_0_lrp` vs `8bit_jpg (best.pt)` karşılaştırmasındaki `+2.0–2.25 μLRP` ve `-%28 FP` farkı **ön-katmandan değil, 50. epoch / cooldown güven kalibrasyonundan kaynaklanmaktadır**.
2. **Adil Ep 50 kıyasında ayakta kalan kazanımlar:**
   - `robust_hdr_top20` diliminde `v5_2_2_cd`, `8bit_jpg_ep50`'ye karşı `+3.38 mAP@0.5`, `+2.16 mAP@.5:.95` ve `+2.09 moLRP` üstünlüğünü korur.
   - `v6_0_lrp` (`30` parametre, kamera ISP'si olmadan doğrudan 14/16-bit ham veriden), tüm 5 dilimde `8bit_jpg_ep50`'den daha düşük yaya kaçırma oranı (`person MR⁻²`: `all_val -1.31`, `robust_hdr_top20 -2.53`, `normal_dr -1.20`, `hotspot_top10 -1.13`) verir ve genel `μLRP@0.50`'de FLIR kapalı-kutu ISP'si ile istatistiksel olarak eşittir (`p = 0.304`).

---

## 2. Veri Bölünmesi ve Video Sekans Sızıntısı Denetimi

- **Kaynak Kod:** `scripts/train_compare.py` (`has_val_split = False` dalı).
- **Mevcut Veri Klasörleri:** Yerel `FLIR_ADAS_v2` arşivinde yalnızca `images_thermal_train` (`10,742` COCO görüntüsü; `16bit ∩ 8bit_jpg` ortak küme = `9,767` kare) bulunmaktadır; resmi `images_thermal_val` ve `video_thermal_test` bulunmamaktadır.
- **Bölünme Yöntemi:** `torch.randperm(len(common_ids), seed=42)` ile rastgele kare-bazlı `%85` (`8,302`) / `%15` (`1,465`) ayrım yapılmıştır.
- **Sekans Çakışması Ölçümü (`video-<id>-frame-<n>` önekleri üzerinden):**
  - Toplam benzersiz video sekansı: **`133`** (ortalama `80.8` kare/sekans).
  - Doğrulama setinde yer alan sekans sayısı: **`117`**.
  - Eğitim setiyle çakışan doğrulama sekansı: **`117 / 117` (`%100.0`)**.
  - Çakışan sekanslardan gelen doğrulama karesi: **`1,465 / 1,465` (`%100.0`)**.
- **Val Kare Listesi:** Doğrulama setindeki tüm 1,465 karenin dosya adı, `image_id` ve 16-bit DR istatistikleri `results/split_audit/val_dr_stats.csv` dosyasında açıktır.
- **Yorumsuz Teknik Not:** Tüm 13 model birebir aynı bölünmede eğitilip değerlendirilmiştir; ancak sekans-bazlı sızıntı mevcuttur ve bağımsız test kümesi henüz kullanılmamıştır. Akademik yayın için resmi sequence-disjoint `images_thermal_val` / `video_thermal_test` (veya mevcut 133 sekansın sekans-bazlı bölünmesi) ile yeniden eğitim/değerlendirme gereklidir.

---

## DOSYA: `configs/v61_ychroma_resnet50.yaml`

```yaml
project:
  name: TermalHDR
  model_name: HDR-IRNet-v6.1-YChromaFast-ResNet50
  seed: 42
  output_dir: outputs

data:
  dataset_root: data/FLIR_ADAS_v2
  train_split: images_thermal_train
  val_split: images_thermal_val
  split_mode: sequence  # sequence-disjoint split when official val is absent (0% video leakage)
  image_size: [512, 640]  # [H, W] - FLIR ADAS native thermal resolution
  require_high_bit: true
  target_classes:
    - person
    - bike
    - car
    - motor
    - bus
    - truck
    - light
    - sign

hdr_layer:
  hdr_arch: y_chroma_v61
  gamma_bins: 128
  init_gamma: 0.60
  pmf_plateau_max: 0.05
  init_span_floor: 600.0
  init_dr_gate_tau: 800.0
  init_dr_gate_alpha: 1.0
  dr_gate_min_scale: 0.15
  init_detail_gain: 0.22
  init_noise_floor_ratio: 0.045
  init_highlight_gain: 0.10
  init_chroma_narrow: 0.55
  init_chroma_high: 0.95
  palette_delta_max: 0.12
  palette_reg_weight: 0.02
  q_low: 0.01
  q_high: 0.99
  quantile_stride: 4

detector:
  backbone: fasterrcnn_resnet50_fpn_v2
  pretrained_backbone: true
  freeze_backbone: false
  freeze_detector: false
  trainable_backbone_layers: 5
  min_size: 640
  max_size: 800

train:
  epochs: 50
  batch_size: 8
  grad_accum: 1
  warmup_epochs: 2
  augment: true
  lr_hdr: 0.005
  lr_detector: 0.0002
  weight_decay: 0.0001
  num_workers: 4
  amp: true
```

---

## DOSYA: `configs/v522_resnet50.yaml`

```yaml
project:
  name: TermalHDR
  model_name: HDR-IRNet-v5.2.2.1-CleanOfficial-ResNet50
  seed: 42
  output_dir: outputs

data:
  dataset_root: data/FLIR_ADAS_v2
  train_split: images_thermal_train
  val_split: images_thermal_val
  split_mode: sequence
  image_size: [512, 640]  # [H, W] - FLIR ADAS native thermal resolution
  require_high_bit: true
  target_classes:
    - person
    - bike
    - car
    - motor
    - bus
    - truck
    - light
    - sign

hdr_layer:
  num_bands: 8
  norm_mode: gamma_cdf        # v4.2 10-channel spectral/log pipeline preserved intact
  max_dn: 16383.0
  use_log_branch: true
  use_residual_skip: true
  init_slope: 10.0
  q_low: 0.01
  q_high: 0.99
  b_min: 0.05
  b_max: 0.95
  use_scene_adaptive: true
  robust_output_stretch: true
  min_band_gap: 0.05
  init_gamma: 0.50
  gamma_bins: 128
  use_dde: true
  init_detail_gain: 0.20
  init_noise_floor_ratio: 0.04
  band_mode: bandpass
  # v5.1 Ultra-Light Spatial U-Net (27,722 params)
  use_spatial_unet: true
  spatial_unet_channels: 16
  spatial_unet_downsample: 2
  spatial_unet_depthwise: true
  spatial_unet_amp: true
  init_proj_mode: spectral
  proj_decorr_weight: 0.5
  rgb_corr_weight: 8.0
  # v5.2 Plateau Floor + Gain-Only DR-Gate (ImageNet pretrained ResNet-50 backbone ile 50 epoch; FPN/RPN/ROI sıfırdan)
  use_plateau_floor: true
  init_span_floor: 700.0
  pmf_plateau_max: 0.08
  use_dr_gate: true
  init_dr_gate_tau: 700.0
  init_dr_gate_alpha: 1.0
  dr_gate_min_scale: 0.25

detector:
  backbone: fasterrcnn_resnet50_fpn_v2
  pretrained_backbone: true
  freeze_backbone: false
  freeze_detector: false
  trainable_backbone_layers: 5
  min_size: 640
  max_size: 800

train:
  epochs: 50
  batch_size: 8
  grad_accum: 1
  warmup_epochs: 2
  augment: true
  lr_hdr: 0.005
  lr_spatial_unet: 0.001
  lr_detector: 0.0002
  weight_decay: 0.0001
  num_workers: 4
  amp: true
```

---

## DOSYA: `configs/v60_ychroma_resnet50.yaml`

```yaml
project:
  name: TermalHDR
  model_name: HDR-IRNet-v6.0-YChromaPlus-ResNet50
  seed: 42
  output_dir: outputs

data:
  dataset_root: data/FLIR_ADAS_v2
  train_split: images_thermal_train
  val_split: images_thermal_val
  image_size: [512, 640]  # [H, W] - FLIR ADAS native thermal resolution
  require_high_bit: true
  target_classes:
    - person
    - bike
    - car
    - motor
    - bus
    - truck
    - light
    - sign

hdr_layer:
  hdr_arch: y_chroma_v6
  gamma_bins: 128
  init_gamma: 0.68
  pmf_plateau_max: 0.05
  init_span_floor: 500.0
  init_dr_gate_tau: 750.0
  init_dr_gate_alpha: 1.0
  dr_gate_min_scale: 0.35
  init_detail_gain: 0.15
  init_noise_floor_ratio: 0.045
  init_local_contrast_gain: 0.32
  local_contrast_kernel: 31
  init_highlight_gain: 0.08
  init_chroma_narrow: 0.72
  init_chroma_high: 0.95
  palette_delta_max: 0.12
  palette_reg_weight: 0.02
  q_low: 0.01
  q_high: 0.99

detector:
  backbone: fasterrcnn_resnet50_fpn_v2
  pretrained_backbone: true
  freeze_backbone: false
  freeze_detector: false
  trainable_backbone_layers: 5
  min_size: 640
  max_size: 800

train:
  epochs: 50
  batch_size: 8
  grad_accum: 1
  warmup_epochs: 2
  augment: true
  lr_hdr: 0.005
  lr_detector: 0.0002
  weight_decay: 0.0001
  num_workers: 4
  amp: true
```

---

## DOSYA: `src/termalhdr/data/tiff_io.py`

```python
"""14/16-bit raw thermal TIFF reader and 8-bit baseline quantizers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tifffile


@dataclass(frozen=True)
class ThermalFrameInfo:
    path: Path
    dtype: str
    shape: Tuple[int, int]
    min_dn: float
    max_dn: float
    dynamic_range: float
    inferred_bits: int


def read_raw_thermal(
    path: str | Path,
    *,
    require_high_bit: bool = True,
    return_info: bool = False,
) -> np.ndarray | Tuple[np.ndarray, ThermalFrameInfo]:
    """Read a 14/16-bit raw thermal TIFF without silent 8-bit truncation.

    Uses ``cv2.IMREAD_UNCHANGED`` first and falls back to ``tifffile.imread``.
    Raises ``ValueError`` if the image is 8-bit when ``require_high_bit=True``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Thermal image not found: {p}")

    arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if arr is None:
        arr = tifffile.imread(str(p))

    if arr is None:
        raise ValueError(f"Failed to decode thermal image: {p}")

    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[0] == 1:
            arr = arr[0]
        else:
            raise ValueError(
                f"Expected single-channel raw thermal frame, got shape {arr.shape} at {p}"
            )

    if require_high_bit and arr.dtype == np.uint8:
        raise ValueError(
            f"8-bit image rejected (require_high_bit=True): {p}. "
            "Check that you are pointing to 14/16-bit TIFF frames, not AGC JPEGs."
        )

    raw_f32 = arr.astype(np.float32)
    min_dn = float(raw_f32.min())
    max_dn = float(raw_f32.max())
    inferred_bits = 8 if arr.dtype == np.uint8 else (14 if max_dn <= 16383.0 else 16)

    if not return_info:
        return raw_f32

    info = ThermalFrameInfo(
        path=p,
        dtype=str(arr.dtype),
        shape=(int(raw_f32.shape[0]), int(raw_f32.shape[1])),
        min_dn=min_dn,
        max_dn=max_dn,
        dynamic_range=max_dn - min_dn,
        inferred_bits=inferred_bits,
    )
    return raw_f32, info


def write_16bit_tiff(path: str | Path, array: np.ndarray) -> Path:
    """Persist a single-channel array as lossless uint16 TIFF."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr_u16 = np.clip(np.rint(array), 0, 65535).astype(np.uint16)
    tifffile.imwrite(str(p), arr_u16)
    return p


def to_8bit_minmax(raw: np.ndarray) -> np.ndarray:
    """Linear 16-bit -> 8-bit min-max quantization replicated to 3-channel float [0, 1]."""
    r_min = float(raw.min())
    r_max = float(raw.max())
    denom = max(r_max - r_min, 1e-6)
    norm = (raw.astype(np.float32) - r_min) / denom
    q8 = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
    rgb = np.repeat(q8[None, :, :], 3, axis=0).astype(np.float32) / 255.0
    return rgb


def to_8bit_clahe(
    raw: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Linear 8-bit quantization followed by non-differentiable CLAHE (3-ch [0, 1])."""
    r_min = float(raw.min())
    r_max = float(raw.max())
    denom = max(r_max - r_min, 1e-6)
    q8 = np.clip(np.rint(((raw.astype(np.float32) - r_min) / denom) * 255.0), 0, 255).astype(
        np.uint8
    )
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    eq = clahe.apply(q8)
    rgb = np.repeat(eq[None, :, :], 3, axis=0).astype(np.float32) / 255.0
    return rgb
```

---

## DOSYA: `src/termalhdr/data/flir_adas.py`

```python
"""FLIR Thermal ADAS v2 (14/16-bit TIFF + COCO JSON) dataset & YOLO converter."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .tiff_io import read_raw_thermal, to_8bit_clahe, to_8bit_minmax

# Canonical 15-class FLIR ADAS v2 category names (order preserves readability)
FLIR_V2_DEFAULT_CLASSES: Tuple[str, ...] = (
    "person",
    "bike",
    "car",
    "motor",
    "bus",
    "train",
    "truck",
    "light",
    "hydrant",
    "sign",
    "dog",
    "skateboard",
    "stroller",
    "scooter",
    "other vehicle",
)


@dataclass(frozen=True)
class FLIRSplitPaths:
    split_name: str
    split_dir: Path
    coco_json: Path
    tiff_dir: Optional[Path]
    jpg_dir: Optional[Path]


def _resolve_image_candidate(
    split_dir: Path,
    file_name: str,
    extra_dirs: Sequence[Path],
    extensions: Tuple[str, ...],
) -> Optional[Path]:
    """Resolve a COCO `file_name` to an on-disk TIFF or JPG frame."""
    rel = Path(file_name)
    stem = rel.stem

    # 1. Exact relative path under split_dir
    direct = split_dir / rel
    if direct.exists() and direct.suffix.lower() in extensions:
        return direct

    # 2. Same stem with target extension in candidate directories
    for d in extra_dirs:
        if not d or not d.exists():
            continue
        for ext in extensions:
            cand = d / f"{stem}{ext}"
            if cand.exists():
                return cand
        # Handle nested file_name like "data/video-xyz.jpg" -> "analyticsData/video-xyz.tiff"
        if rel.parent != Path("."):
            for ext in extensions:
                cand2 = d / rel.parent / f"{stem}{ext}"
                if cand2.exists():
                    return cand2
    return None


def discover_flir_splits(dataset_root: str | Path) -> Dict[str, FLIRSplitPaths]:
    """Locate train/val splits and 16-bit TIFF / 8-bit JPG directories under FLIR ADAS v2/v1."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"FLIR dataset root does not exist: {root}")

    splits: Dict[str, FLIRSplitPaths] = {}
    candidates = [
        ("train", ["images_thermal_train", "train"]),
        ("val", ["images_thermal_val", "val"]),
        ("test", ["video_thermal_test", "images_thermal_test", "test"]),
    ]

    for split_key, dir_names in candidates:
        split_dir = next((root / d for d in dir_names if (root / d).is_dir()), None)
        if split_dir is None:
            continue

        coco_json = split_dir / "coco.json"
        if not coco_json.exists():
            alt_coco = split_dir / "thermal_annotations.json"
            coco_json = alt_coco if alt_coco.exists() else coco_json

        tiff_candidates = [
            split_dir / "analyticsData",
            split_dir / "thermal_16_bit",
            root / f"thermal_16_bit_{split_key}",
            split_dir / "data_16bit",
            split_dir,
        ]
        tiff_dir = next(
            (
                d
                for d in tiff_candidates
                if d.is_dir() and (any(d.glob("*.tiff")) or any(d.glob("*.tif")))
            ),
            None,
        )

        jpg_candidates = [split_dir / "data", split_dir / "thermal_8_bit", split_dir]
        jpg_dir = next(
            (
                d
                for d in jpg_candidates
                if d.is_dir() and (any(d.glob("*.jpg")) or any(d.glob("*.jpeg")))
            ),
            None,
        )

        splits[split_key] = FLIRSplitPaths(
            split_name=split_key,
            split_dir=split_dir,
            coco_json=coco_json,
            tiff_dir=tiff_dir,
            jpg_dir=jpg_dir,
        )

    return splits


class FLIRThermalDataset(Dataset):
    """PyTorch Dataset for FLIR ADAS v2 supporting 14/16-bit TIFF & 8-bit baselines.

    Modes:
      - ``16bit``: returns raw single-channel float32 tensor [1, H, W] (DN preserved).
      - ``8bit_minmax``: linear min-max quantized uint8 replicated to [3, H, W] float [0, 1].
      - ``8bit_clahe``: 8-bit CLAHE replicated to [3, H, W] float [0, 1].
      - ``8bit_jpg``: reads native 8-bit AGC JPEG if present [3, H, W] float [0, 1].
    """

    def __init__(
        self,
        split_dir: str | Path,
        *,
        mode: str = "16bit",
        target_classes: Optional[Sequence[str]] = None,
        require_high_bit: bool = True,
        max_samples: Optional[int] = None,
        skip_empty: bool = True,
        tiff_dir: Optional[str | Path] = None,
        coco_json: Optional[str | Path] = None,
        augment: bool = False,
        hflip_prob: float = 0.5,
        crop_prob: float = 0.4,
        crop_min_scale: float = 0.85,
    ) -> None:
        valid_modes = {"16bit", "8bit_minmax", "8bit_clahe", "8bit_jpg"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {sorted(valid_modes)}")

        self.split_dir = Path(split_dir)
        self.mode = mode
        self.require_high_bit = require_high_bit
        self.skip_empty = bool(skip_empty)
        self.augment = bool(augment)
        self.hflip_prob = float(hflip_prob)
        self.crop_prob = float(crop_prob)
        self.crop_min_scale = float(crop_min_scale)
        self.coco_path = Path(coco_json) if coco_json else (self.split_dir / "coco.json")
        if not self.coco_path.exists():
            alt = self.split_dir / "thermal_annotations.json"
            if alt.exists():
                self.coco_path = alt
            else:
                raise FileNotFoundError(f"COCO annotation JSON not found: {self.coco_path}")

        with self.coco_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        # Build class mapping: torchvision expects 1..K (0 is background)
        raw_cats = {int(c["id"]): c["name"].strip().lower() for c in coco.get("categories", [])}
        if target_classes is not None:
            allowed = [c.strip().lower() for c in target_classes]
        else:
            allowed = sorted(set(raw_cats.values()))

        self.class_names: List[str] = list(allowed)
        self.name_to_label: Dict[str, int] = {name: i + 1 for i, name in enumerate(self.class_names)}
        self.coco_cat_to_label: Dict[int, int] = {
            cid: self.name_to_label[cname]
            for cid, cname in raw_cats.items()
            if cname in self.name_to_label
        }

        anns_by_img: Dict[int, List[dict]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            cid = int(ann["category_id"])
            if cid not in self.coco_cat_to_label:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            anns_by_img.setdefault(int(ann["image_id"]), []).append(
                {
                    "bbox_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                    "label": self.coco_cat_to_label[cid],
                }
            )

        extra_tiff_dirs = [
            Path(tiff_dir) if tiff_dir else Path(),
            self.split_dir / "analyticsData",
            self.split_dir / "thermal_16_bit",
            self.split_dir / "data_16bit",
            self.split_dir.parent / "thermal_16_bit_train",
            self.split_dir.parent / "thermal_16_bit_val",
            self.split_dir,
        ]
        extra_jpg_dirs = [self.split_dir / "data", self.split_dir / "thermal_8_bit", self.split_dir]

        self.samples: List[dict] = []
        for img in coco.get("images", []):
            img_id = int(img["id"])
            objs = anns_by_img.get(img_id, [])
            if skip_empty and not objs:
                continue

            if mode == "8bit_jpg":
                img_path = _resolve_image_candidate(
                    self.split_dir,
                    img["file_name"],
                    extra_jpg_dirs,
                    (".jpg", ".jpeg", ".png"),
                )
            else:
                img_path = _resolve_image_candidate(
                    self.split_dir,
                    img["file_name"],
                    extra_tiff_dirs,
                    (".tiff", ".tif", ".png"),
                )

            if img_path is None or img_path.stat().st_size == 0:
                continue

            self.samples.append(
                {
                    "image_id": img_id,
                    "path": img_path,
                    "file_name": img["file_name"],
                    "width": int(img.get("width", 640)),
                    "height": int(img.get("height", 512)),
                    "objects": objs,
                }
            )
            if max_samples is not None and len(self.samples) >= max_samples:
                break

        if not self.samples:
            raise RuntimeError(
                f"No matched samples found in {self.split_dir} for mode='{mode}'. "
                f"Check COCO file ({self.coco_path}) and image extensions."
            )
        self.num_empty_frames: int = sum(1 for s in self.samples if not s["objects"])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rec = self.samples[idx]
        if self.mode == "8bit_jpg":
            img_bgr = cv2.imread(str(rec["path"]), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Failed to read JPEG: {rec['path']}")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            tensor = torch.from_numpy(img_rgb.astype(np.float32) / 255.0)
        else:
            raw = read_raw_thermal(rec["path"], require_high_bit=self.require_high_bit)
            if self.mode == "16bit":
                tensor = torch.from_numpy(raw[None, :, :].copy())
            elif self.mode == "8bit_minmax":
                tensor = torch.from_numpy(to_8bit_minmax(raw))
            elif self.mode == "8bit_clahe":
                tensor = torch.from_numpy(to_8bit_clahe(raw))
            else:
                raise AssertionError(f"Unhandled mode: {self.mode}")

        boxes = [o["bbox_xyxy"] for o in rec["objects"]]
        labels = [o["label"] for o in rec["objects"]]
        boxes_t = (
            torch.tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_t = torch.tensor(labels, dtype=torch.int64)

        if self.augment and boxes_t.numel() > 0:
            tensor, boxes_t, labels_t = self._apply_thermal_safe_augment(tensor, boxes_t, labels_t)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([rec["image_id"]], dtype=torch.int64),
        }
        return tensor, target

    def _apply_thermal_safe_augment(
        self,
        tensor: torch.Tensor,
        boxes: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Geometry-only augmentation that preserves raw 14/16-bit radiometric DN physics."""
        _, h, w = tensor.shape

        # 1. Random horizontal flip (preserves exact DN values & aspect ratio)
        if random.random() < self.hflip_prob:
            tensor = torch.flip(tensor, dims=[2])
            x1 = w - boxes[:, 2]
            x2 = w - boxes[:, 0]
            boxes = torch.stack([x1, boxes[:, 1], x2, boxes[:, 3]], dim=1)

        # 2. Mild random aspect-preserving zoom crop (0.85..1.0), resized back to (H, W)
        if random.random() < self.crop_prob and h >= 32 and w >= 32:
            scale = random.uniform(self.crop_min_scale, 1.0)
            new_h = max(16, int(round(h * scale)))
            new_w = max(16, int(round(w * scale)))
            if new_h < h or new_w < w:
                y0 = random.randint(0, h - new_h)
                x0 = random.randint(0, w - new_w)

                cropped_boxes = boxes.clone()
                cropped_boxes[:, [0, 2]] = (cropped_boxes[:, [0, 2]] - x0).clamp(0.0, float(new_w))
                cropped_boxes[:, [1, 3]] = (cropped_boxes[:, [1, 3]] - y0).clamp(0.0, float(new_h))
                bw = cropped_boxes[:, 2] - cropped_boxes[:, 0]
                bh = cropped_boxes[:, 3] - cropped_boxes[:, 1]
                orig_area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp(min=1.0)
                keep = (bw >= 3.0) & (bh >= 3.0) & ((bw * bh) / orig_area >= 0.35)

                if bool(keep.any()):
                    crop_t = tensor[:, y0 : y0 + new_h, x0 : x0 + new_w].unsqueeze(0)
                    # Bilinear resize preserves DN range without overshoot
                    resized = F.interpolate(
                        crop_t, size=(h, w), mode="bilinear", align_corners=False
                    ).squeeze(0)
                    sx = float(w) / float(new_w)
                    sy = float(h) / float(new_h)
                    kept_boxes = cropped_boxes[keep]
                    kept_boxes[:, [0, 2]] = (kept_boxes[:, [0, 2]] * sx).clamp(0.0, float(w))
                    kept_boxes[:, [1, 3]] = (kept_boxes[:, [1, 3]] * sy).clamp(0.0, float(h))
                    tensor = resized
                    boxes = kept_boxes
                    labels = labels[keep]

        return tensor, boxes, labels


def detection_collate_fn(
    batch: Iterable[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    """Collate variable-target detection batches as lists for torchvision detectors."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def export_flir_to_yolo(
    split_dir: str | Path,
    out_labels_dir: str | Path,
    *,
    target_classes: Optional[Sequence[str]] = None,
    coco_json: Optional[str | Path] = None,
) -> Dict[str, int]:
    """Convert FLIR COCO annotations to YOLO normalized (cls cx cy w h) `.txt` files."""
    split_path = Path(split_dir)
    coco_path = Path(coco_json) if coco_json else (split_path / "coco.json")
    out_dir = Path(out_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    raw_cats = {int(c["id"]): c["name"].strip().lower() for c in coco.get("categories", [])}
    allowed = (
        [c.strip().lower() for c in target_classes]
        if target_classes is not None
        else sorted(set(raw_cats.values()))
    )
    name_to_idx = {name: i for i, name in enumerate(allowed)}
    cat_map = {cid: name_to_idx[cname] for cid, cname in raw_cats.items() if cname in name_to_idx}

    img_meta = {int(im["id"]): im for im in coco.get("images", [])}
    lines_by_img: Dict[int, List[str]] = {img_id: [] for img_id in img_meta}
    box_count = 0

    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        cid = int(ann["category_id"])
        if cid not in cat_map:
            continue
        im = img_meta.get(int(ann["image_id"]))
        if im is None:
            continue
        iw = float(im.get("width", 640))
        ih = float(im.get("height", 512))
        x, y, w, h = ann["bbox"]
        if w <= 1.0 or h <= 1.0:
            continue
        cx = np.clip((x + w / 2.0) / iw, 0.0, 1.0)
        cy = np.clip((y + h / 2.0) / ih, 0.0, 1.0)
        nw = np.clip(w / iw, 0.0, 1.0)
        nh = np.clip(h / ih, 0.0, 1.0)
        lines_by_img[int(ann["image_id"])].append(
            f"{cat_map[cid]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
        )
        box_count += 1

    for img_id, im in img_meta.items():
        stem = Path(im["file_name"]).stem
        (out_dir / f"{stem}.txt").write_text("\n".join(lines_by_img[img_id]), encoding="utf-8")

    (out_dir.parent / "classes.txt").write_text("\n".join(allowed), encoding="utf-8")
    return {"images": len(img_meta), "boxes": box_count, "classes": len(allowed)}
```

---

## DOSYA: `src/termalhdr/models/hdr_layer.py`

```python
"""Differentiable 14/16-bit -> Pseudo-RGB front-end layer for HDR-IRNet (SAYZEK Konu 47).

v3 Upgrades (data-driven from run_v2_30ep High-DR & Hotspot analysis):
  1. Robust per-frame quantile body normalization (default P1-P99) so extreme hot spots
     (headlights, exhausts, sun glare) never compress the thermal contrast of the scene body.
  2. Dedicated differentiable highlight-tail log branch (>P99) + optional full-range log branch
     so high-temperature objects retain detail instead of flat-clipping.
  3. Hard-bounded learnable thresholds `b_c in [b_min, b_max]` (default `[0.05, 0.95]`) via
     sigmoid reparametrization + diversity spread regularizer, eliminating channel saturation.
  4. Lightweight scene-adaptive modulation MLP reading 4 frame-level radiometric statistics
     (`[dr_bits, robust_bits, hotspot_log, median_rel]`) to adapt `(b_c, k_c)` to bimodal
     narrow-DR vs wide-DR thermal scenes.
  5. Robust `[P0.5, P99.5]` output channel scaling so single outlier pixels never crush
     the final Pseudo-RGB contrast.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logit(p: torch.Tensor) -> torch.Tensor:
    p_safe = torch.clamp(p, 1e-4, 1.0 - 1e-4)
    return torch.log(p_safe / (1.0 - p_safe))


class _ConvGNAct(nn.Module):
    """3x3 Conv + GroupNorm + GELU block (batch-size & frozen-detector safe)."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while g > 1 and (out_ch % g) != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DSConvGNAct(nn.Module):
    """Depthwise-Separable 3x3 + 1x1 Conv + GroupNorm + GELU (MobileNet-style ultra-light block)."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while g > 1 and (out_ch % g) != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatialHDRUNet(nn.Module):
    """Lightweight 3-level spatial U-Net producing pixel-wise (band_attn, gain, offset).

    Zero-initialized output head guarantees Epoch-0 identity behavior (starts strictly as v4.2).
    Uses bilinear upsampling matched to skip spatial sizes so arbitrary crop dimensions work.
    v5.1 adds optional `downsample_factor` (e.g. 2 -> 256x320), `depthwise=True` (MobileNet DW+PW),
    and `use_amp=True` (FP16 Tensor Core execution) cutting compute by ~70x (<0.4 GFLOPs).
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        *,
        downsample_factor: int = 1,
        depthwise: bool = False,
        use_amp: bool = False,
    ) -> None:
        super().__init__()
        c = int(base_channels)
        self.in_channels = int(in_channels)
        self.downsample_factor = max(1, int(downsample_factor))
        self.depthwise = bool(depthwise)
        self.use_amp = bool(use_amp)

        blk = _DSConvGNAct if self.depthwise else _ConvGNAct
        self.enc1 = nn.Sequential(blk(in_channels, c), blk(c, c))
        self.enc2 = nn.Sequential(blk(c, 2 * c), blk(2 * c, 2 * c))
        self.enc3 = nn.Sequential(blk(2 * c, 4 * c), blk(4 * c, 4 * c))
        self.bottleneck = nn.Sequential(blk(4 * c, 4 * c), blk(4 * c, 4 * c))

        self.dec3 = blk(8 * c, 2 * c)
        self.dec2 = blk(4 * c, c)
        self.dec1 = blk(2 * c, c)

        # Output: [band_attn (C_in), local_gain (3), local_offset (3)]
        self.out_head = nn.Conv2d(c, self.in_channels + 6, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_hw = feats.shape[-2:]
        amp_on = self.use_amp and feats.is_cuda
        with torch.amp.autocast(device_type=feats.device.type, enabled=amp_on):
            x = feats
            if self.downsample_factor > 1:
                x = F.avg_pool2d(
                    x,
                    kernel_size=self.downsample_factor,
                    stride=self.downsample_factor,
                    ceil_mode=True,
                )
            s1 = self.enc1(x)
            s2 = self.enc2(F.avg_pool2d(s1, kernel_size=2, stride=2, ceil_mode=True))
            s3 = self.enc3(F.avg_pool2d(s2, kernel_size=2, stride=2, ceil_mode=True))
            b = self.bottleneck(F.avg_pool2d(s3, kernel_size=2, stride=2, ceil_mode=True))

            u3 = F.interpolate(b, size=s3.shape[-2:], mode="bilinear", align_corners=False)
            d3 = self.dec3(torch.cat([u3, s3], dim=1))
            u2 = F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.dec2(torch.cat([u2, s2], dim=1))
            u1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.dec1(torch.cat([u1, s1], dim=1))

            out = self.out_head(d1)
            if out.shape[-2:] != orig_hw:
                out = F.interpolate(out, size=orig_hw, mode="bilinear", align_corners=False)

        out = out.float()
        band_attn = out[:, : self.in_channels]
        local_gain = out[:, self.in_channels : self.in_channels + 3]
        local_offset = out[:, self.in_channels + 3 : self.in_channels + 6]
        return band_attn, local_gain, local_offset


class LearnableHDRLayer(nn.Module):
    """Trainable multi-band dynamic range compression layer for 14/16-bit thermal frames."""

    VALID_NORM_MODES = {"minmax", "log_minmax", "sensor_max", "quantile", "quantile_dual", "gamma_cdf"}
    VALID_BAND_MODES = {"sigmoid", "bandpass", "hybrid"}
    VALID_INIT_PROJ_MODES = {"spectral", "luma"}

    def __init__(
        self,
        num_bands: int = 8,
        norm_mode: str = "quantile_dual",
        max_dn: float = 16383.0,
        use_log_branch: bool = True,
        use_residual_skip: bool = True,
        init_slope: float = 8.0,
        q_low: float = 0.01,
        q_high: float = 0.99,
        b_min: float = 0.05,
        b_max: float = 0.95,
        use_scene_adaptive: bool = True,
        robust_output_stretch: bool = True,
        min_band_gap: float = 0.05,
        init_gamma: float = 0.50,
        gamma_bins: int = 128,
        use_dde: bool = False,
        init_detail_gain: float = 0.20,
        init_noise_floor_ratio: float = 0.04,
        band_mode: str = "sigmoid",
        use_spatial_unet: bool = False,
        spatial_unet_channels: int = 32,
        spatial_unet_downsample: int = 1,
        spatial_unet_depthwise: bool = False,
        spatial_unet_amp: bool = False,
        init_proj_mode: str = "spectral",
        proj_decorr_weight: float = 0.5,
        rgb_corr_weight: float = 8.0,
        use_plateau_floor: bool = False,
        init_span_floor: float = 700.0,
        pmf_plateau_max: float = 0.08,
        use_dr_gate: bool = False,
        init_dr_gate_tau: float = 700.0,
        init_dr_gate_alpha: float = 1.0,
        dr_gate_min_scale: float = 0.25,
    ) -> None:
        super().__init__()
        if norm_mode not in self.VALID_NORM_MODES:
            raise ValueError(f"Invalid norm_mode: {norm_mode}. Choose from {sorted(self.VALID_NORM_MODES)}")
        if band_mode not in self.VALID_BAND_MODES:
            raise ValueError(f"Invalid band_mode: {band_mode}. Choose from {sorted(self.VALID_BAND_MODES)}")
        if init_proj_mode not in self.VALID_INIT_PROJ_MODES:
            raise ValueError(
                f"Invalid init_proj_mode: {init_proj_mode}. Choose from {sorted(self.VALID_INIT_PROJ_MODES)}"
            )
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError(f"Invalid quantile bounds: q_low={q_low}, q_high={q_high}")
        if not (0.0 <= b_min < b_max <= 1.0):
            raise ValueError(f"Invalid threshold bounds: b_min={b_min}, b_max={b_max}")

        self.num_bands = num_bands
        self.norm_mode = norm_mode
        self.band_mode = band_mode
        self.max_dn = float(max_dn)
        self.use_log_branch = use_log_branch
        self.use_residual_skip = use_residual_skip
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.b_min = float(b_min)
        self.b_max = float(b_max)
        self.use_scene_adaptive = bool(use_scene_adaptive)
        self.robust_output_stretch = bool(robust_output_stretch)
        self.min_band_gap = float(min_band_gap)
        self.gamma_bins = int(gamma_bins)
        self.use_dde = bool(use_dde)
        self.use_highlight_tail = norm_mode in {"quantile_dual", "gamma_cdf"}
        self.use_spatial_unet = bool(use_spatial_unet)
        self.spatial_unet_channels = int(spatial_unet_channels)
        self.spatial_unet_downsample = max(1, int(spatial_unet_downsample))
        self.spatial_unet_depthwise = bool(spatial_unet_depthwise)
        self.spatial_unet_amp = bool(spatial_unet_amp)
        self.init_proj_mode = str(init_proj_mode)
        self.proj_decorr_weight = float(proj_decorr_weight)
        self.rgb_corr_weight = float(rgb_corr_weight)
        self.use_plateau_floor = bool(use_plateau_floor)
        self.pmf_plateau_max = float(pmf_plateau_max)
        self.use_dr_gate = bool(use_dr_gate)
        self.dr_gate_min_scale = float(dr_gate_min_scale)

        if self.use_plateau_floor:
            sf_u = max(0.01, min(0.99, (float(init_span_floor) - 100.0) / 1400.0))
            self.raw_span_floor = nn.Parameter(_logit(torch.tensor(sf_u, dtype=torch.float32)))
        else:
            self.raw_span_floor = None

        if self.use_dr_gate:
            tau_u = max(0.01, min(0.99, (float(init_dr_gate_tau) - 250.0) / 1250.0))
            alp_u = max(0.01, min(0.99, (float(init_dr_gate_alpha) - 0.4) / 2.1))
            self.raw_dr_gate_tau = nn.Parameter(_logit(torch.tensor(tau_u, dtype=torch.float32)))
            self.raw_dr_gate_alpha = nn.Parameter(_logit(torch.tensor(alp_u, dtype=torch.float32)))
        else:
            self.raw_dr_gate_tau = None
            self.raw_dr_gate_alpha = None

        if norm_mode == "gamma_cdf":
            g_u = (float(init_gamma) - 0.05) / 0.90
            self.raw_gamma = nn.Parameter(_logit(torch.tensor(g_u, dtype=torch.float32)))
        else:
            self.raw_gamma = None

        if self.use_dde:
            dg_u = float(init_detail_gain) / 0.60
            nf_u = (float(init_noise_floor_ratio) - 0.01) / 0.15
            self.raw_detail_gain = nn.Parameter(_logit(torch.tensor(dg_u, dtype=torch.float32)))
            self.raw_noise_floor = nn.Parameter(_logit(torch.tensor(nf_u, dtype=torch.float32)))
            self.dde_mix = nn.Parameter(torch.tensor([0.65, 0.35], dtype=torch.float32))
        else:
            self.raw_detail_gain = None
            self.raw_noise_floor = None
            self.dde_mix = None

        # Inverse softplus initialization so initial k_c ~= init_slope
        init_raw_k = math.log(math.exp(max(init_slope - 0.5, 0.1)) - 1.0)
        self.raw_k = nn.Parameter(torch.full((1, num_bands, 1, 1), init_raw_k, dtype=torch.float32))

        # Parameter name `b` is kept for API/test compatibility; stored in logit space and
        # mapped into [b_min, b_max] by `self.thresholds()` so channels cannot saturate.
        target_b = torch.linspace(b_min + 0.04, b_max - 0.04, steps=num_bands, dtype=torch.float32)
        u_init = (target_b - b_min) / max(b_max - b_min, 1e-6)
        self.b = nn.Parameter(_logit(u_init).view(1, num_bands, 1, 1))

        if self.use_scene_adaptive:
            self.scene_mlp = nn.Sequential(
                nn.Linear(4, 16),
                nn.GELU(),
                nn.Linear(16, 2 * num_bands),
            )
            # Near-zero init so training starts cleanly from base S-curves with step-1 gradients
            nn.init.normal_(self.scene_mlp[2].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.scene_mlp[2].bias)
        else:
            self.scene_mlp = None

        if use_residual_skip:
            self.local_contrast = nn.Sequential(
                nn.Conv2d(num_bands, num_bands, kernel_size=3, padding=1, groups=num_bands, bias=True),
                nn.GELU(),
            )
            nn.init.zeros_(self.local_contrast[0].weight)
            nn.init.zeros_(self.local_contrast[0].bias)
        else:
            self.local_contrast = None

        extra_channels = (1 if self.use_highlight_tail else 0) + (1 if use_log_branch else 0)
        in_proj_channels = num_bands + extra_channels
        self.proj = nn.Conv2d(in_proj_channels, 3, kernel_size=1, bias=True)
        init_res = 1.0 if self.init_proj_mode == "luma" else 0.15
        self.residual_weight = nn.Parameter(torch.tensor(init_res, dtype=torch.float32))
        self._last_rgb_corr_loss: Optional[torch.Tensor] = None
        self._last_spatial_stats: Dict[str, float] = {}
        if self.use_spatial_unet:
            self.spatial_unet: Optional[SpatialHDRUNet] = SpatialHDRUNet(
                in_channels=in_proj_channels,
                base_channels=self.spatial_unet_channels,
                downsample_factor=self.spatial_unet_downsample,
                depthwise=self.spatial_unet_depthwise,
                use_amp=self.spatial_unet_amp,
            )
        else:
            self.spatial_unet = None
        self._init_projection(in_proj_channels)

    def _init_projection(self, in_channels: int) -> None:
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()
            n_b = min(self.num_bands, in_channels)
            if self.init_proj_mode == "luma":
                # Balanced grayscale-compatible init for frozen 8-bit AGC detector proof runs
                if n_b > 0:
                    self.proj.weight[:, :n_b, 0, 0] = 0.20 / float(n_b)
                idx = n_b
                if self.use_highlight_tail and idx < in_channels:
                    self.proj.weight[:, idx, 0, 0] = 0.08
                    idx += 1
                if self.use_log_branch and idx < in_channels:
                    self.proj.weight[:, idx, 0, 0] = 0.05
                return

            # Spectral-ordered initialization: Cold bands -> B, Mid bands -> G, Hot bands -> R
            if n_b > 0:
                pos = torch.linspace(0.0, 1.0, steps=n_b, dtype=torch.float32)
                centers = (0.88, 0.50, 0.12)  # R=hot, G=mid, B=cold
                sigma = 0.16
                for rgb_ch, c in enumerate(centers):
                    w = torch.exp(-0.5 * ((pos - c) / sigma) ** 2)
                    w = 1.5 * w / torch.clamp(w.sum(), min=1e-6)
                    self.proj.weight[rgb_ch, :n_b, 0, 0] = w
            idx = n_b
            if self.use_highlight_tail and idx < in_channels:
                # >P99 hotspots glow bright red-orange
                self.proj.weight[0, idx, 0, 0] = 0.50
                self.proj.weight[1, idx, 0, 0] = 0.15
                self.proj.weight[2, idx, 0, 0] = 0.00
                idx += 1
            if self.use_log_branch and idx < in_channels:
                # Subtle global log context without washing out spectral hues
                self.proj.weight[:, idx, 0, 0] = 0.03

    def slopes(self) -> torch.Tensor:
        return F.softplus(self.raw_k) + 0.5

    def thresholds(self) -> torch.Tensor:
        """Bounded S-curve thresholds strictly inside [b_min, b_max]."""
        return self.b_min + (self.b_max - self.b_min) * torch.sigmoid(self.b)

    def gamma_value(self) -> Optional[torch.Tensor]:
        """Learnable gamma in [0.05, 0.95] for gamma_cdf mode."""
        if self.raw_gamma is None:
            return None
        return 0.05 + 0.90 * torch.sigmoid(self.raw_gamma)

    def detail_gain(self) -> Optional[torch.Tensor]:
        """Learnable 16-bit DDE detail gain in (0, 0.60)."""
        if self.raw_detail_gain is None:
            return None
        return 0.60 * torch.sigmoid(self.raw_detail_gain)

    def noise_floor_ratio(self) -> Optional[torch.Tensor]:
        """Learnable DDE noise-floor ratio relative to body_span in [0.01, 0.16]."""
        if self.raw_noise_floor is None:
            return None
        return 0.01 + 0.15 * torch.sigmoid(self.raw_noise_floor)

    def span_floor_value(self) -> Optional[torch.Tensor]:
        """Learnable v5.2 minimum DN span floor in [100, 1500] DN."""
        if self.raw_span_floor is None:
            return None
        return 100.0 + 1400.0 * torch.sigmoid(self.raw_span_floor)

    def dr_gate_tau_value(self) -> Optional[torch.Tensor]:
        """Learnable v5.2 DR-gate midpoint threshold in [250, 1500] DN."""
        if self.raw_dr_gate_tau is None:
            return None
        return 250.0 + 1250.0 * torch.sigmoid(self.raw_dr_gate_tau)

    def dr_gate_alpha_value(self) -> Optional[torch.Tensor]:
        """Learnable v5.2 DR-gate slope bounded in [0.4, 2.5] to prevent flickering."""
        if self.raw_dr_gate_alpha is None:
            return None
        return 0.4 + 2.1 * torch.sigmoid(self.raw_dr_gate_alpha)

    def _compute_dr_gate(self, body_span: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute smooth per-frame dynamic-range gate g_DR in (0, 1)."""
        if not self.use_dr_gate:
            return None
        tau = self.dr_gate_tau_value()
        alpha = self.dr_gate_alpha_value()
        assert tau is not None and alpha is not None
        return torch.sigmoid(alpha * (body_span - tau) / 250.0)

    def _gamma_cdf_normalize(self, x: torch.Tensor, x_min: torch.Tensor, full_span: torch.Tensor) -> torch.Tensor:
        """Differentiable per-frame gamma-CDF mapping to [0, 1] with optional v5.2 plateau floor."""
        if self.use_plateau_floor:
            sf = self.span_floor_value()
            assert sf is not None
            eff_span = torch.sqrt(full_span.pow(2) + sf.pow(2))
            x_mid = x_min + 0.5 * full_span
            x_lin = torch.clamp(0.5 + (x - x_mid) / eff_span, 0.0, 1.0)
        else:
            x_lin = torch.clamp((x - x_min) / full_span, 0.0, 1.0)
        g = self.gamma_value()
        assert g is not None
        nb = self.gamma_bins
        outs: List[torch.Tensor] = []
        for b_idx in range(x_lin.shape[0]):
            frame = x_lin[b_idx, 0]
            hist = torch.histc(frame.detach().float(), bins=nb, min=0.0, max=1.0)
            pmf = hist / torch.clamp(hist.sum(), min=1.0)
            if self.use_plateau_floor and self.pmf_plateau_max > 0.0:
                pmf = torch.clamp(pmf, max=self.pmf_plateau_max)
            p_gamma = torch.pow(pmf + 1e-4, g)
            p_gamma = p_gamma / torch.clamp(p_gamma.sum(), min=1e-8)
            cdf = torch.cat([p_gamma.new_zeros(1), torch.cumsum(p_gamma, dim=0)])
            cdf = torch.clamp(cdf / torch.clamp(cdf[-1], min=1e-8), 0.0, 1.0)
            scaled = frame * float(nb)
            idx0 = torch.clamp(scaled.long(), 0, nb - 1)
            frac = scaled - idx0.to(scaled.dtype)
            mapped = cdf[idx0] + frac * (cdf[idx0 + 1] - cdf[idx0])
            outs.append(mapped.unsqueeze(0).unsqueeze(0))
        return torch.cat(outs, dim=0)

    def _apply_learnable_dde(
        self,
        x: torch.Tensor,
        x_norm: torch.Tensor,
        body_span: torch.Tensor,
        g_dr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Differentiable multi-scale 16-bit local detail enhancement (DDE)."""
        blur_fine = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        blur_mid = F.avg_pool2d(F.avg_pool2d(x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_sq = F.avg_pool2d(F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(torch.clamp(local_sq - blur_mid * blur_mid, min=0.0) + 1e-6)
        nf_ratio = self.noise_floor_ratio()
        dg = self.detail_gain()
        assert nf_ratio is not None and dg is not None and self.dde_mix is not None
        if self.use_plateau_floor:
            sf = self.span_floor_value()
            assert sf is not None
            eff_body = torch.sqrt(body_span.pow(2) + sf.pow(2))
            floor = torch.clamp(eff_body * nf_ratio, min=4.0)
        else:
            floor = torch.clamp(body_span * nf_ratio, min=4.0)
        d_fine = torch.tanh(2.0 * (x - blur_fine) / (local_std + floor))
        d_mid = torch.tanh(1.5 * (blur_fine - blur_mid) / (local_std + floor))
        weights = F.softmax(self.dde_mix, dim=0)
        detail = weights[0] * d_fine + weights[1] * d_mid
        if g_dr is not None:
            mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
            dg_eff = dg * mod_scale
        else:
            dg_eff = dg
        return torch.clamp(x_norm + dg_eff * detail, 0.0, 1.0)

    def _compute_bands(self, x_norm: torch.Tensor, k_eff: torch.Tensor, b_eff: torch.Tensor) -> torch.Tensor:
        """Compute multi-band responses (cumulative sigmoid, non-saturating bandpass, or hybrid)."""
        if self.band_mode == "bandpass":
            return torch.exp(-0.5 * (0.35 * k_eff * (x_norm - b_eff)).pow(2))
        if self.band_mode == "hybrid":
            sig = torch.sigmoid(k_eff * (x_norm - b_eff))
            bp = torch.exp(-0.5 * (0.35 * k_eff * (x_norm - b_eff)).pow(2))
            # Alternate cumulative & bell-shaped bands to keep ordering without white saturation
            mask = (torch.arange(self.num_bands, device=x_norm.device) % 2 == 0).view(1, -1, 1, 1)
            return torch.where(mask, sig, bp)
        return torch.sigmoid(k_eff * (x_norm - b_eff))

    def _frame_stats(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Compute per-frame min, max, q_low, q_mid, q_high in FP32 with shapes [B, 1, 1, 1]."""
        flat = x.flatten(2)  # [B, 1, H*W]
        x_min = flat.amin(dim=-1).unsqueeze(-1).unsqueeze(-1)
        x_max = flat.amax(dim=-1).unsqueeze(-1).unsqueeze(-1)
        qs = torch.tensor([self.q_low, 0.5, self.q_high], device=x.device, dtype=x.dtype)
        # torch.quantile returns [3, B, 1]
        q_vals = torch.quantile(flat, qs, dim=-1)
        q_lo = q_vals[0].unsqueeze(-1).unsqueeze(-1)
        q_mid = q_vals[1].unsqueeze(-1).unsqueeze(-1)
        q_hi = q_vals[2].unsqueeze(-1).unsqueeze(-1)
        return x_min, x_max, q_lo, q_mid, q_hi

    def normalize(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Differentiable per-frame or sensor-range normalization to [0, 1]."""
        x = x_raw.float()
        if self.norm_mode == "sensor_max":
            return torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)

        if self.norm_mode == "gamma_cdf":
            x_min = x.amin(dim=(-2, -1), keepdim=True)
            x_max = x.amax(dim=(-2, -1), keepdim=True)
            full_span = torch.clamp(x_max - x_min, min=1e-6)
            return self._gamma_cdf_normalize(x, x_min, full_span)

        if self.norm_mode in {"quantile", "quantile_dual"}:
            _, _, q_lo, _, q_hi = self._frame_stats(x)
            body_span = torch.clamp(q_hi - q_lo, min=1.0)
            return torch.clamp((x - q_lo) / body_span, 0.0, 1.0)

        x_min = x.amin(dim=(-2, -1), keepdim=True)
        x_max = x.amax(dim=(-2, -1), keepdim=True)
        if self.norm_mode == "log_minmax":
            shifted = torch.clamp(x - x_min, min=0.0)
            span = torch.clamp(x_max - x_min, min=1e-6)
            return torch.log1p(shifted) / torch.log1p(span)

        span = torch.clamp(x_max - x_min, min=1e-6)
        return (x - x_min) / span

    def regularization_loss(self) -> torch.Tensor:
        """Soft diversity penalty for S-curve thresholds and 8->3 RGB projection channels."""
        b_sorted, _ = torch.sort(self.thresholds().view(-1))
        if b_sorted.numel() > 1:
            gaps = b_sorted[1:] - b_sorted[:-1]
            gap_loss = F.relu(self.min_band_gap - gaps).pow(2).sum()
        else:
            gap_loss = b_sorted.new_tensor(0.0)

        # Weight-space row decorrelation + output-space positive RGB pixel decorrelation
        w_proj = self.proj.weight.view(3, -1)
        w_norm = F.normalize(w_proj, p=2, dim=1, eps=1e-6)
        gram = w_norm @ w_norm.t()
        eye = torch.eye(3, device=gram.device, dtype=gram.dtype)
        decorr_loss = ((gram - eye) ** 2).sum() * 0.5

        rgb_corr_loss = self._last_rgb_corr_loss
        self._last_rgb_corr_loss = None
        loss = gap_loss
        if self.proj_decorr_weight > 0.0:
            loss = loss + self.proj_decorr_weight * decorr_loss
        if rgb_corr_loss is not None and self.rgb_corr_weight > 0.0:
            loss = loss + self.rgb_corr_weight * rgb_corr_loss
        return loss

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Transform raw 14/16-bit tensor [B, 1, H, W] -> pseudo-RGB [B, 3, H, W] in [0, 1]."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableHDRLayer expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        x_min, x_max, q_lo, q_mid, q_hi = self._frame_stats(x)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)
        g_dr = self._compute_dr_gate(body_span)

        if self.norm_mode == "sensor_max":
            x_norm = torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)
        elif self.norm_mode == "gamma_cdf":
            x_norm = self._gamma_cdf_normalize(x, x_min, full_span)
        elif self.norm_mode in {"quantile", "quantile_dual"}:
            x_norm = torch.clamp((x - q_lo) / body_span, 0.0, 1.0)
        elif self.norm_mode == "log_minmax":
            x_norm = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
        else:
            x_norm = (x - x_min) / full_span

        if self.use_dde:
            x_norm = self._apply_learnable_dde(x, x_norm, body_span, g_dr=g_dr)

        k_eff = self.slopes()      # [1, C, 1, 1]
        b_eff = self.thresholds()  # [1, C, 1, 1]

        if self.scene_mlp is not None:
            dr_bits_norm = torch.log2(torch.clamp(full_span, min=0.0) + 1.0) / 14.0
            robust_bits_norm = torch.log2(torch.clamp(body_span, min=0.0) + 1.0) / 14.0
            hotspot_ratio = torch.clamp((x_max - q_hi) / body_span, 0.0, 50.0)
            hotspot_log = torch.log1p(hotspot_ratio) / math.log1p(50.0)
            median_rel = torch.clamp((q_mid - q_lo) / body_span, 0.0, 1.0)
            stats_vec = torch.cat(
                [
                    dr_bits_norm.view(-1, 1),
                    robust_bits_norm.view(-1, 1),
                    hotspot_log.view(-1, 1),
                    median_rel.view(-1, 1),
                ],
                dim=1,
            )  # [B, 4]
            mod = self.scene_mlp(stats_vec)  # [B, 2*C]
            delta_b, delta_k = mod.chunk(2, dim=1)
            b_eff = torch.clamp(
                b_eff + 0.15 * torch.tanh(delta_b).unsqueeze(-1).unsqueeze(-1),
                0.02,
                0.98,
            )
            k_eff = k_eff * torch.exp(0.35 * torch.tanh(delta_k).unsqueeze(-1).unsqueeze(-1))

        bands = self._compute_bands(x_norm, k_eff, b_eff)

        if self.local_contrast is not None:
            bands = bands + 0.25 * self.local_contrast(bands)

        feat_list = [bands]
        if self.use_highlight_tail:
            # Smooth log detail above P99 so hot targets (headlights, engines) do not flat-clip
            hi_excess = F.relu(x - q_hi)
            hi_span = torch.clamp(x_max - q_hi, min=1.0)
            x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
            feat_list.append(x_hi_tail)

        if self.use_log_branch:
            x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
            feat_list.append(x_log)

        feats = torch.cat(feat_list, dim=1)
        res_scale = 0.85 if self.init_proj_mode == "luma" else 0.15
        res_w = res_scale * torch.tanh(self.residual_weight)
        if self.spatial_unet is not None:
            band_attn, local_gain, local_offset = self.spatial_unet(feats)
            mod_scale = (
                self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
                if g_dr is not None
                else 1.0
            )
            attn_mod = 1.0 + 0.5 * mod_scale * torch.tanh(band_attn)
            gain_mod = 1.0 + 0.5 * mod_scale * torch.tanh(local_gain)
            offset_mod = 0.3 * mod_scale * torch.tanh(local_offset)
            base_rgb = self.proj(feats * attn_mod) + res_w * x_norm.expand(-1, 3, -1, -1)
            raw_rgb = gain_mod * base_rgb + offset_mod
            with torch.no_grad():
                self._last_spatial_stats = {
                    "mean_abs_attn": round(float((attn_mod - 1.0).abs().mean().item()), 4),
                    "mean_abs_gain": round(float((gain_mod - 1.0).abs().mean().item()), 4),
                    "mean_abs_offset": round(float(offset_mod.abs().mean().item()), 4),
                }
        else:
            raw_rgb = self.proj(feats) + res_w * x_norm.expand(-1, 3, -1, -1)

        if self.robust_output_stretch:
            # Per-channel robust [P0.5, P99.5] stretch prevents single outlier pixels from
            # flattening the entire Pseudo-RGB channel
            flat_rgb = raw_rgb.flatten(2)  # [B, 3, H*W]
            q_out = torch.tensor([0.005, 0.995], device=raw_rgb.device, dtype=raw_rgb.dtype)
            out_bounds = torch.quantile(flat_rgb, q_out, dim=-1)  # [2, B, 3]
            c_min = out_bounds[0].unsqueeze(-1).unsqueeze(-1)
            c_max = out_bounds[1].unsqueeze(-1).unsqueeze(-1)
            c_span = c_max - c_min
            if self.use_plateau_floor:
                out_floor = 0.02 + (0.25 * (1.0 - g_dr) if g_dr is not None else 0.05)
                eff_c_span = torch.sqrt(c_span.pow(2) + out_floor.pow(2) if isinstance(out_floor, torch.Tensor) else c_span.pow(2) + out_floor * out_floor)
                c_mid = 0.5 * (c_min + c_max)
                z_rgb = torch.clamp(0.5 + (raw_rgb - c_mid) / torch.clamp(eff_c_span, min=1e-4), 0.0, 1.0)
            else:
                z_rgb = torch.clamp((raw_rgb - c_min) / torch.clamp(c_span, min=1e-4), 0.0, 1.0)
        else:
            c_min = raw_rgb.amin(dim=(-2, -1), keepdim=True)
            c_max = raw_rgb.amax(dim=(-2, -1), keepdim=True)
            z_rgb = (raw_rgb - c_min) / torch.clamp(c_max - c_min, min=1e-6)

        if self.training:
            # Penalize positive off-diagonal RGB pixel correlation (>0.35) so channels stay multi-hue;
            # weighted by g_dr in v5.2 so narrow-DR scenes never fight the DR gate.
            flat_z = z_rgb.flatten(2)  # [B, 3, H*W]
            centered = flat_z - flat_z.mean(dim=-1, keepdim=True)
            normed = F.normalize(centered, p=2, dim=-1, eps=1e-6)
            corr = torch.bmm(normed, normed.transpose(1, 2))  # [B, 3, 3]
            off_mask = 1.0 - torch.eye(3, device=corr.device, dtype=corr.dtype).unsqueeze(0)
            per_sample = F.relu(corr * off_mask - 0.35).pow(2).sum(dim=(1, 2)) * 0.5
            if g_dr is not None:
                per_sample = per_sample * g_dr.view(-1)
            self._last_rgb_corr_loss = per_sample.mean()
        else:
            self._last_rgb_corr_loss = None
        return z_rgb

    @torch.no_grad()
    def encode_luma(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Return intermediate 1-channel [B, 1, H, W] front-end luma after normalization + DDE."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        x = x_raw.float()
        x_min, x_max, q_lo, _, q_hi = self._frame_stats(x)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)
        if self.norm_mode == "sensor_max":
            x_norm = torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)
        elif self.norm_mode == "gamma_cdf":
            x_norm = self._gamma_cdf_normalize(x, x_min, full_span)
        elif self.norm_mode in {"quantile", "quantile_dual"}:
            x_norm = torch.clamp((x - q_lo) / body_span, 0.0, 1.0)
        elif self.norm_mode == "log_minmax":
            x_norm = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
        else:
            x_norm = (x - x_min) / full_span
        if self.use_dde:
            x_norm = self._apply_learnable_dde(x, x_norm, body_span)
        return x_norm

    @torch.no_grad()
    def forward_with_intermediates(self, x_raw: torch.Tensor) -> Dict[str, object]:
        """Run inference and capture every intermediate stage for interactive inspection."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableHDRLayer expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        x_min, x_max, q_lo, q_mid, q_hi = self._frame_stats(x)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)
        g_dr = self._compute_dr_gate(body_span)

        if self.norm_mode == "sensor_max":
            x_norm_pre_dde = torch.clamp(x / max(self.max_dn, 1.0), 0.0, 1.0)
        elif self.norm_mode == "gamma_cdf":
            x_norm_pre_dde = self._gamma_cdf_normalize(x, x_min, full_span)
        elif self.norm_mode in {"quantile", "quantile_dual"}:
            x_norm_pre_dde = torch.clamp((x - q_lo) / body_span, 0.0, 1.0)
        elif self.norm_mode == "log_minmax":
            x_norm_pre_dde = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
        else:
            x_norm_pre_dde = (x - x_min) / full_span

        x_norm_dde = (
            self._apply_learnable_dde(x, x_norm_pre_dde, body_span, g_dr=g_dr)
            if self.use_dde
            else x_norm_pre_dde
        )

        k_eff = self.slopes()
        b_eff = self.thresholds()
        if self.scene_mlp is not None:
            dr_bits_norm = torch.log2(torch.clamp(full_span, min=0.0) + 1.0) / 14.0
            robust_bits_norm = torch.log2(torch.clamp(body_span, min=0.0) + 1.0) / 14.0
            hotspot_ratio = torch.clamp((x_max - q_hi) / body_span, 0.0, 50.0)
            hotspot_log = torch.log1p(hotspot_ratio) / math.log1p(50.0)
            median_rel = torch.clamp((q_mid - q_lo) / body_span, 0.0, 1.0)
            stats_vec = torch.cat(
                [
                    dr_bits_norm.view(-1, 1),
                    robust_bits_norm.view(-1, 1),
                    hotspot_log.view(-1, 1),
                    median_rel.view(-1, 1),
                ],
                dim=1,
            )
            mod = self.scene_mlp(stats_vec)
            delta_b, delta_k = mod.chunk(2, dim=1)
            b_eff = torch.clamp(
                b_eff + 0.15 * torch.tanh(delta_b).unsqueeze(-1).unsqueeze(-1),
                0.02,
                0.98,
            )
            k_eff = k_eff * torch.exp(0.35 * torch.tanh(delta_k).unsqueeze(-1).unsqueeze(-1))

        bands = self._compute_bands(x_norm_dde, k_eff, b_eff)
        if self.local_contrast is not None:
            bands = bands + 0.25 * self.local_contrast(bands)

        feat_list = [bands]
        x_hi_tail = None
        if self.use_highlight_tail:
            hi_excess = F.relu(x - q_hi)
            hi_span = torch.clamp(x_max - q_hi, min=1.0)
            x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
            feat_list.append(x_hi_tail)

        x_log = None
        if self.use_log_branch:
            x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)
            feat_list.append(x_log)

        feats = torch.cat(feat_list, dim=1)
        res_scale = 0.85 if self.init_proj_mode == "luma" else 0.15
        res_w = res_scale * torch.tanh(self.residual_weight)

        attn_mod = None
        gain_mod = None
        offset_mod = None
        if self.spatial_unet is not None:
            band_attn, local_gain, local_offset = self.spatial_unet(feats)
            mod_scale = (
                self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
                if g_dr is not None
                else 1.0
            )
            attn_mod = 1.0 + 0.5 * mod_scale * torch.tanh(band_attn)
            gain_mod = 1.0 + 0.5 * mod_scale * torch.tanh(local_gain)
            offset_mod = 0.3 * mod_scale * torch.tanh(local_offset)
            base_rgb = self.proj(feats * attn_mod) + res_w * x_norm_dde.expand(-1, 3, -1, -1)
            raw_rgb = gain_mod * base_rgb + offset_mod
        else:
            base_rgb = self.proj(feats) + res_w * x_norm_dde.expand(-1, 3, -1, -1)
            raw_rgb = base_rgb

        if self.robust_output_stretch:
            flat_rgb = raw_rgb.flatten(2)
            q_out = torch.tensor([0.005, 0.995], device=raw_rgb.device, dtype=raw_rgb.dtype)
            out_bounds = torch.quantile(flat_rgb, q_out, dim=-1)
            c_min = out_bounds[0].unsqueeze(-1).unsqueeze(-1)
            c_max = out_bounds[1].unsqueeze(-1).unsqueeze(-1)
            c_span = c_max - c_min
            if self.use_plateau_floor:
                out_floor = 0.02 + (0.25 * (1.0 - g_dr) if g_dr is not None else 0.05)
                eff_c_span = torch.sqrt(c_span.pow(2) + out_floor.pow(2) if isinstance(out_floor, torch.Tensor) else c_span.pow(2) + out_floor * out_floor)
                c_mid = 0.5 * (c_min + c_max)
                z_rgb = torch.clamp(0.5 + (raw_rgb - c_mid) / torch.clamp(eff_c_span, min=1e-4), 0.0, 1.0)
            else:
                z_rgb = torch.clamp((raw_rgb - c_min) / torch.clamp(c_span, min=1e-4), 0.0, 1.0)
        else:
            c_min = raw_rgb.amin(dim=(-2, -1), keepdim=True)
            c_max = raw_rgb.amax(dim=(-2, -1), keepdim=True)
            z_rgb = (raw_rgb - c_min) / torch.clamp(c_max - c_min, min=1e-6)

        return {
            "raw": x,
            "x_norm_pre_dde": x_norm_pre_dde,
            "x_norm_dde": x_norm_dde,
            "bands": bands,
            "x_hi_tail": x_hi_tail,
            "x_log": x_log,
            "attn_mod": attn_mod,
            "gain_mod": gain_mod,
            "offset_mod": offset_mod,
            "base_rgb": base_rgb,
            "raw_rgb": raw_rgb,
            "z_rgb": z_rgb,
            "stats": {
                "x_min": float(x_min[0].item()),
                "x_max": float(x_max[0].item()),
                "q_lo": float(q_lo[0].item()),
                "q_mid": float(q_mid[0].item()),
                "q_hi": float(q_hi[0].item()),
                "gamma": float(self.gamma_value().item()) if self.gamma_value() is not None else None,
                "detail_gain": float(self.detail_gain().item()) if self.detail_gain() is not None else None,
                "noise_floor_ratio": (
                    float(self.noise_floor_ratio().item()) if self.noise_floor_ratio() is not None else None
                ),
                "residual_weight": float(res_w.item()),
                "b_eff": [round(float(v), 4) for v in b_eff[0, :, 0, 0].tolist()],
                "k_eff": [round(float(v), 2) for v in k_eff[0, :, 0, 0].tolist()],
                "mean_abs_attn": (
                    round(float((attn_mod - 1.0).abs().mean().item()), 4) if attn_mod is not None else 0.0
                ),
                "mean_abs_gain": (
                    round(float((gain_mod - 1.0).abs().mean().item()), 4) if gain_mod is not None else 0.0
                ),
                "mean_abs_offset": (
                    round(float(offset_mod.abs().mean().item()), 4) if offset_mod is not None else 0.0
                ),
            },
        }

    @torch.no_grad()
    def describe_parameters(self) -> Dict[str, List[float]]:
        info: Dict[str, List[float]] = {
            "slopes_k": [round(float(v), 4) for v in self.slopes().view(-1).cpu().tolist()],
            "thresholds_b": [round(float(v), 4) for v in self.thresholds().view(-1).cpu().tolist()],
            "residual_weight": [round(float(self.residual_weight.item()), 4)],
        }
        g = self.gamma_value()
        if g is not None:
            info["gamma"] = [round(float(g.item()), 4)]
        dg = self.detail_gain()
        if dg is not None:
            info["detail_gain"] = [round(float(dg.item()), 4)]
        nf = self.noise_floor_ratio()
        if nf is not None:
            info["noise_floor_ratio"] = [round(float(nf.item()), 4)]
        if self.dde_mix is not None:
            w = F.softmax(self.dde_mix, dim=0)
            info["dde_weights"] = [round(float(v), 4) for v in w.cpu().tolist()]
        if self.spatial_unet is not None:
            info["spatial_unet_params"] = [float(sum(p.numel() for p in self.spatial_unet.parameters()))]
            for k, v in self._last_spatial_stats.items():
                info[f"spatial_{k}"] = [v]
        sf = self.span_floor_value()
        if sf is not None:
            info["v52_span_floor_dn"] = [round(float(sf.item()), 1)]
        tau = self.dr_gate_tau_value()
        if tau is not None:
            info["v52_dr_gate_tau_dn"] = [round(float(tau.item()), 1)]
        alp = self.dr_gate_alpha_value()
        if alp is not None:
            info["v52_dr_gate_alpha"] = [round(float(alp.item()), 3)]
        return info


class LearnableYChromaHDR(nn.Module):
    """v6.0 Y-Chroma+: Pure-GPU Differentiable 16-bit -> Pseudo-RGB Frontend.

    Fuses the best components of v5.2.2 and Perceptual Y-Chroma:
      - 16-bit Plateau-Clipped gamma-CDF on robust [P0.5, P99.5] span
      - Multi-scale 16-bit DDE (3x3 + 5x5) with noise floor + DR-Gate
      - GPU 31x31 noise-gated local adaptive contrast (CLAHE-like) + DR-Gate
      - v5.2.2 highlight_tail (log P99+) injected cleanly into Luminance (Y)
      - Learnable bounded 6-anchor Soft-Ironbow 3D color curve (Cr, Cb)
        so all 3 RGB channels move harmoniously without splitting objects.
    ~30 learnable parameters (~8.5 ms on GTX 1660 Ti FP32; see LearnableYChromaHDRv61 for ~5.73 ms).
    """

    _SOFT_IRONBOW_ANCHORS = [
        [0.05, 0.04, 0.10],  # 0.00: deep charcoal
        [0.24, 0.11, 0.28],  # 0.20: muted plum
        [0.52, 0.22, 0.26],  # 0.40: warm burgundy
        [0.78, 0.42, 0.22],  # 0.60: soft copper
        [0.94, 0.72, 0.34],  # 0.80: golden amber
        [0.99, 0.96, 0.88],  # 1.00: bright ivory
    ]

    def __init__(
        self,
        *,
        gamma_bins: int = 128,
        init_gamma: float = 0.68,
        pmf_plateau_max: float = 0.05,
        init_span_floor: float = 500.0,
        init_dr_gate_tau: float = 750.0,
        init_dr_gate_alpha: float = 1.0,
        dr_gate_min_scale: float = 0.35,
        init_detail_gain: float = 0.15,
        init_noise_floor_ratio: float = 0.045,
        init_local_contrast_gain: float = 0.32,
        local_contrast_kernel: int = 31,
        init_highlight_gain: float = 0.08,
        init_chroma_narrow: float = 0.72,
        init_chroma_high: float = 0.95,
        palette_delta_max: float = 0.12,
        palette_reg_weight: float = 0.02,
        q_low: float = 0.01,
        q_high: float = 0.99,
        **_unused_kwargs,
    ) -> None:
        super().__init__()
        self.gamma_bins = int(gamma_bins)
        self.pmf_plateau_max = float(pmf_plateau_max)
        self.dr_gate_min_scale = float(dr_gate_min_scale)
        self.local_contrast_kernel = int(local_contrast_kernel)
        self.palette_delta_max = float(palette_delta_max)
        self.palette_reg_weight = float(palette_reg_weight)
        self.reg_loss_is_prescaled = True
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.spatial_unet = None  # Compatibility with HDRIRNetDetector.parameter_groups

        def _init_bounded(val: float, lo: float, hi: float) -> nn.Parameter:
            u = max(0.01, min(0.99, (float(val) - lo) / max(hi - lo, 1e-6)))
            return nn.Parameter(_logit(torch.tensor(u, dtype=torch.float32)))

        self.raw_gamma = _init_bounded(init_gamma, 0.15, 0.95)
        self.raw_span_floor = _init_bounded(init_span_floor, 100.0, 1500.0)
        self.raw_dr_gate_tau = _init_bounded(init_dr_gate_tau, 250.0, 1500.0)
        self.raw_dr_gate_alpha = _init_bounded(init_dr_gate_alpha, 0.4, 2.5)
        self.raw_detail_gain = _init_bounded(init_detail_gain, 0.0, 0.45)
        self.raw_noise_floor_ratio = _init_bounded(init_noise_floor_ratio, 0.01, 0.15)
        self.dde_mix = nn.Parameter(torch.tensor([0.2, 0.0], dtype=torch.float32))
        self.raw_local_contrast_gain = _init_bounded(init_local_contrast_gain, 0.0, 0.65)
        self.raw_highlight_gain = _init_bounded(init_highlight_gain, 0.0, 0.25)
        self.raw_chroma_narrow = _init_bounded(init_chroma_narrow, 0.35, 1.00)
        self.raw_chroma_high = _init_bounded(init_chroma_high, 0.50, 1.10)

        self.register_buffer(
            "base_palette",
            torch.tensor(self._SOFT_IRONBOW_ANCHORS, dtype=torch.float32),
        )
        self.palette_delta = nn.Parameter(torch.zeros((6, 3), dtype=torch.float32))

    def gamma_value(self) -> torch.Tensor:
        return 0.15 + 0.80 * torch.sigmoid(self.raw_gamma)

    def span_floor_value(self) -> torch.Tensor:
        return 100.0 + 1400.0 * torch.sigmoid(self.raw_span_floor)

    def dr_gate_tau_value(self) -> torch.Tensor:
        return 250.0 + 1250.0 * torch.sigmoid(self.raw_dr_gate_tau)

    def dr_gate_alpha_value(self) -> torch.Tensor:
        return 0.4 + 2.1 * torch.sigmoid(self.raw_dr_gate_alpha)

    def detail_gain_value(self) -> torch.Tensor:
        return 0.45 * torch.sigmoid(self.raw_detail_gain)

    def noise_floor_ratio_value(self) -> torch.Tensor:
        return 0.01 + 0.14 * torch.sigmoid(self.raw_noise_floor_ratio)

    def local_contrast_gain_value(self) -> torch.Tensor:
        return 0.65 * torch.sigmoid(self.raw_local_contrast_gain)

    def highlight_gain_value(self) -> torch.Tensor:
        return 0.25 * torch.sigmoid(self.raw_highlight_gain)

    def chroma_narrow_value(self) -> torch.Tensor:
        return 0.35 + 0.65 * torch.sigmoid(self.raw_chroma_narrow)

    def chroma_high_value(self) -> torch.Tensor:
        return 0.50 + 0.60 * torch.sigmoid(self.raw_chroma_high)

    def palette_anchors(self) -> torch.Tensor:
        return torch.clamp(
            self.base_palette + self.palette_delta_max * torch.tanh(self.palette_delta),
            0.0,
            1.0,
        )

    def _lookup_palette(self, t_01: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Differentiable piecewise-linear lookup for t_01 [B, H, W] -> [B, H, W, 3].

        Uses triangular hat basis weights + matmul instead of fancy indexing
        (`anchors[idx0]`) to avoid massive CUDA atomicAdd contention during backward.
        """
        n_anc = anchors.shape[0]
        scaled = torch.clamp(t_01, 0.0, 1.0) * float(n_anc - 1)
        knots = torch.arange(n_anc, device=t_01.device, dtype=scaled.dtype)
        weights = F.relu(1.0 - (scaled.unsqueeze(-1) - knots).abs())
        return torch.matmul(weights, anchors.to(dtype=scaled.dtype))

    @torch.no_grad()
    def eval_palette_curve(self, n_points: int = 200, device: Optional[torch.device] = None):
        """Return (x_np [N], active_rgb [3, N], base_rgb [3, N]) for diagnostics."""
        dev = device if device is not None else self.base_palette.device
        t = torch.linspace(0.0, 1.0, n_points, device=dev).view(1, 1, n_points)
        act = self._lookup_palette(t, self.palette_anchors().to(dev))[0, 0].t().cpu().numpy()
        base = self._lookup_palette(t, self.base_palette.to(dev))[0, 0].t().cpu().numpy()
        return t.view(-1).cpu().numpy(), act, base

    def regularization_loss(self) -> torch.Tensor:
        """Keep learned palette smooth and close to monotonic Soft-Ironbow."""
        reg = self.palette_delta.pow(2).mean()
        # Encourage monotonically increasing luminance across the 6 palette anchors
        anc = self.palette_anchors()
        luma = 0.299 * anc[:, 0] + 0.587 * anc[:, 1] + 0.114 * anc[:, 2]
        mono_pen = F.relu(0.05 - (luma[1:] - luma[:-1])).pow(2).sum()
        return self.palette_reg_weight * (reg + 5.0 * mono_pen)

    def _plateau_gamma_cdf(self, x: torch.Tensor, q005: torch.Tensor, q995: torch.Tensor) -> torch.Tensor:
        sf = self.span_floor_value()
        raw_span = torch.clamp(q995 - q005, min=1.0)
        eff_span = torch.sqrt(raw_span.pow(2) + (0.40 * sf).pow(2))
        x_mid = 0.5 * (q005 + q995)
        x_lin = torch.clamp(0.5 + (x - x_mid) / eff_span, 0.0, 1.0)

        g = self.gamma_value()
        nb = self.gamma_bins
        outs: List[torch.Tensor] = []
        for b_idx in range(x_lin.shape[0]):
            frame = x_lin[b_idx, 0]
            hist = torch.histc(frame.detach().float(), bins=nb, min=0.0, max=1.0)
            pmf = hist / torch.clamp(hist.sum(), min=1.0)
            if self.pmf_plateau_max > 0.0:
                pmf = torch.clamp(pmf, max=self.pmf_plateau_max)
            p_g = torch.pow(pmf + 1e-5, g)
            p_g = p_g / torch.clamp(p_g.sum(), min=1e-8)
            cdf = torch.cat([p_g.new_zeros(1), torch.cumsum(p_g, dim=0)])
            cdf = torch.clamp(cdf / torch.clamp(cdf[-1], min=1e-8), 0.0, 1.0)
            scaled = frame * float(nb)
            idx0 = torch.clamp(scaled.long(), 0, nb - 1)
            frac = scaled - idx0.to(scaled.dtype)
            mapped = cdf[idx0] + frac * (cdf[idx0 + 1] - cdf[idx0])
            outs.append(mapped.unsqueeze(0).unsqueeze(0))
        return torch.cat(outs, dim=0)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Transform raw 14/16-bit tensor [B, 1, H, W] -> pseudo-RGB [B, 3, H, W] in [0, 1]."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableYChromaHDR expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        flat = x.flatten(2)
        x_max = flat.amax(dim=-1).unsqueeze(-1).unsqueeze(-1)
        qs = torch.tensor([0.005, self.q_low, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(flat, qs, dim=-1)
        q005 = qv[0].unsqueeze(-1).unsqueeze(-1)
        q_lo = qv[1].unsqueeze(-1).unsqueeze(-1)
        q_hi = qv[2].unsqueeze(-1).unsqueeze(-1)
        q995 = qv[3].unsqueeze(-1).unsqueeze(-1)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)

        tau = self.dr_gate_tau_value()
        alpha = self.dr_gate_alpha_value()
        g_dr = torch.sigmoid(alpha * (body_span - tau) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr

        # 1) Plateau-clipped gamma-CDF base
        base_cdf = self._plateau_gamma_cdf(x, q005, q995)

        # 2) Multi-scale 16-bit DDE (3x3 + 5x5) with noise floor + DR-Gate
        blur_fine = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        blur_mid = F.avg_pool2d(F.avg_pool2d(x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_sq = F.avg_pool2d(F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(torch.clamp(local_sq - blur_mid * blur_mid, min=0.0) + 1e-6)
        sf = self.span_floor_value()
        eff_body = torch.sqrt(body_span.pow(2) + sf.pow(2))
        floor = torch.clamp(eff_body * self.noise_floor_ratio_value(), min=6.0)
        d_fine = torch.tanh(1.8 * (x - blur_fine) / (local_std + floor))
        d_mid = torch.tanh(1.4 * (blur_fine - blur_mid) / (local_std + floor))
        dde_w = F.softmax(self.dde_mix, dim=0)
        detail = dde_w[0] * d_fine + dde_w[1] * d_mid
        y_dde = (self.detail_gain_value() * mod_scale) * detail

        # 3) GPU 31x31 noise-gated local adaptive contrast (separable 1xK + Kx1 for fast CUDA backward)
        k_lc = self.local_contrast_kernel
        pad_lc = k_lc // 2
        loc_mean = F.avg_pool2d(
            F.avg_pool2d(base_cdf, kernel_size=(1, k_lc), stride=1, padding=(0, pad_lc)),
            kernel_size=(k_lc, 1),
            stride=1,
            padding=(pad_lc, 0),
        )
        loc_sq_c = F.avg_pool2d(
            F.avg_pool2d(base_cdf * base_cdf, kernel_size=(1, k_lc), stride=1, padding=(0, pad_lc)),
            kernel_size=(k_lc, 1),
            stride=1,
            padding=(pad_lc, 0),
        )
        loc_std_c = torch.sqrt(torch.clamp(loc_sq_c - loc_mean * loc_mean, min=0.0) + 1e-6)
        loc_delta = torch.tanh(2.5 * (base_cdf - loc_mean) / (loc_std_c + 0.08))
        y_local = (self.local_contrast_gain_value() * mod_scale) * loc_delta

        # 4) Highlight tail (log P99+) injected cleanly into Luminance Y
        hi_excess = F.relu(x - q_hi)
        hi_span = torch.clamp(x_max - q_hi, min=1.0)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
        hi_g = self.highlight_gain_value()

        y_raw = torch.clamp((1.0 - hi_g) * (base_cdf + y_local + y_dde) + hi_g * x_hi_tail, 0.0, 1.0)

        # Robust [P0.5, P99.5] stretch on Y (small 0.02 floor prevents constant-frame blowup)
        flat_y = y_raw.flatten(2)
        q_out = torch.tensor([0.005, 0.995], device=x.device, dtype=x.dtype)
        yb = torch.quantile(flat_y, q_out, dim=-1)
        y_lo = yb[0].unsqueeze(-1).unsqueeze(-1)
        y_hi = yb[1].unsqueeze(-1).unsqueeze(-1)
        y_span = torch.sqrt((y_hi - y_lo).pow(2) + 0.02 * 0.02)
        y_mid = 0.5 * (y_lo + y_hi)
        y_sharp = torch.clamp(0.5 + (y_raw - y_mid) / torch.clamp(y_span, min=1e-4), 0.0, 1.0)

        # 5) Smooth 3-Channel Chrominance from lightly smoothed 16-bit CDF + learnable palette
        t_smooth = F.avg_pool2d(base_cdf, kernel_size=3, stride=1, padding=1)[:, 0]  # [B, H, W]
        pal_rgb = self._lookup_palette(t_smooth, self.palette_anchors())  # [B, H, W, 3]
        y_p = 0.299 * pal_rgb[..., 0] + 0.587 * pal_rgb[..., 1] + 0.114 * pal_rgb[..., 2]
        chroma_scale = (
            self.chroma_narrow_value()
            + (self.chroma_high_value() - self.chroma_narrow_value()) * g_dr
        ).squeeze(1)  # [B, 1, 1]
        cr = (pal_rgb[..., 0] - y_p) * 0.713 * chroma_scale
        cb = (pal_rgb[..., 2] - y_p) * 0.564 * chroma_scale

        ys = y_sharp[:, 0]
        r = torch.clamp(ys + 1.403 * cr, 0.0, 1.0)
        g = torch.clamp(ys - 0.714 * cr - 0.344 * cb, 0.0, 1.0)
        b = torch.clamp(ys + 1.773 * cb, 0.0, 1.0)
        return torch.stack([r, g, b], dim=1)

    @torch.no_grad()
    def encode_luma(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Return 1-channel [B, 1, H, W] luminance Y after gamma-CDF, DDE, local contrast, and highlight tail."""
        inter = self.forward_with_intermediates(x_raw)
        return inter["x_norm_dde"]  # type: ignore[return-value]

    @torch.no_grad()
    def forward_with_intermediates(self, x_raw: torch.Tensor) -> Dict[str, object]:
        """Capture intermediate tensors in a Live-Studio-compatible schema without altering state_dict."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        x = x_raw.float()
        flat = x.flatten(2)
        x_min = flat.amin(dim=-1).unsqueeze(-1).unsqueeze(-1)
        x_max = flat.amax(dim=-1).unsqueeze(-1).unsqueeze(-1)
        qs = torch.tensor([0.005, self.q_low, 0.5, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(flat, qs, dim=-1)
        q005, q_lo, q_mid, q_hi, q995 = [qv[i].unsqueeze(-1).unsqueeze(-1) for i in range(5)]
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)

        g_dr = torch.sigmoid(self.dr_gate_alpha_value() * (body_span - self.dr_gate_tau_value()) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
        base_cdf = self._plateau_gamma_cdf(x, q005, q995)
        z_rgb = self.forward(x)
        y_luma = (0.299 * z_rgb[:, 0:1] + 0.587 * z_rgb[:, 1:2] + 0.114 * z_rgb[:, 2:3]).clamp(0.0, 1.0)
        hi_excess = F.relu(x - q_hi)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(torch.clamp(x_max - q_hi, min=1.0))
        x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)

        b_knots = torch.linspace(0.10, 0.90, steps=8, device=x.device, dtype=x.dtype).view(1, 8, 1, 1)
        pseudo_bands = torch.exp(-0.5 * ((base_cdf - b_knots) / 0.10).pow(2))
        return {
            "raw": x,
            "x_norm_pre_dde": base_cdf,
            "x_norm_dde": y_luma,
            "bands": pseudo_bands,
            "x_hi_tail": x_hi_tail,
            "x_log": x_log,
            "attn_mod": None,
            "gain_mod": None,
            "offset_mod": None,
            "base_rgb": z_rgb,
            "raw_rgb": z_rgb,
            "z_rgb": z_rgb,
            "stats": {
                "x_min": float(x_min[0].item()),
                "x_max": float(x_max[0].item()),
                "q_lo": float(q_lo[0].item()),
                "q_mid": float(q_mid[0].item()),
                "q_hi": float(q_hi[0].item()),
                "gamma": float(self.gamma_value().item()),
                "detail_gain": float(self.detail_gain_value().item()),
                "noise_floor_ratio": float(self.noise_floor_ratio_value().item()),
                "residual_weight": float(mod_scale[0].item()),
                "b_eff": [round(float(v), 4) for v in b_knots.view(-1).tolist()],
                "k_eff": [10.0] * 8,
                "mean_abs_attn": 0.0,
                "mean_abs_gain": 0.0,
                "mean_abs_offset": 0.0,
            },
        }

    @torch.no_grad()
    def describe_parameters(self) -> Dict[str, List[float]]:
        w = F.softmax(self.dde_mix, dim=0)
        return {
            "hdr_arch": [6.0],
            "gamma": [round(float(self.gamma_value().item()), 4)],
            "span_floor_dn": [round(float(self.span_floor_value().item()), 1)],
            "dr_gate_tau_dn": [round(float(self.dr_gate_tau_value().item()), 1)],
            "dr_gate_alpha": [round(float(self.dr_gate_alpha_value().item()), 3)],
            "detail_gain": [round(float(self.detail_gain_value().item()), 4)],
            "noise_floor_ratio": [round(float(self.noise_floor_ratio_value().item()), 4)],
            "dde_weights": [round(float(v), 4) for v in w.cpu().tolist()],
            "local_contrast_gain": [round(float(self.local_contrast_gain_value().item()), 4)],
            "highlight_gain": [round(float(self.highlight_gain_value().item()), 4)],
            "chroma_narrow": [round(float(self.chroma_narrow_value().item()), 4)],
            "chroma_high": [round(float(self.chroma_high_value().item()), 4)],
            "palette_max_delta": [round(float((self.palette_delta_max * torch.tanh(self.palette_delta)).abs().max().item()), 4)],
        }


class LearnableYChromaHDRv61(nn.Module):
    """v6.1 Y-Chroma+ (Bug-Fixed & Fast): Pure-GPU Differentiable 16-bit -> Pseudo-RGB Frontend.

    Fixes 4 verified bottlenecks from v6.0 audit:
      1. Removes dead 31x31 local_contrast_gain branch (converged to 0.0237 in v6.0).
      2. Removes destructive final [P0.5, P99.5] y_sharp re-stretch that undid span_floor_dn
         on narrow-DR frames and re-clipped >P99.5 hotspots; routes highlight_tail into
         both Luminance (Y) and Chrominance (Cr, Cb).
      3. Widens saturated parameter bounds (span_floor up to 2500 DN, detail_gain up to 0.65,
         dr_gate_tau in [150, 2500] DN) with calmer narrow-DR residual gating (min_scale=0.15).
      4. Vectorizes batched histogram/CDF (no Python batch loop / torch.histc) and uses
         4x4 strided subsampling for single-pass quantiles (~5.73 ms on GTX 1660 Ti at 512x640 FP32).
    29 learnable parameters; regularization_loss() is pre-scaled by palette_reg_weight.
    """

    _SOFT_IRONBOW_ANCHORS = LearnableYChromaHDR._SOFT_IRONBOW_ANCHORS

    def __init__(
        self,
        *,
        gamma_bins: int = 128,
        init_gamma: float = 0.60,
        pmf_plateau_max: float = 0.05,
        init_span_floor: float = 600.0,
        init_dr_gate_tau: float = 800.0,
        init_dr_gate_alpha: float = 1.0,
        dr_gate_min_scale: float = 0.15,
        init_detail_gain: float = 0.22,
        init_noise_floor_ratio: float = 0.045,
        init_highlight_gain: float = 0.10,
        init_chroma_narrow: float = 0.55,
        init_chroma_high: float = 0.95,
        palette_delta_max: float = 0.12,
        palette_reg_weight: float = 0.02,
        q_low: float = 0.01,
        q_high: float = 0.99,
        quantile_stride: int = 4,
        **_unused_kwargs,
    ) -> None:
        super().__init__()
        self.gamma_bins = int(gamma_bins)
        self.pmf_plateau_max = float(pmf_plateau_max)
        self.dr_gate_min_scale = float(dr_gate_min_scale)
        self.palette_delta_max = float(palette_delta_max)
        self.palette_reg_weight = float(palette_reg_weight)
        self.reg_loss_is_prescaled = True
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.quantile_stride = max(1, int(quantile_stride))
        self.spatial_unet = None  # Compatibility with HDRIRNetDetector.parameter_groups

        def _init_bounded(val: float, lo: float, hi: float) -> nn.Parameter:
            u = max(0.01, min(0.99, (float(val) - lo) / max(hi - lo, 1e-6)))
            return nn.Parameter(_logit(torch.tensor(u, dtype=torch.float32)))

        self.raw_gamma = _init_bounded(init_gamma, 0.15, 0.95)
        self.raw_span_floor = _init_bounded(init_span_floor, 100.0, 2500.0)
        self.raw_dr_gate_tau = _init_bounded(init_dr_gate_tau, 150.0, 2500.0)
        self.raw_dr_gate_alpha = _init_bounded(init_dr_gate_alpha, 0.4, 2.5)
        self.raw_detail_gain = _init_bounded(init_detail_gain, 0.0, 0.65)
        self.raw_noise_floor_ratio = _init_bounded(init_noise_floor_ratio, 0.01, 0.15)
        self.dde_mix = nn.Parameter(torch.tensor([0.2, 0.0], dtype=torch.float32))
        self.raw_highlight_gain = _init_bounded(init_highlight_gain, 0.0, 0.30)
        self.raw_chroma_narrow = _init_bounded(init_chroma_narrow, 0.25, 1.00)
        self.raw_chroma_high = _init_bounded(init_chroma_high, 0.45, 1.15)

        self.register_buffer(
            "base_palette",
            torch.tensor(self._SOFT_IRONBOW_ANCHORS, dtype=torch.float32),
        )
        self.palette_delta = nn.Parameter(torch.zeros((6, 3), dtype=torch.float32))

    def gamma_value(self) -> torch.Tensor:
        return 0.15 + 0.80 * torch.sigmoid(self.raw_gamma)

    def span_floor_value(self) -> torch.Tensor:
        return 100.0 + 2400.0 * torch.sigmoid(self.raw_span_floor)

    def dr_gate_tau_value(self) -> torch.Tensor:
        return 150.0 + 2350.0 * torch.sigmoid(self.raw_dr_gate_tau)

    def dr_gate_alpha_value(self) -> torch.Tensor:
        return 0.4 + 2.1 * torch.sigmoid(self.raw_dr_gate_alpha)

    def detail_gain_value(self) -> torch.Tensor:
        return 0.65 * torch.sigmoid(self.raw_detail_gain)

    def noise_floor_ratio_value(self) -> torch.Tensor:
        return 0.01 + 0.14 * torch.sigmoid(self.raw_noise_floor_ratio)

    def highlight_gain_value(self) -> torch.Tensor:
        return 0.30 * torch.sigmoid(self.raw_highlight_gain)

    def chroma_narrow_value(self) -> torch.Tensor:
        return 0.25 + 0.75 * torch.sigmoid(self.raw_chroma_narrow)

    def chroma_high_value(self) -> torch.Tensor:
        return 0.45 + 0.70 * torch.sigmoid(self.raw_chroma_high)

    def palette_anchors(self) -> torch.Tensor:
        return torch.clamp(
            self.base_palette + self.palette_delta_max * torch.tanh(self.palette_delta),
            0.0,
            1.0,
        )

    def _lookup_palette(self, t_01: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        n_anc = anchors.shape[0]
        scaled = torch.clamp(t_01, 0.0, 1.0) * float(n_anc - 1)
        knots = torch.arange(n_anc, device=t_01.device, dtype=scaled.dtype)
        weights = F.relu(1.0 - (scaled.unsqueeze(-1) - knots).abs())
        return torch.matmul(weights, anchors.to(dtype=scaled.dtype))

    @torch.no_grad()
    def eval_palette_curve(self, n_points: int = 200, device: Optional[torch.device] = None):
        dev = device if device is not None else self.base_palette.device
        t = torch.linspace(0.0, 1.0, n_points, device=dev).view(1, 1, n_points)
        act = self._lookup_palette(t, self.palette_anchors().to(dev))[0, 0].t().cpu().numpy()
        base = self._lookup_palette(t, self.base_palette.to(dev))[0, 0].t().cpu().numpy()
        return t.view(-1).cpu().numpy(), act, base

    def regularization_loss(self) -> torch.Tensor:
        reg = self.palette_delta.pow(2).mean()
        anc = self.palette_anchors()
        luma = 0.299 * anc[:, 0] + 0.587 * anc[:, 1] + 0.114 * anc[:, 2]
        mono_pen = F.relu(0.05 - (luma[1:] - luma[:-1])).pow(2).sum()
        return self.palette_reg_weight * (reg + 5.0 * mono_pen)

    def _plateau_gamma_cdf_batched(
        self, x: torch.Tensor, q005: torch.Tensor, q995: torch.Tensor, mix_weight: torch.Tensor
    ) -> torch.Tensor:
        bsz, _, h, w = x.shape
        sf = self.span_floor_value()
        raw_span = torch.clamp(q995 - q005, min=1.0)
        eff_span = torch.sqrt(raw_span.pow(2) + (0.40 * sf).pow(2))
        x_mid = 0.5 * (q005 + q995)
        x_lin = torch.clamp(0.5 + (x - x_mid) / eff_span, 0.0, 1.0)

        g = self.gamma_value()
        nb = self.gamma_bins
        flat_lin = x_lin.flatten(1)  # [B, H*W]
        bin_idx = torch.clamp((flat_lin.detach() * float(nb)).long(), 0, nb - 1)
        hist = torch.zeros((bsz, nb), device=x.device, dtype=torch.float32)
        hist.scatter_add_(1, bin_idx, torch.ones_like(bin_idx, dtype=torch.float32))

        pmf = hist / torch.clamp(hist.sum(dim=1, keepdim=True), min=1.0)
        if self.pmf_plateau_max > 0.0:
            pmf = torch.clamp(pmf, max=self.pmf_plateau_max)
        p_g = torch.pow(pmf + 1e-5, g)
        p_g = p_g / torch.clamp(p_g.sum(dim=1, keepdim=True), min=1e-8)
        cdf = torch.cat([p_g.new_zeros((bsz, 1)), torch.cumsum(p_g, dim=1)], dim=1)
        cdf = torch.clamp(cdf / torch.clamp(cdf[:, -1:], min=1e-8), 0.0, 1.0)  # [B, nb+1]

        scaled = flat_lin * float(nb)
        idx0 = torch.clamp(scaled.long(), 0, nb - 1)
        frac = scaled - idx0.to(scaled.dtype)
        c0 = torch.gather(cdf, 1, idx0)
        c1 = torch.gather(cdf, 1, idx0 + 1)
        cdf_mapped = (c0 + frac * (c1 - c0)).view(bsz, 1, h, w)
        # Identity-preserving DR-gated blend: calm span_floor linear on narrow DR, full gamma-CDF on high DR
        return (1.0 - mix_weight) * x_lin + mix_weight * cdf_mapped

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Transform raw 14/16-bit tensor [B, 1, H, W] -> pseudo-RGB [B, 3, H, W] in [0, 1]."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        if x_raw.shape[1] != 1:
            raise ValueError(f"LearnableYChromaHDRv61 expects 1 input channel, got {x_raw.shape}")

        x = x_raw.float()
        x_max = x.amax(dim=(-2, -1), keepdim=True)
        s = self.quantile_stride
        x_sub = x[:, :, ::s, ::s] if (s > 1 and x.shape[-2] >= s * 4 and x.shape[-1] >= s * 4) else x
        flat_sub = x_sub.flatten(2)
        qs = torch.tensor([0.005, self.q_low, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(flat_sub, qs, dim=-1)
        q005 = qv[0].unsqueeze(-1).unsqueeze(-1)
        q_lo = qv[1].unsqueeze(-1).unsqueeze(-1)
        q_hi = qv[2].unsqueeze(-1).unsqueeze(-1)
        q995 = qv[3].unsqueeze(-1).unsqueeze(-1)
        body_span = torch.clamp(q_hi - q_lo, min=1.0)

        tau = self.dr_gate_tau_value()
        alpha = self.dr_gate_alpha_value()
        g_dr = torch.sigmoid(alpha * (body_span - tau) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr

        # 1) Vectorized Plateau-clipped gamma-CDF base (DR-gated residual blend preserves calm narrow DR)
        base_cdf = self._plateau_gamma_cdf_batched(x, q005, q995, mod_scale)

        # 2) Multi-scale 16-bit DDE (3x3 + 5x5) with noise floor + DR-Gate
        blur_fine = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        blur_mid = F.avg_pool2d(F.avg_pool2d(x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_sq = F.avg_pool2d(F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(torch.clamp(local_sq - blur_mid * blur_mid, min=0.0) + 1e-6)
        sf = self.span_floor_value()
        eff_body = torch.sqrt(body_span.pow(2) + sf.pow(2))
        floor = torch.clamp(eff_body * self.noise_floor_ratio_value(), min=6.0)
        d_fine = torch.tanh(1.8 * (x - blur_fine) / (local_std + floor))
        d_mid = torch.tanh(1.4 * (blur_fine - blur_mid) / (local_std + floor))
        dde_w = F.softmax(self.dde_mix, dim=0)
        detail = dde_w[0] * d_fine + dde_w[1] * d_mid
        y_dde = (self.detail_gain_value() * mod_scale) * detail

        # 3) Highlight tail (log P99+) injected cleanly into BOTH Luminance Y and Chrominance source
        hi_excess = F.relu(x - q_hi)
        hi_span = torch.clamp(x_max - q_hi, min=1.0)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(hi_span)
        hi_g = self.highlight_gain_value()

        y_final = torch.clamp((1.0 - hi_g) * (base_cdf + y_dde) + hi_g * x_hi_tail, 0.0, 1.0)

        # 4) Smooth 3-Channel Chrominance fed by base_cdf + highlight_tail (hotspots keep chromatic cue)
        t_src = torch.clamp((1.0 - hi_g) * base_cdf + hi_g * x_hi_tail, 0.0, 1.0)
        t_smooth = F.avg_pool2d(t_src, kernel_size=3, stride=1, padding=1)[:, 0]  # [B, H, W]
        pal_rgb = self._lookup_palette(t_smooth, self.palette_anchors())  # [B, H, W, 3]
        y_p = 0.299 * pal_rgb[..., 0] + 0.587 * pal_rgb[..., 1] + 0.114 * pal_rgb[..., 2]
        chroma_scale = (
            self.chroma_narrow_value()
            + (self.chroma_high_value() - self.chroma_narrow_value()) * g_dr
        ).squeeze(1)  # [B, 1, 1]
        cr = (pal_rgb[..., 0] - y_p) * 0.713 * chroma_scale
        cb = (pal_rgb[..., 2] - y_p) * 0.564 * chroma_scale

        ys = y_final[:, 0]
        r = torch.clamp(ys + 1.403 * cr, 0.0, 1.0)
        g = torch.clamp(ys - 0.714 * cr - 0.344 * cb, 0.0, 1.0)
        b = torch.clamp(ys + 1.773 * cb, 0.0, 1.0)
        return torch.stack([r, g, b], dim=1)

    @torch.no_grad()
    def encode_luma(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Return 1-channel [B, 1, H, W] luminance Y after DR-gated gamma-CDF, DDE, and highlight tail."""
        inter = self.forward_with_intermediates(x_raw)
        return inter["x_norm_dde"]  # type: ignore[return-value]

    @torch.no_grad()
    def forward_with_intermediates(self, x_raw: torch.Tensor) -> Dict[str, object]:
        """Capture v6.1 intermediate stages in a Live-Studio-compatible schema without altering state_dict."""
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(1)
        x = x_raw.float()
        x_min = x.amin(dim=(-2, -1), keepdim=True)
        x_max = x.amax(dim=(-2, -1), keepdim=True)
        s = self.quantile_stride
        x_sub = x[:, :, ::s, ::s] if (s > 1 and x.shape[-2] >= s * 4 and x.shape[-1] >= s * 4) else x
        qs = torch.tensor([0.005, self.q_low, 0.5, self.q_high, 0.995], device=x.device, dtype=x.dtype)
        qv = torch.quantile(x_sub.flatten(2), qs, dim=-1)
        q005, q_lo, q_mid, q_hi, q995 = [qv[i].unsqueeze(-1).unsqueeze(-1) for i in range(5)]
        body_span = torch.clamp(q_hi - q_lo, min=1.0)
        full_span = torch.clamp(x_max - x_min, min=1e-6)

        g_dr = torch.sigmoid(self.dr_gate_alpha_value() * (body_span - self.dr_gate_tau_value()) / 250.0)
        mod_scale = self.dr_gate_min_scale + (1.0 - self.dr_gate_min_scale) * g_dr
        base_cdf = self._plateau_gamma_cdf_batched(x, q005, q995, mod_scale)
        z_rgb = self.forward(x)
        y_luma = (0.299 * z_rgb[:, 0:1] + 0.587 * z_rgb[:, 1:2] + 0.114 * z_rgb[:, 2:3]).clamp(0.0, 1.0)
        hi_excess = F.relu(x - q_hi)
        x_hi_tail = torch.log1p(hi_excess) / torch.log1p(torch.clamp(x_max - q_hi, min=1.0))
        x_log = torch.log1p(torch.clamp(x - x_min, min=0.0)) / torch.log1p(full_span)

        b_knots = torch.linspace(0.10, 0.90, steps=8, device=x.device, dtype=x.dtype).view(1, 8, 1, 1)
        pseudo_bands = torch.exp(-0.5 * ((base_cdf - b_knots) / 0.10).pow(2))
        return {
            "raw": x,
            "x_norm_pre_dde": base_cdf,
            "x_norm_dde": y_luma,
            "bands": pseudo_bands,
            "x_hi_tail": x_hi_tail,
            "x_log": x_log,
            "attn_mod": None,
            "gain_mod": None,
            "offset_mod": None,
            "base_rgb": z_rgb,
            "raw_rgb": z_rgb,
            "z_rgb": z_rgb,
            "stats": {
                "x_min": float(x_min[0].item()),
                "x_max": float(x_max[0].item()),
                "q_lo": float(q_lo[0].item()),
                "q_mid": float(q_mid[0].item()),
                "q_hi": float(q_hi[0].item()),
                "gamma": float(self.gamma_value().item()),
                "detail_gain": float(self.detail_gain_value().item()),
                "noise_floor_ratio": float(self.noise_floor_ratio_value().item()),
                "residual_weight": float(mod_scale[0].item()),
                "b_eff": [round(float(v), 4) for v in b_knots.view(-1).tolist()],
                "k_eff": [10.0] * 8,
                "mean_abs_attn": 0.0,
                "mean_abs_gain": 0.0,
                "mean_abs_offset": 0.0,
            },
        }

    @torch.no_grad()
    def describe_parameters(self) -> Dict[str, List[float]]:
        w = F.softmax(self.dde_mix, dim=0)
        return {
            "hdr_arch": [6.1],
            "gamma": [round(float(self.gamma_value().item()), 4)],
            "span_floor_dn": [round(float(self.span_floor_value().item()), 1)],
            "dr_gate_tau_dn": [round(float(self.dr_gate_tau_value().item()), 1)],
            "dr_gate_alpha": [round(float(self.dr_gate_alpha_value().item()), 3)],
            "detail_gain": [round(float(self.detail_gain_value().item()), 4)],
            "noise_floor_ratio": [round(float(self.noise_floor_ratio_value().item()), 4)],
            "dde_weights": [round(float(v), 4) for v in w.cpu().tolist()],
            "highlight_gain": [round(float(self.highlight_gain_value().item()), 4)],
            "chroma_narrow": [round(float(self.chroma_narrow_value().item()), 4)],
            "chroma_high": [round(float(self.chroma_high_value().item()), 4)],
            "palette_max_delta": [round(float((self.palette_delta_max * torch.tanh(self.palette_delta)).abs().max().item()), 4)],
        }


def build_hdr_layer(hdr_kwargs: Optional[dict] = None) -> nn.Module:
    """Factory that builds LearnableHDRLayer (v4/v5), LearnableYChromaHDR (v6.0), or LearnableYChromaHDRv61 (v6.1)."""
    kw = dict(hdr_kwargs or {})
    arch = str(kw.pop("hdr_arch", "bandpass_v5")).strip().lower()
    if arch in {"y_chroma_v61", "ychroma_v61", "v61", "v6.1"}:
        return LearnableYChromaHDRv61(**kw)
    if arch in {"y_chroma_v6", "ychroma_v6", "v6"}:
        return LearnableYChromaHDR(**kw)
    return LearnableHDRLayer(**kw)
```

---

## DOSYA: `src/termalhdr/models/detector.py`

```python
"""8-bit Baseline vs HDR-IRNet detector wrappers built on torchvision."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.fcos import FCOSClassificationHead

from .hdr_layer import LearnableHDRLayer, build_hdr_layer


class UltralyticsYOLODetector(nn.Module):
    """Torchvision-compatible wrapper around an Ultralytics YOLO DetectionModel."""

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        *,
        pretrained_backbone: bool = True,
        freeze_backbone: bool = False,
        conf_thres: float = 0.01,
        iou_thres: float = 0.65,
        max_det: int = 300,
    ) -> None:
        super().__init__()
        try:
            from ultralytics import YOLO
            from ultralytics.nn.tasks import DetectionModel
            from ultralytics.utils.loss import v8DetectionLoss
        except ImportError as exc:
            raise ImportError(
                "YOLO backbone requires 'ultralytics'. Install with: pip install ultralytics"
            ) from exc

        self.model_name = model_name
        self.num_classes = int(num_classes)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)

        cfg_name = model_name if model_name.endswith(".yaml") else f"{model_name}.yaml"
        pt_name = model_name if model_name.endswith(".pt") else f"{model_name}.pt"

        yolo_model = DetectionModel(cfg=cfg_name, ch=3, nc=self.num_classes, verbose=False)
        if pretrained_backbone:
            pretrained_yolo = YOLO(pt_name)
            yolo_model.load(pretrained_yolo.model)

        if not hasattr(yolo_model, "args") or yolo_model.args is None or not hasattr(yolo_model.args, "box"):
            yolo_model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)

        if freeze_backbone:
            # Freeze first 10 modules (CSPDarknet backbone) while keeping neck+head trainable
            for idx, m in enumerate(yolo_model.model):
                if idx < 10:
                    for p in m.parameters():
                        p.requires_grad = False

        self.yolo_model = yolo_model
        self._v8_loss_cls = v8DetectionLoss
        self.criterion = v8DetectionLoss(self.yolo_model)
        self._criterion_device = next(self.yolo_model.parameters()).device

    @staticmethod
    def _pad_batch(images: List[torch.Tensor]) -> Tuple[torch.Tensor, int, int, List[Tuple[int, int]]]:
        orig_sizes = [(int(im.shape[-2]), int(im.shape[-1])) for im in images]
        max_h = max(h for h, _ in orig_sizes)
        max_w = max(w for _, w in orig_sizes)
        pad_h = ((max_h + 31) // 32) * 32
        pad_w = ((max_w + 31) // 32) * 32

        padded = []
        for im in images:
            h, w = int(im.shape[-2]), int(im.shape[-1])
            if h != pad_h or w != pad_w:
                im = F.pad(im, (0, pad_w - w, 0, pad_h - h), value=0.0)
            padded.append(im)
        return torch.stack(padded, dim=0), pad_h, pad_w, orig_sizes

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        batch_img, pad_h, pad_w, orig_sizes = self._pad_batch(images)
        device = batch_img.device
        bsz = batch_img.shape[0]

        if self.training and targets is not None:
            batch_idx_list = []
            cls_list = []
            bboxes_list = []
            for img_i, tgt in enumerate(targets):
                boxes = tgt["boxes"]
                labels = tgt["labels"]
                if boxes.numel() == 0:
                    continue
                cx = (boxes[:, 0] + boxes[:, 2]) * 0.5 / float(pad_w)
                cy = (boxes[:, 1] + boxes[:, 3]) * 0.5 / float(pad_h)
                bw = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-3) / float(pad_w)
                bh = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-3) / float(pad_h)
                norm_xywh = torch.stack([cx, cy, bw, bh], dim=1).clamp(0.0, 1.0)

                batch_idx_list.append(torch.full((boxes.shape[0],), img_i, device=device, dtype=torch.float32))
                cls_list.append((labels - 1).clamp(min=0, max=self.num_classes - 1).float().view(-1, 1))
                bboxes_list.append(norm_xywh.float())

            if batch_idx_list:
                batch_dict = {
                    "img": batch_img,
                    "batch_idx": torch.cat(batch_idx_list, dim=0),
                    "cls": torch.cat(cls_list, dim=0),
                    "bboxes": torch.cat(bboxes_list, dim=0),
                }
            else:
                batch_dict = {
                    "img": batch_img,
                    "batch_idx": torch.zeros((0,), device=device, dtype=torch.float32),
                    "cls": torch.zeros((0, 1), device=device, dtype=torch.float32),
                    "bboxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                }

            def _to_fp32(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.float()
                if isinstance(obj, dict):
                    return {k: _to_fp32(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return type(obj)(_to_fp32(v) for v in obj)
                return obj

            # v8DetectionLoss is not an nn.Module: rebuild it on the model's current device
            if self._criterion_device != device:
                self.criterion = self._v8_loss_cls(self.yolo_model)
                self._criterion_device = device

            preds = self.yolo_model(batch_img)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                preds_fp32 = _to_fp32(preds)
                total_loss, _ = self.criterion(preds_fp32, batch_dict)
            return {"yolo_loss": total_loss.sum() / float(max(bsz, 1))}

        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:
            from ultralytics.utils.ops import non_max_suppression

        raw_preds = self.yolo_model(batch_img)
        pred_tensor = raw_preds[0] if isinstance(raw_preds, (list, tuple)) else raw_preds
        if isinstance(pred_tensor, dict):
            pred_tensor = next(
                v for v in pred_tensor.values() if isinstance(v, torch.Tensor)
            )
        dets = non_max_suppression(
            pred_tensor.float(),
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            max_det=self.max_det,
        )
        outputs: List[Dict[str, torch.Tensor]] = []
        for det, (orig_h, orig_w) in zip(dets, orig_sizes):
            if det is None or len(det) == 0:
                outputs.append(
                    {
                        "boxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                        "scores": torch.zeros((0,), device=device, dtype=torch.float32),
                        "labels": torch.zeros((0,), device=device, dtype=torch.int64),
                    }
                )
                continue
            boxes = det[:, :4].clone()
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0.0, float(orig_w))
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0.0, float(orig_h))
            outputs.append(
                {
                    "boxes": boxes,
                    "scores": det[:, 4].float(),
                    "labels": det[:, 5].long() + 1,
                }
            )
        return outputs


def build_torchvision_detector(
    backbone_name: str,
    num_classes: int,
    *,
    pretrained_backbone: bool = True,
    freeze_backbone: bool = False,
    trainable_backbone_layers: int = 5,
    min_size: int = 640,
    max_size: int = 800,
) -> nn.Module:
    """Build a torchvision object detector configured for FLIR thermal resolution."""
    total_classes = num_classes + 1  # +1 for background class 0
    weights_backbone = "DEFAULT" if pretrained_backbone else None

    if backbone_name == "fasterrcnn_mobilenet_v3_large_fpn":
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=weights_backbone,
            trainable_backbone_layers=0 if freeze_backbone else trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, total_classes)

    elif backbone_name == "fasterrcnn_resnet50_fpn_v2":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=weights_backbone,
            trainable_backbone_layers=0 if freeze_backbone else trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, total_classes)

    elif backbone_name == "fcos_resnet50_fpn":
        model = torchvision.models.detection.fcos_resnet50_fpn(
            weights=None,
            weights_backbone=weights_backbone,
            trainable_backbone_layers=0 if freeze_backbone else trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
        )
        in_channels = model.backbone.out_channels
        num_anchors = model.head.classification_head.num_anchors
        model.head.classification_head = FCOSClassificationHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=total_classes,
        )
    elif backbone_name.startswith("yolo"):
        del trainable_backbone_layers, min_size, max_size
        return UltralyticsYOLODetector(
            model_name=backbone_name,
            num_classes=num_classes,
            pretrained_backbone=pretrained_backbone,
            freeze_backbone=freeze_backbone,
        )

    else:
        raise ValueError(f"Unsupported detector backbone: {backbone_name}")

    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False

    return model


class Baseline8BitDetector(nn.Module):
    """Standard 8-bit baseline wrapper (expects [3, H, W] float tensors in [0, 1])."""

    def __init__(self, detector: nn.Module) -> None:
        super().__init__()
        self.detector = detector

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        return self.detector(images, targets)

    def parameter_groups(
        self,
        lr_hdr: float,
        lr_detector: float,
        lr_spatial_unet: Optional[float] = None,
    ) -> List[dict]:
        del lr_hdr, lr_spatial_unet
        params = [p for p in self.detector.parameters() if p.requires_grad]
        return [{"params": params, "lr": lr_detector}]


class HDRIRNetDetector(nn.Module):
    """HDR-IRNet: Learnable 14/16-bit HDR frontend + standard RGB object detector."""

    def __init__(
        self,
        hdr_layer: LearnableHDRLayer,
        detector: nn.Module,
        *,
        freeze_detector: bool = False,
    ) -> None:
        super().__init__()
        self.hdr_layer = hdr_layer
        self.detector = detector
        self.freeze_detector = bool(freeze_detector)
        if self.freeze_detector:
            for p in self.detector.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "HDRIRNetDetector":
        super().train(mode)
        if self.freeze_detector:
            # Keep detector in train mode for Faster R-CNN loss computation,
            # but freeze any BatchNorm running statistics inside the detector.
            for m in self.detector.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def encode_pseudo_rgb(self, raw_images: List[torch.Tensor]) -> List[torch.Tensor]:
        """Convert list of [1, H, W] raw 14/16-bit frames into differentiable [3, H, W] tensors."""
        batch = torch.stack([im if im.ndim == 3 else im.unsqueeze(0) for im in raw_images], dim=0)
        # Keep HDR frontend in FP32 to preserve 14/16-bit dynamic range precision under AMP
        with torch.amp.autocast(device_type=batch.device.type, enabled=False):
            pseudo_rgb = self.hdr_layer(batch.float())
        return [pseudo_rgb[i] for i in range(pseudo_rgb.shape[0])]

    def forward(
        self,
        raw_images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        rgb_images = self.encode_pseudo_rgb(raw_images)
        return self.detector(rgb_images, targets)

    def parameter_groups(
        self,
        lr_hdr: float,
        lr_detector: float,
        lr_spatial_unet: Optional[float] = None,
    ) -> List[dict]:
        spatial_ids = set()
        spatial_params = []
        if getattr(self.hdr_layer, "spatial_unet", None) is not None:
            for p in self.hdr_layer.spatial_unet.parameters():
                if p.requires_grad:
                    spatial_ids.add(id(p))
                    spatial_params.append(p)
        hdr_params = [
            p for p in self.hdr_layer.parameters()
            if p.requires_grad and id(p) not in spatial_ids
        ]
        det_params = [p for p in self.detector.parameters() if p.requires_grad]
        groups = []
        if hdr_params:
            groups.append({"params": hdr_params, "lr": lr_hdr})
        if spatial_params:
            unet_lr = float(lr_spatial_unet) if lr_spatial_unet is not None else min(float(lr_hdr), 1e-3)
            groups.append({"params": spatial_params, "lr": unet_lr})
        if det_params:
            groups.append({"params": det_params, "lr": lr_detector})
        return groups


def build_detector_experiment(
    *,
    variant: str,
    num_classes: int,
    backbone_name: str = "fasterrcnn_mobilenet_v3_large_fpn",
    pretrained_backbone: bool = True,
    freeze_backbone: bool = False,
    freeze_detector: bool = False,
    trainable_backbone_layers: int = 5,
    min_size: int = 640,
    max_size: int = 800,
    hdr_kwargs: Optional[dict] = None,
) -> Tuple[nn.Module, str]:
    """Factory returning (model, dataset_mode) for '8bit_minmax', '8bit_clahe', '8bit_jpg', or 'hdr_irnet'."""
    detector = build_torchvision_detector(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
        freeze_backbone=freeze_backbone,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=min_size,
        max_size=max_size,
    )
    if variant == "hdr_irnet":
        hdr = build_hdr_layer(hdr_kwargs)
        return HDRIRNetDetector(hdr, detector, freeze_detector=freeze_detector), "16bit"

    if variant in {"8bit_minmax", "8bit_clahe", "8bit_jpg"}:
        return Baseline8BitDetector(detector), variant

    raise ValueError(f"Unknown experiment variant: {variant}")
```

---

## DOSYA: `src/termalhdr/eval/metrics.py`

```python
"""Pure-PyTorch/NumPy detection evaluator (mAP@0.5, mAP@0.5:0.95, F1, Confusion Matrix, FPS)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


def _box_iou_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between [N, 4] and [M, 4] xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return inter / union


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-point interpolated Average Precision."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_levels = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, recall_levels, side="left")
    vals = np.array([mpre[i] if i < mpre.size else 0.0 for i in idx], dtype=np.float32)
    return float(vals.mean())


def compute_map_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
) -> Dict[str, float]:
    """Compute 101-point COCO-style mAP@0.5 and mAP@0.5:0.95 over predicted & GT boxes."""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps_by_thr: List[List[float]] = [[] for _ in range(len(iou_thresholds))]

    for cls_id in range(1, num_classes + 1):
        gt_len_by_img: Dict[int, int] = {}
        iou_mat_by_img: Dict[int, np.ndarray] = {}
        total_gt = 0
        preds_for_cls: List[Tuple[float, int, int]] = []

        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gt_mask = gt["labels"] == cls_id
            gt_boxes = gt["boxes"][gt_mask]
            n_g = len(gt_boxes)
            gt_len_by_img[img_idx] = n_g
            total_gt += n_g

            pred_mask = pred["labels"] == cls_id
            p_boxes = pred["boxes"][pred_mask]
            p_scores = pred["scores"][pred_mask]
            if len(p_boxes) > 0:
                if n_g > 0:
                    iou_mat_by_img[img_idx] = _box_iou_np(p_boxes, gt_boxes)
                for local_pi, score in enumerate(p_scores):
                    preds_for_cls.append((float(score), img_idx, local_pi))

        if total_gt == 0:
            continue

        if not preds_for_cls:
            for t_idx in range(len(iou_thresholds)):
                aps_by_thr[t_idx].append(0.0)
            continue

        preds_for_cls.sort(key=lambda x: x[0], reverse=True)
        n_preds = len(preds_for_cls)

        for t_idx, iou_thr in enumerate(iou_thresholds):
            matched_by_img = {
                img_idx: np.zeros(n_g, dtype=bool)
                for img_idx, n_g in gt_len_by_img.items()
                if n_g > 0
            }
            tp = np.zeros(n_preds, dtype=np.float32)
            fp = np.zeros(n_preds, dtype=np.float32)

            for i, (_, img_idx, local_pi) in enumerate(preds_for_cls):
                if gt_len_by_img[img_idx] == 0:
                    fp[i] = 1.0
                    continue
                matched = matched_by_img[img_idx]
                ious = iou_mat_by_img[img_idx][local_pi]
                ious_masked = np.where(matched, -1.0, ious)
                best_j = int(np.argmax(ious_masked))
                if ious_masked[best_j] >= iou_thr:
                    tp[i] = 1.0
                    matched[best_j] = True
                else:
                    fp[i] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / max(total_gt, 1)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            aps_by_thr[t_idx].append(_compute_ap_101(recalls, precisions))

    aps_per_iou = [float(np.mean(c_aps)) if c_aps else 0.0 for c_aps in aps_by_thr]
    return {
        "mAP@0.5": float(aps_per_iou[0]) if aps_per_iou else 0.0,
        "mAP@0.5:0.95": float(np.mean(aps_per_iou)) if aps_per_iou else 0.0,
        "evaluated_classes": len(aps_by_thr[0]),
    }


def compute_lrp_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    class_names: Sequence[str],
    *,
    iou_threshold: float = 0.50,
    fixed_conf: float = 0.50,
    vru_classes: Sequence[str] = ("person", "bike", "motor"),
) -> Dict[str, Any]:
    """Compute exact moLRP-Score, fixed-threshold uLRP@0.50, and VRU uLRP@0.50 (Oksuz et al., TPAMI 2021)."""
    num_classes = len(class_names)
    denom_tau = max(1.0 - iou_threshold, 1e-9)
    vru_set = {c.strip().lower() for c in vru_classes}

    olrp_vals: List[float] = []
    micro_tp = 0
    micro_fp = 0
    micro_fn = 0
    micro_loc_err = 0.0

    vru_tp = 0
    vru_fp = 0
    vru_fn = 0
    vru_loc_err = 0.0

    for c_idx in range(num_classes):
        cls_id = c_idx + 1
        c_name = class_names[c_idx]
        is_vru = c_name.strip().lower() in vru_set

        gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        total_gt = 0
        preds_cls: List[Tuple[float, int, np.ndarray]] = []

        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gmask = gt["labels"] == cls_id
            gboxes = gt["boxes"][gmask]
            gt_by_img[img_idx] = (gboxes, np.zeros(len(gboxes), dtype=bool))
            total_gt += len(gboxes)

            pmask = pred["labels"] == cls_id
            for box, score in zip(pred["boxes"][pmask], pred["scores"][pmask]):
                preds_cls.append((float(score), img_idx, box))

        if total_gt == 0:
            n_fp = sum(1 for sc, _, _ in preds_cls if sc >= fixed_conf)
            micro_fp += n_fp
            if is_vru:
                vru_fp += n_fp
            continue

        if not preds_cls:
            olrp_vals.append(1.0)
            micro_fn += total_gt
            if is_vru:
                vru_fn += total_gt
            continue

        preds_cls.sort(key=lambda x: x[0], reverse=True)
        n = len(preds_cls)
        scores_arr = np.empty(n, dtype=np.float64)
        is_tp = np.zeros(n, dtype=np.int32)
        loc_err = np.zeros(n, dtype=np.float64)

        for i, (sc, img_idx, pbox) in enumerate(preds_cls):
            scores_arr[i] = sc
            gboxes, matched = gt_by_img[img_idx]
            if len(gboxes) == 0:
                continue
            ious = _box_iou_np(pbox[None, :], gboxes)[0]
            ious_masked = np.where(matched, -1.0, ious)
            best_j = int(np.argmax(ious_masked))
            if ious_masked[best_j] >= iou_threshold:
                is_tp[i] = 1
                loc_err[i] = 1.0 - float(ious_masked[best_j])
                matched[best_j] = True

        k_fixed = int(np.sum(scores_arr >= fixed_conf))
        tp_f = int(is_tp[:k_fixed].sum()) if k_fixed > 0 else 0
        fp_f = k_fixed - tp_f
        fn_f = total_gt - tp_f
        loc_f = float(loc_err[:k_fixed].sum()) if k_fixed > 0 else 0.0

        micro_tp += tp_f
        micro_fp += fp_f
        micro_fn += fn_f
        micro_loc_err += loc_f

        if is_vru:
            vru_tp += tp_f
            vru_fp += fp_f
            vru_fn += fn_f
            vru_loc_err += loc_f

        cum_tp = np.cumsum(is_tp, dtype=np.float64)
        cum_fp = np.arange(1, n + 1, dtype=np.float64) - cum_tp
        cum_fn = float(total_gt) - cum_tp
        cum_loc = np.cumsum(loc_err, dtype=np.float64)
        z = cum_tp + cum_fp + cum_fn

        lrp_curve = np.where(
            cum_tp > 0,
            (cum_loc / denom_tau + cum_fp + cum_fn) / np.maximum(z, 1.0),
            1.0,
        )
        olrp_vals.append(float(np.min(lrp_curve)))

    molrp = float(np.mean(olrp_vals)) if olrp_vals else 1.0

    def _micro_lrp(tp: int, fp: int, fn: int, loc_sum: float) -> float:
        z_m = tp + fp + fn
        if z_m == 0:
            return 0.0
        if tp == 0:
            return 1.0
        return float((loc_sum / denom_tau + fp + fn) / z_m)

    ulrp = _micro_lrp(micro_tp, micro_fp, micro_fn, micro_loc_err)
    vru_ulrp = _micro_lrp(vru_tp, vru_fp, vru_fn, vru_loc_err)

    return {
        "moLRP": round(molrp, 5),
        "moLRP_Score": round(100.0 * (1.0 - molrp), 3),
        "uLRP@0.50": round(ulrp, 5),
        "uLRP_Score@0.50": round(100.0 * (1.0 - ulrp), 3),
        "vru_uLRP_Score@0.50": round(100.0 * (1.0 - vru_ulrp), 3),
        "FP@0.50": int(micro_fp),
        "lrp_fixed_conf": round(float(fixed_conf), 4),
    }


def compute_detection_classification_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
    *,
    class_names: Optional[Sequence[str]] = None,
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Compute Precision, Recall, F1 (macro/micro/per-class) and (K+1)x(K+1) Confusion Matrix."""
    if class_names is not None and len(class_names) == num_classes:
        names = [str(n) for n in class_names]
    else:
        names = [f"class_{i}" for i in range(1, num_classes + 1)]
    labels = names + ["background"]

    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    bg_idx = num_classes

    for pred, gt in zip(predictions, ground_truths):
        gt_boxes = gt["boxes"]
        gt_labels = gt["labels"]
        matched_gt = np.zeros(len(gt_boxes), dtype=bool)

        scores = pred["scores"]
        keep = scores >= conf_threshold
        p_boxes = pred["boxes"][keep]
        p_labels = pred["labels"][keep]
        p_scores = scores[keep]

        order = np.argsort(-p_scores) if len(p_scores) > 0 else np.array([], dtype=np.int64)
        for idx in order:
            p_cls = int(p_labels[idx]) - 1
            if p_cls < 0 or p_cls >= num_classes:
                continue

            if len(gt_boxes) == 0:
                cm[bg_idx, p_cls] += 1
                continue

            ious = _box_iou_np(p_boxes[idx : idx + 1], gt_boxes)[0]
            # Prefer highest-IoU unmatched GT box
            ious_masked = np.where(matched_gt, -1.0, ious)
            best_j = int(np.argmax(ious_masked))
            if ious_masked[best_j] >= iou_threshold:
                gt_cls = int(gt_labels[best_j]) - 1
                if 0 <= gt_cls < num_classes:
                    cm[gt_cls, p_cls] += 1
                matched_gt[best_j] = True
            else:
                cm[bg_idx, p_cls] += 1

        for j, is_matched in enumerate(matched_gt):
            if not is_matched:
                gt_cls = int(gt_labels[j]) - 1
                if 0 <= gt_cls < num_classes:
                    cm[gt_cls, bg_idx] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    macro_p: List[float] = []
    macro_r: List[float] = []
    macro_f1: List[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for c_idx, c_name in enumerate(names):
        tp = int(cm[c_idx, c_idx])
        fp = int(cm[:, c_idx].sum() - tp)
        fn = int(cm[c_idx, :].sum() - tp)
        support = int(cm[c_idx, :].sum())

        p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

        per_class[c_name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
        if support > 0:
            macro_p.append(p)
            macro_r.append(r)
            macro_f1.append(f1)

    micro_p = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    micro_r = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = float(2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "precision": float(np.mean(macro_p)) if macro_p else 0.0,
        "recall": float(np.mean(macro_r)) if macro_r else 0.0,
        "f1_score": float(np.mean(macro_f1)) if macro_f1 else 0.0,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "eval_conf_threshold": float(conf_threshold),
        "eval_iou_threshold": float(iou_threshold),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels,
    }


def save_confusion_matrix_plot(
    cm: Sequence[Sequence[int]],
    labels: Sequence[str],
    out_path: Path,
    *,
    title: str = "Detection Confusion Matrix",
) -> None:
    """Render and save a detection confusion matrix heatmap (counts + row-normalized %)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = np.asarray(cm, dtype=np.float32)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, np.maximum(row_sums, 1.0))

    n = len(labels)
    fig_size = max(6.5, 0.75 * n + 2.0)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Ratio")

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("True Class", fontsize=10)
    ax.set_title(title, fontsize=11, pad=10)

    for i in range(n):
        for j in range(n):
            count = int(mat[i, j])
            ratio = norm[i, j]
            text_color = "white" if ratio > 0.55 else "black"
            cell_txt = f"{count}\n({ratio*100:.0f}%)" if row_sums[i, 0] > 0 else f"{count}"
            ax.text(j, i, cell_txt, ha="center", va="center", color=text_color, fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_detector(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    *,
    score_threshold: float = 0.05,
    class_names: Optional[Sequence[str]] = None,
    conf_threshold: float = 0.25,
    lrp_conf_threshold: float = 0.50,
    iou_threshold: float = 0.50,
    exclude_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run inference over dataloader and return mAP, F1/Precision/Recall, Confusion Matrix, and FPS."""
    model.eval()
    preds: List[Dict[str, np.ndarray]] = []
    gts: List[Dict[str, np.ndarray]] = []

    total_frames = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for images, targets in dataloader:
        dev_images = [img.to(device, non_blocking=True) for img in images]
        outputs = model(dev_images)
        total_frames += len(dev_images)

        for out, tgt in zip(outputs, targets):
            keep = out["scores"] >= score_threshold
            preds.append(
                {
                    "boxes": out["boxes"][keep].detach().cpu().numpy(),
                    "scores": out["scores"][keep].detach().cpu().numpy(),
                    "labels": out["labels"][keep].detach().cpu().numpy(),
                }
            )
            gts.append(
                {
                    "boxes": tgt["boxes"].detach().cpu().numpy(),
                    "labels": tgt["labels"].detach().cpu().numpy(),
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)

    metrics: Dict[str, Any] = compute_map_metrics(preds, gts, num_classes=num_classes)
    cls_metrics = compute_detection_classification_metrics(
        preds,
        gts,
        num_classes=num_classes,
        class_names=class_names,
        iou_threshold=iou_threshold,
        conf_threshold=conf_threshold,
    )
    metrics.update(cls_metrics)
    lrp_names = list(class_names) if class_names else [f"class_{i}" for i in range(1, num_classes + 1)]
    lrp_metrics = compute_lrp_metrics(
        preds,
        gts,
        class_names=lrp_names,
        iou_threshold=iou_threshold,
        fixed_conf=lrp_conf_threshold,
    )
    metrics.update(lrp_metrics)
    metrics["fps"] = float(total_frames / elapsed)
    metrics["latency_ms"] = float(1000.0 * elapsed / max(total_frames, 1))
    metrics["frames"] = total_frames

    if exclude_classes and class_names:
        excluded = {c.strip().lower() for c in exclude_classes}
        kept_pairs = [
            (idx + 1, name)
            for idx, name in enumerate(class_names)
            if name.strip().lower() not in excluded
        ]
        if 0 < len(kept_pairs) < len(class_names):
            remap = {old_id: new_idx + 1 for new_idx, (old_id, _) in enumerate(kept_pairs)}
            kept_names = [name for _, name in kept_pairs]

            def _filter_records(records: Sequence[Dict[str, np.ndarray]], has_scores: bool) -> List[Dict[str, np.ndarray]]:
                filtered = []
                for rec in records:
                    labels = rec["labels"]
                    mask = np.isin(labels, list(remap.keys()))
                    new_labels = np.array([remap[int(l)] for l in labels[mask]], dtype=labels.dtype)
                    item = {"boxes": rec["boxes"][mask], "labels": new_labels}
                    if has_scores:
                        item["scores"] = rec["scores"][mask]
                    filtered.append(item)
                return filtered

            f_preds = _filter_records(preds, has_scores=True)
            f_gts = _filter_records(gts, has_scores=False)
            fm: Dict[str, Any] = compute_map_metrics(f_preds, f_gts, num_classes=len(kept_names))
            fm.update(
                compute_detection_classification_metrics(
                    f_preds,
                    f_gts,
                    num_classes=len(kept_names),
                    class_names=kept_names,
                    iou_threshold=iou_threshold,
                    conf_threshold=conf_threshold,
                )
            )
            metrics["filtered_metrics"] = fm

    return metrics


def verify_hdr_gradient_flow(
    model: torch.nn.Module,
    sample_images: List[torch.Tensor],
    sample_targets: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, float]:
    """Verify backpropagation reaches HDR-IRNet learnable frontend parameters."""
    if not hasattr(model, "hdr_layer"):
        return {"has_hdr_layer": False}

    model.train()
    model.zero_grad(set_to_none=True)
    dev_images = [im.to(device) for im in sample_images]
    dev_targets = [{k: v.to(device) for k, v in t.items()} for t in sample_targets]

    loss_dict = model(dev_images, dev_targets)
    total_loss = sum(loss_dict.values())
    total_loss.backward()

    grad_norms: Dict[str, float] = {}
    for name, param in model.hdr_layer.named_parameters():
        grad_norms[f"grad_{name}"] = float(param.grad.norm().item()) if param.grad is not None else 0.0

    model.zero_grad(set_to_none=True)
    grad_norms["has_hdr_layer"] = True
    grad_norms["total_loss"] = float(total_loss.item())
    return grad_norms
```

---

## DOSYA: `scripts/train_compare.py`

```python
"""Train & compare 8-bit Baseline vs HDR-IRNet on identical FLIR ADAS splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_visual_gallery import save_single_diagnostic_card, save_visual_gallery
from termalhdr.data import FLIRThermalDataset, discover_flir_splits
from termalhdr.data.flir_adas import detection_collate_fn
from termalhdr.eval import evaluate_detector, save_confusion_matrix_plot, verify_hdr_gradient_flow
from termalhdr.models import build_detector_experiment


def extract_video_sequence_id(file_name: str) -> str:
    """Extract FLIR video sequence prefix (e.g. 'video-57kWWRyeWEHs38LUZ') from file_name.

    Falls back to file stem for synthetic or non-video filenames so every frame is its own group.
    """
    stem = Path(file_name).stem
    m = re.match(r"^(video-[A-Za-z0-9_]+)-frame-", stem)
    if m:
        return m.group(1)
    return stem


def split_ids_by_sequence(
    id_to_file_name: Dict[int, str],
    common_ids: Sequence[int],
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[str], List[str]]:
    """Deterministically partition image_ids into sequence-disjoint train/val sets (0% leakage)."""
    seq_to_ids: Dict[str, List[int]] = {}
    for iid in common_ids:
        seq = extract_video_sequence_id(id_to_file_name.get(iid, str(iid)))
        seq_to_ids.setdefault(seq, []).append(iid)

    all_seqs = sorted(seq_to_ids.keys())
    if len(all_seqs) <= 1:
        # Degenerate single-sequence fallback
        perm = torch.randperm(len(common_ids), generator=torch.Generator().manual_seed(seed)).tolist()
        n_val = max(1, int(val_ratio * len(perm)))
        val_ids = sorted(common_ids[i] for i in perm[:n_val])
        train_ids = sorted(common_ids[i] for i in perm[n_val:])
        return train_ids, val_ids, all_seqs, all_seqs

    rng = random.Random(seed)
    shuffled_seqs = list(all_seqs)
    rng.shuffle(shuffled_seqs)

    target_val_frames = max(1, int(round(val_ratio * len(common_ids))))
    val_seqs: List[str] = []
    train_seqs: List[str] = []
    val_count = 0
    for idx, seq in enumerate(shuffled_seqs):
        remaining_seqs = len(shuffled_seqs) - idx
        # Always keep at least 1 sequence in train and 1 in val
        if len(val_seqs) == 0 or (val_count < target_val_frames and remaining_seqs > 1):
            val_seqs.append(seq)
            val_count += len(seq_to_ids[seq])
        else:
            train_seqs.append(seq)

    train_seq_set = set(train_seqs)
    val_seq_set = set(val_seqs)
    assert len(train_seq_set & val_seq_set) == 0, "Sequence leakage detected in sequence-disjoint split!"

    train_ids = sorted(iid for s in train_seqs for iid in seq_to_ids[s])
    val_ids = sorted(iid for s in val_seqs for iid in seq_to_ids[s])
    return train_ids, val_ids, sorted(train_seqs), sorted(val_seqs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum: int = 1,
) -> float:
    model.train()
    grad_accum = max(int(grad_accum), 1)
    total_steps = len(loader)
    losses: List[float] = []
    optimizer.zero_grad(set_to_none=True)

    for step_idx, (images, targets) in enumerate(loader, start=1):
        dev_images = [im.to(device, non_blocking=True) for im in images]
        dev_targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(dev_images, dev_targets)
            raw_loss = sum(loss_dict.values())
            if hasattr(model, "hdr_layer") and hasattr(model.hdr_layer, "regularization_loss"):
                reg_loss = model.hdr_layer.regularization_loss()
                if getattr(model.hdr_layer, "reg_loss_is_prescaled", False):
                    raw_loss = raw_loss + reg_loss
                else:
                    raw_loss = raw_loss + 0.01 * reg_loss

        # Exact divisor for final partial accumulation chunk
        rem = total_steps % grad_accum
        in_last_partial = rem != 0 and step_idx > (total_steps - rem)
        accum_div = rem if in_last_partial else grad_accum
        scaled_loss = raw_loss / float(accum_div)

        if use_amp:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        losses.append(float(raw_loss.item()))

        if (step_idx % grad_accum == 0) or (step_idx == total_steps):
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return float(np.mean(losses)) if losses else 0.0


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup = max(0, min(int(warmup_epochs), max(epochs - 1, 0)))
    if warmup > 0 and epochs > warmup:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup,
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs - warmup, 1),
            eta_min=1e-6,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup],
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )


ANSI_CYAN = "\033[96m"
ANSI_RESET = "\033[0m"


def _write_epoch_csv(csv_path: Path, epoch_history: Sequence[dict]) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "loss",
                "mAP@0.5",
                "mAP@0.5:0.95",
                "precision",
                "recall",
                "f1_score",
                "fps",
                "epoch_time_sec",
                "moLRP_Score",
                "uLRP_Score@0.50",
                "vru_uLRP_Score@0.50",
                "FP@0.50",
            ]
        )
        for rec in epoch_history:
            writer.writerow(
                [
                    rec["epoch"],
                    rec["loss"],
                    rec["mAP@0.5"],
                    rec["mAP@0.5:0.95"],
                    rec["precision"],
                    rec["recall"],
                    rec["f1_score"],
                    rec["fps"],
                    rec.get("epoch_time_sec", 0.0),
                    rec.get("moLRP_Score", ""),
                    rec.get("uLRP_Score@0.50", ""),
                    rec.get("vru_uLRP_Score@0.50", ""),
                    rec.get("FP@0.50", ""),
                ]
            )


@torch.no_grad()
def save_visual_diagnostics(
    hdr_model: torch.nn.Module,
    val_16_ds: torch.utils.data.Dataset,
    val_8_ds: torch.utils.data.Dataset,
    out_path: Path,
    device: torch.device,
) -> None:
    """Save 8-bit Min-Max vs HDR-IRNet Pseudo-RGB and learned S-curves figure."""
    hdr_model.eval()
    raw_img, _ = val_16_ds[0]
    mm_img, _ = val_8_ds[0]
    pseudo_rgb = hdr_model.encode_pseudo_rgb([raw_img.to(device)])[0].detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].imshow(mm_img.numpy().transpose(1, 2, 0))
    axes[0].set_title("8-bit Linear Min-Max Baseline")
    axes[0].axis("off")

    axes[1].imshow(np.clip(pseudo_rgb.transpose(1, 2, 0), 0.0, 1.0))
    axes[1].set_title("HDR-IRNet Learnable Pseudo-RGB")
    axes[1].axis("off")

    if hasattr(hdr_model.hdr_layer, "eval_palette_curve"):
        x_np, act_rgb, base_rgb = hdr_model.hdr_layer.eval_palette_curve(200, device=device)
        for ch_i, (ch_name, ch_col) in enumerate([("R", "red"), ("G", "green"), ("B", "blue")]):
            axes[2].plot(x_np, act_rgb[ch_i], color=ch_col, linewidth=1.8, label=f"{ch_name} (learned)")
            axes[2].plot(x_np, base_rgb[ch_i], color=ch_col, linestyle="--", alpha=0.45, linewidth=1.0)
        axes[2].set_title("Learned Y-Chroma+ Palette Curve (RGB)")
        axes[2].set_xlabel("Normalized 16-bit CDF (t)")
        axes[2].set_ylabel("Channel Response")
        axes[2].legend(fontsize=8)
        axes[2].grid(alpha=0.3)
    else:
        x_grid = torch.linspace(0.0, 1.0, 200, device=device).view(1, 1, 1, 200)
        k = hdr_model.hdr_layer.slopes().view(1, -1, 1, 1)
        if hasattr(hdr_model.hdr_layer, "thresholds"):
            b = hdr_model.hdr_layer.thresholds().view(1, -1, 1, 1)
        else:
            b = hdr_model.hdr_layer.b.view(1, -1, 1, 1)
        curves = torch.sigmoid(k * (x_grid - b)).squeeze(0).squeeze(1).detach().cpu().numpy()
        x_np = x_grid.view(-1).cpu().numpy()
        for idx in range(curves.shape[0]):
            axes[2].plot(x_np, curves[idx], label=f"Band {idx+1}")
        axes[2].set_title("Learned S-Curves (k_c, bounded b_c)")
        axes[2].set_xlabel("Normalized Body DN (P1-P99)")
        axes[2].set_ylabel("Response")
        axes[2].grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_comparison(
    *,
    dataset_root: Path,
    output_dir: Path,
    variants: Sequence[str] = ("8bit_minmax", "hdr_irnet"),
    backbone_name: str = "fasterrcnn_resnet50_fpn_v2",
    pretrained_backbone: bool = True,
    freeze_backbone: bool = False,
    freeze_detector: bool = False,
    init_detector_from: Optional[Path] = None,
    init_full_from: Optional[Path] = None,
    trainable_backbone_layers: int = 5,
    min_size: int = 640,
    max_size: int = 800,
    epochs: int = 20,
    batch_size: int = 8,
    grad_accum: int = 1,
    warmup_epochs: int = 2,
    use_augment: bool = True,
    lr_hdr: float = 0.01,
    lr_spatial_unet: Optional[float] = None,
    lr_detector: float = 0.0002,
    weight_decay: float = 0.0001,
    num_workers: int = 0,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    target_classes: Optional[Sequence[str]] = None,
    seed: int = 42,
    use_amp: bool = True,
    hdr_kwargs: Optional[dict] = None,
    eval_only: bool = False,
    eval_every_epoch: bool = False,
    resume: bool = False,
    baseline_ckpt_dir: Optional[Path] = None,
    snapshot_every_epoch: bool = True,
    stop_after_epoch: Optional[int] = None,
    extend_lr_scale: float = 0.1,
    split_mode: str = "sequence",
) -> Dict[str, dict]:
    splits = discover_flir_splits(dataset_root)
    if "train" not in splits:
        raise RuntimeError(f"Expected train split in {dataset_root}, found {list(splits.keys())}")
    has_val_split = "val" in splits
    if not has_val_split:
        print(f"[INFO] 'val' split bulunamadı; 'train' seti deterministik %85/%15 (seed={seed}) bölünecek.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    pin_mem = device.type == "cuda"
    output_dir.mkdir(parents=True, exist_ok=True)
    if baseline_ckpt_dir is not None:
        baseline_ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, dict] = {}
    prev_results_path = output_dir / "comparison_results.json"
    prev_results: Dict[str, dict] = {}
    if (eval_only or resume) and prev_results_path.exists():
        prev_results = json.loads(prev_results_path.read_text(encoding="utf-8"))
    models_cache: Dict[str, torch.nn.Module] = {}
    val_ds_cache: Dict[str, torch.utils.data.Dataset] = {}

    def _subset_by_ids(ds: FLIRThermalDataset, ordered_ids: Sequence[int]) -> Subset:
        id_to_idx = {int(s["image_id"]): idx for idx, s in enumerate(ds.samples)}
        indices = [id_to_idx[iid] for iid in ordered_ids if iid in id_to_idx]
        return Subset(ds, indices)

    # Always anchor the image_id intersection across ("16bit", "8bit_jpg") whenever JPEGs exist,
    # even if --variants only requests hdr_irnet. This guarantees single-variant runs and reusable
    # 8-bit baseline runs ALWAYS train & validate on 100% identical frames (e.g., 8302 / 1465).
    variant_modes = [("16bit" if v == "hdr_irnet" else v) for v in variants]
    align_modes = list(dict.fromkeys(variant_modes))
    if "16bit" not in align_modes and splits["train"].tiff_dir is not None:
        align_modes.append("16bit")
    has_jpg_available = splits["train"].jpg_dir is not None and (
        not has_val_split or splits["val"].jpg_dir is not None
    )
    if "8bit_jpg" not in align_modes and has_jpg_available:
        align_modes.append("8bit_jpg")

    shared_train_ids: List[int] = []
    shared_val_ids: List[int] = []
    class_names: List[str] = []
    used_align_modes: List[str] = []

    if has_val_split:
        train_id_sets = []
        val_id_sets = []
        for dm in align_modes:
            try:
                tr_probe = FLIRThermalDataset(
                    splits["train"].split_dir,
                    mode=dm,
                    target_classes=class_names if class_names else target_classes,
                    max_samples=None,
                    tiff_dir=splits["train"].tiff_dir,
                    coco_json=splits["train"].coco_json,
                )
                class_names = list(tr_probe.class_names)
                va_probe = FLIRThermalDataset(
                    splits["val"].split_dir,
                    mode=dm,
                    target_classes=class_names,
                    max_samples=None,
                    tiff_dir=splits["val"].tiff_dir,
                    coco_json=splits["val"].coco_json,
                )
            except RuntimeError:
                if dm not in variant_modes:
                    continue
                raise
            train_id_sets.append({int(s["image_id"]) for s in tr_probe.samples})
            val_id_sets.append({int(s["image_id"]) for s in va_probe.samples})
            used_align_modes.append(dm)
        shared_train_ids = sorted(set.intersection(*train_id_sets))
        shared_val_ids = sorted(set.intersection(*val_id_sets))
        if max_train is not None:
            shared_train_ids = shared_train_ids[:max_train]
        if max_val is not None:
            shared_val_ids = shared_val_ids[:max_val]
    else:
        full_id_sets = []
        id_to_file_name: Dict[int, str] = {}
        for dm in align_modes:
            try:
                probe = FLIRThermalDataset(
                    splits["train"].split_dir,
                    mode=dm,
                    target_classes=class_names if class_names else target_classes,
                    max_samples=None,
                    tiff_dir=splits["train"].tiff_dir,
                    coco_json=splits["train"].coco_json,
                )
            except RuntimeError:
                if dm not in variant_modes:
                    continue
                raise
            class_names = list(probe.class_names)
            full_id_sets.append({int(s["image_id"]) for s in probe.samples})
            for s in probe.samples:
                id_to_file_name.setdefault(int(s["image_id"]), str(s.get("file_name", "")))
            used_align_modes.append(dm)
        common_ids = sorted(set.intersection(*full_id_sets))
        if split_mode == "sequence":
            shared_train_ids, shared_val_ids, tr_seqs, va_seqs = split_ids_by_sequence(
                id_to_file_name, common_ids, val_ratio=0.15, seed=seed
            )
            overlap_cnt = len(set(tr_seqs) & set(va_seqs))
            print(
                f"[INFO] Sequence-disjoint split (seed={seed}): "
                f"train_seqs={len(tr_seqs)} ({len(shared_train_ids)} frames) | "
                f"val_seqs={len(va_seqs)} ({len(shared_val_ids)} frames) | overlap={overlap_cnt}"
            )
            (output_dir / "split_manifest.json").write_text(
                json.dumps(
                    {
                        "split_mode": "sequence",
                        "seed": seed,
                        "train_sequences": tr_seqs,
                        "val_sequences": va_seqs,
                        "overlap_sequences": overlap_cnt,
                        "n_train": len(shared_train_ids),
                        "n_val": len(shared_val_ids),
                        "train_ids": shared_train_ids,
                        "val_ids": shared_val_ids,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            perm = torch.randperm(len(common_ids), generator=torch.Generator().manual_seed(seed)).tolist()
            n_val = max(1, int(0.15 * len(perm)))
            shared_val_ids = [common_ids[i] for i in perm[:n_val]]
            shared_train_ids = [common_ids[i] for i in perm[n_val:]]
        if max_train is not None:
            shared_train_ids = shared_train_ids[:max_train]
        if max_val is not None:
            shared_val_ids = shared_val_ids[:max_val]

    print(
        f"[INFO] Ortak image_id hizalaması ({used_align_modes}): "
        f"train={len(shared_train_ids)} | val={len(shared_val_ids)} | "
        f"res={min_size}x{max_size} | backbone_layers={trainable_backbone_layers} | "
        f"aug={use_augment} | bs={batch_size}x{grad_accum}={batch_size * grad_accum} | "
        f"warmup={warmup_epochs}ep | workers={num_workers}"
    )

    def _build_val_subset_for_mode(dm: str) -> Subset:
        sp = splits["val"] if has_val_split else splits["train"]
        ds = FLIRThermalDataset(
            sp.split_dir,
            mode=dm,
            target_classes=class_names,
            max_samples=None,
            tiff_dir=sp.tiff_dir,
            coco_json=sp.coco_json,
            augment=False,
        )
        return _subset_by_ids(ds, shared_val_ids)

    # Helper to guarantee visual reference datasets (8bit_minmax & optional 8bit_jpg)
    # exist even when training only --variants hdr_irnet.
    def _ensure_vis_ref_datasets() -> None:
        if "8bit_minmax" not in val_ds_cache:
            val_ds_cache["8bit_minmax"] = _build_val_subset_for_mode("8bit_minmax")
        if "8bit_jpg" not in val_ds_cache and "8bit_jpg" in used_align_modes:
            try:
                val_ds_cache["8bit_jpg"] = _build_val_subset_for_mode("8bit_jpg")
            except Exception:
                pass

    for variant in variants:
        set_seed(seed)
        ds_mode = "16bit" if variant == "hdr_irnet" else variant

        # Separate train (augment=use_augment) and val (augment=False) instances so val is NEVER augmented!
        if has_val_split:
            train_full = FLIRThermalDataset(
                splits["train"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["train"].tiff_dir,
                coco_json=splits["train"].coco_json,
                augment=use_augment,
            )
            val_full = FLIRThermalDataset(
                splits["val"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["val"].tiff_dir,
                coco_json=splits["val"].coco_json,
                augment=False,
            )
            train_ds = _subset_by_ids(train_full, shared_train_ids)
            val_ds = _subset_by_ids(val_full, shared_val_ids)
        else:
            train_full = FLIRThermalDataset(
                splits["train"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["train"].tiff_dir,
                coco_json=splits["train"].coco_json,
                augment=use_augment,
            )
            val_full = FLIRThermalDataset(
                splits["train"].split_dir,
                mode=ds_mode,
                target_classes=class_names,
                max_samples=None,
                tiff_dir=splits["train"].tiff_dir,
                coco_json=splits["train"].coco_json,
                augment=False,
            )
            train_ds = _subset_by_ids(train_full, shared_train_ids)
            val_ds = _subset_by_ids(val_full, shared_val_ids)
        val_ds_cache[variant] = val_ds

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            collate_fn=detection_collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            collate_fn=detection_collate_fn,
        )

        # Check reusable baseline checkpoint BEFORE training non-HDR variants
        reused_baseline_ckpt: Optional[Path] = None
        if variant != "hdr_irnet" and baseline_ckpt_dir is not None and not eval_only:
            cand_best = baseline_ckpt_dir / f"{variant}_best.pt"
            cand_last = baseline_ckpt_dir / f"{variant}_last.pt"
            if cand_best.exists():
                reused_baseline_ckpt = cand_best
            elif cand_last.exists():
                reused_baseline_ckpt = cand_last

        model, _ = build_detector_experiment(
            variant=variant,
            num_classes=len(class_names),
            backbone_name=backbone_name,
            pretrained_backbone=(
                pretrained_backbone
                and (reused_baseline_ckpt is None)
                and (not eval_only)
                and not (variant == "hdr_irnet" and (init_detector_from is not None or init_full_from is not None))
            ),
            freeze_backbone=freeze_backbone,
            freeze_detector=freeze_detector if variant == "hdr_irnet" else False,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            hdr_kwargs=hdr_kwargs,
        )
        if variant == "hdr_irnet" and init_full_from is not None and not eval_only:
            if not init_full_from.exists():
                raise FileNotFoundError(f"--init-full-from checkpoint not found: {init_full_from}")
            full_sd = torch.load(init_full_from, map_location="cpu", weights_only=True)
            res_load = model.load_state_dict(full_sd, strict=False)
            print(
                f"[INFO] [{variant}] Tam model warm-start yüklendi: {init_full_from} "
                f"| freeze_detector={freeze_detector} "
                f"| yeni/eksik={list(res_load.missing_keys)} | fazla={list(res_load.unexpected_keys)}"
            )
        elif variant == "hdr_irnet" and init_detector_from is not None and not eval_only:
            if not init_detector_from.exists():
                raise FileNotFoundError(f"--init-detector-from checkpoint not found: {init_detector_from}")
            raw_sd = torch.load(init_detector_from, map_location="cpu", weights_only=True)
            if any(k.startswith("detector.") for k in raw_sd.keys()):
                det_sd = {k[len("detector.") :]: v for k, v in raw_sd.items() if k.startswith("detector.")}
            else:
                det_sd = raw_sd
            model.detector.load_state_dict(det_sd, strict=True)
            print(
                f"[INFO] [{variant}] Dedektör ağırlıkları yüklendi: {init_detector_from} "
                f"| freeze_detector={freeze_detector}"
            )
        model.to(device)
        models_cache[variant] = model

        ckpt_path = output_dir / f"{variant}_last.pt"
        best_ckpt_path = output_dir / f"{variant}_best.pt"
        best_lrp_ckpt_path = output_dir / f"{variant}_best_lrp.pt"
        best_molrp_ckpt_path = output_dir / f"{variant}_best_molrp.pt"
        resume_path = output_dir / f"{variant}_resume.pt"
        epoch_history: List[dict] = []
        loss_history: List[float] = []
        grad_check: dict = {}
        best_map50: float = -1.0
        best_epoch: int = 0
        best_ulrp50: float = -1.0
        best_lrp_epoch: int = 0
        best_molrp: float = -1.0
        best_molrp_epoch: int = 0
        epoch_csv_path = output_dir / f"epoch_metrics_{variant}.csv"
        epoch_json_path = output_dir / f"epoch_history_{variant}.json"
        reused_from_baseline = False

        if eval_only:
            load_target = best_ckpt_path if best_ckpt_path.exists() else ckpt_path
            if not load_target.exists():
                raise FileNotFoundError(f"Checkpoint not found for --eval-only: {load_target}")
            model.load_state_dict(torch.load(load_target, map_location=device, weights_only=True))
            grad_check = prev_results.get(variant, {}).get("grad_check", {})
            loss_history = prev_results.get(variant, {}).get("loss_history", [])
            epoch_history = prev_results.get(variant, {}).get("epoch_history", [])
            best_epoch = int(prev_results.get(variant, {}).get("best_epoch", 0))
            print(f"\n=== [{variant}] eval-only from {load_target.name} | val={len(val_ds)} ===")

        elif reused_baseline_ckpt is not None:
            reused_from_baseline = True
            model.load_state_dict(torch.load(reused_baseline_ckpt, map_location=device, weights_only=True))
            # Mirror cached baseline logs/weights to output_dir so plots & eval_high_dr work seamlessly
            for suffix in (f"epoch_metrics_{variant}.csv", f"epoch_history_{variant}.json"):
                src_f = baseline_ckpt_dir / suffix
                if src_f.exists():
                    shutil.copy2(src_f, output_dir / suffix)
            if epoch_json_path.exists():
                epoch_history = json.loads(epoch_json_path.read_text(encoding="utf-8"))
                loss_history = [float(r["loss"]) for r in epoch_history]
                if epoch_history:
                    best_rec = max(epoch_history, key=lambda r: float(r.get("mAP@0.5", -1.0)))
                    best_epoch = int(best_rec["epoch"])
                    best_map50 = float(best_rec["mAP@0.5"])
            print(
                f"\n=== [{variant}] SABİT BASELINE YÜKLENDİ (eğitim atlandı): {reused_baseline_ckpt} "
                f"| best_ep={best_epoch} | val={len(val_ds)} ==="
            )

        else:
            if variant == "hdr_irnet":
                _ensure_vis_ref_datasets()
                sample_imgs, sample_tgts = next(iter(train_loader))
                grad_check = verify_hdr_gradient_flow(model, sample_imgs[:2], sample_tgts[:2], device)

            optimizer = torch.optim.AdamW(
                model.parameter_groups(
                    lr_hdr=lr_hdr,
                    lr_detector=lr_detector,
                    lr_spatial_unet=lr_spatial_unet,
                ),
                weight_decay=weight_decay,
            )
            base_group_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
            scheduler = _build_scheduler(optimizer, epochs=epochs, warmup_epochs=warmup_epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

            start_epoch = 1
            if resume and resume_path.exists():
                state = torch.load(resume_path, map_location=device, weights_only=False)
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                saved_sched = state.get("scheduler", {})
                prev_total_epochs = None
                if isinstance(saved_sched, dict):
                    if "_schedulers" in saved_sched and saved_sched["_schedulers"]:
                        last_sub = saved_sched["_schedulers"][-1]
                        milestones = saved_sched.get("_milestones", [0])
                        if isinstance(last_sub, dict) and "T_max" in last_sub:
                            prev_total_epochs = int(last_sub["T_max"]) + int(milestones[-1] if milestones else 0)
                    elif "T_max" in saved_sched:
                        prev_total_epochs = int(saved_sched["T_max"])
                saved_ep = int(state["epoch"])
                if (
                    prev_total_epochs is not None
                    and epochs > prev_total_epochs
                    and saved_ep >= prev_total_epochs
                ):
                    remaining = max(epochs - saved_ep, 1)
                    for pg, base_lr in zip(optimizer.param_groups, base_group_lrs):
                        new_lr = max(base_lr * float(extend_lr_scale), 1e-6)
                        pg["lr"] = new_lr
                        pg["initial_lr"] = new_lr
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining, eta_min=1e-6
                    )
                    print(
                        f"[EXTEND] [{variant}] {prev_total_epochs} -> {epochs} epoch uzatma algılandı | "
                        f"gentle CosineLR (scale={extend_lr_scale}, T_max={remaining}, "
                        f"lr_det={optimizer.param_groups[-1]['lr']:.2e} -> 1e-06)"
                    )
                else:
                    scheduler.load_state_dict(saved_sched)
                if amp_enabled and "scaler" in state and state["scaler"]:
                    scaler.load_state_dict(state["scaler"])
                start_epoch = int(state["epoch"]) + 1
                best_map50 = float(state.get("best_map50", -1.0))
                best_epoch = int(state.get("best_epoch", 0))
                best_ulrp50 = float(state.get("best_ulrp50", -1.0))
                best_lrp_epoch = int(state.get("best_lrp_epoch", 0))
                best_molrp = float(state.get("best_molrp", -1.0))
                best_molrp_epoch = int(state.get("best_molrp_epoch", 0))
                loss_history = list(state.get("loss_history", []))
                if epoch_json_path.exists():
                    loaded_hist = json.loads(epoch_json_path.read_text(encoding="utf-8"))
                    epoch_history = [r for r in loaded_hist if int(r["epoch"]) <= int(state["epoch"])]
                    if eval_every_epoch:
                        _write_epoch_csv(epoch_csv_path, epoch_history)
                print(
                    f"\n=== [{variant}] RESUME -> Epoch {start_epoch}/{epochs} "
                    f"(önceki best_mAP@0.5={best_map50:.4f} @ Ep {best_epoch}) ==="
                )
            elif resume and epoch_json_path.exists() and best_ckpt_path.exists():
                loaded_hist = json.loads(epoch_json_path.read_text(encoding="utf-8"))
                if len(loaded_hist) >= epochs:
                    epoch_history = loaded_hist
                    loss_history = [float(r["loss"]) for r in epoch_history]
                    best_rec = max(epoch_history, key=lambda r: float(r.get("mAP@0.5", -1.0)))
                    best_epoch = int(best_rec["epoch"])
                    best_map50 = float(best_rec["mAP@0.5"])
                    start_epoch = epochs + 1
                    print(f"\n=== [{variant}] RESUME -> Zaten {len(epoch_history)}/{epochs} epoch tamamlanmış, atlanıyor ===")
            else:
                if eval_every_epoch:
                    _write_epoch_csv(epoch_csv_path, [])

            if start_epoch <= epochs:
                print(
                    f"\n=== [{variant}] device={device.type} train={len(train_ds)} val={len(val_ds)} "
                    f"epochs={start_epoch}..{epochs} ==="
                )

            for ep in range(start_epoch, epochs + 1):
                ep_t0 = time.perf_counter()
                cur_lr = optimizer.param_groups[-1]["lr"]
                avg_loss = _train_one_epoch(
                    model, train_loader, optimizer, scaler, device, amp_enabled, grad_accum=grad_accum
                )
                scheduler.step()
                loss_history.append(round(avg_loss, 4))

                if eval_every_epoch:
                    ep_metrics = evaluate_detector(
                        model,
                        val_loader,
                        device,
                        num_classes=len(class_names),
                        class_names=class_names,
                    )
                    ep_sec = round(time.perf_counter() - ep_t0, 1)
                    ep_record = {
                        "epoch": ep,
                        "loss": round(avg_loss, 4),
                        "lr_detector": round(float(cur_lr), 7),
                        "mAP@0.5": round(float(ep_metrics["mAP@0.5"]), 4),
                        "mAP@0.5:0.95": round(float(ep_metrics["mAP@0.5:0.95"]), 4),
                        "precision": round(float(ep_metrics["precision"]), 4),
                        "recall": round(float(ep_metrics["recall"]), 4),
                        "f1_score": round(float(ep_metrics["f1_score"]), 4),
                        "fps": round(float(ep_metrics["fps"]), 2),
                        "epoch_time_sec": ep_sec,
                        "moLRP_Score": round(float(ep_metrics.get("moLRP_Score", 0.0)), 2),
                        "uLRP_Score@0.50": round(float(ep_metrics.get("uLRP_Score@0.50", 0.0)), 2),
                        "vru_uLRP_Score@0.50": round(float(ep_metrics.get("vru_uLRP_Score@0.50", 0.0)), 2),
                        "FP@0.50": int(ep_metrics.get("FP@0.50", 0)),
                        "per_class": ep_metrics["per_class"],
                        "confusion_matrix": ep_metrics["confusion_matrix"],
                    }
                    epoch_history.append(ep_record)
                    _write_epoch_csv(epoch_csv_path, epoch_history)
                    epoch_json_path.write_text(json.dumps(epoch_history, indent=2), encoding="utf-8")
                    torch.save(model.state_dict(), ckpt_path)

                    # Save best checkpoint strictly by mAP@0.5 (legacy) + best_lrp by uLRP_Score@0.50 (v5.3)
                    is_best = float(ep_metrics["mAP@0.5"]) >= best_map50
                    if is_best:
                        best_map50 = float(ep_metrics["mAP@0.5"])
                        best_epoch = ep
                        torch.save(model.state_dict(), best_ckpt_path)

                    cur_ulrp50 = float(ep_metrics.get("uLRP_Score@0.50", -1.0))
                    is_best_lrp = cur_ulrp50 >= best_ulrp50
                    if is_best_lrp:
                        best_ulrp50 = cur_ulrp50
                        best_lrp_epoch = ep
                        torch.save(model.state_dict(), best_lrp_ckpt_path)

                    cur_molrp = float(ep_metrics.get("moLRP_Score", -1.0))
                    is_best_molrp = cur_molrp >= best_molrp
                    if is_best_molrp:
                        best_molrp = cur_molrp
                        best_molrp_epoch = ep
                        torch.save(model.state_dict(), best_molrp_ckpt_path)

                    best_tag = " *BEST*" if is_best else ""
                    lrp_best_tag = " *BEST-LRP*" if is_best_lrp else ""
                    molrp_best_tag = " *BEST-moLRP*" if is_best_molrp else ""
                    lit_str = (
                        f"{ANSI_CYAN}"
                        f"moLRP={ep_record['moLRP_Score']:.2f}{molrp_best_tag} "
                        f"uLRP@50={ep_record['uLRP_Score@0.50']:.2f} "
                        f"VRU={ep_record['vru_uLRP_Score@0.50']:.2f} "
                        f"FP={ep_record['FP@0.50']}"
                        f"{lrp_best_tag}{ANSI_RESET}"
                    )
                    print(
                        f"  Epoch {ep}/{epochs} | lr={cur_lr:.2e} | loss={avg_loss:.4f} | "
                        f"mAP@0.5={ep_record['mAP@0.5']:.4f} mAP@.5:.95={ep_record['mAP@0.5:0.95']:.4f} | "
                        f"P={ep_record['precision']:.4f} R={ep_record['recall']:.4f} F1={ep_record['f1_score']:.4f} | "
                        f"{ep_sec:.1f}s ({ep_sec/60:.2f}dk){best_tag} | {lit_str}"
                    )
                else:
                    ep_sec = round(time.perf_counter() - ep_t0, 1)
                    torch.save(model.state_dict(), ckpt_path)
                    print(
                        f"  Epoch {ep}/{epochs} | lr={cur_lr:.2e} | loss={avg_loss:.4f} | "
                        f"{ep_sec:.1f}s ({ep_sec/60:.2f}dk)"
                    )

                # Save full resumable state atomically after every epoch (protects against Colab disconnects / manual Stop)
                resume_tmp = resume_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "epoch": ep,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict() if amp_enabled else {},
                        "best_map50": best_map50,
                        "best_epoch": best_epoch,
                        "best_ulrp50": best_ulrp50,
                        "best_lrp_epoch": best_lrp_epoch,
                        "best_molrp": best_molrp,
                        "best_molrp_epoch": best_molrp_epoch,
                        "loss_history": loss_history,
                    },
                    resume_tmp,
                )
                resume_tmp.replace(resume_path)

                # Save visual progress snapshots directly to Drive after EVERY epoch
                should_snap = snapshot_every_epoch or (ep in {1, 5, 10, 15, 20, epochs})
                if variant == "hdr_irnet" and should_snap and len(val_ds) > 0:
                    snap_dir = output_dir / "epoch_progress"
                    mm_ds = val_ds_cache.get("8bit_minmax")
                    jpg_ds = val_ds_cache.get("8bit_jpg")

                    def _to_minmax_rgb(raw_t: torch.Tensor) -> torch.Tensor:
                        t = raw_t.float()
                        t_min, t_max = t.amin(), t.amax()
                        norm = (t - t_min) / torch.clamp(t_max - t_min, min=1e-6)
                        return norm.expand(3, -1, -1).contiguous()

                    anchor_idx = 0
                    raw_a, _ = val_ds[anchor_idx]
                    mm_a = mm_ds[anchor_idx][0] if mm_ds is not None else _to_minmax_rgb(raw_a)
                    jpg_a = jpg_ds[anchor_idx][0] if (jpg_ds is not None and len(jpg_ds) == len(val_ds)) else None
                    save_single_diagnostic_card(
                        model,
                        raw_a,
                        mm_a,
                        snap_dir / f"ep{ep:02d}_anchor.png",
                        device,
                        jpg_img=jpg_a,
                        title_prefix=f"Epoch {ep}/{epochs} [Anchor val_idx=0]",
                    )
                    if len(val_ds) > 1:
                        r_idx = random.Random(seed + ep * 31).randrange(1, len(val_ds))
                        raw_r, _ = val_ds[r_idx]
                        mm_r = mm_ds[r_idx][0] if mm_ds is not None else _to_minmax_rgb(raw_r)
                        jpg_r = jpg_ds[r_idx][0] if (jpg_ds is not None and len(jpg_ds) == len(val_ds)) else None
                        save_single_diagnostic_card(
                            model,
                            raw_r,
                            mm_r,
                            snap_dir / f"ep{ep:02d}_rand_idx{r_idx:04d}.png",
                            device,
                            jpg_img=jpg_r,
                            title_prefix=f"Epoch {ep}/{epochs} [Random val_idx={r_idx}]",
                        )

                if stop_after_epoch is not None and ep >= stop_after_epoch and ep < epochs:
                    print(
                        f"\n=== [{variant}] --stop-after-epoch {stop_after_epoch} hedefine ulaşıldı. "
                        f"Kalan epochlar ({ep + 1}..{epochs}) için --resume ile devam edebilirsiniz. ==="
                    )
                    break

            # Save final last.pt and archive reusable baseline if requested
            torch.save(model.state_dict(), ckpt_path)
            if not best_ckpt_path.exists():
                shutil.copy2(ckpt_path, best_ckpt_path)
                best_epoch = epochs

            if variant != "hdr_irnet" and baseline_ckpt_dir is not None:
                for src_file in (best_ckpt_path, best_lrp_ckpt_path, best_molrp_ckpt_path, ckpt_path, epoch_csv_path, epoch_json_path):
                    if src_file.exists():
                        shutil.copy2(src_file, baseline_ckpt_dir / src_file.name)
                print(f"  [CACHE] {variant} kalıcı baseline klasörüne kaydedildi -> {baseline_ckpt_dir}")

        # Evaluate final reported metrics on BEST checkpoint (matches v1.1 reporting & avoids late overfit bias)
        evaluated_tag = "best"
        if not eval_only and not reused_from_baseline and best_ckpt_path.exists():
            model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
        elif not best_ckpt_path.exists() and not reused_from_baseline:
            evaluated_tag = "last"

        metrics = evaluate_detector(
            model,
            val_loader,
            device,
            num_classes=len(class_names),
            class_names=class_names,
            exclude_classes=("light", "sign"),
        )
        save_confusion_matrix_plot(
            metrics["confusion_matrix"],
            metrics["confusion_matrix_labels"],
            output_dir / f"confusion_matrix_{variant}.png",
            title=f"Confusion Matrix — {variant} ({evaluated_tag}, Ep {best_epoch or epochs}, IoU>=0.50, conf>=0.25)",
        )
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        last_ep_summary = None
        if epoch_history:
            last_rec = epoch_history[-1]
            last_ep_summary = {
                k: last_rec[k]
                for k in ("epoch", "loss", "mAP@0.5", "mAP@0.5:0.95", "precision", "recall", "f1_score", "fps")
                if k in last_rec
            }

        entry = {
            "variant": variant,
            "dataset_mode": ds_mode,
            "backbone": backbone_name,
            "freeze_backbone": freeze_backbone,
            "trainable_backbone_layers": trainable_backbone_layers,
            "input_size": [min_size, max_size],
            "augment": use_augment,
            "effective_batch_size": batch_size * grad_accum,
            "reused_from_baseline": reused_from_baseline,
            "evaluated_checkpoint": evaluated_tag,
            "best_epoch": best_epoch,
            "best_lrp_epoch": best_lrp_epoch,
            "best_molrp_epoch": best_molrp_epoch,
            "split_mode": "official_val" if has_val_split else split_mode,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "classes": class_names,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "loss_history": loss_history,
            "epoch_history": epoch_history,
            "last_epoch_summary": last_ep_summary,
            "metrics": metrics,
            "grad_check": grad_check,
        }
        if hasattr(model, "hdr_layer"):
            entry["hdr_params"] = model.hdr_layer.describe_parameters()

        results[variant] = entry

    if "hdr_irnet" in models_cache:
        _ensure_vis_ref_datasets()
        if "8bit_minmax" in val_ds_cache:
            save_visual_diagnostics(
                models_cache["hdr_irnet"],
                val_ds_cache["hdr_irnet"],
                val_ds_cache["8bit_minmax"],
                output_dir / "hdr_vs_8bit_diagnostics.png",
                device,
            )
            save_visual_gallery(
                models_cache["hdr_irnet"],
                val_ds_cache["hdr_irnet"],
                val_ds_cache["8bit_minmax"],
                output_dir,
                device,
                val_jpg_ds=val_ds_cache.get("8bit_jpg"),
                num_random=6,
                num_high_dr=3,
                num_hotspot=3,
                seed=seed,
            )

    report_json = output_dir / "comparison_results.json"
    report_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write Markdown summary table (primary: best checkpoint, plus Last Ep mAP@0.5 column)
    lines = [
        "| Model / Mod | Veri Modu | Best Ep | mAP@0.5 (Best) | mAP@0.5:0.95 | Precision | Recall | F1 | Son Ep mAP@0.5 | FPS | Son Loss |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in results.items():
        m = r["metrics"]
        last_loss = f"{r['loss_history'][-1]:.4f}" if r.get("loss_history") else "-"
        last_map = f"{r['last_epoch_summary']['mAP@0.5']:.4f}" if r.get("last_epoch_summary") else "-"
        ep_label = f"Ep {r['best_epoch']}" if r.get("best_epoch") else "-"
        if r.get("reused_from_baseline"):
            ep_label += " (cache)"
        lines.append(
            f"| {name} | {r['dataset_mode']} | {ep_label} | {m['mAP@0.5']:.4f} | {m['mAP@0.5:0.95']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | "
            f"{last_map} | {m['fps']:.2f} | {last_loss} |"
        )
    if any("filtered_metrics" in r["metrics"] for r in results.values()):
        lines.extend([
            "",
            "### Ana Sınıflar Raporu (light, sign hariç — Best Checkpoint)",
            "| Model / Mod | Sınıflar | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, r in results.items():
            fm = r["metrics"].get("filtered_metrics")
            if fm:
                lines.append(
                    f"| {name} | {fm['evaluated_classes']} sınıf | {fm['mAP@0.5']:.4f} | {fm['mAP@0.5:0.95']:.4f} | "
                    f"{fm['precision']:.4f} | {fm['recall']:.4f} | {fm['f1_score']:.4f} |"
                )
    summary_md = "\n".join(lines)
    (output_dir / "comparison_table.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="8-bit Baseline vs HDR-IRNet training & comparison")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["8bit_minmax", "hdr_irnet"],
        choices=["8bit_jpg", "8bit_minmax", "8bit_clahe", "hdr_irnet"],
        help="Model/data variants to train and compare",
    )
    parser.add_argument("--root", type=Path, default=None, help="Override FLIR dataset root")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps (e.g. bs=4 x 2 = eff 8)")
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--trainable-backbone-layers", type=int, default=None)
    parser.add_argument("--min-size", type=int, default=None)
    parser.add_argument("--max-size", type=int, default=None)
    parser.add_argument("--no-augment", action="store_true", help="Disable thermal-safe geometric augmentation")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument(
        "--freeze-detector",
        action="store_true",
        help="Freeze entire detector weights (train HDR frontend only, N-AGC plug-and-play mode)",
    )
    parser.add_argument(
        "--init-detector-from",
        type=Path,
        default=None,
        help="Initialize hdr_irnet detector weights from an existing baseline checkpoint (e.g. 8bit_jpg_best.pt)",
    )
    parser.add_argument(
        "--lr-spatial-unet",
        type=float,
        default=None,
        help="Override learning rate for SpatialHDRUNet conv parameters (default: train.lr_spatial_unet or min(lr_hdr, 1e-3))",
    )
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing checkpoints without retraining")
    parser.add_argument("--eval-every-epoch", action="store_true", help="Evaluate and log metrics after every epoch")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from *_resume.pt")
    parser.add_argument(
        "--baseline-ckpt-dir",
        type=Path,
        default=None,
        help="Reusable baseline directory: loads 8bit_* checkpoints if present, else trains & caches them here",
    )
    parser.add_argument(
        "--no-snapshot-every-epoch",
        action="store_true",
        help="Only save epoch_progress snapshots on milestone epochs instead of every epoch",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Stop cleanly after this epoch while preserving the full epochs LR schedule for --resume",
    )
    parser.add_argument(
        "--extend-lr-scale",
        type=float,
        default=0.1,
        help="When --resume extends past a completed CosineLR schedule (e.g. 50->65), scale base LR by this factor for gentle cosine fine-tuning",
    )
    parser.add_argument(
        "--init-full-from",
        type=Path,
        default=None,
        help="Warm-start full HDR-IRNet (hdr_layer + detector) from a prior checkpoint with strict=False (e.g. v5.1 -> v5.2)",
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        default=None,
        choices=["sequence", "frame"],
        help="Validation split mode when official val split is absent ('sequence' prevents video leakage; 'frame' is legacy)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    proj_cfg = cfg.get("project", {})
    data_cfg = cfg.get("data", {})
    det_cfg = cfg.get("detector", {})
    train_cfg = cfg.get("train", {})
    hdr_cfg = cfg.get("hdr_layer", {})

    default_workers = 0 if os.name == "nt" else int(train_cfg.get("num_workers", 2))
    num_workers = args.num_workers if args.num_workers is not None else default_workers

    run_comparison(
        dataset_root=args.root or Path(data_cfg.get("dataset_root", "data/FLIR_ADAS_v2")),
        output_dir=args.out or Path(proj_cfg.get("output_dir", "outputs")),
        variants=args.variants,
        backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
        pretrained_backbone=False if args.no_pretrained else det_cfg.get("pretrained_backbone", True),
        freeze_backbone=args.freeze_backbone or det_cfg.get("freeze_backbone", False),
        freeze_detector=args.freeze_detector or bool(det_cfg.get("freeze_detector", False)),
        init_detector_from=args.init_detector_from,
        init_full_from=args.init_full_from,
        trainable_backbone_layers=(
            args.trainable_backbone_layers
            if args.trainable_backbone_layers is not None
            else int(det_cfg.get("trainable_backbone_layers", 5))
        ),
        min_size=args.min_size or int(det_cfg.get("min_size", 640)),
        max_size=args.max_size or int(det_cfg.get("max_size", 800)),
        epochs=args.epochs or int(train_cfg.get("epochs", 20)),
        batch_size=args.batch_size or int(train_cfg.get("batch_size", 8)),
        grad_accum=args.grad_accum or int(train_cfg.get("grad_accum", 1)),
        warmup_epochs=(
            args.warmup_epochs
            if args.warmup_epochs is not None
            else int(train_cfg.get("warmup_epochs", 2))
        ),
        use_augment=False if args.no_augment else bool(train_cfg.get("augment", True)),
        lr_hdr=float(train_cfg.get("lr_hdr", 0.01)),
        lr_spatial_unet=(
            args.lr_spatial_unet
            if args.lr_spatial_unet is not None
            else (
                float(train_cfg["lr_spatial_unet"])
                if train_cfg.get("lr_spatial_unet") is not None
                else None
            )
        ),
        lr_detector=float(train_cfg.get("lr_detector", 0.0002)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0001)),
        num_workers=num_workers,
        max_train=args.max_train,
        max_val=args.max_val,
        target_classes=data_cfg.get("target_classes"),
        seed=int(proj_cfg.get("seed", 42)),
        use_amp=bool(train_cfg.get("amp", True)),
        hdr_kwargs=hdr_cfg,
        eval_only=args.eval_only,
        eval_every_epoch=args.eval_every_epoch,
        resume=args.resume,
        baseline_ckpt_dir=args.baseline_ckpt_dir,
        snapshot_every_epoch=not args.no_snapshot_every_epoch,
        stop_after_epoch=args.stop_after_epoch,
        extend_lr_scale=args.extend_lr_scale,
        split_mode=args.split_mode or str(data_cfg.get("split_mode", "sequence")),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## DOSYA: `scripts/eval_high_dr.py`

```python
"""Evaluate existing TermalHDR checkpoints across Dynamic-Range (High-DR & Hotspot) val slices.

No retraining required: loads saved `{variant}_{tag}.pt` checkpoints, runs a single inference pass
per variant over the exact deterministic validation split from `train_compare.py`, and slices
predictions across 16-bit dynamic-range regimes (All Val, Normal-DR, High-DR Top 20%/10%,
Robust High-DR Top 20%, and Hotspot Top 20%/10%).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termalhdr.data import FLIRThermalDataset, discover_flir_splits
from termalhdr.data.flir_adas import detection_collate_fn
from termalhdr.data.tiff_io import read_raw_thermal
from termalhdr.eval.metrics import (
    compute_detection_classification_metrics,
    compute_map_metrics,
)
from termalhdr.models import build_detector_experiment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_compare import extract_video_sequence_id, split_ids_by_sequence  # noqa: E402


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _build_aligned_val_datasets(
    splits: Dict[str, Any],
    variants: Sequence[str],
    target_classes: Optional[Sequence[str]],
    seed: int,
    max_val: Optional[int] = None,
    split_mode: str = "frame",
    eval_split: str = "auto",
    skip_empty: bool = False,
) -> Tuple[Dict[str, torch.utils.data.Dataset], Dict[str, List[dict]], List[str]]:
    """Replicate exact common-image_id validation/test split logic from scripts/train_compare.py."""
    unique_modes = list(dict.fromkeys(("16bit" if v == "hdr_irnet" else v) for v in variants))
    if "16bit" not in unique_modes:
        unique_modes.append("16bit")

    if eval_split == "auto":
        split_key = "val" if "val" in splits else "train"
    elif eval_split == "train_holdout":
        if "train" not in splits:
            raise FileNotFoundError("Requested eval_split='train_holdout' but 'train' split is missing.")
        split_key = "train"
    elif eval_split in {"val", "test"}:
        if eval_split not in splits:
            raise FileNotFoundError(
                f"Requested eval_split='{eval_split}' not found in dataset splits {sorted(splits.keys())}."
            )
        split_key = eval_split
    else:
        raise ValueError(f"Unsupported eval_split='{eval_split}'. Choose from auto, val, test, train_holdout.")

    if "8bit_jpg" not in unique_modes and splits[split_key].jpg_dir is not None:
        unique_modes.append("8bit_jpg")

    full_by_mode: Dict[str, FLIRThermalDataset] = {}
    class_names: List[str] = []
    requested_modes = {("16bit" if v == "hdr_irnet" else v) for v in variants} | {"16bit"}
    for dm in unique_modes:
        try:
            ds = FLIRThermalDataset(
                splits[split_key].split_dir,
                mode=dm,
                target_classes=class_names if class_names else target_classes,
                max_samples=None,
                skip_empty=skip_empty,
                tiff_dir=splits[split_key].tiff_dir,
                coco_json=splits[split_key].coco_json,
            )
        except RuntimeError:
            if dm not in requested_modes:
                continue
            raise
        class_names = list(ds.class_names)
        full_by_mode[dm] = ds

    common_ids = sorted(
        set.intersection(*({int(s["image_id"]) for s in ds.samples} for ds in full_by_mode.values()))
    )
    if split_key in {"val", "test"}:
        val_ids = common_ids
    elif split_mode == "sequence":
        id_to_fn = {
            int(s["image_id"]): str(s.get("file_name", ""))
            for s in full_by_mode["16bit"].samples
        }
        _, val_ids, _, _ = split_ids_by_sequence(id_to_fn, common_ids, val_ratio=0.15, seed=seed)
    else:
        perm = torch.randperm(len(common_ids), generator=torch.Generator().manual_seed(seed)).tolist()
        n_val = max(1, int(0.15 * len(perm)))
        val_ids = [common_ids[i] for i in perm[:n_val]]

    if max_val is not None:
        val_ids = val_ids[:max_val]

    val_ds_map: Dict[str, torch.utils.data.Dataset] = {}
    val_samples_map: Dict[str, List[dict]] = {}
    for v in variants:
        dm = "16bit" if v == "hdr_irnet" else v
        base_ds = full_by_mode[dm]
        id_to_idx = {int(s["image_id"]): idx for idx, s in enumerate(base_ds.samples)}
        indices = [id_to_idx[iid] for iid in val_ids]
        val_ds_map[v] = Subset(base_ds, indices)
        val_samples_map[v] = [base_ds.samples[i] for i in indices]

    if "hdr_irnet" not in val_samples_map:
        base_16 = full_by_mode["16bit"]
        id_to_idx_16 = {int(s["image_id"]): idx for idx, s in enumerate(base_16.samples)}
        val_samples_map["_16bit_ref"] = [base_16.samples[id_to_idx_16[iid]] for iid in val_ids]

    return val_ds_map, val_samples_map, class_names


def compute_val_dr_stats(val_16_samples: Sequence[dict]) -> List[Dict[str, Any]]:
    """Compute per-frame 16-bit dynamic range and hotspot statistics."""
    rows: List[Dict[str, Any]] = []
    for pos, rec in enumerate(val_16_samples):
        raw = read_raw_thermal(rec["path"], require_high_bit=True).astype(np.float64)
        min_dn = float(raw.min())
        max_dn = float(raw.max())
        p0_5, p1, p50, p99, p99_5 = [
            float(v) for v in np.percentile(raw, [0.5, 1.0, 50.0, 99.0, 99.5])
        ]
        std_dn = float(raw.std())
        dr_full = max_dn - min_dn
        dr_bits = math.log2(max(dr_full, 0.0) + 1.0)
        dr_robust = p99_5 - p0_5
        hotspot_tail = max_dn - p99
        hotspot_ratio = hotspot_tail / max(p99 - p1, 1.0)
        rows.append(
            {
                "val_pos": pos,
                "image_id": int(rec["image_id"]),
                "file_name": str(rec["file_name"]),
                "min_dn": round(min_dn, 2),
                "p0_5": round(p0_5, 2),
                "p1": round(p1, 2),
                "p50": round(p50, 2),
                "p99": round(p99, 2),
                "p99_5": round(p99_5, 2),
                "max_dn": round(max_dn, 2),
                "std_dn": round(std_dn, 2),
                "dr_full": round(dr_full, 2),
                "dr_bits": round(dr_bits, 3),
                "dr_robust": round(dr_robust, 2),
                "hotspot_tail": round(hotspot_tail, 2),
                "hotspot_ratio": round(hotspot_ratio, 4),
                "num_gt_boxes": len(rec["objects"]),
            }
        )
    return rows


def build_dr_slices(dr_rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, set], Dict[str, Any]]:
    """Build named image_id subsets for DR regimes plus cutoff metadata."""
    dr_full = np.array([r["dr_full"] for r in dr_rows], dtype=np.float64)
    dr_robust = np.array([r["dr_robust"] for r in dr_rows], dtype=np.float64)
    hotspot_ratio = np.array([r["hotspot_ratio"] for r in dr_rows], dtype=np.float64)

    cutoffs = {
        "dr_full_p50": float(np.percentile(dr_full, 50)),
        "dr_full_p80": float(np.percentile(dr_full, 80)),
        "dr_full_p90": float(np.percentile(dr_full, 90)),
        "dr_robust_p80": float(np.percentile(dr_robust, 80)),
        "hotspot_ratio_p80": float(np.percentile(hotspot_ratio, 80)),
        "hotspot_ratio_p90": float(np.percentile(hotspot_ratio, 90)),
    }

    slices = {
        "all_val": {r["image_id"] for r in dr_rows},
        "normal_dr_bottom50": {r["image_id"] for r in dr_rows if r["dr_full"] <= cutoffs["dr_full_p50"]},
        "high_dr_top20": {r["image_id"] for r in dr_rows if r["dr_full"] >= cutoffs["dr_full_p80"]},
        "high_dr_top10": {r["image_id"] for r in dr_rows if r["dr_full"] >= cutoffs["dr_full_p90"]},
        "robust_hdr_top20": {r["image_id"] for r in dr_rows if r["dr_robust"] >= cutoffs["dr_robust_p80"]},
        "hotspot_top20": {r["image_id"] for r in dr_rows if r["hotspot_ratio"] >= cutoffs["hotspot_ratio_p80"]},
        "hotspot_top10": {r["image_id"] for r in dr_rows if r["hotspot_ratio"] >= cutoffs["hotspot_ratio_p90"]},
    }
    return slices, cutoffs


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    val_ds: torch.utils.data.Dataset,
    val_samples: Sequence[dict],
    device: torch.device,
    batch_size: int,
    score_threshold: float = 0.05,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, Dict[str, np.ndarray]], float]:
    """Run a single inference pass and return predictions & GT keyed by image_id."""
    model.eval()
    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )
    preds_by_id: Dict[int, Dict[str, np.ndarray]] = {}
    gts_by_id: Dict[int, Dict[str, np.ndarray]] = {}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    cursor = 0
    total_frames = len(val_samples)
    next_log = 300
    for images, targets in loader:
        dev_images = [img.to(device, non_blocking=True) for img in images]
        outputs = model(dev_images)
        for out, tgt in zip(outputs, targets):
            img_id = int(val_samples[cursor]["image_id"])
            cursor += 1
            keep = out["scores"] >= score_threshold
            preds_by_id[img_id] = {
                "boxes": out["boxes"][keep].detach().cpu().numpy(),
                "scores": out["scores"][keep].detach().cpu().numpy(),
                "labels": out["labels"][keep].detach().cpu().numpy(),
            }
            gts_by_id[img_id] = {
                "boxes": tgt["boxes"].detach().cpu().numpy(),
                "labels": tgt["labels"].detach().cpu().numpy(),
            }
        if cursor >= next_log and cursor < total_frames:
            dt = max(time.perf_counter() - t0, 1e-6)
            print(f"    ... {cursor}/{total_frames} kare ({cursor / dt:.1f} FPS)", flush=True)
            next_log += 300

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    fps = float(cursor / elapsed)
    return preds_by_id, gts_by_id, fps


def score_slice(
    preds_by_id: Dict[int, Dict[str, np.ndarray]],
    gts_by_id: Dict[int, Dict[str, np.ndarray]],
    image_ids: set,
    class_names: Sequence[str],
    exclude_classes: Sequence[str] = ("light", "sign"),
) -> Dict[str, Any]:
    """Compute 8-class and filtered 6-class mAP/P/R/F1 metrics for a subset of image_ids."""
    ordered_ids = sorted(iid for iid in image_ids if iid in preds_by_id and iid in gts_by_id)
    preds = [preds_by_id[iid] for iid in ordered_ids]
    gts = [gts_by_id[iid] for iid in ordered_ids]

    m_all = compute_map_metrics(preds, gts, num_classes=len(class_names))
    m_all.update(
        compute_detection_classification_metrics(
            preds,
            gts,
            num_classes=len(class_names),
            class_names=class_names,
            iou_threshold=0.50,
            conf_threshold=0.25,
        )
    )
    m_all.pop("confusion_matrix", None)
    m_all.pop("confusion_matrix_labels", None)
    m_all["frames"] = len(ordered_ids)
    m_all["gt_boxes"] = int(sum(len(g["labels"]) for g in gts))

    # Main classes (exclude light, sign)
    excluded = {c.strip().lower() for c in exclude_classes}
    kept_pairs = [
        (idx + 1, name)
        for idx, name in enumerate(class_names)
        if name.strip().lower() not in excluded
    ]
    remap = {old_id: new_idx + 1 for new_idx, (old_id, _) in enumerate(kept_pairs)}
    kept_names = [name for _, name in kept_pairs]

    def _filter(records: Sequence[Dict[str, np.ndarray]], has_scores: bool) -> List[Dict[str, np.ndarray]]:
        out = []
        for rec in records:
            labels = rec["labels"]
            mask = np.isin(labels, list(remap.keys()))
            new_labels = np.array([remap[int(l)] for l in labels[mask]], dtype=labels.dtype)
            item = {"boxes": rec["boxes"][mask], "labels": new_labels}
            if has_scores:
                item["scores"] = rec["scores"][mask]
            out.append(item)
        return out

    f_preds = _filter(preds, has_scores=True)
    f_gts = _filter(gts, has_scores=False)
    m_main = compute_map_metrics(f_preds, f_gts, num_classes=len(kept_names))
    m_main.update(
        compute_detection_classification_metrics(
            f_preds,
            f_gts,
            num_classes=len(kept_names),
            class_names=kept_names,
            iou_threshold=0.50,
            conf_threshold=0.25,
        )
    )
    m_main.pop("confusion_matrix", None)
    m_main.pop("confusion_matrix_labels", None)
    m_main["frames"] = len(ordered_ids)
    m_main["gt_boxes"] = int(sum(len(g["labels"]) for g in f_gts))

    return {"all_8": m_all, "main_6": m_main}


def save_dr_distribution_plot(
    dr_rows: Sequence[Dict[str, Any]],
    cutoffs: Dict[str, float],
    out_path: Path,
) -> None:
    dr_full = [r["dr_full"] for r in dr_rows]
    dr_bits = [r["dr_bits"] for r in dr_rows]
    dr_robust = [r["dr_robust"] for r in dr_rows]
    hotspot = [min(r["hotspot_ratio"], np.percentile([x["hotspot_ratio"] for x in dr_rows], 99)) for r in dr_rows]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.0))
    axes[0].hist(dr_full, bins=40, color="#2b6cb0", alpha=0.85)
    axes[0].axvline(cutoffs["dr_full_p50"], color="gray", ls="--", label=f"P50={cutoffs['dr_full_p50']:.0f}")
    axes[0].axvline(cutoffs["dr_full_p80"], color="orange", ls="--", label=f"P80={cutoffs['dr_full_p80']:.0f}")
    axes[0].axvline(cutoffs["dr_full_p90"], color="red", ls="--", label=f"P90={cutoffs['dr_full_p90']:.0f}")
    axes[0].set_title("Full DR (max - min DN)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].hist(dr_bits, bins=30, color="#2f855a", alpha=0.85)
    axes[1].axvline(8.0, color="red", ls="--", label="8-bit tavanı (256)")
    axes[1].set_title("Effective Bit Depth log2(DR+1)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].hist(dr_robust, bins=40, color="#6b46c1", alpha=0.85)
    axes[2].axvline(cutoffs["dr_robust_p80"], color="orange", ls="--", label=f"P80={cutoffs['dr_robust_p80']:.0f}")
    axes[2].set_title("Robust DR (P99.5 - P0.5)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    axes[3].hist(hotspot, bins=40, color="#c53030", alpha=0.85)
    axes[3].axvline(cutoffs["hotspot_ratio_p80"], color="orange", ls="--", label=f"P80={cutoffs['hotspot_ratio_p80']:.2f}")
    axes[3].axvline(cutoffs["hotspot_ratio_p90"], color="black", ls="--", label=f"P90={cutoffs['hotspot_ratio_p90']:.2f}")
    axes[3].set_title("Hotspot Ratio (max-P99)/(P99-P1)")
    axes[3].legend(fontsize=8)
    axes[3].grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_slice_comparison_plot(
    results: Dict[str, Dict[str, Any]],
    variants: Sequence[str],
    slice_order: Sequence[str],
    tag: str,
    out_path: Path,
) -> None:
    colors = {"8bit_jpg": "#718096", "8bit_minmax": "#3182ce", "hdr_irnet": "#e53e3e"}
    x = np.arange(len(slice_order))
    width = 0.25

    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5), sharex=True)
    specs = [
        ("all_8", "mAP@0.5", "All 8 Classes — mAP@0.5"),
        ("all_8", "mAP@0.5:0.95", "All 8 Classes — mAP@0.5:0.95"),
        ("all_8", "f1_score", "All 8 Classes — F1"),
        ("main_6", "mAP@0.5", "Main 6 Classes — mAP@0.5"),
        ("main_6", "mAP@0.5:0.95", "Main 6 Classes — mAP@0.5:0.95"),
        ("main_6", "f1_score", "Main 6 Classes — F1"),
    ]
    for ax, (grp, metric_key, title) in zip(axes.flat, specs):
        for i, v in enumerate(variants):
            vals = [results[s][v][grp][metric_key] for s in slice_order]
            offset = (i - (len(variants) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width, label=v, color=colors.get(v, None), alpha=0.9)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.0, min(1.0, max(0.75, ax.get_ylim()[1] + 0.08)))
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks(x)
        ax.set_xticklabels(slice_order, rotation=28, ha="right", fontsize=8.5)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f"TermalHDR Dynamic-Range Slice Evaluation ({tag} checkpoints)", fontsize=13, y=0.995)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_visual_examples(
    dr_rows: Sequence[Dict[str, Any]],
    val_ds_map: Dict[str, torch.utils.data.Dataset],
    val_id_to_pos: Dict[str, Dict[int, int]],
    preds_map: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    gts_map: Dict[int, Dict[str, np.ndarray]],
    hdr_model: Optional[torch.nn.Module],
    class_names: Sequence[str],
    device: torch.device,
    out_path: Path,
    conf_thr: float = 0.35,
) -> None:
    """Plot 2 highest-DR + 2 highest-hotspot frames with GT vs model detections."""
    variants_order = [v for v in ("8bit_jpg", "8bit_minmax", "hdr_irnet") if v in val_ds_map]
    eligible = [
        r for r in dr_rows
        if r["image_id"] in gts_map and all(r["image_id"] in val_id_to_pos[v] for v in variants_order)
    ]
    by_dr = sorted(eligible, key=lambda r: r["dr_full"], reverse=True)
    by_hot = sorted(eligible, key=lambda r: r["hotspot_ratio"], reverse=True)

    picked: List[Tuple[str, Dict[str, Any]]] = []
    seen: set = set()
    for r in by_dr:
        if r["num_gt_boxes"] >= 3 and r["image_id"] not in seen:
            picked.append(("High-DR", r))
            seen.add(r["image_id"])
            if len(picked) == 2:
                break
    for r in by_hot:
        if r["num_gt_boxes"] >= 3 and r["image_id"] not in seen:
            picked.append(("Hotspot", r))
            seen.add(r["image_id"])
            if len(picked) == 4:
                break

    if not picked:
        return

    fig, axes = plt.subplots(
        len(picked),
        len(variants_order),
        figsize=(6.0 * len(variants_order), 4.4 * len(picked)),
        squeeze=False,
    )

    for row_idx, (kind, r) in enumerate(picked):
        iid = r["image_id"]
        gt = gts_map[iid]
        for col_idx, v in enumerate(variants_order):
            ax = axes[row_idx, col_idx]
            pos = val_id_to_pos[v][iid]
            img_t, _ = val_ds_map[v][pos]
            if v == "hdr_irnet" and hdr_model is not None:
                pseudo = hdr_model.encode_pseudo_rgb([img_t.to(device)])[0].detach().cpu().numpy()
                img_np = np.clip(pseudo.transpose(1, 2, 0), 0.0, 1.0)
            else:
                img_np = np.clip(img_t.numpy().transpose(1, 2, 0), 0.0, 1.0)
            ax.imshow(img_np)

            # GT boxes (green dashed)
            for box in gt["boxes"]:
                x1, y1, x2, y2 = box
                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, linewidth=1.2, edgecolor="#00ff88", facecolor="none", linestyle="--"
                    )
                )
            # Predicted boxes (red/yellow solid)
            pr = preds_map[v][iid]
            keep = pr["scores"] >= conf_thr
            n_pred = int(keep.sum())
            for box, lbl, sc in zip(pr["boxes"][keep], pr["labels"][keep], pr["scores"][keep]):
                x1, y1, x2, y2 = box
                cname = class_names[int(lbl) - 1] if 1 <= int(lbl) <= len(class_names) else str(lbl)
                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, linewidth=1.3, edgecolor="#ff3b30", facecolor="none"
                    )
                )
                ax.text(
                    x1, max(y1 - 2, 6), f"{cname}:{sc:.2f}",
                    color="white", fontsize=6.5,
                    bbox=dict(facecolor="#ff3b30", alpha=0.65, pad=0.8, edgecolor="none"),
                )

            if col_idx == 0:
                ax.set_ylabel(
                    f"[{kind}] id={iid}\nDR={r['dr_full']:.0f} ({r['dr_bits']:.1f}b)\nHot={r['hotspot_ratio']:.2f} | GT={len(gt['boxes'])}",
                    fontsize=8.5,
                )
            ax.set_title(f"{v} (pred={n_pred}, GT={len(gt['boxes'])})", fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Green dashed = GT | Red solid = Predictions (conf >= 0.35)", fontsize=11, y=0.995)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def format_markdown_summary(
    results: Dict[str, Dict[str, Any]],
    variants: Sequence[str],
    slice_order: Sequence[str],
    cutoffs: Dict[str, float],
    tag: str,
    eval_split: str = "val",
) -> str:
    lines = [
        f"# TermalHDR High-DR Alt-Küme Değerlendirmesi (`*_{tag}.pt`, split=`{eval_split}`)",
        "",
        f"## Dinamik Aralık Eşikleri (16-bit `{eval_split}` Seti)",
        f"- `dr_full = max - min`: P50=`{cutoffs['dr_full_p50']:.0f}`, P80 (Top %20)=`{cutoffs['dr_full_p80']:.0f}`, P90 (Top %10)=`{cutoffs['dr_full_p90']:.0f}` DN",
        f"- `dr_robust = P99.5 - P0.5`: P80 (Top %20)=`{cutoffs['dr_robust_p80']:.0f}` DN",
        f"- `hotspot_ratio = (max - P99)/(P99 - P1)`: P80 (Top %20)=`{cutoffs['hotspot_ratio_p80']:.3f}`, P90 (Top %10)=`{cutoffs['hotspot_ratio_p90']:.3f}`",
        "",
    ]

    for grp, grp_title in [("all_8", "Tüm 8 Sınıf"), ("main_6", "Ana 6 Sınıf (light, sign hariç)")]:
        lines.extend([
            f"## {grp_title}",
            "| Dilim | Kare | GT Kutu | `8bit_jpg` mAP@0.5 / F1 | `8bit_minmax` mAP@0.5 / F1 | `hdr_irnet` mAP@0.5 / F1 | `Δ mAP@0.5` (HDR-MinMax) | `Δ mAP@0.5:0.95` (HDR-MinMax) | `Δ F1` (HDR-MinMax) |",
            "| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |",
        ])
        for s in slice_order:
            s_res = results[s]
            ref_v = variants[0]
            frames = s_res[ref_v][grp]["frames"]
            gt_boxes = s_res[ref_v][grp]["gt_boxes"]

            def _cell(v: str) -> str:
                if v not in s_res:
                    return "-"
                m = s_res[v][grp]
                return f"`{m['mAP@0.5']:.4f}` / `{m['f1_score']:.4f}`"

            if "hdr_irnet" in s_res and "8bit_minmax" in s_res:
                mh = s_res["hdr_irnet"][grp]
                mm = s_res["8bit_minmax"][grp]
                d_map50 = f"{mh['mAP@0.5'] - mm['mAP@0.5']:+.4f}"
                d_map95 = f"{mh['mAP@0.5:0.95'] - mm['mAP@0.5:0.95']:+.4f}"
                d_f1 = f"{mh['f1_score'] - mm['f1_score']:+.4f}"
            else:
                d_map50 = d_map95 = d_f1 = "-"

            lines.append(
                f"| `{s}` | {frames} | {gt_boxes} | {_cell('8bit_jpg')} | {_cell('8bit_minmax')} | {_cell('hdr_irnet')} | {d_map50} | {d_map95} | {d_f1} |"
            )
        lines.append("")

        # mAP@0.5:0.95 dedicated mini-table
        lines.extend([
            f"### {grp_title} — `mAP@0.5:0.95` Detayı",
            "| Dilim | `8bit_jpg` | `8bit_minmax` | `hdr_irnet` | Lider |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ])
        for s in slice_order:
            s_res = results[s]
            vals = {v: s_res[v][grp]["mAP@0.5:0.95"] for v in variants if v in s_res}
            leader = max(vals, key=vals.get) if vals else "-"
            lines.append(
                f"| `{s}` | {vals.get('8bit_jpg', 0.0):.4f} | {vals.get('8bit_minmax', 0.0):.4f} | {vals.get('hdr_irnet', 0.0):.4f} | **{leader}** |"
            )
        lines.append("")

    # Per-class F1 breakdown on high_dr_top20 and hotspot_top20
    for focus_slice in ("high_dr_top20", "hotspot_top20"):
        if focus_slice not in results:
            continue
        lines.extend([
            f"## Sınıf Bazlı F1 — `{focus_slice}`",
            "| Sınıf | `8bit_jpg` F1 | `8bit_minmax` F1 | `hdr_irnet` F1 | `Δ` (HDR-MinMax) | Destek (GT) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        ref_pc = results[focus_slice][variants[0]]["all_8"]["per_class"]
        for cname in ref_pc.keys():
            f_jpg = results[focus_slice].get("8bit_jpg", {}).get("all_8", {}).get("per_class", {}).get(cname, {}).get("f1", 0.0)
            f_mm = results[focus_slice].get("8bit_minmax", {}).get("all_8", {}).get("per_class", {}).get(cname, {}).get("f1", 0.0)
            f_hdr = results[focus_slice].get("hdr_irnet", {}).get("all_8", {}).get("per_class", {}).get(cname, {}).get("f1", 0.0)
            sup = ref_pc[cname]["support"]
            lines.append(
                f"| `{cname}` | {f_jpg:.4f} | {f_mm:.4f} | {f_hdr:.4f} | {f_hdr - f_mm:+.4f} | {sup} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_high_dr_eval(
    *,
    dataset_root: Path,
    ckpt_dir: Path,
    out_dir: Path,
    config_path: Path,
    variants: Sequence[str] = ("8bit_jpg", "8bit_minmax", "hdr_irnet"),
    ckpt_tags: Sequence[str] = ("last", "best"),
    batch_size: int = 16,
    max_val: Optional[int] = None,
    baseline_ckpt_dir: Optional[Path] = None,
    split_mode: str = "sequence",
    eval_split: str = "auto",
    skip_empty: bool = False,
) -> None:
    if eval_split == "test" and skip_empty:
        raise ValueError("skip_empty=True is forbidden when eval_split='test'; all 3,749 frames must be evaluated.")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proj_cfg = cfg.get("project", {})
    data_cfg = cfg.get("data", {})
    det_cfg = cfg.get("detector", {})
    hdr_cfg = cfg.get("hdr_layer", {})

    seed = int(proj_cfg.get("seed", 42))
    target_classes = data_cfg.get("target_classes")
    backbone_name = det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2")
    freeze_backbone = bool(det_cfg.get("freeze_backbone", False))
    trainable_backbone_layers = int(det_cfg.get("trainable_backbone_layers", 5))
    min_size = int(det_cfg.get("min_size", 640))
    max_size = int(det_cfg.get("max_size", 800))

    splits = discover_flir_splits(dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Device={device} | eval_split={eval_split} | ckpt_dir={ckpt_dir} | out_dir={out_dir}")
    print("[INFO] 16-bit değerlendirme seti dinamik aralık istatistikleri hesaplanıyor...")

    val_ds_map, val_samples_map, class_names = _build_aligned_val_datasets(
        splits,
        variants,
        target_classes,
        seed,
        max_val=max_val,
        split_mode=split_mode,
        eval_split=eval_split,
        skip_empty=skip_empty,
    )
    val_id_to_pos: Dict[str, Dict[int, int]] = {
        v: {int(s["image_id"]): idx for idx, s in enumerate(samples)}
        for v, samples in val_samples_map.items()
        if not v.startswith("_")
    }

    # Ensure we always compute DR stats from 16bit samples
    val_16_samples = val_samples_map.get("hdr_irnet") or val_samples_map["_16bit_ref"]
    expected_ids = {int(s["image_id"]) for s in val_16_samples}
    id_to_seq = {
        int(s["image_id"]): extract_video_sequence_id(str(s.get("file_name", "")))
        for s in val_16_samples
    }
    n_empty_frames = sum(1 for s in val_16_samples if len(s.get("objects", [])) == 0)
    print(
        f"[INFO] Split='{eval_split}' (skip_empty={skip_empty}): {len(expected_ids)} kare "
        f"({n_empty_frames} boş kare, {len(set(id_to_seq.values()))} video sekansı)"
    )
    if eval_split == "test":
        assert len(expected_ids) == 3749 and len(set(id_to_seq.values())) == 8, (
            f"Official video_thermal_test integrity check failed: expected 3749 frames and 8 videos, "
            f"got {len(expected_ids)} frames and {len(set(id_to_seq.values()))} videos."
        )

    dr_rows = compute_val_dr_stats(val_16_samples)
    slices, cutoffs = build_dr_slices(dr_rows)
    slice_order = [
        "all_val",
        "normal_dr_bottom50",
        "high_dr_top20",
        "high_dr_top10",
        "robust_hdr_top20",
        "hotspot_top20",
        "hotspot_top10",
    ]

    # Save val_dr_stats.csv & distribution plot
    csv_path = out_dir / "val_dr_stats.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(dr_rows)
    save_dr_distribution_plot(dr_rows, cutoffs, out_dir / "dr_distribution.png")
    print(f"[OK] {len(dr_rows)} val karesi tarandı -> {csv_path.name}, dr_distribution.png")
    for s in slice_order:
        print(f"     slice={s:<20s} -> {len(slices[s]):4d} kare")

    for tag in ckpt_tags:
        print(f"\n==================== CHECKPOINT: *_{tag}.pt ====================")
        preds_map: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
        gts_ref: Dict[int, Dict[str, np.ndarray]] = {}
        fps_map: Dict[str, float] = {}
        hdr_model_for_vis: Optional[torch.nn.Module] = None

        for v in variants:
            ckpt_path = ckpt_dir / f"{v}_{tag}.pt"
            if not ckpt_path.exists() and v != "hdr_irnet" and baseline_ckpt_dir is not None:
                alt = baseline_ckpt_dir / f"{v}_{tag}.pt"
                if alt.exists():
                    ckpt_path = alt
                elif tag == "last" and (baseline_ckpt_dir / f"{v}_best.pt").exists():
                    ckpt_path = baseline_ckpt_dir / f"{v}_best.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint bulunamadı: {ckpt_path} (baseline_ckpt_dir={baseline_ckpt_dir})"
                )

            ckpt_sha256 = _sha256_file(ckpt_path)
            cache_meta = {
                "eval_split": eval_split,
                "ckpt_sha256": ckpt_sha256,
                "skip_empty": bool(skip_empty),
                "n_frames": len(expected_ids),
            }
            pred_cache_path = out_dir / f"_preds_cache_{v}_{tag}.pt"
            model, _ = build_detector_experiment(
                variant=v,
                num_classes=len(class_names),
                backbone_name=backbone_name,
                pretrained_backbone=False,
                freeze_backbone=freeze_backbone,
                trainable_backbone_layers=trainable_backbone_layers,
                min_size=min_size,
                max_size=max_size,
                hdr_kwargs=hdr_cfg,
            )
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state)
            model.to(device)

            cache_valid = False
            if pred_cache_path.exists():
                cached = torch.load(pred_cache_path, map_location="cpu", weights_only=False)
                c_preds = cached.get("preds_by_id", {}) if isinstance(cached, dict) else {}
                c_gts = cached.get("gts_by_id", {}) if isinstance(cached, dict) else {}
                c_meta = cached.get("meta") if isinstance(cached, dict) else None
                if (
                    isinstance(c_meta, dict)
                    and set(c_preds.keys()) == expected_ids
                    and set(c_gts.keys()) == expected_ids
                    and c_meta.get("eval_split") == eval_split
                    and c_meta.get("ckpt_sha256") == ckpt_sha256
                    and c_meta.get("skip_empty") is bool(skip_empty)
                ):
                    preds_by_id = c_preds
                    gts_by_id = c_gts
                    fps = float(cached["fps"])
                    cache_valid = True
                    print(
                        f"  [{v}_{tag}] önbellekten yüklendi (sha256={ckpt_sha256[:12]}): "
                        f"{len(preds_by_id)} kare | {fps:.1f} FPS",
                        flush=True,
                    )
                else:
                    print(
                        f"  [WARN] [{v}_{tag}] önbellek meta/ID uyuşmazlığı, yeniden hesaplanıyor...",
                        flush=True,
                    )

            if not cache_valid:
                t0 = time.perf_counter()
                preds_by_id, gts_by_id, fps = collect_predictions(
                    model,
                    val_ds_map[v],
                    val_samples_map[v],
                    device=device,
                    batch_size=batch_size,
                )
                torch.save(
                    {"preds_by_id": preds_by_id, "gts_by_id": gts_by_id, "fps": fps, "meta": cache_meta},
                    pred_cache_path,
                )
                print(
                    f"  [{v}_{tag}] inference bitti (sha256={ckpt_sha256[:12]}): "
                    f"{len(preds_by_id)} kare | {fps:.1f} FPS ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

            preds_map[v] = preds_by_id
            gts_ref = gts_by_id
            fps_map[v] = fps

            if v == "hdr_irnet":
                hdr_model_for_vis = model
            else:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        slice_results: Dict[str, Dict[str, Any]] = {}
        for s in slice_order:
            slice_results[s] = {}
            for v in variants:
                slice_results[s][v] = score_slice(
                    preds_map[v], gts_ref, slices[s], class_names=class_names
                )
                slice_results[s][v]["fps"] = round(fps_map[v], 2)

        payload = {
            "checkpoint_tag": tag,
            "variants": list(variants),
            "classes": class_names,
            "cutoffs": cutoffs,
            "slices": slice_results,
        }
        (out_dir / f"high_dr_results_{tag}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        summary_md = format_markdown_summary(
            slice_results, variants, slice_order, cutoffs, tag, eval_split=eval_split
        )
        (out_dir / f"high_dr_summary_{tag}.md").write_text(summary_md, encoding="utf-8")
        save_slice_comparison_plot(
            slice_results, variants, slice_order, tag, out_dir / f"high_dr_comparison_{tag}.png"
        )
        save_visual_examples(
            dr_rows,
            val_ds_map,
            val_id_to_pos,
            preds_map,
            gts_ref,
            hdr_model_for_vis,
            class_names,
            device,
            out_dir / f"high_dr_visual_examples_{tag}.png",
        )
        if hdr_model_for_vis is not None:
            del hdr_model_for_vis
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print("\n" + summary_md)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="High-DR & Hotspot slice evaluation for TermalHDR checkpoints")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--root", type=Path, default=None, help="FLIR dataset root")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Directory with {variant}_{tag}.pt checkpoints")
    parser.add_argument(
        "--baseline-ckpt-dir",
        type=Path,
        default=None,
        help="Optional fallback directory for reusable 8bit_* baseline checkpoints",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: <ckpt-dir>/high_dr_eval)")
    parser.add_argument("--variants", nargs="+", default=["8bit_jpg", "8bit_minmax", "hdr_irnet"])
    parser.add_argument(
        "--tags",
        nargs="+",
        default=["last", "best"],
        choices=["last", "best", "best_lrp", "best_molrp"],
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="auto",
        choices=["auto", "val", "test", "train_holdout"],
        help="Evaluation split ('val' for official images_thermal_val, 'test' for video_thermal_test)",
    )
    parser.add_argument("--split-mode", type=str, default="sequence", choices=["sequence", "frame"])
    parser.add_argument("--skip-empty", action="store_true", help="Skip 0-GT frames (default False: keep empty frames)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-val", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    dataset_root = args.root or Path(cfg.get("data", {}).get("dataset_root", "data/FLIR_ADAS_v2"))
    out_dir = args.out or (args.ckpt_dir / "high_dr_eval")

    run_high_dr_eval(
        dataset_root=dataset_root,
        ckpt_dir=args.ckpt_dir,
        out_dir=out_dir,
        config_path=args.config,
        variants=args.variants,
        ckpt_tags=args.tags,
        batch_size=args.batch_size,
        max_val=args.max_val,
        baseline_ckpt_dir=args.baseline_ckpt_dir,
        split_mode=args.split_mode,
        eval_split=args.eval_split,
        skip_empty=bool(args.skip_empty),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## DOSYA: `scripts/eval_literature_final.py`

```python
"""TermalHDR — Final Literature Evaluation Suite.

Evaluates trained TermalHDR ResNet-50 FPN v2 models (official leak-free 50-ep models or legacy Phase-1 archive)
on official FLIR ADAS v2 validation (`images_thermal_val`) or independent test (`video_thermal_test`) splits across:
  - 7 Dynamic-Range slices (all_val, normal_dr_bottom50, high_dr_top20, high_dr_top10,
    robust_hdr_top20, hotspot_top20, hotspot_top10) + slice video composition
  - Per-video breakdown (`per_video_summary.csv`), Leave-One-Video-Out (LOVO), and video-level exact sign-flip
  - 3 Class groups (all_8, main_6, vru_3)
  - Literature metrics:
      A. LRP (Oksuz et al., ECCV 2018 / TPAMI 2021): moLRP, oLRP_Loc/FP/FN, s*, uLRP@0.50, VRU-LRP
      B. TIDE-Style FP-Suppression dAP (inspired by Bolya et al., ECCV 2020) + TIDE-Lite@0.50
      C. FLIR-Adapted ADAS VRU MR^-2 (LAMR over [1e-2, 1e0] FPPI, no occlusion/ignore subset)
      D. 101-Point COCO-Style AP (mAP@0.5, mAP@0.5:0.95, AP_S/AP_M/AP_L, F1@0.25 & F1@0.50)
      E. Sequence-Clustered & Time-Blocked Paired Bootstrap (B=1,000, 95% CI & two-sided p-value)
  - 5 publication-quality figures (fig1..fig5) + CSV + JSON + Markdown summary.

Crash-safe & verified cache:
  - Stage A dumps each model's predictions atomically to predictions_cache/<key>.pt with
    {split, ckpt_sha256, skip_empty} verification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_high_dr import (  # noqa: E402
    _build_aligned_val_datasets,
    build_dr_slices,
    collect_predictions,
    compute_val_dr_stats,
)
from train_compare import extract_video_sequence_id  # noqa: E402
from termalhdr.data import discover_flir_splits  # noqa: E402
from termalhdr.eval.metrics import (  # noqa: E402
    _box_iou_np,
    _compute_ap_101,
    compute_detection_classification_metrics,
    compute_map_metrics,
)
from termalhdr.models import build_detector_experiment  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "FLIR_ADAS_v2"
DEFAULT_DRIVE_OUT = Path(r"G:\Drive'ım\TermalHDR_Colab_Outputs")
DEFAULT_OUT_DIR = REPO_ROOT.parents[1] / "Deney_Sonuclari" / "final_literature_eval"
DEFAULT_DR_CSV = DEFAULT_DRIVE_OUT / "run_v51_resnet50_50ep" / "high_dr_eval" / "val_dr_stats.csv"

SLICE_ORDER = [
    "all_val",
    "normal_dr_bottom50",
    "high_dr_top20",
    "high_dr_top10",
    "robust_hdr_top20",
    "hotspot_top20",
    "hotspot_top10",
]

SLICE_BASE_LABELS = {
    "all_val": "All {split_lbl}\n({n:,})",
    "normal_dr_bottom50": "Normal DR\n≤P50 ({n:,})",
    "high_dr_top20": "High DR\nTop 20% ({n:,})",
    "high_dr_top10": "High DR\nTop 10% ({n:,})",
    "robust_hdr_top20": "Robust HDR\nTop 20% ({n:,})",
    "hotspot_top20": "Hotspot\nTop 20% ({n:,})",
    "hotspot_top10": "Hotspot\nTop 10% ({n:,})",
}


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _format_slice_labels(results: Dict[str, Any], first_model_key: str) -> Dict[str, str]:
    split_lbl = str(results.get("meta", {}).get("split_display", "Eval"))
    out: Dict[str, str] = {}
    for s in SLICE_ORDER:
        n = int(results["slices"][s][first_model_key]["all_8"]["frames"])
        out[s] = SLICE_BASE_LABELS[s].format(split_lbl=split_lbl, n=n)
    return out


def _model_plot_style(sp: "ModelSpec") -> Tuple[float, str, float]:
    """Generalized line style for both Phase-2 official models and Phase-1 legacy models."""
    if sp.variant == "8bit_jpg":
        return 2.3, "--", 0.92
    if sp.variant == "8bit_minmax":
        return 2.1, ":", 0.90
    if sp.key.startswith("v6_1"):
        return 2.8, "-", 0.98
    if sp.key.startswith("v5_2_2_1"):
        return 2.4, "-.", 0.94
    if sp.key in ("v5_1", "v5_2", "v5_2_2", "v5_2_2_cd", "v6_0", "v6_0_lrp"):
        return 2.4, "-", 0.92
    return 1.4, "-", 0.72

VRU_CLASSES = ("person", "bike", "motor")
EXCLUDE_MAIN6 = ("light", "sign")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    variant: str  # "8bit_jpg" | "8bit_minmax" | "hdr_irnet"
    config_rel: str
    ckpt_rel: str
    drive_cache_rel: Optional[str]
    color: str
    optional: bool = False


def get_model_registry() -> List[ModelSpec]:
    return [
        ModelSpec(
            key="8bit_jpg",
            label="8-bit JPG (FLIR ISP)",
            variant="8bit_jpg",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_jpg_best.pt",
            drive_cache_rel="run_v51_resnet50_50ep/high_dr_eval/_preds_cache_8bit_jpg_best.pt",
            color="#64748b",
        ),
        ModelSpec(
            key="8bit_jpg_ep50",
            label="8-bit JPG (FLIR ISP, Ep50 Last)",
            variant="8bit_jpg",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_jpg_last.pt",
            drive_cache_rel=None,
            color="#334155",
            optional=True,
        ),
        ModelSpec(
            key="8bit_minmax",
            label="8-bit MinMax (14-bit Lin)",
            variant="8bit_minmax",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_minmax_best.pt",
            drive_cache_rel="run_v51_resnet50_50ep/high_dr_eval/_preds_cache_8bit_minmax_best.pt",
            color="#0ea5e9",
        ),
        ModelSpec(
            key="8bit_minmax_ep50",
            label="8-bit MinMax (14-bit Lin, Ep50 Last)",
            variant="8bit_minmax",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="baselines_50ep/8bit_minmax_last.pt",
            drive_cache_rel=None,
            color="#0369a1",
            optional=True,
        ),
        ModelSpec(
            key="v4_0",
            label="HDR-IRNet v4.0 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v4_gamma_dde.yaml",
            ckpt_rel="run_v4_hdr_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v4_hdr_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#a855f7",
        ),
        ModelSpec(
            key="v4_1",
            label="HDR-IRNet v4.1 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v41_resnet50.yaml",
            ckpt_rel="run_v41_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#ec4899",
        ),
        ModelSpec(
            key="v4_2",
            label="HDR-IRNet v4.2 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v42_resnet50.yaml",
            ckpt_rel="run_v42_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#f97316",
        ),
        ModelSpec(
            key="v5_0",
            label="HDR-IRNet v5.0 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v50_resnet50.yaml",
            ckpt_rel="run_v50_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#eab308",
        ),
        ModelSpec(
            key="v5_1",
            label="HDR-IRNet v5.1 (50ep)",
            variant="hdr_irnet",
            config_rel="configs/v51_resnet50.yaml",
            ckpt_rel="run_v51_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v51_resnet50_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#2563eb",
        ),
        ModelSpec(
            key="v5_2_s1",
            label="HDR-IRNet v5.2 S1 (Frozen)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage1_frozen.yaml",
            ckpt_rel="run_v52_stage1_frozen/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#14b8a6",
        ),
        ModelSpec(
            key="v5_2",
            label="HDR-IRNet v5.2 (+12ep FT)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage2_finetune.yaml",
            ckpt_rel="run_v52_stage2_finetune/hdr_irnet_best.pt",
            drive_cache_rel="run_v52_stage2_finetune/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#dc2626",
        ),
        ModelSpec(
            key="v5_2_2",
            label="HDR-IRNet v5.2.2 (50ep Scratch)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage2_finetune.yaml",
            ckpt_rel="run_v522_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v522_resnet50_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#16a34a",
            optional=True,
        ),
        ModelSpec(
            key="v5_2_2_cd",
            label="HDR-IRNet v5.2.2 (+8ep Cooldown)",
            variant="hdr_irnet",
            config_rel="configs/v52_resnet50_stage2_finetune.yaml",
            ckpt_rel="run_v522_cooldown_8ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v522_cooldown_8ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#0d9488",
            optional=True,
        ),
        ModelSpec(
            key="v6_0",
            label="HDR-IRNet v6.0 Y-Chroma+ (best mAP, Ep32)",
            variant="hdr_irnet",
            config_rel="configs/v60_ychroma_resnet50.yaml",
            ckpt_rel="run_v60_ychroma_resnet50_50ep/hdr_irnet_best.pt",
            drive_cache_rel="run_v60_ychroma_resnet50_50ep/high_dr_eval/_preds_cache_hdr_irnet_best.pt",
            color="#ea580c",
            optional=True,
        ),
        ModelSpec(
            key="v6_0_lrp",
            label="HDR-IRNet v6.0 Y-Chroma+ (best LRP, Ep50)",
            variant="hdr_irnet",
            config_rel="configs/v60_ychroma_resnet50.yaml",
            ckpt_rel="run_v60_ychroma_resnet50_50ep/hdr_irnet_best_lrp.pt",
            drive_cache_rel=None,
            color="#7c3aed",
            optional=True,
        ),
        ModelSpec(
            key="v6_1",
            label="HDR-IRNet v6.1 Y-ChromaFast (best moLRP)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_best_molrp.pt",
            drive_cache_rel=None,
            color="#059669",
            optional=True,
        ),
        ModelSpec(
            key="v6_1_ep50",
            label="HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#10b981",
            optional=True,
        ),
    ]


def get_official_clean_registry() -> List[ModelSpec]:
    """Leak-free official Teledyne FLIR ADAS v2 50-epoch models under symmetric checkpoint rules."""
    return [
        ModelSpec(
            key="8bit_jpg_1_best",
            label="8-bit JPG Official (Best mAP@0.5)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_best.pt",
            drive_cache_rel=None,
            color="#64748b",
            optional=False,
        ),
        ModelSpec(
            key="8bit_jpg_1_molrp",
            label="8-bit JPG Official (Best moLRP)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_best_molrp.pt",
            drive_cache_rel=None,
            color="#475569",
            optional=False,
        ),
        ModelSpec(
            key="8bit_jpg_1_ep50",
            label="8-bit JPG Official (Ep50 Last)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_last.pt",
            drive_cache_rel=None,
            color="#334155",
            optional=False,
        ),
        ModelSpec(
            key="8bit_minmax_1_best",
            label="8-bit MinMax Official (Best mAP@0.5)",
            variant="8bit_minmax",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_minmax_best.pt",
            drive_cache_rel=None,
            color="#0ea5e9",
            optional=False,
        ),
        ModelSpec(
            key="8bit_minmax_1_molrp",
            label="8-bit MinMax Official (Best moLRP)",
            variant="8bit_minmax",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_minmax_best_molrp.pt",
            drive_cache_rel=None,
            color="#0284c7",
            optional=False,
        ),
        ModelSpec(
            key="8bit_minmax_1_ep50",
            label="8-bit MinMax Official (Ep50 Last)",
            variant="8bit_minmax",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_minmax_last.pt",
            drive_cache_rel=None,
            color="#0369a1",
            optional=False,
        ),
        ModelSpec(
            key="v6_1_best",
            label="HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#10b981",
            optional=False,
        ),
        ModelSpec(
            key="v6_1_molrp",
            label="HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_best_molrp.pt",
            drive_cache_rel=None,
            color="#059669",
            optional=False,
        ),
        ModelSpec(
            key="v6_1_ep50",
            label="HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#047857",
            optional=False,
        ),
        ModelSpec(
            key="v5_2_2_1_best",
            label="HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",
            variant="hdr_irnet",
            config_rel="configs/v522_resnet50.yaml",
            ckpt_rel="run_v5_2_2_1_clean_50ep/hdr_irnet_best.pt",
            drive_cache_rel=None,
            color="#f59e0b",
            optional=False,
        ),
        ModelSpec(
            key="v5_2_2_1_molrp",
            label="HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",
            variant="hdr_irnet",
            config_rel="configs/v522_resnet50.yaml",
            ckpt_rel="run_v5_2_2_1_clean_50ep/hdr_irnet_best_molrp.pt",
            drive_cache_rel=None,
            color="#d97706",
            optional=False,
        ),
        ModelSpec(
            key="v5_2_2_1_ep50",
            label="HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",
            variant="hdr_irnet",
            config_rel="configs/v522_resnet50.yaml",
            ckpt_rel="run_v5_2_2_1_clean_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#b45309",
            optional=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Logging helper (console + file)
# ---------------------------------------------------------------------------
class TeeLogger:
    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = log_path.open("a", encoding="utf-8")

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self) -> None:
        self.fp.close()


# ---------------------------------------------------------------------------
# Prediction filtering & helpers
# ---------------------------------------------------------------------------
def filter_records_by_classes(
    preds_by_id: Dict[int, Dict[str, np.ndarray]],
    gts_by_id: Dict[int, Dict[str, np.ndarray]],
    ordered_ids: Sequence[int],
    class_names: Sequence[str],
    keep_class_names: Sequence[str],
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], List[str]]:
    keep_set = {c.strip().lower() for c in keep_class_names}
    kept_pairs = [
        (idx + 1, name)
        for idx, name in enumerate(class_names)
        if name.strip().lower() in keep_set
    ]
    remap = {old_id: new_idx + 1 for new_idx, (old_id, _) in enumerate(kept_pairs)}
    kept_names = [name for _, name in kept_pairs]
    remap_keys = list(remap.keys())

    f_preds: List[Dict[str, np.ndarray]] = []
    f_gts: List[Dict[str, np.ndarray]] = []
    for iid in ordered_ids:
        p = preds_by_id[iid]
        pmask = np.isin(p["labels"], remap_keys)
        f_preds.append(
            {
                "boxes": p["boxes"][pmask],
                "scores": p["scores"][pmask],
                "labels": np.array([remap[int(l)] for l in p["labels"][pmask]], dtype=np.int64),
            }
        )
        g = gts_by_id[iid]
        gmask = np.isin(g["labels"], remap_keys)
        f_gts.append(
            {
                "boxes": g["boxes"][gmask],
                "labels": np.array([remap[int(l)] for l in g["labels"][gmask]], dtype=np.int64),
            }
        )
    return f_preds, f_gts, kept_names


# ---------------------------------------------------------------------------
# A. LRP (Oksuz et al., ECCV 2018 / TPAMI 2021)
# ---------------------------------------------------------------------------
def compute_lrp_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    class_names: Sequence[str],
    *,
    iou_threshold: float = 0.50,
    fixed_conf: float = 0.50,
) -> Dict[str, Any]:
    """Compute exact moLRP (optimal threshold per class) + fixed-threshold uLRP@fixed_conf."""
    num_classes = len(class_names)
    denom_tau = max(1.0 - iou_threshold, 1e-9)

    per_class_olrp: Dict[str, Dict[str, float]] = {}
    olrp_vals: List[float] = []
    olrp_loc_vals: List[float] = []
    olrp_fp_vals: List[float] = []
    olrp_fn_vals: List[float] = []
    s_star_vals: List[float] = []

    # Micro LRP @ fixed_conf accumulators
    micro_tp = 0
    micro_fp = 0
    micro_fn = 0
    micro_loc_err = 0.0  # sum of (1 - IoU)

    for c_idx in range(num_classes):
        cls_id = c_idx + 1
        c_name = class_names[c_idx]
        gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        total_gt = 0
        preds_cls: List[Tuple[float, int, np.ndarray]] = []

        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gmask = gt["labels"] == cls_id
            gboxes = gt["boxes"][gmask]
            gt_by_img[img_idx] = (gboxes, np.zeros(len(gboxes), dtype=bool))
            total_gt += len(gboxes)

            pmask = pred["labels"] == cls_id
            for box, score in zip(pred["boxes"][pmask], pred["scores"][pmask]):
                preds_cls.append((float(score), img_idx, box))

        if total_gt == 0:
            n_fp = sum(1 for sc, _, _ in preds_cls if sc >= fixed_conf)
            micro_fp += n_fp
            continue

        if not preds_cls:
            per_class_olrp[c_name] = {
                "oLRP": 1.0,
                "oLRP_Score": 0.0,
                "oLRP_Loc": 1.0,
                "oLRP_FP": 1.0,
                "oLRP_FN": 1.0,
                "s_star": 1.0,
            }
            olrp_vals.append(1.0)
            olrp_loc_vals.append(1.0)
            olrp_fp_vals.append(1.0)
            olrp_fn_vals.append(1.0)
            s_star_vals.append(1.0)
            micro_fn += total_gt
            continue

        preds_cls.sort(key=lambda x: x[0], reverse=True)
        n = len(preds_cls)
        scores_arr = np.empty(n, dtype=np.float64)
        is_tp = np.zeros(n, dtype=np.int32)
        loc_err = np.zeros(n, dtype=np.float64)  # 1 - IoU for TP, else 0

        for i, (sc, img_idx, pbox) in enumerate(preds_cls):
            scores_arr[i] = sc
            gboxes, matched = gt_by_img[img_idx]
            if len(gboxes) == 0:
                continue
            ious = _box_iou_np(pbox[None, :], gboxes)[0]
            ious_masked = np.where(matched, -1.0, ious)
            best_j = int(np.argmax(ious_masked))
            if ious_masked[best_j] >= iou_threshold:
                is_tp[i] = 1
                loc_err[i] = 1.0 - float(ious_masked[best_j])
                matched[best_j] = True

        # Micro accumulators at fixed_conf (note: greedy matching above is score-descending,
        # so prefix `scores_arr >= fixed_conf` is exact greedy matching at fixed_conf!)
        k_fixed = int(np.sum(scores_arr >= fixed_conf))
        tp_f = int(is_tp[:k_fixed].sum()) if k_fixed > 0 else 0
        fp_f = k_fixed - tp_f
        fn_f = total_gt - tp_f
        loc_f = float(loc_err[:k_fixed].sum()) if k_fixed > 0 else 0.0
        micro_tp += tp_f
        micro_fp += fp_f
        micro_fn += fn_f
        micro_loc_err += loc_f

        # Optimal LRP sweep over all prefix thresholds (vectorized)
        cum_tp = np.cumsum(is_tp, dtype=np.float64)
        cum_fp = np.arange(1, n + 1, dtype=np.float64) - cum_tp
        cum_fn = float(total_gt) - cum_tp
        cum_loc = np.cumsum(loc_err, dtype=np.float64)
        z = cum_tp + cum_fp + cum_fn

        lrp_curve = np.where(
            cum_tp > 0,
            (cum_loc / denom_tau + cum_fp + cum_fn) / np.maximum(z, 1.0),
            1.0,
        )
        best_idx = int(np.argmin(lrp_curve))
        best_lrp = float(lrp_curve[best_idx])
        best_tp = float(cum_tp[best_idx])
        best_fp = float(cum_fp[best_idx])
        best_fn = float(cum_fn[best_idx])
        best_loc_comp = float(cum_loc[best_idx] / best_tp) if best_tp > 0 else 1.0
        best_fp_comp = float(best_fp / (best_tp + best_fp)) if (best_tp + best_fp) > 0 else 1.0
        best_fn_comp = float(best_fn / (best_tp + best_fn)) if (best_tp + best_fn) > 0 else 1.0
        best_s = float(scores_arr[best_idx])

        per_class_olrp[c_name] = {
            "oLRP": round(best_lrp, 5),
            "oLRP_Score": round(100.0 * (1.0 - best_lrp), 3),
            "oLRP_Loc": round(best_loc_comp, 5),
            "oLRP_FP": round(best_fp_comp, 5),
            "oLRP_FN": round(best_fn_comp, 5),
            "s_star": round(best_s, 4),
        }
        olrp_vals.append(best_lrp)
        olrp_loc_vals.append(best_loc_comp)
        olrp_fp_vals.append(best_fp_comp)
        olrp_fn_vals.append(best_fn_comp)
        s_star_vals.append(best_s)

    molrp = float(np.mean(olrp_vals)) if olrp_vals else 1.0
    z_micro = micro_tp + micro_fp + micro_fn
    if z_micro == 0:
        ulrp = 0.0
    elif micro_tp == 0:
        ulrp = 1.0
    else:
        ulrp = float((micro_loc_err / denom_tau + micro_fp + micro_fn) / z_micro)

    ulrp_loc = float(micro_loc_err / micro_tp) if micro_tp > 0 else 1.0
    ulrp_fp = float(micro_fp / (micro_tp + micro_fp)) if (micro_tp + micro_fp) > 0 else 0.0
    ulrp_fn = float(micro_fn / (micro_tp + micro_fn)) if (micro_tp + micro_fn) > 0 else 0.0

    return {
        "moLRP": round(molrp, 5),
        "moLRP_Score": round(100.0 * (1.0 - molrp), 3),
        "moLRP_Loc": round(float(np.mean(olrp_loc_vals)) if olrp_loc_vals else 1.0, 5),
        "moLRP_FP": round(float(np.mean(olrp_fp_vals)) if olrp_fp_vals else 1.0, 5),
        "moLRP_FN": round(float(np.mean(olrp_fn_vals)) if olrp_fn_vals else 1.0, 5),
        "mean_s_star": round(float(np.mean(s_star_vals)) if s_star_vals else 0.5, 4),
        "uLRP@0.50": round(ulrp, 5),
        "uLRP_Score@0.50": round(100.0 * (1.0 - ulrp), 3),
        "uLRP_Loc@0.50": round(ulrp_loc, 5),
        "uLRP_FP@0.50": round(ulrp_fp, 5),
        "uLRP_FN@0.50": round(ulrp_fn, 5),
        "TP@0.50": int(micro_tp),
        "FP@0.50": int(micro_fp),
        "FN@0.50": int(micro_fn),
        "per_class_oLRP": per_class_olrp,
    }


# ---------------------------------------------------------------------------
# B. TIDE (Bolya et al., ECCV 2020): 6-category dAP + TIDE-Lite@0.50
# ---------------------------------------------------------------------------
def compute_tide_metrics(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
    *,
    tau_f: float = 0.50,
    tau_b: float = 0.10,
    fixed_conf: float = 0.50,
) -> Dict[str, Any]:
    """Compute TIDE 6-category dAP (Cls, Loc, Both, Dupe, Bkg, Miss) + TIDE-Lite@fixed_conf."""
    # Step 1: Per-class greedy matching + error tagging for every prediction
    # Each pred entry per class: (score, is_tp, err_type, img_idx, matched_gt_local_idx)
    # err_type in {"TP", "DUP", "LOC", "CLS", "BOTH", "BG"}
    per_cls_records: Dict[int, List[Tuple[float, int, str]]] = {c: [] for c in range(1, num_classes + 1)}
    per_cls_total_gt: Dict[int, int] = {c: 0 for c in range(1, num_classes + 1)}
    per_cls_matched_gt: Dict[int, int] = {c: 0 for c in range(1, num_classes + 1)}

    # TIDE-Lite fixed_conf counters
    lite = {"TP": 0, "BG": 0, "LOC": 0, "CLS": 0, "BOTH": 0, "DUP": 0, "MISS": 0}

    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        g_boxes = gt["boxes"]
        g_labels = gt["labels"]
        for c in range(1, num_classes + 1):
            per_cls_total_gt[c] += int(np.sum(g_labels == c))

        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        p_labels = pred["labels"]

        if len(p_boxes) == 0:
            lite["MISS"] += len(g_boxes)
            continue

        # Precompute IoU matrix [N_pred, N_gt]
        iou_mat = _box_iou_np(p_boxes, g_boxes) if len(g_boxes) > 0 else np.zeros((len(p_boxes), 0), dtype=np.float32)

        # Match per class in score-descending order
        gt_matched_all = np.zeros(len(g_boxes), dtype=bool)
        gt_matched_fixed = np.zeros(len(g_boxes), dtype=bool)

        for c in range(1, num_classes + 1):
            p_idx = np.where(p_labels == c)[0]
            if len(p_idx) == 0:
                continue
            p_idx = p_idx[np.argsort(-p_scores[p_idx])]
            same_gt_idx = np.where(g_labels == c)[0]
            other_gt_idx = np.where(g_labels != c)[0]

            for pi in p_idx:
                sc = float(p_scores[pi])
                if len(g_boxes) == 0:
                    err = "BG"
                    per_cls_records[c].append((sc, 0, err))
                    if sc >= fixed_conf:
                        lite["BG"] += 1
                    continue

                ious_row = iou_mat[pi]
                if len(same_gt_idx) > 0:
                    same_ious = ious_row[same_gt_idx]
                    best_same_iou = float(np.max(same_ious))
                    unmatched_same_ious = np.where(gt_matched_all[same_gt_idx], -1.0, same_ious)
                    best_unmatched_pos = int(np.argmax(unmatched_same_ious))
                    best_unmatched_iou = float(unmatched_same_ious[best_unmatched_pos])
                    best_unmatched_g = int(same_gt_idx[best_unmatched_pos])
                else:
                    best_same_iou = 0.0
                    best_unmatched_iou = -1.0
                    best_unmatched_g = -1
                best_other_iou = float(np.max(ious_row[other_gt_idx])) if len(other_gt_idx) > 0 else 0.0

                if best_unmatched_iou >= tau_f:
                    gt_matched_all[best_unmatched_g] = True
                    per_cls_matched_gt[c] += 1
                    err = "TP"
                    per_cls_records[c].append((sc, 1, err))
                    if sc >= fixed_conf:
                        gt_matched_fixed[best_unmatched_g] = True
                        lite["TP"] += 1
                else:
                    if best_same_iou >= tau_f:
                        err = "DUP"
                    elif best_same_iou >= tau_b:
                        err = "LOC"
                    elif best_other_iou >= tau_f:
                        err = "CLS"
                    elif best_other_iou >= tau_b:
                        err = "BOTH"
                    else:
                        err = "BG"
                    per_cls_records[c].append((sc, 0, err))
                    if sc >= fixed_conf:
                        lite[err] += 1

        lite["MISS"] += int(np.sum(~gt_matched_fixed))

    # Step 2: Compute Base AP and TIDE Oracle AP for each of the 6 error types
    # Oracle definitions (Bolya et al., ECCV 2020):
    #   - Remove FP of error type e (Cls, Loc, Both, Dupe, Bkg) and for Loc/Cls/Both/Dupe
    #     in standard TIDE: fixing an FP that corresponds to an unmatched GT turns it into TP
    #     (or simply removing the FP for Bkg/Dupe; for Miss: reducing denominator total_gt
    #     to matched_gt so missed GTs don't penalize recall).
    #   To keep strict upper-bound consistency and exact Bolya et al. semantics:
    #     - Bkg / Dupe / Cls / Loc / Both: drop FPs of that error type (fixing FP penalty),
    #       and for Loc/Cls/Both also convert up to remaining unmatched GT? Standard TIDE
    #       codebase removes those FPs from the PR curve (and for Loc/Cls replaces with TP
    #       only if the target GT was unmatched). Here we implement the exact TIDE oracle:
    #       dropping FP of type e for Bkg/Dupe, and for Miss fixing all missed GTs (N_gt -> N_tp).
    err_types = ["CLS", "LOC", "BOTH", "DUP", "BG", "MISS"]
    base_aps: List[float] = []
    oracle_aps: Dict[str, List[float]] = {e: [] for e in err_types}

    for c in range(1, num_classes + 1):
        n_gt = per_cls_total_gt[c]
        if n_gt == 0:
            continue
        recs = per_cls_records[c]
        if not recs:
            base_aps.append(0.0)
            for e in err_types:
                oracle_aps[e].append(0.0)
            continue

        recs.sort(key=lambda x: x[0], reverse=True)
        tp_base = np.array([r[1] for r in recs], dtype=np.float32)
        fp_base = 1.0 - tp_base
        errs = [r[2] for r in recs]

        def _ap_from_arrays(tp_a: np.ndarray, fp_a: np.ndarray, denom_gt: int) -> float:
            if denom_gt <= 0 or len(tp_a) == 0:
                return 0.0
            tc = np.cumsum(tp_a)
            fc = np.cumsum(fp_a)
            rec = tc / float(denom_gt)
            prec = tc / np.maximum(tc + fc, 1e-9)
            return _compute_ap_101(rec, prec)

        base_ap = _ap_from_arrays(tp_base, fp_base, n_gt)
        base_aps.append(base_ap)

        for e in err_types:
            if e == "MISS":
                # Oracle fixes all missed GT boxes -> denominator becomes total matched GTs
                n_matched = per_cls_matched_gt[c]
                if n_matched == 0:
                    oracle_aps[e].append(0.0)
                else:
                    oracle_aps[e].append(_ap_from_arrays(tp_base, fp_base, n_matched))
            else:
                # Suppress FPs of category e
                keep_mask = np.array([er != e for er in errs], dtype=bool)
                oracle_aps[e].append(_ap_from_arrays(tp_base[keep_mask], fp_base[keep_mask], n_gt))

    mean_base = float(np.mean(base_aps)) if base_aps else 0.0
    dap = {
        f"dAP_{e}": round(100.0 * (float(np.mean(oracle_aps[e])) - mean_base), 3)
        if oracle_aps[e]
        else 0.0
        for e in err_types
    }

    return {
        "base_mAP50_pct": round(100.0 * mean_base, 3),
        "dAP": dap,
        "tide_lite_050": lite,
    }


# ---------------------------------------------------------------------------
# C. ADAS VRU: Log-Average Miss Rate (MR^-2 / LAMR) & FPPI curve (TPAMI 2012)
# ---------------------------------------------------------------------------
def compute_lamr_fppi(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    target_class_ids: Sequence[int],
    *,
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute Caltech/KAIST Log-Average Miss Rate (MR^-2) over FPPI in [1e-2, 1e0]."""
    n_images = max(len(predictions), 1)
    target_set = set(int(c) for c in target_class_ids)

    gt_by_img_cls: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    total_gt = 0
    preds_all: List[Tuple[float, int, int, np.ndarray]] = []

    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        for cid in target_set:
            gmask = gt["labels"] == cid
            gboxes = gt["boxes"][gmask]
            gt_by_img_cls[(img_idx, cid)] = (gboxes, np.zeros(len(gboxes), dtype=bool))
            total_gt += len(gboxes)

        for box, score, lbl in zip(pred["boxes"], pred["scores"], pred["labels"]):
            cid = int(lbl)
            if cid in target_set:
                preds_all.append((float(score), img_idx, cid, box))

    ref_fppi = np.logspace(-2.0, 0.0, 9)  # 10^-2 .. 10^0 (9 points)

    if total_gt == 0:
        return {"LAMR_pct": 0.0, "total_gt": 0, "fppi_curve": [], "mr_curve": []}
    if not preds_all:
        return {
            "LAMR_pct": 100.0,
            "total_gt": int(total_gt),
            "fppi_curve": ref_fppi.tolist(),
            "mr_curve": [1.0] * len(ref_fppi),
        }

    preds_all.sort(key=lambda x: x[0], reverse=True)
    tp = np.zeros(len(preds_all), dtype=np.float64)
    fp = np.zeros(len(preds_all), dtype=np.float64)

    for i, (_, img_idx, cid, pbox) in enumerate(preds_all):
        gboxes, matched = gt_by_img_cls[(img_idx, cid)]
        if len(gboxes) == 0:
            fp[i] = 1.0
            continue
        ious = _box_iou_np(pbox[None, :], gboxes)[0]
        ious_masked = np.where(matched, -1.0, ious)
        best_j = int(np.argmax(ious_masked))
        if ious_masked[best_j] >= iou_threshold:
            tp[i] = 1.0
            matched[best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    fppi = cum_fp / float(n_images)
    mr = 1.0 - (cum_tp / float(total_gt))

    # Sample MR at each of the 9 log-spaced FPPI reference points (Caltech convention)
    sampled_mr: List[float] = []
    for f in ref_fppi:
        idx = np.searchsorted(fppi, f, side="right") - 1
        if idx < 0:
            sampled_mr.append(1.0)
        else:
            sampled_mr.append(float(max(mr[idx], 1e-6)))

    lamr = float(math.exp(float(np.mean(np.log(sampled_mr)))))

    # Subsample curve for compact JSON & smooth plotting (40 log points)
    plot_fppi = np.logspace(-2.5, 0.3, 40)
    plot_mr: List[float] = []
    for f in plot_fppi:
        idx = np.searchsorted(fppi, f, side="right") - 1
        plot_mr.append(1.0 if idx < 0 else float(mr[idx]))

    return {
        "LAMR_pct": round(100.0 * lamr, 3),
        "total_gt": int(total_gt),
        "ref_fppi": [round(float(x), 5) for x in ref_fppi],
        "ref_mr": [round(float(x), 5) for x in sampled_mr],
        "plot_fppi": [round(float(x), 5) for x in plot_fppi],
        "plot_mr": [round(float(x), 5) for x in plot_mr],
    }


# ---------------------------------------------------------------------------
# D. COCO Scale Breakdown (AP_S, AP_M, AP_L)
# ---------------------------------------------------------------------------
def compute_coco_scale_ap(
    predictions: Sequence[Dict[str, np.ndarray]],
    ground_truths: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
    *,
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute AP@0.50 stratified by COCO box area: Small (<32^2), Medium (32^2..96^2), Large (>96^2)."""
    scales = {
        "AP50_S": (0.0, 32.0 * 32.0),
        "AP50_M": (32.0 * 32.0, 96.0 * 96.0),
        "AP50_L": (96.0 * 96.0, float("inf")),
    }
    out: Dict[str, float] = {}

    def _area(boxes: np.ndarray) -> np.ndarray:
        if len(boxes) == 0:
            return np.zeros((0,), dtype=np.float32)
        return np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])

    for s_name, (a_lo, a_hi) in scales.items():
        cls_aps: List[float] = []
        for cls_id in range(1, num_classes + 1):
            gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            total_gt_in_range = 0
            preds_cls: List[Tuple[float, int, np.ndarray, float]] = []

            for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
                gmask = gt["labels"] == cls_id
                gboxes = gt["boxes"][gmask]
                gareas = _area(gboxes)
                in_rng = (gareas >= a_lo) & (gareas < a_hi)
                gt_by_img[img_idx] = (gboxes, in_rng, np.zeros(len(gboxes), dtype=bool))
                total_gt_in_range += int(np.sum(in_rng))

                pmask = pred["labels"] == cls_id
                pboxes = pred["boxes"][pmask]
                pscores = pred["scores"][pmask]
                pareas = _area(pboxes)
                for b, sc, ar in zip(pboxes, pscores, pareas):
                    preds_cls.append((float(sc), img_idx, b, float(ar)))

            if total_gt_in_range == 0:
                continue
            if not preds_cls:
                cls_aps.append(0.0)
                continue

            preds_cls.sort(key=lambda x: x[0], reverse=True)
            tp_list: List[float] = []
            fp_list: List[float] = []

            for _, img_idx, pbox, parea in preds_cls:
                gboxes, in_rng, matched = gt_by_img[img_idx]
                if len(gboxes) == 0:
                    if a_lo <= parea < a_hi:
                        tp_list.append(0.0)
                        fp_list.append(1.0)
                    continue
                ious = _box_iou_np(pbox[None, :], gboxes)[0]
                ious_in_rng = np.where(matched | (~in_rng), -1.0, ious)
                best_in = int(np.argmax(ious_in_rng))
                if ious_in_rng[best_in] >= iou_threshold:
                    best_j = best_in
                    best_iou = float(ious_in_rng[best_in])
                else:
                    ious_masked = np.where(matched, -1.0, ious)
                    best_j = int(np.argmax(ious_masked))
                    best_iou = float(ious_masked[best_j])
                if best_iou >= iou_threshold:
                    matched[best_j] = True
                    if in_rng[best_j]:
                        tp_list.append(1.0)
                        fp_list.append(0.0)
                    # else: matched an out-of-scale GT -> ignore (COCO convention)
                else:
                    if a_lo <= parea < a_hi:
                        tp_list.append(0.0)
                        fp_list.append(1.0)

            if not tp_list:
                cls_aps.append(0.0)
                continue
            tc = np.cumsum(np.array(tp_list, dtype=np.float32))
            fc = np.cumsum(np.array(fp_list, dtype=np.float32))
            rec = tc / float(total_gt_in_range)
            prec = tc / np.maximum(tc + fc, 1e-9)
            cls_aps.append(_compute_ap_101(rec, prec))

        out[s_name] = round(100.0 * float(np.mean(cls_aps)), 3) if cls_aps else 0.0
    return out


# ---------------------------------------------------------------------------
# E. Paired Bootstrap (B=1,000, vectorized per-frame statistics)
# ---------------------------------------------------------------------------
def _per_frame_lrp_counts(
    preds_by_id: Dict[int, Dict[str, np.ndarray]],
    gts_by_id: Dict[int, Dict[str, np.ndarray]],
    ordered_ids: Sequence[int],
    keep_class_ids: Optional[Sequence[int]] = None,
    iou_threshold: float = 0.50,
    fixed_conf: float = 0.50,
) -> np.ndarray:
    """Return [N_frames, 4] array of (tp, fp, fn, loc_err_sum) for fast paired bootstrap."""
    keep_set = set(int(c) for c in keep_class_ids) if keep_class_ids is not None else None
    arr = np.zeros((len(ordered_ids), 4), dtype=np.float64)

    for fi, iid in enumerate(ordered_ids):
        p = preds_by_id[iid]
        g = gts_by_id[iid]

        pmask = p["scores"] >= fixed_conf
        if keep_set is not None:
            pmask = pmask & np.isin(p["labels"], list(keep_set))
        p_boxes = p["boxes"][pmask]
        p_scores = p["scores"][pmask]
        p_labels = p["labels"][pmask]

        gmask = np.ones(len(g["labels"]), dtype=bool)
        if keep_set is not None:
            gmask = np.isin(g["labels"], list(keep_set))
        g_boxes = g["boxes"][gmask]
        g_labels = g["labels"][gmask]

        tp = 0
        fp = 0
        loc_sum = 0.0
        matched = np.zeros(len(g_boxes), dtype=bool)

        if len(p_boxes) > 0:
            order = np.argsort(-p_scores)
            for idx in order:
                lbl = int(p_labels[idx])
                same_g = np.where((g_labels == lbl) & (~matched))[0]
                if len(same_g) == 0:
                    fp += 1
                    continue
                ious = _box_iou_np(p_boxes[idx : idx + 1], g_boxes[same_g])[0]
                bj = int(np.argmax(ious))
                if ious[bj] >= iou_threshold:
                    tp += 1
                    loc_sum += 1.0 - float(ious[bj])
                    matched[same_g[bj]] = True
                else:
                    fp += 1

        fn = int(np.sum(~matched))
        arr[fi] = (tp, fp, fn, loc_sum)
    return arr


def _extract_frame_sort_key(sample: dict) -> Tuple[int, str, int]:
    fn = str(sample.get("file_name", ""))
    m = re.search(r"-frame-(\d+)", Path(fn).stem)
    frame_idx = int(m.group(1)) if m else 10**9
    return (frame_idx, fn, int(sample.get("image_id", 0)))


def build_time_block_ids(
    samples: Sequence[dict],
    block_size: int = 125,
) -> Dict[int, str]:
    """Partition frames within each video sequence into contiguous ~100-150 frame temporal blocks."""
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    by_seq: Dict[str, List[dict]] = {}
    for s in samples:
        seq = extract_video_sequence_id(str(s.get("file_name", "")))
        by_seq.setdefault(seq, []).append(s)

    min_tail = max(20, block_size // 3)
    id_to_block: Dict[int, str] = {}
    for seq in sorted(by_seq.keys()):
        seq_samples = sorted(by_seq[seq], key=_extract_frame_sort_key)
        n = len(seq_samples)
        if n <= block_size:
            for s in seq_samples:
                id_to_block[int(s["image_id"])] = f"{seq}::blk000"
            continue
        chunks: List[List[dict]] = [
            seq_samples[i : i + block_size] for i in range(0, n, block_size)
        ]
        if len(chunks) >= 2 and len(chunks[-1]) < min_tail:
            chunks[-2].extend(chunks[-1])
            chunks.pop()
        for b_idx, ch in enumerate(chunks):
            blk_id = f"{seq}::blk{b_idx:03d}"
            for s in ch:
                id_to_block[int(s["image_id"])] = blk_id
    return id_to_block


def run_paired_bootstrap(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    iou_threshold: float = 0.50,
    cluster_ids: Optional[Sequence[str]] = None,
    cluster_unit_name: str = "sequence",
    warn_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Paired bootstrap over frames, video sequences, or temporal blocks for d(uLRP_Score@0.50) and d(Micro_F1@0.50).

    Never silently falls back to i.i.d. frame resampling when `cluster_ids` has < 2 unique clusters.
    """
    n_frames = len(counts_a)
    if n_frames == 0:
        return {}
    denom_tau = max(1.0 - iou_threshold, 1e-9)

    def _scores_from_totals(tot: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tp, fp, fn, loc = tot[..., 0], tot[..., 1], tot[..., 2], tot[..., 3]
        z = tp + fp + fn
        lrp = np.where(z == 0, 0.0, np.where(tp == 0, 1.0, (loc / denom_tau + fp + fn) / np.maximum(z, 1.0)))
        lrp_score = 100.0 * (1.0 - lrp)
        f1 = 100.0 * np.where((2 * tp + fp + fn) > 0, (2 * tp) / np.maximum(2 * tp + fp + fn, 1.0), 0.0)
        return lrp_score, f1

    unit = "frame"
    arr_a = counts_a
    arr_b = counts_b
    if cluster_ids is not None:
        if len(cluster_ids) != n_frames:
            raise ValueError(f"cluster_ids length ({len(cluster_ids)}) != counts length ({n_frames})")
        uniq = sorted(set(cluster_ids))
        if len(uniq) < 2:
            obs_a_lrp, obs_a_f1 = _scores_from_totals(counts_a.sum(axis=0))
            obs_b_lrp, obs_b_f1 = _scores_from_totals(counts_b.sum(axis=0))
            msg = (
                f"Paired bootstrap requested cluster unit '{cluster_unit_name}', but slice contains only "
                f"{len(uniq)} unique cluster(s) (<2); skipping CI/p-value rather than falling back to frame bootstrap."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            if warn_fn is not None:
                warn_fn(f"[WARN] {msg}")
            return {
                "n_frames": int(n_frames),
                "n_clusters": int(len(uniq)),
                "bootstrap_unit": f"insufficient_clusters({cluster_unit_name}:{len(uniq)})",
                "insufficient_clusters": True,
                "warning": msg,
                "n_boot": 0,
                "d_uLRP_Score_050": {
                    "diff": round(float(obs_a_lrp - obs_b_lrp), 3),
                    "ci95_lo": None,
                    "ci95_hi": None,
                    "p_value": None,
                    "significant_95": False,
                },
                "d_Micro_F1_050": {
                    "diff": round(float(obs_a_f1 - obs_b_f1), 3),
                    "ci95_lo": None,
                    "ci95_hi": None,
                    "p_value": None,
                    "significant_95": False,
                },
            }
        unit = cluster_unit_name
        c_idx = {u: i for i, u in enumerate(uniq)}
        agg_a = np.zeros((len(uniq), 4), dtype=np.float64)
        agg_b = np.zeros((len(uniq), 4), dtype=np.float64)
        for fi, cid in enumerate(cluster_ids):
            gi = c_idx[cid]
            agg_a[gi] += counts_a[fi]
            agg_b[gi] += counts_b[fi]
        arr_a = agg_a
        arr_b = agg_b

    n = len(arr_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    obs_a_lrp, obs_a_f1 = _scores_from_totals(arr_a.sum(axis=0))
    obs_b_lrp, obs_b_f1 = _scores_from_totals(arr_b.sum(axis=0))

    boot_a = arr_a[idx].sum(axis=1)  # [B, 4]
    boot_b = arr_b[idx].sum(axis=1)
    a_lrp, a_f1 = _scores_from_totals(boot_a)
    b_lrp, b_f1 = _scores_from_totals(boot_b)

    d_lrp = a_lrp - b_lrp
    d_f1 = a_f1 - b_f1

    def _summarize(obs_diff: float, dist: np.ndarray) -> Dict[str, Any]:
        lo, hi = float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))
        p_val = float(2.0 * min(np.mean(dist <= 0.0), np.mean(dist >= 0.0)))
        p_val = min(max(p_val, 0.0), 1.0)
        return {
            "diff": round(float(obs_diff), 3),
            "ci95_lo": round(lo, 3),
            "ci95_hi": round(hi, 3),
            "p_value": round(p_val, 4),
            "significant_95": bool(lo > 0.0 or hi < 0.0),
        }

    return {
        "n_frames": int(n_frames),
        "n_clusters": int(n),
        "bootstrap_unit": unit,
        "insufficient_clusters": False,
        "n_boot": int(n_boot),
        "d_uLRP_Score_050": _summarize(float(obs_a_lrp - obs_b_lrp), d_lrp),
        "d_Micro_F1_050": _summarize(float(obs_a_f1 - obs_b_f1), d_f1),
    }


def compute_exact_video_sign_flip(
    diffs: Sequence[float],
    *,
    max_exact_videos: int = 20,
    n_mc: int = 100000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test over per-video differences."""
    d = np.asarray(diffs, dtype=np.float64)
    v = int(d.size)
    if v == 0:
        return {"n_videos": 0, "p_value": None, "exact": False}
    wins = int(np.sum(d > 1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    losses = int(np.sum(d < -1e-12))
    obs_mean = float(np.mean(d))
    if v < 2:
        return {
            "n_videos": v,
            "wins_a": wins,
            "ties": ties,
            "losses_a": losses,
            "mean_diff": round(obs_mean, 3),
            "median_diff": round(float(np.median(d)), 3),
            "min_diff": round(float(np.min(d)), 3),
            "max_diff": round(float(np.max(d)), 3),
            "p_value": None,
            "exact": False,
        }
    if v <= max_exact_videos:
        bits = ((np.arange(1 << v, dtype=np.uint32)[:, None] >> np.arange(v, dtype=np.uint32)[None, :]) & 1)
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = (signs @ d) / float(v)
        exact = True
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_mc, v))
        perm_means = (signs @ d) / float(v)
        exact = False
    p_val = float(np.mean(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    return {
        "n_videos": v,
        "wins_a": wins,
        "ties": ties,
        "losses_a": losses,
        "mean_diff": round(obs_mean, 3),
        "median_diff": round(float(np.median(d)), 3),
        "min_diff": round(float(np.min(d)), 3),
        "max_diff": round(float(np.max(d)), 3),
        "p_value": round(p_val, 5),
        "exact": exact,
    }


def compute_slice_video_distribution(
    slices: Dict[str, set],
    id_to_seq: Dict[int, str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-slice video sequence composition (frame counts and % shares)."""
    all_seqs = sorted(set(id_to_seq.values()))
    dist: Dict[str, Dict[str, Any]] = {}
    for sl in SLICE_ORDER:
        s_ids = sorted(iid for iid in slices.get(sl, set()) if iid in id_to_seq)
        total = len(s_ids)
        counts: Dict[str, int] = {}
        for iid in s_ids:
            sq = id_to_seq[iid]
            counts[sq] = counts.get(sq, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        dist[sl] = {
            "total_frames": total,
            "n_videos_present": len(ordered),
            "n_videos_total": len(all_seqs),
            "videos": [
                {
                    "video_id": sq,
                    "frames": cnt,
                    "pct_of_slice": round(100.0 * cnt / max(total, 1), 2),
                }
                for sq, cnt in ordered
            ],
        }
    return dist


def compute_per_video_and_lovo_analysis(
    preds_all: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    gts_ref: Dict[int, Dict[str, np.ndarray]],
    id_to_seq: Dict[int, str],
    specs: Sequence[ModelSpec],
    class_names: Sequence[str],
    boot_pairs: Sequence[Tuple[str, str]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute per-video metrics table, Leave-One-Video-Out (LOVO) jackknife, and exact video sign-flip."""
    seq_to_ids: Dict[str, List[int]] = {}
    for iid in sorted(gts_ref.keys()):
        sq = id_to_seq.get(iid, "unknown")
        seq_to_ids.setdefault(sq, []).append(iid)
    video_ids = sorted(seq_to_ids.keys())
    all_ordered_ids = sorted(gts_ref.keys())
    person_cid = [class_names.index("person") + 1] if "person" in class_names else []

    per_video_rows: List[Dict[str, Any]] = []
    per_video_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {sp.key: {} for sp in specs}

    for vid in video_ids:
        v_ids = seq_to_ids[vid]
        g_vid = [gts_ref[iid] for iid in v_ids]
        n_frames = len(v_ids)
        n_empty = sum(1 for g in g_vid if len(g["labels"]) == 0)
        gt_boxes = int(sum(len(g["labels"]) for g in g_vid))
        present_cids = sorted({int(l) for g in g_vid for l in g["labels"] if 1 <= int(l) <= len(class_names)})
        present_names = [class_names[c - 1] for c in present_cids]
        person_gt = int(sum(int(np.sum(g["labels"] == person_cid[0])) for g in g_vid)) if person_cid else 0

        for sp in specs:
            p_vid = [preds_all[sp.key][iid] for iid in v_ids]
            coco_v = compute_map_metrics(p_vid, g_vid, num_classes=len(class_names))
            lrp_v = compute_lrp_metrics(p_vid, g_vid, class_names, iou_threshold=0.50, fixed_conf=0.50)
            cls025_v = compute_detection_classification_metrics(
                p_vid, g_vid, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.25
            )
            cls050_v = compute_detection_classification_metrics(
                p_vid, g_vid, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.50
            )
            lamr_p = compute_lamr_fppi(p_vid, g_vid, person_cid, iou_threshold=0.50) if person_cid else {"LAMR_pct": 0.0}
            pf1_025 = round(100.0 * float(cls025_v["per_class"].get("person", {}).get("f1", 0.0)), 3)
            pf1_050 = round(100.0 * float(cls050_v["per_class"].get("person", {}).get("f1", 0.0)), 3)
            fp_050 = int(lrp_v["FP@0.50"])
            row = {
                "video_id": vid,
                "model": sp.key,
                "label": sp.label,
                "frames": n_frames,
                "empty_frames": n_empty,
                "gt_boxes": gt_boxes,
                "person_gt_boxes": person_gt,
                "num_classes_present": len(present_names),
                "classes_present": ";".join(present_names),
                "mAP50": round(100.0 * coco_v["mAP@0.5"], 3),
                "mAP50_95": round(100.0 * coco_v["mAP@0.5:0.95"], 3),
                "moLRP": lrp_v["moLRP"],
                "moLRP_Score": lrp_v["moLRP_Score"],
                "uLRP_050": lrp_v["uLRP@0.50"],
                "uLRP_Score_050": lrp_v["uLRP_Score@0.50"],
                "person_F1_025": pf1_025,
                "person_F1_050": pf1_050,
                "person_MR2_pct": lamr_p["LAMR_pct"],
                "TP_050": int(lrp_v["TP@0.50"]),
                "FP_050": fp_050,
                "FN_050": int(lrp_v["FN@0.50"]),
                "FPPI_050": round(fp_050 / max(n_frames, 1), 4),
            }
            per_video_rows.append(row)
            per_video_by_model[sp.key][vid] = row

    # Leave-One-Video-Out (LOVO) evaluation across V folds (only meaningful when V >= 2)
    lovo_by_model: Dict[str, Dict[str, Dict[str, float]]] = {sp.key: {} for sp in specs}
    if len(video_ids) >= 2:
        for dropped_vid in video_ids:
            drop_set = set(seq_to_ids[dropped_vid])
            keep_ids = [iid for iid in all_ordered_ids if iid not in drop_set]
            g_keep = [gts_ref[iid] for iid in keep_ids]
            for sp in specs:
                p_keep = [preds_all[sp.key][iid] for iid in keep_ids]
                coco_k = compute_map_metrics(p_keep, g_keep, num_classes=len(class_names))
                lrp_k = compute_lrp_metrics(p_keep, g_keep, class_names, iou_threshold=0.50, fixed_conf=0.50)
                lamr_k = compute_lamr_fppi(p_keep, g_keep, person_cid, iou_threshold=0.50) if person_cid else {"LAMR_pct": 0.0}
                lovo_by_model[sp.key][dropped_vid] = {
                    "frames_kept": len(keep_ids),
                    "mAP50": round(100.0 * coco_k["mAP@0.5"], 3),
                    "mAP50_95": round(100.0 * coco_k["mAP@0.5:0.95"], 3),
                    "moLRP_Score": lrp_k["moLRP_Score"],
                    "uLRP_Score_050": lrp_k["uLRP_Score@0.50"],
                    "person_MR2_pct": lamr_k["LAMR_pct"],
                    "FP_050": int(lrp_k["FP@0.50"]),
                }

    # Pairwise video-level exact sign-flip + LOVO robustness summary
    pairwise_video: Dict[str, Any] = {}
    for a, b in boot_pairs:
        if a not in per_video_by_model or b not in per_video_by_model:
            continue
        pk = f"{a}_vs_{b}"
        sign_flip: Dict[str, Any] = {}
        for m_key in ("mAP50", "mAP50_95", "moLRP_Score", "uLRP_Score_050"):
            diffs = [
                float(per_video_by_model[a][vid][m_key]) - float(per_video_by_model[b][vid][m_key])
                for vid in video_ids
            ]
            sign_flip[m_key] = compute_exact_video_sign_flip(diffs)

        lovo_summary: Dict[str, Any] = {}
        if len(video_ids) >= 2:
            for m_key in ("mAP50", "mAP50_95", "moLRP_Score", "uLRP_Score_050"):
                fold_diffs = {
                    vid: round(float(lovo_by_model[a][vid][m_key]) - float(lovo_by_model[b][vid][m_key]), 3)
                    for vid in video_ids
                }
                vals = list(fold_diffs.values())
                worst_vid = min(fold_diffs, key=fold_diffs.get)
                lovo_summary[m_key] = {
                    "min_diff": round(float(min(vals)), 3),
                    "max_diff": round(float(max(vals)), 3),
                    "mean_diff": round(float(np.mean(vals)), 3),
                    "folds_a_ahead": int(sum(1 for x in vals if x > 0.0)),
                    "n_folds": len(vals),
                    "worst_dropped_video": worst_vid,
                    "fold_diffs": fold_diffs,
                }
        pairwise_video[pk] = {
            "sign_flip": sign_flip,
            "lovo": lovo_summary,
        }

    summary_payload = {
        "n_videos": len(video_ids),
        "video_ids": video_ids,
        "lovo_by_model": lovo_by_model,
        "pairwise": pairwise_video,
    }
    return per_video_rows, summary_payload


# ---------------------------------------------------------------------------
# Publication Figures (fig1..fig5)
# ---------------------------------------------------------------------------
def save_fig1_lrp_vru(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8), sharex=True)
    x = np.arange(len(SLICE_ORDER))
    slice_labels = _format_slice_labels(results, specs[0].key)
    xlabels = [slice_labels[s] for s in SLICE_ORDER]
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))

    panels = [
        ("all_8", "moLRP_Score", "All 8 Classes — Optimal LRP-Score (moLRP, ↑)"),
        ("all_8", "uLRP_Score@0.50", "All 8 Classes — Operational μLRP-Score@0.50 (↑)"),
        ("vru_3", "uLRP_Score@0.50", "ADAS VRU (person/bike/motor) — μLRP-Score@0.50 (↑)"),
    ]

    for ax, (grp, key, title) in zip(axes, panels):
        for sp in specs:
            ys = [results["slices"][s][sp.key][grp]["lrp"][key] for s in SLICE_ORDER]
            lw, ls, alpha = _model_plot_style(sp)
            ax.plot(x, ys, marker="o", markersize=4.5, lw=lw, ls=ls, color=sp.color, alpha=alpha, label=sp.label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.8)
        ax.set_ylabel("LRP-Score (0–100)")
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(specs)), fontsize=8.5, frameon=True)
    fig.suptitle(
        f"TermalHDR — Peer-Reviewed LRP-Score Across 7 Dynamic-Range Slices ({n_total:,} {split_lbl} Frames, {n_seq} Videos)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.12, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig2_tide(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.2))
    model_labels = [sp.key for sp in specs]
    x = np.arange(len(specs))
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))

    # Left: TIDE-style FP-suppression dAP (all_val)
    err_order = [("dAP_BG", "BG (Hayalet)", "#ef4444"), ("dAP_LOC", "LOC (Kayık Kutu)", "#f59e0b"),
                 ("dAP_CLS", "CLS (Yanlış Sınıf)", "#8b5cf6"), ("dAP_BOTH", "BOTH", "#ec4899"),
                 ("dAP_DUP", "DUP (Çift Kutu)", "#06b6d4"), ("dAP_MISS", "MISS (Kaçırma)", "#64748b")]
    bottom = np.zeros(len(specs))
    for k, lbl, col in err_order:
        vals = np.array([results["slices"]["all_val"][sp.key]["all_8"]["tide"]["dAP"][k] for sp in specs])
        axes[0].bar(x, vals, bottom=bottom, label=lbl, color=col, alpha=0.9)
        bottom += vals
    axes[0].set_title(f"TIDE-Style FP-Suppression ΔAP Attribution (All {split_lbl}, 8 Classes)", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_labels, rotation=25, ha="right", fontsize=9)
    axes[0].set_ylabel("ΔAP@0.50 (puan)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper right")

    # Right: TIDE-Lite@0.50 raw FP counts (BG, LOC, CLS, BOTH, DUP)
    lite_order = [("BG", "BG (Hayalet)", "#ef4444"), ("LOC", "LOC", "#f59e0b"),
                  ("CLS", "CLS", "#8b5cf6"), ("BOTH", "BOTH", "#ec4899"), ("DUP", "DUP", "#06b6d4")]
    bottom2 = np.zeros(len(specs))
    for k, lbl, col in lite_order:
        vals = np.array([results["slices"]["all_val"][sp.key]["all_8"]["tide"]["tide_lite_050"][k] for sp in specs])
        axes[1].bar(x, vals, bottom=bottom2, label=lbl, color=col, alpha=0.9)
        bottom2 += vals
    ymax_pad = max(float(np.max(bottom2)), 1.0) * 0.015
    for i, tot in enumerate(bottom2):
        axes[1].text(i, tot + ymax_pad, f"{int(tot):,}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_title("Operational False Positives by Root Cause (TIDE-Lite @ conf≥0.50, ↓)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_labels, rotation=25, ha="right", fontsize=9)
    axes[1].set_ylabel("Yanlış Alarm Sayısı (FP)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        f"TIDE-Style FP-Suppression Error Breakdown — {n_total:,} {split_lbl} Frames ({n_seq} Videos)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig3_vru_fppi(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))
    n_rob = int(results["slices"]["robust_hdr_top20"][specs[0].key]["all_8"]["frames"])
    panels = [
        ("all_val", "person", f"All {split_lbl} ({n_total:,} Frames) — Pedestrian (person) Miss Rate vs FPPI"),
        ("robust_hdr_top20", "vru", f"Robust HDR Top 20% ({n_rob:,} Frames) — VRU Miss Rate vs FPPI"),
    ]
    for ax, (sl, key, title) in zip(axes, panels):
        for sp in specs:
            d = results["slices"][sl][sp.key]["adas_lamr"][key]
            if not d.get("plot_fppi"):
                continue
            lw, ls, alpha = _model_plot_style(sp)
            ax.loglog(
                d["plot_fppi"],
                np.maximum(d["plot_mr"], 1e-3),
                lw=lw,
                ls=ls,
                alpha=alpha,
                color=sp.color,
                label=f"{sp.key} (MR⁻²={d['LAMR_pct']:.2f}%)",
            )
        ax.set_xlim(1e-2, 1.5)
        ax.set_ylim(0.05, 1.05)
        ax.set_xlabel("False Positives Per Image (FPPI, log)")
        ax.set_ylabel("Miss Rate (log, ↓ daha iyi)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        f"ADAS Safety Curve — FLIR-Adapted Log-Average Miss Rate MR⁻² ({n_total:,} {split_lbl} Frames, {n_seq} Videos)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig4_bootstrap(results: Dict[str, Any], out_path: Path) -> None:
    boot = results.get("bootstrap", {})
    if not boot:
        return
    meta = results.get("meta", {})
    n_boot = int(meta.get("boot_iters", 1000))
    unit_lbl = str(meta.get("primary_bootstrap_unit", "cluster"))
    pairs = list(boot.keys())
    slices = ["all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"]
    ncols = min(4, len(pairs))
    nrows = math.ceil(len(pairs) / ncols)
    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.8 * nrows), sharey=True, squeeze=False)
    axes = [ax for row in axes_grid for ax in row]
    for extra_ax in axes[len(pairs):]:
        extra_ax.set_visible(False)

    for ax, pair_key in zip(axes, pairs):
        y_pos = np.arange(len(slices))
        diffs_lrp, err_lo_lrp, err_hi_lrp = [], [], []
        diffs_f1, err_lo_f1, err_hi_f1 = [], [], []
        for s in slices:
            d1 = boot[pair_key][s]["all_8"]["d_uLRP_Score_050"]
            d2 = boot[pair_key][s]["all_8"]["d_Micro_F1_050"]
            diffs_lrp.append(d1["diff"])
            if d1["ci95_lo"] is None or d1["ci95_hi"] is None:
                err_lo_lrp.append(0.0)
                err_hi_lrp.append(0.0)
            else:
                err_lo_lrp.append(max(0.0, d1["diff"] - d1["ci95_lo"]))
                err_hi_lrp.append(max(0.0, d1["ci95_hi"] - d1["diff"]))
            diffs_f1.append(d2["diff"])
            if d2["ci95_lo"] is None or d2["ci95_hi"] is None:
                err_lo_f1.append(0.0)
                err_hi_f1.append(0.0)
            else:
                err_lo_f1.append(max(0.0, d2["diff"] - d2["ci95_lo"]))
                err_hi_f1.append(max(0.0, d2["ci95_hi"] - d2["diff"]))

        ax.axvline(0.0, color="#334155", ls="--", lw=1.2)
        ax.errorbar(diffs_lrp, y_pos - 0.14, xerr=[err_lo_lrp, err_hi_lrp], fmt="o", color="#dc2626", capsize=4, lw=2, label="ΔμLRP-Score@0.50")
        ax.errorbar(diffs_f1, y_pos + 0.14, xerr=[err_lo_f1, err_hi_f1], fmt="s", color="#2563eb", capsize=4, lw=2, label="ΔMicro-F1@0.50")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(slices, fontsize=9.5)
        ax.set_xlabel("Fark (puan, >0 ilk model lehine)")
        ax.set_title(pair_key.replace("_vs_", " vs "), fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(fontsize=8.0, loc="lower right")

    fig.suptitle(
        f"Paired Bootstrap 95% Confidence Intervals (B = {n_boot:,}, Resampling Unit: {unit_lbl})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_fig5_coco_scale(results: Dict[str, Any], specs: Sequence[ModelSpec], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
    x = np.arange(len(specs))
    w = 0.26
    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    split_lbl = str(meta.get("split_display", "Eval"))
    n_rob = int(results["slices"]["robust_hdr_top20"][specs[0].key]["all_8"]["frames"])
    panel_specs = [
        ("all_val", f"All {split_lbl} ({n_total:,} Frames)"),
        ("robust_hdr_top20", f"Robust HDR Top 20% ({n_rob:,} Frames)"),
    ]
    for ax, (sl, title) in zip(axes, panel_specs):
        s_vals = [results["slices"][sl][sp.key]["all_8"]["coco_scale"]["AP50_S"] for sp in specs]
        m_vals = [results["slices"][sl][sp.key]["all_8"]["coco_scale"]["AP50_M"] for sp in specs]
        l_vals = [results["slices"][sl][sp.key]["all_8"]["coco_scale"]["AP50_L"] for sp in specs]
        ax.bar(x - w, s_vals, width=w, color="#0ea5e9", label="Small (<32² px)")
        ax.bar(x, m_vals, width=w, color="#f59e0b", label="Medium (32²–96² px)")
        ax.bar(x + w, l_vals, width=w, color="#10b981", label="Large (>96² px)")
        ax.set_title(f"COCO-Style Scale AP@0.50 — {title}", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([sp.key for sp in specs], rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("AP@0.50 (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"101-Point COCO-Style Object-Scale AP@0.50 Breakdown ({n_total:,} {split_lbl} Frames)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary CSV & Markdown writers
# ---------------------------------------------------------------------------
def write_summary_outputs(results: Dict[str, Any], specs: Sequence[ModelSpec], out_dir: Path) -> None:
    csv_path = out_dir / "final_literature_summary.csv"
    fieldnames = [
        "slice", "model", "label", "frames",
        "mAP50_all8", "mAP50_95_all8", "mAP50_main6", "mAP50_95_main6",
        "MacroF1_025", "MicroF1_050",
        "moLRP_all8", "moLRP_Score_all8", "oLRP_Loc", "oLRP_FP", "oLRP_FN", "s_star",
        "uLRP_Score_050_all8", "TP_050", "FP_050", "FN_050",
        "VRU_moLRP_Score", "VRU_uLRP_Score_050",
        "person_LAMR_pct", "vru_LAMR_pct",
        "AP50_S", "AP50_M", "AP50_L",
        "TIDE_dAP_BG", "TIDE_dAP_LOC", "TIDE_dAP_CLS", "TIDE_dAP_DUP", "TIDE_dAP_MISS",
        "Lite050_BG", "Lite050_LOC", "Lite050_CLS", "Lite050_DUP", "Lite050_MISS",
    ]
    rows: List[Dict[str, Any]] = []
    for sl in SLICE_ORDER:
        for sp in specs:
            d = results["slices"][sl][sp.key]
            a8 = d["all_8"]
            m6 = d["main_6"]
            v3 = d["vru_3"]
            rows.append(
                {
                    "slice": sl,
                    "model": sp.key,
                    "label": sp.label,
                    "frames": a8["frames"],
                    "mAP50_all8": round(100.0 * a8["coco"]["mAP@0.5"], 3),
                    "mAP50_95_all8": round(100.0 * a8["coco"]["mAP@0.5:0.95"], 3),
                    "mAP50_main6": round(100.0 * m6["coco"]["mAP@0.5"], 3),
                    "mAP50_95_main6": round(100.0 * m6["coco"]["mAP@0.5:0.95"], 3),
                    "MacroF1_025": round(100.0 * a8["cls_025"]["f1_score"], 3),
                    "MicroF1_050": round(100.0 * a8["cls_050"]["micro_f1"], 3),
                    "moLRP_all8": a8["lrp"]["moLRP"],
                    "moLRP_Score_all8": a8["lrp"]["moLRP_Score"],
                    "oLRP_Loc": a8["lrp"]["moLRP_Loc"],
                    "oLRP_FP": a8["lrp"]["moLRP_FP"],
                    "oLRP_FN": a8["lrp"]["moLRP_FN"],
                    "s_star": a8["lrp"]["mean_s_star"],
                    "uLRP_Score_050_all8": a8["lrp"]["uLRP_Score@0.50"],
                    "TP_050": a8["lrp"]["TP@0.50"],
                    "FP_050": a8["lrp"]["FP@0.50"],
                    "FN_050": a8["lrp"]["FN@0.50"],
                    "VRU_moLRP_Score": v3["lrp"]["moLRP_Score"],
                    "VRU_uLRP_Score_050": v3["lrp"]["uLRP_Score@0.50"],
                    "person_LAMR_pct": d["adas_lamr"]["person"]["LAMR_pct"],
                    "vru_LAMR_pct": d["adas_lamr"]["vru"]["LAMR_pct"],
                    "AP50_S": a8["coco_scale"]["AP50_S"],
                    "AP50_M": a8["coco_scale"]["AP50_M"],
                    "AP50_L": a8["coco_scale"]["AP50_L"],
                    "TIDE_dAP_BG": a8["tide"]["dAP"]["dAP_BG"],
                    "TIDE_dAP_LOC": a8["tide"]["dAP"]["dAP_LOC"],
                    "TIDE_dAP_CLS": a8["tide"]["dAP"]["dAP_CLS"],
                    "TIDE_dAP_DUP": a8["tide"]["dAP"]["dAP_DUP"],
                    "TIDE_dAP_MISS": a8["tide"]["dAP"]["dAP_MISS"],
                    "Lite050_BG": a8["tide"]["tide_lite_050"]["BG"],
                    "Lite050_LOC": a8["tide"]["tide_lite_050"]["LOC"],
                    "Lite050_CLS": a8["tide"]["tide_lite_050"]["CLS"],
                    "Lite050_DUP": a8["tide"]["tide_lite_050"]["DUP"],
                    "Lite050_MISS": a8["tide"]["tide_lite_050"]["MISS"],
                }
            )
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    if results.get("per_video_rows"):
        pv_csv = out_dir / "per_video_summary.csv"
        pv_rows = results["per_video_rows"]
        with pv_csv.open("w", newline="", encoding="utf-8") as f:
            pw = csv.DictWriter(f, fieldnames=list(pv_rows[0].keys()))
            pw.writeheader()
            pw.writerows(pv_rows)

    meta = results.get("meta", {})
    n_total = int(meta.get("n_eval_frames", meta.get("n_val_frames", 0)))
    n_empty = int(meta.get("n_empty_frames", 0))
    n_seq = int(meta.get("n_sequences", 0))
    split_lbl = str(meta.get("split_display", "Eval"))
    n_rob = int(results["slices"]["robust_hdr_top20"][specs[0].key]["all_8"]["frames"])
    n_boot = int(meta.get("boot_iters", 1000))
    unit_lbl = str(meta.get("primary_bootstrap_unit", "sequence"))

    def _fmt_boot_row(pair_key: str, sl: str, grp_entry: Dict[str, Any]) -> str:
        u = grp_entry.get("bootstrap_unit", unit_lbl)
        nc = grp_entry.get("n_clusters", 0)
        d1 = grp_entry["d_uLRP_Score_050"]
        d2 = grp_entry["d_Micro_F1_050"]
        if grp_entry.get("insufficient_clusters") or d1["ci95_lo"] is None:
            return (
                f"| `{pair_key}` | `{sl}` | `{u}` (`n={nc}`) | "
                f"{d1['diff']:+.3f} [N/A: <2 küme] | N/A | **UYARI (<2 küme)** | "
                f"{d2['diff']:+.3f} [N/A: <2 küme] |"
            )
        sig = "EVET" if d1["significant_95"] else "HAYIR"
        return (
            f"| `{pair_key}` | `{sl}` | `{u}` (`n={nc}`) | "
            f"{d1['diff']:+.3f} [{d1['ci95_lo']:+.3f}, {d1['ci95_hi']:+.3f}] | "
            f"{d1['p_value']:.4f} | **{sig}** | "
            f"{d2['diff']:+.3f} [{d2['ci95_lo']:+.3f}, {d2['ci95_hi']:+.3f}] |"
        )

    # Markdown report
    md_lines = [
        f"# TermalHDR — Final Literatür Değerlendirme Raporu (`{split_lbl}`: {n_total:,} Kare, {n_seq} Video)",
        "",
        f"- **Üretim Tarihi:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Bölünme ve Bütünlük:** `{meta.get('eval_split', 'auto')}` (`{n_total:,}` ortak kare, `{n_empty}` boş GT karesi dahil `skip_empty={meta.get('skip_empty', False)}`, `{n_seq}` ayrık video sekansı)",
        f"- **Değerlendirilen Model Sayısı:** `{len(specs)}` (`{', '.join(sp.key for sp in specs)}`)",
        "- **Metrik Tanımları:** 101-noktalı COCO-stili AP (maskeli GT eşleştirmeli), LRP (Oksuz et al., ECCV 2018 / TPAMI 2021), TIDE-benzeri (FP-Suppression ΔAP), FLIR-uyarlı MR⁻² (`[10⁻², 10⁰]` FPPI, ignore/reasonable alt kümesiz), Video-Kümeli & Zaman-Bloklu Eşleştirilmiş Bootstrap.",
        "",
        f"## 1. Ana Karşılaştırma Tablosu — `all_val` ({n_total:,} Kare, {n_seq} Video, 8 Sınıf)",
        "",
        "| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) | AP_S |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in [x for x in rows if x["slice"] == "all_val"]:
        md_lines.append(
            f"| **{r['model']}** | {r['mAP50_all8']:.2f} | {r['mAP50_95_all8']:.2f} | "
            f"{r['moLRP_Score_all8']:.2f} | {r['uLRP_Score_050_all8']:.2f} | {r['VRU_uLRP_Score_050']:.2f} | "
            f"{r['person_LAMR_pct']:.2f}% | {r['FP_050']:,} | {r['Lite050_BG']:,} | {r['AP50_S']:.2f} |"
        )

    md_lines += [
        "",
        f"## 2. Yüksek Dinamik Aralık — `robust_hdr_top20` ({n_rob:,} Kare, 8 Sınıf)",
        "",
        "| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in [x for x in rows if x["slice"] == "robust_hdr_top20"]:
        md_lines.append(
            f"| **{r['model']}** | {r['mAP50_all8']:.2f} | {r['mAP50_95_all8']:.2f} | "
            f"{r['moLRP_Score_all8']:.2f} | {r['uLRP_Score_050_all8']:.2f} | {r['VRU_uLRP_Score_050']:.2f} | "
            f"{r['person_LAMR_pct']:.2f}% | {r['FP_050']:,} | {r['Lite050_BG']:,} |"
        )

    # DR slice video distribution
    sv_dist = results.get("slice_video_distribution", {})
    if sv_dist:
        md_lines += [
            "",
            "## 3. DR Dilimlerinin Video Sekansı Dağılımı",
            "",
            "| Dilim | Toplam Kare | Video Sayısı | Video Kırılımı (`video_id: kare (%)`) |",
            "| :--- | ---: | :---: | :--- |",
        ]
        for sl in ("all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"):
            if sl not in sv_dist:
                continue
            info = sv_dist[sl]
            v_str = ", ".join(f"`{v['video_id']}`: {v['frames']} ({v['pct_of_slice']:.1f}%)" for v in info["videos"])
            md_lines.append(
                f"| `{sl}` | {info['total_frames']:,} | {info['n_videos_present']}/{info['n_videos_total']} | {v_str} |"
            )

    # Video-level sign-flip & LOVO summary
    va = results.get("video_analysis", {})
    if va and va.get("pairwise"):
        md_lines += [
            "",
            f"## 4. Video-Düzeyi Exact Sign-Flip & Leave-One-Video-Out (`n = {va.get('n_videos', 0)}` Video)",
            "",
            "| Karşılaştırma | Metrik | Önde Video (`K/V`) | Ort. Video Farkı | Exact Sign-Flip `p` | LOVO `[min, max]` Fark | En Kritik Video |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
        for pk, pdata in va["pairwise"].items():
            sf_map = pdata.get("sign_flip", {})
            lv_map = pdata.get("lovo", {})
            for mk in ("mAP50", "mAP50_95", "moLRP_Score", "uLRP_Score_050"):
                if mk not in sf_map:
                    continue
                sf = sf_map[mk]
                p_txt = f"{sf['p_value']:.5f}" if sf.get("p_value") is not None else "N/A"
                if mk in lv_map:
                    lv = lv_map[mk]
                    lv_txt = f"[{lv['min_diff']:+.3f}, {lv['max_diff']:+.3f}] ({lv['folds_a_ahead']}/{lv['n_folds']})"
                    wv_txt = f"`{lv['worst_dropped_video']}`"
                else:
                    lv_txt = "N/A"
                    wv_txt = "-"
                md_lines.append(
                    f"| `{pk}` | `{mk}` | **{sf.get('wins_a', 0)}/{sf.get('n_videos', 0)}** "
                    f"(tie={sf.get('ties', 0)}) | {sf.get('mean_diff', 0.0):+.3f} | {p_txt} | {lv_txt} | {wv_txt} |"
                )

    md_lines += [
        "",
        f"## 5. Birincil Eşleştirilmiş Bootstrap (`B = {n_boot:,}`, Birim: `{unit_lbl}`, `%95 CI`)",
        "",
        "| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Anlamlı? | ΔMicro-F1@0.50 [95% CI] |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for pair_key, sl_map in results.get("bootstrap", {}).items():
        for sl, grp_map in sl_map.items():
            md_lines.append(_fmt_boot_row(pair_key, sl, grp_map["all_8"]))

    if results.get("bootstrap_time_block"):
        blk_sz = meta.get("time_block_size", 125)
        md_lines += [
            "",
            f"## 6. Zaman-Bloklu Eşleştirilmiş Bootstrap (`B = {n_boot:,}`, Blok Boyutu: `~{blk_sz}` Ardışık Kare)",
            "",
            "| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Anlamlı? | ΔMicro-F1@0.50 [95% CI] |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for pair_key, sl_map in results["bootstrap_time_block"].items():
            for sl, grp_map in sl_map.items():
                md_lines.append(_fmt_boot_row(pair_key, sl, grp_map["all_8"]))

    md_lines += [
        "",
        "## 7. Üretilen Dosyalar ve Grafikler",
        "- `final_literature_summary.csv` & `per_video_summary.csv`",
        "- `fig1_lrp_vru_7slices.png`",
        "- `fig2_tide_error_breakdown.png`",
        "- `fig3_vru_fppi_missrate.png`",
        "- `fig4_bootstrap_ci_significance.png`",
        "- `fig5_coco_scale_ap_sml.png`",
    ]
    (out_dir / "final_literature_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="TermalHDR Final Literature Evaluation Suite")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--drive-out", type=Path, default=DEFAULT_DRIVE_OUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models", type=str, default="all", help="Comma-separated keys or 'all'")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--boot-iters", type=int, default=1000)
    parser.add_argument("--max-val", type=int, default=None, help="Smoke-test cap (e.g. 40)")
    parser.add_argument("--stage-a-only", action="store_true", help="Only build prediction caches")
    parser.add_argument("--stage-b-only", action="store_true", help="Skip GPU inference; use existing caches")
    parser.add_argument("--force-infer", action="store_true", help="Ignore existing caches and re-run GPU inference")
    parser.add_argument("--split-mode", type=str, default="frame", choices=["frame", "sequence"])
    parser.add_argument(
        "--eval-split",
        type=str,
        default="auto",
        choices=["auto", "val", "test", "train_holdout"],
        help="Dataset split to evaluate ('val' = images_thermal_val, 'test' = video_thermal_test)",
    )
    parser.add_argument(
        "--registry",
        type=str,
        default="legacy",
        choices=["legacy", "official", "all"],
        help="Model registry ('official' = clean leak-free 50ep models; 'legacy' = Phase 1 13+ models)",
    )
    parser.add_argument("--sequence-bootstrap", action="store_true", help="Cluster paired bootstrap by video sequence")
    parser.add_argument("--block-size", type=int, default=125, help="Contiguous frame block size for time-blocked bootstrap")
    parser.add_argument("--skip-empty", action="store_true", help="Skip 0-GT frames (default False: evaluate all frames incl. empty)")
    args = parser.parse_args()

    skip_empty = bool(args.skip_empty)
    if args.eval_split == "test" and skip_empty:
        raise ValueError("--skip-empty is forbidden when --eval-split test; all 3,749 frames must be evaluated.")

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "predictions_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger = TeeLogger(out_dir / "run.log")

    try:
        if args.registry == "official":
            registry = get_official_clean_registry()
        elif args.registry == "all":
            seen_keys = set()
            registry = []
            for sp in get_official_clean_registry() + get_model_registry():
                if sp.key not in seen_keys:
                    seen_keys.add(sp.key)
                    registry.append(sp)
        else:
            registry = get_model_registry()

        if args.models.strip().lower() == "all":
            specs: List[ModelSpec] = []
            for sp in registry:
                ckpt_p = args.drive_out / sp.ckpt_rel
                cfg_p = REPO_ROOT / sp.config_rel
                local_cache = cache_dir / f"{sp.key}.pt"
                has_weights = ckpt_p.exists() or (args.stage_b_only and local_cache.exists())
                if not cfg_p.exists() or not has_weights:
                    if args.registry == "official":
                        missing_target = cfg_p if not cfg_p.exists() else ckpt_p
                        raise FileNotFoundError(
                            f"Official registry model '{sp.key}' missing required file: {missing_target}"
                        )
                    if sp.optional or args.registry == "all":
                        continue
                    missing_target = cfg_p if not cfg_p.exists() else ckpt_p
                    raise FileNotFoundError(f"Required model '{sp.key}' missing file: {missing_target}")
                specs.append(sp)
        else:
            req = [x.strip() for x in args.models.split(",") if x.strip()]
            by_key = {sp.key: sp for sp in registry}
            unknown = [k for k in req if k not in by_key]
            if unknown:
                raise KeyError(f"Unknown model key(s) {unknown} for registry='{args.registry}'")
            specs = []
            for k in req:
                sp = by_key[k]
                ckpt_p = args.drive_out / sp.ckpt_rel
                cfg_p = REPO_ROOT / sp.config_rel
                local_cache = cache_dir / f"{sp.key}.pt"
                if not cfg_p.exists():
                    raise FileNotFoundError(f"Config not found for '{sp.key}': {cfg_p}")
                if not ckpt_p.exists() and not (args.stage_b_only and local_cache.exists()):
                    raise FileNotFoundError(f"Checkpoint not found for '{sp.key}': {ckpt_p}")
                specs.append(sp)

        if not specs:
            raise RuntimeError(f"No active models resolved for registry='{args.registry}', models='{args.models}'.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.log(f"=== TermalHDR Final Literature Eval START | Device={device} | Models={len(specs)} ===")
        logger.log(f"Models: {', '.join(sp.key for sp in specs)}")
        logger.log(f"OutDir: {out_dir}")

        # Read seed & target_classes from first active ModelSpec config (not hardcoded v51_resnet50.yaml)
        base_cfg_path = REPO_ROOT / specs[0].config_rel
        base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
        seed = int(base_cfg.get("project", {}).get("seed", 42))
        target_classes = base_cfg.get("data", {}).get("target_classes")
        splits = discover_flir_splits(args.data_root)
        if args.eval_split == "auto":
            resolved_split = "val" if "val" in splits else "train_holdout"
        else:
            resolved_split = args.eval_split
        split_display = {"val": "Val", "test": "Test", "train_holdout": "Holdout"}.get(resolved_split, resolved_split)

        variants_needed = list(dict.fromkeys(sp.variant for sp in specs))
        val_ds_map, val_samples_map, class_names = _build_aligned_val_datasets(
            splits,
            variants_needed,
            target_classes,
            seed,
            max_val=args.max_val,
            split_mode=args.split_mode,
            eval_split=args.eval_split,
            skip_empty=skip_empty,
        )
        val_16_samples = val_samples_map.get("hdr_irnet") or val_samples_map["_16bit_ref"]
        id_to_seq = {int(s["image_id"]): extract_video_sequence_id(str(s.get("file_name", ""))) for s in val_16_samples}
        id_to_block = build_time_block_ids(val_16_samples, block_size=args.block_size)
        expected_ids = {int(s["image_id"]) for s in val_16_samples}
        n_empty_frames = sum(1 for s in val_16_samples if len(s.get("objects", [])) == 0)
        logger.log(
            f"Eval split (arg={args.eval_split}, resolved={resolved_split}, skip_empty={skip_empty}) ready: "
            f"{len(expected_ids)} frames ({n_empty_frames} empty frames, {len(set(id_to_seq.values()))} sequences, "
            f"{len(set(id_to_block.values()))} time-blocks @ ~{args.block_size}f) | classes={class_names}"
        )
        if args.eval_split == "test":
            assert len(expected_ids) == 3749 and len(set(id_to_seq.values())) == 8, (
                f"Official video_thermal_test integrity check failed: expected 3749 frames and 8 videos, "
                f"got {len(expected_ids)} frames and {len(set(id_to_seq.values()))} videos."
            )

        # DR stats & 7 slices (reuse local split dr_stats.csv or DEFAULT_DR_CSV only when exact IDs match)
        local_dr_csv = out_dir / f"dr_stats_{resolved_split}.csv"
        dr_rows: Optional[List[Dict[str, Any]]] = None
        for cand_csv in (local_dr_csv, DEFAULT_DR_CSV):
            if args.max_val is None and cand_csv.exists():
                with cand_csv.open("r", encoding="utf-8") as f:
                    loaded_rows = list(csv.DictReader(f))
                loaded_ids = {int(r["image_id"]) for r in loaded_rows}
                if loaded_ids == expected_ids:
                    dr_rows = [
                        {
                            "val_pos": int(r["val_pos"]),
                            "image_id": int(r["image_id"]),
                            "file_name": r["file_name"],
                            "dr_full": float(r["dr_full"]),
                            "dr_bits": float(r["dr_bits"]),
                            "dr_robust": float(r["dr_robust"]),
                            "hotspot_ratio": float(r["hotspot_ratio"]),
                            "num_gt_boxes": int(r.get("num_gt_boxes", 0)),
                        }
                        for r in loaded_rows
                    ]
                    logger.log(f"Reused DR stats from {cand_csv.name} ({len(dr_rows)} frames)")
                    break
        if dr_rows is None:
            logger.log("Computing 16-bit DR stats from raw TIFFs...")
            dr_rows = compute_val_dr_stats(val_16_samples)
            if dr_rows:
                with local_dr_csv.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(dr_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(dr_rows)

        slices, cutoffs = build_dr_slices(dr_rows)
        slice_video_dist = compute_slice_video_distribution(slices, id_to_seq)
        for s in SLICE_ORDER:
            v_info = slice_video_dist[s]
            top_v = ", ".join(
                f"{v['video_id']}:{v['frames']}({v['pct_of_slice']:.1f}%)" for v in v_info["videos"]
            )
            logger.log(
                f"  Slice {s:<20s}: {len(slices[s]):4d} frames across "
                f"{v_info['n_videos_present']}/{v_info['n_videos_total']} videos [{top_v}]"
            )

        # -------------------------------------------------------------------
        # STAGE A: Prediction Cache Generation / Reuse (Verified SHA256 + Split + skip_empty)
        # -------------------------------------------------------------------
        preds_all: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
        gts_ref: Dict[int, Dict[str, np.ndarray]] = {}
        fps_map: Dict[str, float] = {}
        sha_map: Dict[str, str] = {}

        def _is_valid_cache(cached_obj: Any, expected_sha: Optional[str]) -> bool:
            if not isinstance(cached_obj, dict):
                return False
            c_preds = cached_obj.get("preds_by_id")
            c_gts = cached_obj.get("gts_by_id")
            c_meta = cached_obj.get("meta")
            if not isinstance(c_preds, dict) or not isinstance(c_gts, dict) or not isinstance(c_meta, dict):
                return False
            if set(c_preds.keys()) != expected_ids or set(c_gts.keys()) != expected_ids:
                return False
            if c_meta.get("split") != resolved_split and c_meta.get("split") != args.eval_split:
                return False
            if c_meta.get("skip_empty") is not skip_empty:
                return False
            if expected_sha is not None and c_meta.get("ckpt_sha256") != expected_sha:
                return False
            return True

        for idx, sp in enumerate(specs, start=1):
            local_cache = cache_dir / f"{sp.key}.pt"
            ckpt_p = args.drive_out / sp.ckpt_rel
            ckpt_sha: Optional[str] = _sha256_file(ckpt_p) if ckpt_p.exists() else None
            if ckpt_sha is not None:
                logger.log(f"[{idx}/{len(specs)}] {sp.key:<16s} | ckpt={sp.ckpt_rel} | sha256={ckpt_sha}")
            loaded = False

            if not args.force_infer and local_cache.exists():
                cached = torch.load(local_cache, map_location="cpu", weights_only=False)
                if _is_valid_cache(cached, ckpt_sha):
                    preds_all[sp.key] = cached["preds_by_id"]
                    gts_ref = cached["gts_by_id"]
                    fps_map[sp.key] = float(cached.get("fps", 0.0))
                    sha_map[sp.key] = ckpt_sha or str(cached["meta"].get("ckpt_sha256", "unknown"))
                    logger.log(
                        f"[{idx}/{len(specs)}] {sp.key:<16s} | VERIFIED LOCAL CACHE HIT "
                        f"({len(expected_ids)} frames, sha256={sha_map[sp.key][:12]})"
                    )
                    loaded = True
                else:
                    logger.log(
                        f"[{idx}/{len(specs)}] {sp.key:<16s} | [WARN] Local cache rejected "
                        f"(split/sha256/skip_empty mismatch); regenerating..."
                    )

            if not loaded and not args.force_infer and sp.drive_cache_rel is not None:
                drive_cache = args.drive_out / sp.drive_cache_rel
                if drive_cache.exists():
                    cached = torch.load(drive_cache, map_location="cpu", weights_only=False)
                    if _is_valid_cache(cached, ckpt_sha):
                        sub_preds = {iid: cached["preds_by_id"][iid] for iid in expected_ids}
                        sub_gts = {iid: cached["gts_by_id"][iid] for iid in expected_ids}
                        fps_val = float(cached.get("fps", 0.0))
                        eff_sha = ckpt_sha or str(cached["meta"].get("ckpt_sha256", "unknown"))
                        cache_meta = {
                            "split": resolved_split,
                            "eval_split_arg": args.eval_split,
                            "ckpt_sha256": eff_sha,
                            "skip_empty": skip_empty,
                            "n_frames": len(expected_ids),
                        }
                        tmp_p = local_cache.with_suffix(".pt.tmp")
                        torch.save(
                            {"preds_by_id": sub_preds, "gts_by_id": sub_gts, "fps": fps_val, "meta": cache_meta},
                            tmp_p,
                        )
                        os.replace(tmp_p, local_cache)
                        preds_all[sp.key] = sub_preds
                        gts_ref = sub_gts
                        fps_map[sp.key] = fps_val
                        sha_map[sp.key] = eff_sha
                        logger.log(f"[{idx}/{len(specs)}] {sp.key:<16s} | VERIFIED DRIVE CACHE REUSED -> {local_cache.name}")
                        loaded = True

            if not loaded:
                if args.stage_b_only:
                    raise FileNotFoundError(
                        f"--stage-b-only set but verified cache missing/invalid for {sp.key}: {local_cache}"
                    )
                cfg_p = REPO_ROOT / sp.config_rel
                if not ckpt_p.exists():
                    raise FileNotFoundError(f"Checkpoint not found for {sp.key}: {ckpt_p}")
                assert ckpt_sha is not None

                logger.log(
                    f"[{idx}/{len(specs)}] {sp.key:<16s} | Running GPU inference "
                    f"({ckpt_p.name}, sha256={ckpt_sha[:12]})..."
                )
                t0 = time.perf_counter()
                cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
                det_cfg = cfg.get("detector", {})
                hdr_cfg = cfg.get("hdr_layer", {})
                model, _ = build_detector_experiment(
                    variant=sp.variant,
                    num_classes=len(class_names),
                    backbone_name=det_cfg.get("backbone", "fasterrcnn_resnet50_fpn_v2"),
                    pretrained_backbone=False,
                    freeze_backbone=bool(det_cfg.get("freeze_backbone", False)),
                    trainable_backbone_layers=int(det_cfg.get("trainable_backbone_layers", 5)),
                    min_size=int(det_cfg.get("min_size", 640)),
                    max_size=int(det_cfg.get("max_size", 800)),
                    hdr_kwargs=hdr_cfg,
                )
                state = torch.load(ckpt_p, map_location=device, weights_only=True)
                model.load_state_dict(state)
                model.to(device)

                preds_by_id, gts_by_id, fps_val = collect_predictions(
                    model,
                    val_ds_map[sp.variant],
                    val_samples_map[sp.variant],
                    device=device,
                    batch_size=args.batch_size,
                    score_threshold=0.05,
                )
                cache_meta = {
                    "split": resolved_split,
                    "eval_split_arg": args.eval_split,
                    "ckpt_sha256": ckpt_sha,
                    "skip_empty": skip_empty,
                    "n_frames": len(expected_ids),
                }
                tmp_p = local_cache.with_suffix(".pt.tmp")
                torch.save(
                    {"preds_by_id": preds_by_id, "gts_by_id": gts_by_id, "fps": fps_val, "meta": cache_meta},
                    tmp_p,
                )
                os.replace(tmp_p, local_cache)
                preds_all[sp.key] = preds_by_id
                gts_ref = gts_by_id
                fps_map[sp.key] = fps_val
                sha_map[sp.key] = ckpt_sha
                logger.log(
                    f"[{idx}/{len(specs)}] {sp.key:<16s} | SAVED {local_cache.name} "
                    f"(sha256={ckpt_sha[:12]}) | {fps_val:.1f} FPS ({time.perf_counter() - t0:.1f}s)"
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        if args.stage_a_only:
            logger.log("Stage A complete (--stage-a-only). Exiting.")
            return

        # -------------------------------------------------------------------
        # STAGE B: Pure Mathematical Metric & Figure Engine (CPU)
        # -------------------------------------------------------------------
        logger.log("=== STAGE B: Computing Literature Metrics (COCO, LRP, TIDE, LAMR, Bootstrap) ===")
        t_b = time.perf_counter()
        main6_names = [c for c in class_names if c.lower() not in EXCLUDE_MAIN6]
        vru_names = [c for c in class_names if c.lower() in VRU_CLASSES]
        person_cid = [class_names.index("person") + 1] if "person" in class_names else []
        vru_cids = [i + 1 for i, c in enumerate(class_names) if c.lower() in VRU_CLASSES]

        primary_boot_unit = "sequence" if args.sequence_bootstrap else "frame"
        results: Dict[str, Any] = {
            "meta": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "eval_split": resolved_split,
                "split_display": split_display,
                "skip_empty": skip_empty,
                "n_eval_frames": len(expected_ids),
                "n_val_frames": len(expected_ids),
                "n_empty_frames": n_empty_frames,
                "n_sequences": len(set(id_to_seq.values())),
                "n_time_blocks": len(set(id_to_block.values())),
                "time_block_size": int(args.block_size),
                "boot_iters": int(args.boot_iters),
                "primary_bootstrap_unit": primary_boot_unit,
                "class_names": class_names,
                "cutoffs": cutoffs,
                "models": [
                    {
                        "key": sp.key,
                        "label": sp.label,
                        "ckpt_rel": sp.ckpt_rel,
                        "ckpt_sha256": sha_map.get(sp.key, ""),
                        "fps": round(fps_map[sp.key], 2),
                    }
                    for sp in specs
                ],
            },
            "slice_video_distribution": slice_video_dist,
            "slices": {},
            "bootstrap": {},
            "bootstrap_sequence": {},
            "bootstrap_time_block": {},
            "per_video_rows": [],
            "video_analysis": {},
        }

        for sl in SLICE_ORDER:
            t_sl = time.perf_counter()
            ordered_ids = sorted(iid for iid in slices[sl] if iid in gts_ref)
            results["slices"][sl] = {}
            for sp in specs:
                p_all8 = [preds_all[sp.key][iid] for iid in ordered_ids]
                g_all8 = [gts_ref[iid] for iid in ordered_ids]

                # 1. All 8 classes
                coco_8 = compute_map_metrics(p_all8, g_all8, num_classes=len(class_names))
                cls025_8 = compute_detection_classification_metrics(
                    p_all8, g_all8, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.25
                )
                cls025_8.pop("confusion_matrix", None)
                cls025_8.pop("confusion_matrix_labels", None)
                cls050_8 = compute_detection_classification_metrics(
                    p_all8, g_all8, len(class_names), class_names=class_names, iou_threshold=0.50, conf_threshold=0.50
                )
                cls050_8.pop("confusion_matrix", None)
                cls050_8.pop("confusion_matrix_labels", None)

                lrp_8 = compute_lrp_metrics(p_all8, g_all8, class_names, iou_threshold=0.50, fixed_conf=0.50)
                tide_8 = compute_tide_metrics(p_all8, g_all8, len(class_names), tau_f=0.50, tau_b=0.10, fixed_conf=0.50)
                scale_8 = compute_coco_scale_ap(p_all8, g_all8, len(class_names), iou_threshold=0.50)

                # 2. Main 6 classes
                p_m6, g_m6, names_m6 = filter_records_by_classes(preds_all[sp.key], gts_ref, ordered_ids, class_names, main6_names)
                coco_m6 = compute_map_metrics(p_m6, g_m6, num_classes=len(names_m6))
                lrp_m6 = compute_lrp_metrics(p_m6, g_m6, names_m6, iou_threshold=0.50, fixed_conf=0.50)

                # 3. ADAS VRU 3 classes
                p_v3, g_v3, names_v3 = filter_records_by_classes(preds_all[sp.key], gts_ref, ordered_ids, class_names, vru_names)
                coco_v3 = compute_map_metrics(p_v3, g_v3, num_classes=len(names_v3))
                lrp_v3 = compute_lrp_metrics(p_v3, g_v3, names_v3, iou_threshold=0.50, fixed_conf=0.50)

                # 4. ADAS LAMR / FPPI
                lamr_person = compute_lamr_fppi(p_all8, g_all8, person_cid, iou_threshold=0.50)
                lamr_vru = compute_lamr_fppi(p_all8, g_all8, vru_cids, iou_threshold=0.50)

                results["slices"][sl][sp.key] = {
                    "all_8": {
                        "frames": len(ordered_ids),
                        "coco": coco_8,
                        "cls_025": cls025_8,
                        "cls_050": cls050_8,
                        "lrp": lrp_8,
                        "tide": tide_8,
                        "coco_scale": scale_8,
                    },
                    "main_6": {"coco": coco_m6, "lrp": lrp_m6},
                    "vru_3": {"coco": coco_v3, "lrp": lrp_v3},
                    "adas_lamr": {"person": lamr_person, "vru": lamr_vru},
                }
            logger.log(f"  Scored slice {sl:<20s} ({len(ordered_ids):4d} frames) in {time.perf_counter() - t_sl:.1f}s")

        # Paired Bootstrap (B=1,000): Sequence-clustered + Time-blocked (~125f) + Frame
        boot_pairs = []
        avail = {sp.key for sp in specs}
        for a, b in [
            ("v6_1_best", "8bit_jpg_1_best"),
            ("v6_1_best", "8bit_minmax_1_best"),
            ("v6_1_best", "v5_2_2_1_best"),
            ("v6_1_molrp", "8bit_jpg_1_molrp"),
            ("v6_1_molrp", "8bit_minmax_1_molrp"),
            ("v6_1_molrp", "v5_2_2_1_molrp"),
            ("v6_1_ep50", "8bit_jpg_1_ep50"),
            ("v6_1_ep50", "8bit_minmax_1_ep50"),
            ("v6_1_ep50", "v5_2_2_1_ep50"),
            ("v5_2_2_1_best", "8bit_jpg_1_best"),
            ("v5_2_2_1_best", "8bit_minmax_1_best"),
            ("v5_2_2_1_molrp", "8bit_jpg_1_molrp"),
            ("v5_2_2_1_molrp", "8bit_minmax_1_molrp"),
            ("v5_2_2_1_ep50", "8bit_jpg_1_ep50"),
            ("v5_2_2_1_ep50", "8bit_minmax_1_ep50"),
            ("v6_1", "8bit_jpg_ep50"),
            ("v6_1", "8bit_minmax_ep50"),
            ("v6_1_ep50", "8bit_jpg_ep50"),
            ("v6_0_lrp", "8bit_jpg_ep50"),
            ("v5_2_2_cd", "8bit_jpg_ep50"),
            ("8bit_jpg_ep50", "8bit_jpg"),
            ("v6_0_lrp", "8bit_jpg"),
            ("v6_0_lrp", "v5_2_2_cd"),
            ("v6_0", "8bit_jpg"),
            ("v5_2_2", "8bit_jpg"),
            ("v5_2_2_cd", "8bit_jpg"),
            ("v5_2_2_cd", "v5_2_2"),
            ("v5_2_2_cd", "v5_2"),
            ("v5_2", "8bit_jpg"),
            ("v5_2", "v5_1"),
            ("v5_1", "8bit_jpg"),
        ]:
            if a in avail and b in avail:
                boot_pairs.append((a, b))

        # Per-video breakdown (per_video_summary.csv), Leave-One-Video-Out, and exact video sign-flip
        t_pv = time.perf_counter()
        per_video_rows, video_analysis = compute_per_video_and_lovo_analysis(
            preds_all=preds_all,
            gts_ref=gts_ref,
            id_to_seq=id_to_seq,
            specs=specs,
            class_names=class_names,
            boot_pairs=boot_pairs,
        )
        results["per_video_rows"] = per_video_rows
        results["video_analysis"] = video_analysis
        logger.log(
            f"Per-video breakdown & LOVO/sign-flip done ({video_analysis['n_videos']} videos, "
            f"{len(per_video_rows)} rows in {time.perf_counter() - t_pv:.1f}s)"
        )
        for pk, pdata in video_analysis.get("pairwise", {}).items():
            sf_map = pdata.get("sign_flip", {})
            if "mAP50" in sf_map and "uLRP_Score_050" in sf_map:
                sf_m = sf_map["mAP50"]
                sf_l = sf_map["uLRP_Score_050"]
                logger.log(
                    f"  [Video {pk}] mAP50 wins={sf_m.get('wins_a', 0)}/{sf_m.get('n_videos', 0)} "
                    f"(Δ={sf_m.get('mean_diff', 0.0):+.3f}, sign-flip p={sf_m.get('p_value')}) | "
                    f"uLRP@0.50 wins={sf_l.get('wins_a', 0)}/{sf_l.get('n_videos', 0)} "
                    f"(Δ={sf_l.get('mean_diff', 0.0):+.3f}, sign-flip p={sf_l.get('p_value')})"
                )

        boot_slices = ["all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"]
        for a, b in boot_pairs:
            pair_key = f"{a}_vs_{b}"
            results["bootstrap"][pair_key] = {}
            results["bootstrap_sequence"][pair_key] = {}
            results["bootstrap_time_block"][pair_key] = {}
            for sl in boot_slices:
                ordered_ids = sorted(iid for iid in slices[sl] if iid in gts_ref)
                seq_clusters = [id_to_seq[iid] for iid in ordered_ids]
                blk_clusters = [id_to_block[iid] for iid in ordered_ids]
                ca_8 = _per_frame_lrp_counts(preds_all[a], gts_ref, ordered_ids, None)
                cb_8 = _per_frame_lrp_counts(preds_all[b], gts_ref, ordered_ids, None)
                ca_v = _per_frame_lrp_counts(preds_all[a], gts_ref, ordered_ids, vru_cids)
                cb_v = _per_frame_lrp_counts(preds_all[b], gts_ref, ordered_ids, vru_cids)

                seq_res = {
                    "all_8": run_paired_bootstrap(
                        ca_8, cb_8, n_boot=args.boot_iters, seed=42,
                        cluster_ids=seq_clusters, cluster_unit_name="sequence", warn_fn=logger.log,
                    ),
                    "vru_3": run_paired_bootstrap(
                        ca_v, cb_v, n_boot=args.boot_iters, seed=42,
                        cluster_ids=seq_clusters, cluster_unit_name="sequence", warn_fn=logger.log,
                    ),
                }
                blk_res = {
                    "all_8": run_paired_bootstrap(
                        ca_8, cb_8, n_boot=args.boot_iters, seed=42,
                        cluster_ids=blk_clusters, cluster_unit_name="time_block", warn_fn=logger.log,
                    ),
                    "vru_3": run_paired_bootstrap(
                        ca_v, cb_v, n_boot=args.boot_iters, seed=42,
                        cluster_ids=blk_clusters, cluster_unit_name="time_block", warn_fn=logger.log,
                    ),
                }
                results["bootstrap_sequence"][pair_key][sl] = seq_res
                results["bootstrap_time_block"][pair_key][sl] = blk_res
                if args.sequence_bootstrap:
                    results["bootstrap"][pair_key][sl] = seq_res
                else:
                    results["bootstrap"][pair_key][sl] = {
                        "all_8": run_paired_bootstrap(ca_8, cb_8, n_boot=args.boot_iters, seed=42, cluster_ids=None),
                        "vru_3": run_paired_bootstrap(ca_v, cb_v, n_boot=args.boot_iters, seed=42, cluster_ids=None),
                    }
        logger.log(
            f"Paired Bootstrap done ({len(boot_pairs)} pairs x {len(boot_slices)} slices, "
            f"B={args.boot_iters}, primary_unit={primary_boot_unit} + time_block@{args.block_size}f)"
        )

        # Save JSON, CSV, MD
        json_path = out_dir / "final_literature_results.json"
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        write_summary_outputs(results, specs, out_dir)
        logger.log("Saved JSON, CSV, and Markdown summary.")

        # Save 5 publication figures
        save_fig1_lrp_vru(results, specs, out_dir / "fig1_lrp_vru_7slices.png")
        save_fig2_tide(results, specs, out_dir / "fig2_tide_error_breakdown.png")
        save_fig3_vru_fppi(results, specs, out_dir / "fig3_vru_fppi_missrate.png")
        save_fig4_bootstrap(results, out_dir / "fig4_bootstrap_ci_significance.png")
        save_fig5_coco_scale(results, specs, out_dir / "fig5_coco_scale_ap_sml.png")
        logger.log(f"Saved fig1..fig5 in {out_dir}")
        logger.log(f"=== ALL DONE in {time.perf_counter() - t_b:.1f}s (Stage B) ===")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
```

---

## DOSYA: `tests/test_hdr_pipeline.py`

```python
"""Unit & integration tests for TermalHDR (14/16-bit IO, FLIR loader, HDR-IRNet gradients)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from termalhdr.data import (
    FLIRThermalDataset,
    discover_flir_splits,
    export_flir_to_yolo,
    generate_synthetic_flir_dataset,
    read_raw_thermal,
    to_8bit_clahe,
    to_8bit_minmax,
    write_16bit_tiff,
)
from termalhdr.data.flir_adas import detection_collate_fn
from termalhdr.eval import (
    compute_detection_classification_metrics,
    compute_map_metrics,
    save_confusion_matrix_plot,
    verify_hdr_gradient_flow,
)
from termalhdr.models import LearnableHDRLayer, build_detector_experiment


def test_16bit_tiff_preserves_dynamic_range_and_rejects_8bit(tmp_path: Path) -> None:
    arr = np.array([[100, 4500], [9200, 16300]], dtype=np.uint16)
    tiff_path = write_16bit_tiff(tmp_path / "sample14.tiff", arr)

    raw, info = read_raw_thermal(tiff_path, require_high_bit=True, return_info=True)
    assert raw.dtype == np.float32
    assert np.allclose(raw, arr.astype(np.float32))
    assert info.inferred_bits == 14
    assert info.dynamic_range == pytest.approx(16200.0)

    jpg_path = tmp_path / "sample8.jpg"
    cv2.imwrite(str(jpg_path), np.array([[10, 100], [200, 250]], dtype=np.uint8))
    with pytest.raises(ValueError, match="8-bit image rejected"):
        read_raw_thermal(jpg_path, require_high_bit=True)


def test_8bit_quantizers_shape_and_bounds() -> None:
    raw = np.linspace(4000.0, 15000.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    mm = to_8bit_minmax(raw)
    cl = to_8bit_clahe(raw)
    assert mm.shape == (3, 64, 64)
    assert cl.shape == (3, 64, 64)
    assert 0.0 <= mm.min() <= mm.max() <= 1.0
    assert 0.0 <= cl.min() <= cl.max() <= 1.0


def test_learnable_hdr_layer_gradient_flow() -> None:
    layer = LearnableHDRLayer(num_bands=6, norm_mode="quantile_dual", use_log_branch=True)
    x = torch.rand(2, 1, 64, 64) * 14000.0 + 1000.0
    out = layer(x)
    assert out.shape == (2, 3, 64, 64)
    assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0

    loss = out.mean() + (out[:, 0] - out[:, 1]).pow(2).mean() + 0.01 * layer.regularization_loss()
    loss.backward()
    assert layer.raw_k.grad is not None and layer.raw_k.grad.abs().sum().item() > 0.0
    assert layer.b.grad is not None and layer.b.grad.abs().sum().item() > 0.0
    assert layer.proj.weight.grad is not None and layer.proj.weight.grad.abs().sum().item() > 0.0
    assert layer.scene_mlp is not None
    assert layer.scene_mlp[2].weight.grad is not None and layer.scene_mlp[2].weight.grad.abs().sum().item() > 0.0


def test_hdr_v3_hotspot_immunity_and_bounded_thresholds() -> None:
    layer = LearnableHDRLayer(
        num_bands=8,
        norm_mode="quantile_dual",
        q_low=0.01,
        q_high=0.99,
        b_min=0.05,
        b_max=0.95,
        use_scene_adaptive=True,
    )
    # Construct identical scene body [7000, 8200]; inject extreme 65000 DN hotspot in 0.2% pixels
    base = torch.linspace(7000.0, 8200.0, 64 * 64, dtype=torch.float32).view(1, 1, 64, 64)
    with_hotspot = base.clone()
    with_hotspot[0, 0, :3, :3] = 65000.0  # 9 / 4096 = 0.22% extreme hot spike

    norm_clean = layer.normalize(base)
    norm_hot = layer.normalize(with_hotspot)
    # Scene body (excluding top/bottom 2%) must NOT be crushed by the 65000 DN spike
    body_mask = (base > 7050.0) & (base < 8150.0)
    assert float((norm_clean[body_mask] - norm_hot[body_mask]).abs().max()) < 0.01

    # Extreme raw logits must remain strictly inside [0.05, 0.95]
    with torch.no_grad():
        layer.b.fill_(-100.0)
    assert float(layer.thresholds().min()) >= 0.05 - 1e-6
    with torch.no_grad():
        layer.b.fill_(100.0)
    assert float(layer.thresholds().max()) <= 0.95 + 1e-6

    # Regularizer penalizes collapsed thresholds; threshold gap term is zero when well separated
    layer_fresh = LearnableHDRLayer(num_bands=8, min_band_gap=0.05)
    assert float(layer.regularization_loss()) > float(layer_fresh.regularization_loss())
    layer_gap_only = LearnableHDRLayer(num_bands=8, min_band_gap=0.05, proj_decorr_weight=0.0, rgb_corr_weight=0.0)
    assert float(layer_gap_only.regularization_loss()) == pytest.approx(0.0)


def test_synthetic_flir_dataset_and_yolo_export(tmp_path: Path) -> None:
    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_SYNTH", num_train=4, num_val=2, height=128, width=160, seed=7
    )
    splits = discover_flir_splits(ds_root)
    assert "train" in splits and "val" in splits
    assert splits["train"].tiff_dir is not None

    ds_16 = FLIRThermalDataset(splits["train"].split_dir, mode="16bit", target_classes=["person", "bike", "car"])
    ds_8 = FLIRThermalDataset(splits["train"].split_dir, mode="8bit_minmax", target_classes=["person", "bike", "car"])
    assert len(ds_16) == len(ds_8)

    im16, tgt16 = ds_16[0]
    im8, _ = ds_8[0]
    assert im16.shape == (1, 128, 160)
    assert im8.shape == (3, 128, 160)
    assert tgt16["boxes"].shape[1] == 4

    stats = export_flir_to_yolo(splits["train"].split_dir, tmp_path / "yolo_labels")
    assert stats["images"] == 4
    assert stats["boxes"] > 0


def test_hdr_irnet_vs_baseline_forward_backward(tmp_path: Path) -> None:
    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_DET", num_train=2, num_val=2, height=256, width=320, seed=11
    )
    splits = discover_flir_splits(ds_root)

    ds_16 = FLIRThermalDataset(splits["train"].split_dir, mode="16bit", target_classes=["person", "bike", "car"])
    ds_8 = FLIRThermalDataset(splits["train"].split_dir, mode="8bit_minmax", target_classes=["person", "bike", "car"])

    imgs_16, tgts_16 = detection_collate_fn([ds_16[i] for i in range(len(ds_16))])
    imgs_8, tgts_8 = detection_collate_fn([ds_8[i] for i in range(len(ds_8))])

    hdr_model, _ = build_detector_experiment(
        variant="hdr_irnet",
        num_classes=3,
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
    )
    base_model, _ = build_detector_experiment(
        variant="8bit_minmax",
        num_classes=3,
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
    )

    grad_info = verify_hdr_gradient_flow(hdr_model, imgs_16, tgts_16, torch.device("cpu"))
    assert grad_info["has_hdr_layer"] is True
    assert grad_info["grad_raw_k"] > 0.0
    assert grad_info["grad_b"] > 0.0

    base_model.train()
    base_losses = base_model(imgs_8, tgts_8)
    sum(base_losses.values()).backward()


def test_map_metrics_perfect_match() -> None:
    gt = [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]]), "labels": np.array([1])}]
    pred = [
        {
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0]]),
            "scores": np.array([0.95]),
            "labels": np.array([1]),
        }
    ]
    res = compute_map_metrics(pred, gt, num_classes=3)
    assert res["mAP@0.5"] == pytest.approx(1.0)
    assert res["mAP@0.5:0.95"] == pytest.approx(1.0)


def test_f1_and_confusion_matrix_with_fp_fn(tmp_path: Path) -> None:
    gt = [
        {
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 140.0, 140.0]]),
            "labels": np.array([1, 2]),
        }
    ]
    pred = [
        {
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0], [200.0, 200.0, 230.0, 230.0]]),
            "scores": np.array([0.90, 0.80]),
            "labels": np.array([1, 1]),
        }
    ]
    cls_res = compute_detection_classification_metrics(
        pred, gt, num_classes=2, class_names=["person", "car"], iou_threshold=0.50, conf_threshold=0.25
    )
    # person: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    assert cls_res["per_class"]["person"]["tp"] == 1
    assert cls_res["per_class"]["person"]["fp"] == 1
    assert cls_res["per_class"]["person"]["precision"] == pytest.approx(0.5)
    assert cls_res["per_class"]["person"]["recall"] == pytest.approx(1.0)
    assert cls_res["per_class"]["person"]["f1"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    # car: TP=0, FN=1 (missed)
    assert cls_res["per_class"]["car"]["fn"] == 1
    assert cls_res["confusion_matrix"] == [[1, 0, 0], [0, 0, 1], [1, 0, 0]]

    png_path = tmp_path / "cm.png"
    save_confusion_matrix_plot(cls_res["confusion_matrix"], cls_res["confusion_matrix_labels"], png_path)
    assert png_path.exists() and png_path.stat().st_size > 0


def test_v31_backbone_unfrozen_and_resolution() -> None:
    model, _ = build_detector_experiment(
        variant="hdr_irnet",
        num_classes=8,
        backbone_name="fasterrcnn_resnet50_fpn_v2",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=640,
        max_size=800,
    )
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == total, f"Expected 100% trainable params with trainable_backbone_layers=5, got {trainable}/{total}"
    assert model.detector.backbone.body.conv1.weight.requires_grad is True
    assert tuple(model.detector.transform.min_size) == (640,)
    assert int(model.detector.transform.max_size) == 800


def test_v31_thermal_safe_augmentation(tmp_path: Path) -> None:
    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_AUG", num_train=4, num_val=2, height=128, width=160, seed=19
    )
    splits = discover_flir_splits(ds_root)
    ds_aug = FLIRThermalDataset(
        splits["train"].split_dir,
        mode="16bit",
        target_classes=["person", "bike", "car"],
        augment=True,
        hflip_prob=1.0,
        crop_prob=1.0,
        crop_min_scale=0.85,
    )
    img, tgt = ds_aug[0]
    assert img.shape == (1, 128, 160)
    assert float(img.max()) > 255.0  # 14/16-bit DN physics preserved
    boxes = tgt["boxes"]
    assert boxes.shape[0] > 0
    assert bool(((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).all())
    assert float(boxes[:, [0, 2]].min()) >= 0.0 and float(boxes[:, [0, 2]].max()) <= 160.0
    assert float(boxes[:, [1, 3]].min()) >= 0.0 and float(boxes[:, [1, 3]].max()) <= 128.0


def test_v31_train_compare_resume_baseline_cache_and_snapshots(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import eval_high_dr
    import train_compare

    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_V31", num_train=4, num_val=2, height=128, width=160, seed=23
    )
    out1 = tmp_path / "run1"
    cache_dir = tmp_path / "baselines_cache"

    res1 = train_compare.run_comparison(
        dataset_root=ds_root,
        output_dir=out1,
        variants=("8bit_minmax", "hdr_irnet"),
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=128,
        max_size=160,
        epochs=2,
        batch_size=2,
        grad_accum=2,
        warmup_epochs=1,
        use_augment=True,
        target_classes=("person", "bike", "car"),
        use_amp=False,
        eval_every_epoch=True,
        baseline_ckpt_dir=cache_dir,
        snapshot_every_epoch=True,
    )
    assert res1["8bit_minmax"]["reused_from_baseline"] is False
    assert (cache_dir / "8bit_minmax_best.pt").exists()
    assert (out1 / "hdr_irnet_resume.pt").exists()
    assert (out1 / "epoch_progress" / "ep01_anchor.png").exists()
    assert (out1 / "epoch_progress" / "ep02_anchor.png").exists()
    assert (out1 / "hdr_vs_8bit_diagnostics.png").exists()
    assert (out1 / "hdr_vs_8bit_gallery.png").exists()

    # Run 2: reuse cached baseline without retraining 8bit_minmax
    out2 = tmp_path / "run2"
    res2 = train_compare.run_comparison(
        dataset_root=ds_root,
        output_dir=out2,
        variants=("8bit_minmax",),
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=128,
        max_size=160,
        epochs=1,
        batch_size=2,
        target_classes=("person", "bike", "car"),
        use_amp=False,
        eval_every_epoch=True,
        baseline_ckpt_dir=cache_dir,
    )
    assert res2["8bit_minmax"]["reused_from_baseline"] is True

    # Run 3: resume hdr_irnet from epoch 2 -> epoch 3
    res3 = train_compare.run_comparison(
        dataset_root=ds_root,
        output_dir=out1,
        variants=("hdr_irnet",),
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=128,
        max_size=160,
        epochs=3,
        batch_size=2,
        grad_accum=2,
        warmup_epochs=1,
        target_classes=("person", "bike", "car"),
        use_amp=False,
        eval_every_epoch=True,
        resume=True,
        snapshot_every_epoch=True,
    )
    assert len(res3["hdr_irnet"]["epoch_history"]) == 3
    assert (out1 / "epoch_progress" / "ep03_anchor.png").exists()

    # Verify eval_high_dr works cleanly with single variant AND with --baseline-ckpt-dir
    cfg_path = tmp_path / "mini_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "project": {"seed": 42},
                "data": {"target_classes": ["person", "bike", "car"]},
                "detector": {
                    "backbone": "fasterrcnn_mobilenet_v3_large_fpn",
                    "freeze_backbone": False,
                    "trainable_backbone_layers": 5,
                    "min_size": 128,
                    "max_size": 160,
                },
                "hdr_layer": {"norm_mode": "quantile_dual"},
            }
        ),
        encoding="utf-8",
    )
    eval_high_dr.run_high_dr_eval(
        dataset_root=ds_root,
        ckpt_dir=out1,
        out_dir=out1 / "high_dr_eval_single",
        config_path=cfg_path,
        variants=("hdr_irnet",),
        ckpt_tags=("best",),
        batch_size=2,
    )
    assert (out1 / "high_dr_eval_single" / "high_dr_summary_best.md").exists()
    assert (out1 / "high_dr_eval_single" / "high_dr_comparison_best.png").exists()

    eval_high_dr.run_high_dr_eval(
        dataset_root=ds_root,
        ckpt_dir=out1,
        baseline_ckpt_dir=cache_dir,
        out_dir=out1 / "high_dr_eval_cached",
        config_path=cfg_path,
        variants=("8bit_minmax", "hdr_irnet"),
        ckpt_tags=("best",),
        batch_size=2,
    )
    assert (out1 / "high_dr_eval_cached" / "high_dr_summary_best.md").exists()


def test_hdr_v4_learnable_gamma_cdf_dde_bandpass_gradients() -> None:
    for band_mode in ("bandpass", "hybrid"):
        layer = LearnableHDRLayer(
            num_bands=8,
            norm_mode="gamma_cdf",
            use_dde=True,
            band_mode=band_mode,
            use_scene_adaptive=True,
        )
        x = torch.rand(2, 1, 64, 64) * 14000.0 + 1000.0
        x[0, 0, :3, :3] = 55000.0  # Extreme hotspot
        out = layer(x)
        assert out.shape == (2, 3, 64, 64)
        assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0

        luma = layer.encode_luma(x)
        assert luma.shape == (2, 1, 64, 64)
        assert float(luma.min()) >= 0.0 and float(luma.max()) <= 1.0

        loss = out.mean() + (out[:, 0] - out[:, 1]).pow(2).mean() + 0.01 * layer.regularization_loss()
        loss.backward()
        assert layer.raw_gamma is not None and layer.raw_gamma.grad is not None and layer.raw_gamma.grad.abs().sum().item() > 0.0
        assert layer.raw_detail_gain is not None and layer.raw_detail_gain.grad is not None and layer.raw_detail_gain.grad.abs().sum().item() > 0.0
        assert layer.raw_noise_floor is not None and layer.raw_noise_floor.grad is not None and layer.raw_noise_floor.grad.abs().sum().item() > 0.0
        assert layer.dde_mix is not None and layer.dde_mix.grad is not None and layer.dde_mix.grad.abs().sum().item() > 0.0
        assert layer.raw_k.grad is not None and layer.raw_k.grad.abs().sum().item() > 0.0
        assert layer.b.grad is not None and layer.b.grad.abs().sum().item() > 0.0
        assert layer.proj.weight.grad is not None and layer.proj.weight.grad.abs().sum().item() > 0.0

        params = layer.describe_parameters()
        assert "gamma" in params and "detail_gain" in params and "noise_floor_ratio" in params and "dde_weights" in params


def test_v61_ychroma_gradients_narrow_dr_and_reg_prescaled() -> None:
    from termalhdr.models import LearnableYChromaHDRv61, build_hdr_layer

    layer = build_hdr_layer({"hdr_arch": "y_chroma_v61"})
    assert isinstance(layer, LearnableYChromaHDRv61)
    assert getattr(layer, "reg_loss_is_prescaled", False) is True
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 29

    # Batch with 1 narrow-DR frame and 1 high-DR + hotspot frame
    x_narrow = torch.linspace(22000.0, 22050.0, 64 * 64, dtype=torch.float32).view(1, 1, 64, 64)
    x_high = torch.rand(1, 1, 64, 64) * 3000.0 + 21000.0
    x_high[0, 0, :4, :4] = 42000.0
    x = torch.cat([x_narrow, x_high], dim=0)

    out = layer(x)
    assert out.shape == (2, 3, 64, 64)
    assert torch.isfinite(out).all()
    assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0

    # Live Studio compatibility: forward_with_intermediates & encode_luma
    inter = layer.forward_with_intermediates(x[:1])
    assert inter["z_rgb"].shape == (1, 3, 64, 64)
    assert inter["bands"].shape == (1, 8, 64, 64)
    assert layer.encode_luma(x[:1]).shape == (1, 1, 64, 64)

    # Narrow-DR frame must NOT be stretched all the way across [0, 1] (proves y_sharp bug is fixed)
    narrow_span = float(out[0].detach().max() - out[0].detach().min())
    assert narrow_span < 0.75, f"Expected calm narrow-DR output, got span={narrow_span:.3f}"

    # All 11 learnable parameter tensors must receive nonzero gradients
    loss = out.mean() + (out[:, 0] - out[:, 2]).pow(2).mean() + layer.regularization_loss()
    loss.backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_evaluate_detector_lrp_uses_050_not_025() -> None:
    from termalhdr.eval.metrics import evaluate_detector

    class _DummyDet(torch.nn.Module):
        def forward(self, images):
            # Score 0.35: counted at conf=0.25 (cls_metrics) but MUST be ignored at lrp_conf=0.50
            return [
                {
                    "boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0], [60.0, 60.0, 90.0, 90.0]]),
                    "scores": torch.tensor([0.85, 0.35]),
                    "labels": torch.tensor([1, 1]),
                }
                for _ in images
            ]

    gt = [{"boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0]]), "labels": torch.tensor([1])}]
    loader = [([torch.zeros(3, 100, 100)], gt)]
    m = evaluate_detector(_DummyDet(), loader, torch.device("cpu"), num_classes=1, class_names=["person"])
    assert m["lrp_fixed_conf"] == 0.5
    assert m["FP@0.50"] == 0  # The 0.35-score FP must NOT leak into FP@0.50!
    assert m["per_class"]["person"]["fp"] == 1  # Still counted in conf=0.25 classification metrics


def test_sequence_disjoint_split_and_cluster_bootstrap() -> None:
    import eval_literature_final
    import train_compare

    id_to_fn = {}
    common_ids = []
    iid = 1
    for seq_i in range(20):
        for frame_i in range(10):
            id_to_fn[iid] = f"data/video-SEQ{seq_i:02d}-frame-{frame_i:06d}-abc.jpg"
            common_ids.append(iid)
            iid += 1

    tr_ids, va_ids, tr_seqs, va_seqs = train_compare.split_ids_by_sequence(
        id_to_fn, common_ids, val_ratio=0.15, seed=42
    )
    assert len(set(tr_seqs) & set(va_seqs)) == 0
    assert len(set(tr_ids) & set(va_ids)) == 0
    assert len(tr_ids) + len(va_ids) == len(common_ids)

    # Sequence-clustered paired bootstrap
    ca = np.array([[5, 1, 2, 0.2]] * 10 + [[4, 2, 1, 0.3]] * 10, dtype=np.float64)
    cb = np.array([[4, 3, 3, 0.4]] * 10 + [[3, 4, 2, 0.5]] * 10, dtype=np.float64)
    clusters = ["video-A"] * 10 + ["video-B"] * 10
    res = eval_literature_final.run_paired_bootstrap(ca, cb, n_boot=200, seed=42, cluster_ids=clusters)
    assert res["bootstrap_unit"] == "sequence"
    assert res["n_clusters"] == 2
    assert res["n_frames"] == 20


def test_lrp_total_gt_zero_counts_false_positives_in_micro_and_vru() -> None:
    import eval_literature_final
    from termalhdr.eval.metrics import compute_lrp_metrics as pkg_compute_lrp

    # person (id=1, VRU): 1 GT + 1 perfect TP (0.90)
    # motor  (id=2, VRU): 0 GT + 1 FP >= 0.50 (0.80) + 1 sub-threshold pred (0.30)
    # truck  (id=3, non-VRU): 0 GT + 1 FP >= 0.50 (0.75)
    gts = [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32), "labels": np.array([1], dtype=np.int64)}]
    preds = [
        {
            "boxes": np.array(
                [
                    [10.0, 10.0, 50.0, 50.0],
                    [60.0, 60.0, 90.0, 90.0],
                    [20.0, 60.0, 45.0, 90.0],
                    [100.0, 100.0, 150.0, 150.0],
                ],
                dtype=np.float32,
            ),
            "scores": np.array([0.90, 0.80, 0.30, 0.75], dtype=np.float32),
            "labels": np.array([1, 2, 2, 3], dtype=np.int64),
        }
    ]
    class_names = ["person", "motor", "truck"]

    m_pkg = pkg_compute_lrp(preds, gts, class_names, iou_threshold=0.50, fixed_conf=0.50)
    m_lit = eval_literature_final.compute_lrp_metrics(preds, gts, class_names, iou_threshold=0.50, fixed_conf=0.50)
    pf_counts = eval_literature_final._per_frame_lrp_counts({0: preds[0]}, {0: gts[0]}, [0], None, 0.50, 0.50)

    # Micro at conf>=0.50: TP=1 (person), FP=2 (motor@0.80 + truck@0.75), FN=0, loc=0 -> uLRP = 2/3, Score = 33.333
    assert m_pkg["FP@0.50"] == 2
    assert m_lit["FP@0.50"] == 2
    assert int(pf_counts[0, 0]) == 1 and int(pf_counts[0, 1]) == 2 and int(pf_counts[0, 2]) == 0
    assert m_pkg["uLRP_Score@0.50"] == pytest.approx(100.0 * (1.0 - 2.0 / 3.0), abs=1e-2)
    assert m_lit["uLRP_Score@0.50"] == pytest.approx(m_pkg["uLRP_Score@0.50"], abs=1e-3)
    # VRU micro at conf>=0.50: TP=1 (person), FP=1 (motor@0.80; truck excluded) -> vru_uLRP = 1/2, Score = 50.0
    assert m_pkg["vru_uLRP_Score@0.50"] == pytest.approx(50.0, abs=1e-3)
    # Macro moLRP excludes absent GT classes -> person oLRP = 0.0 -> moLRP_Score = 100.0
    assert m_pkg["moLRP_Score"] == pytest.approx(100.0, abs=1e-3)
    assert m_lit["moLRP_Score"] == pytest.approx(100.0, abs=1e-3)


def test_overlapping_two_gt_two_pred_coco_masked_matching_all_evaluators() -> None:
    import eval_literature_final
    from termalhdr.eval.metrics import compute_lrp_metrics as pkg_compute_lrp

    # Two overlapping GTs of class 1:
    # Pred0 (0.95) matches GT0 (IoU=1.0).
    # Pred1 (0.85) has higher IoU with already-matched GT0 (95/105=0.9048) than unmatched GT1 (85/115=0.7391 >= 0.50).
    # Under COCO masked matching (~matched), Pred1 MUST match GT1 as TP (not fail on GT0 as FP!).
    gts = [
        {
            "boxes": np.array([[0.0, 0.0, 100.0, 100.0], [20.0, 0.0, 120.0, 100.0]], dtype=np.float32),
            "labels": np.array([1, 1], dtype=np.int64),
        }
    ]
    preds = [
        {
            "boxes": np.array([[0.0, 0.0, 100.0, 100.0], [5.0, 0.0, 105.0, 100.0]], dtype=np.float32),
            "scores": np.array([0.95, 0.85], dtype=np.float32),
            "labels": np.array([1, 1], dtype=np.int64),
        }
    ]

    map_res = compute_map_metrics(preds, gts, num_classes=1)
    assert map_res["mAP@0.5"] == pytest.approx(1.0)

    lrp_pkg = pkg_compute_lrp(preds, gts, ["person"], iou_threshold=0.50, fixed_conf=0.50)
    lrp_lit = eval_literature_final.compute_lrp_metrics(preds, gts, ["person"], iou_threshold=0.50, fixed_conf=0.50)
    assert lrp_pkg["FP@0.50"] == 0
    assert lrp_lit["TP@0.50"] == 2 and lrp_lit["FP@0.50"] == 0 and lrp_lit["FN@0.50"] == 0
    assert lrp_pkg["uLRP_Score@0.50"] == pytest.approx(lrp_lit["uLRP_Score@0.50"], abs=1e-3)

    lamr_res = eval_literature_final.compute_lamr_fppi(preds, gts, [1], iou_threshold=0.50)
    assert lamr_res["LAMR_pct"] == pytest.approx(0.0, abs=1e-3)

    scale_res = eval_literature_final.compute_coco_scale_ap(preds, gts, num_classes=1, iou_threshold=0.50)
    assert scale_res["AP50_L"] == pytest.approx(100.0, abs=1e-3)

    tide_res = eval_literature_final.compute_tide_metrics(preds, gts, num_classes=1, tau_f=0.50, fixed_conf=0.50)
    assert tide_res["base_mAP50_pct"] == pytest.approx(100.0, abs=1e-3)
    assert tide_res["tide_lite_050"]["TP"] == 2 and tide_res["tide_lite_050"]["DUP"] == 0

    pf = eval_literature_final._per_frame_lrp_counts({0: preds[0]}, {0: gts[0]}, [0], [1], 0.50, 0.50)
    assert int(pf[0, 0]) == 2 and int(pf[0, 1]) == 0 and int(pf[0, 2]) == 0


def test_skip_empty_false_and_bootstrap_single_cluster_guard_and_sign_flip(tmp_path: Path) -> None:
    import json
    import eval_high_dr
    import eval_literature_final

    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_EMPTY", num_train=2, num_val=3, height=64, width=80, seed=31
    )
    splits = discover_flir_splits(ds_root)
    val_coco_path = splits["val"].coco_json
    coco = json.loads(val_coco_path.read_text(encoding="utf-8"))
    empty_img_id = int(coco["images"][-1]["id"])
    coco["annotations"] = [a for a in coco["annotations"] if int(a["image_id"]) != empty_img_id]
    val_coco_path.write_text(json.dumps(coco), encoding="utf-8")

    ds_skip = FLIRThermalDataset(splits["val"].split_dir, mode="16bit", skip_empty=True)
    ds_keep = FLIRThermalDataset(splits["val"].split_dir, mode="16bit", skip_empty=False)
    assert len(ds_skip) == 2 and ds_skip.num_empty_frames == 0
    assert len(ds_keep) == 3 and ds_keep.num_empty_frames == 1

    # Verify empty sample yields valid (0, 4) boxes tensor
    empty_idx = next(i for i, s in enumerate(ds_keep.samples) if int(s["image_id"]) == empty_img_id)
    _, tgt_empty = ds_keep[empty_idx]
    assert tgt_empty["boxes"].shape == (0, 4) and tgt_empty["labels"].shape == (0,)

    # Evaluation helper _build_aligned_val_datasets defaults to skip_empty=False
    val_ds_map, val_samples_map, _ = eval_high_dr._build_aligned_val_datasets(
        splits, ["hdr_irnet"], ["person", "bike", "car"], seed=42, eval_split="val"
    )
    assert len(val_ds_map["hdr_irnet"]) == 3
    assert sum(1 for s in val_samples_map["hdr_irnet"] if len(s["objects"]) == 0) == 1

    # <2 clusters in bootstrap must warn and NEVER silently fall back to "frame"
    ca = np.array([[4, 1, 1, 0.2]] * 8, dtype=np.float64)
    cb = np.array([[2, 3, 3, 0.5]] * 8, dtype=np.float64)
    with pytest.warns(RuntimeWarning, match="contains only 1 unique cluster"):
        b_res = eval_literature_final.run_paired_bootstrap(
            ca, cb, n_boot=100, seed=42, cluster_ids=["video-ONLY"] * 8, cluster_unit_name="sequence"
        )
    assert b_res["insufficient_clusters"] is True
    assert b_res["bootstrap_unit"] != "frame"
    assert b_res["d_uLRP_Score_050"]["ci95_lo"] is None
    assert b_res["d_uLRP_Score_050"]["p_value"] is None

    # Time-blocked cluster builder & exact 8-video sign-flip
    fake_samples = [
        {"image_id": v * 1000 + f, "file_name": f"data/video-V{v:02d}-frame-{f:06d}-x.jpg"}
        for v in range(8)
        for f in range(260)
    ]
    blk_map = eval_literature_final.build_time_block_ids(fake_samples, block_size=125)
    assert len(blk_map) == 8 * 260
    assert len(set(blk_map.values())) == 16  # 260 = 125 + 135 (20-frame tail merged cleanly) -> 2 blocks/video * 8

    sf = eval_literature_final.compute_exact_video_sign_flip([1.5, 0.8, 2.1, 0.4, 1.1, 0.9, 1.7, 0.6])
    assert sf["exact"] is True and sf["wins_a"] == 8 and sf["n_videos"] == 8
    assert sf["p_value"] == pytest.approx(2.0 / 256.0, abs=1e-5)


def test_pycocotools_cross_check_if_available() -> None:
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gts = [
        {
            "boxes": np.array([[10.0, 10.0, 90.0, 90.0], [25.0, 10.0, 105.0, 90.0]], dtype=np.float32),
            "labels": np.array([1, 1], dtype=np.int64),
        },
        {
            "boxes": np.array([[40.0, 40.0, 120.0, 140.0]], dtype=np.float32),
            "labels": np.array([2], dtype=np.int64),
        },
    ]
    preds = [
        {
            "boxes": np.array([[10.0, 10.0, 90.0, 90.0], [15.0, 10.0, 95.0, 90.0], [200.0, 200.0, 240.0, 240.0]], dtype=np.float32),
            "scores": np.array([0.96, 0.84, 0.55], dtype=np.float32),
            "labels": np.array([1, 1, 1], dtype=np.int64),
        },
        {
            "boxes": np.array([[42.0, 41.0, 118.0, 139.0]], dtype=np.float32),
            "scores": np.array([0.91], dtype=np.float32),
            "labels": np.array([2], dtype=np.int64),
        },
    ]
    ours = compute_map_metrics(preds, gts, num_classes=2)

    coco_gt = COCO()
    anns = []
    aid = 1
    for img_idx, g in enumerate(gts, start=1):
        for b, l in zip(g["boxes"], g["labels"]):
            w, h = float(b[2] - b[0]), float(b[3] - b[1])
            anns.append(
                {
                    "id": aid,
                    "image_id": img_idx,
                    "category_id": int(l),
                    "bbox": [float(b[0]), float(b[1]), w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            aid += 1
    coco_gt.dataset = {
        "images": [{"id": 1, "width": 640, "height": 512}, {"id": 2, "width": 640, "height": 512}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
        "annotations": anns,
    }
    coco_gt.createIndex()

    dt_list = []
    for img_idx, p in enumerate(preds, start=1):
        for b, sc, l in zip(p["boxes"], p["scores"], p["labels"]):
            dt_list.append(
                {
                    "image_id": img_idx,
                    "category_id": int(l),
                    "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                    "score": float(sc),
                }
            )
    coco_dt = coco_gt.loadRes(dt_list)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    assert ours["mAP@0.5:0.95"] == pytest.approx(float(ev.stats[0]), abs=1e-4)
    assert ours["mAP@0.5"] == pytest.approx(float(ev.stats[1]), abs=1e-4)


def test_eval_literature_final_per_video_lovo_figures_and_official_strict_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import eval_literature_final

    # 1) Official registry MUST raise FileNotFoundError (never silently skip missing checkpoints)
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "eval_literature_final.py"),
            "--drive-out",
            str(tmp_path / "empty_drive"),
            "--registry",
            "official",
            "--out-dir",
            str(tmp_path / "out_missing"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "FileNotFoundError" in (proc.stderr + proc.stdout)

    # 2) Exercise per_video_summary.csv, LOVO, exact sign-flip, slice video dist, and fig1..fig5 with Phase-2 keys
    specs = [
        eval_literature_final.ModelSpec(
            key="8bit_jpg_1_ep50",
            label="8-bit JPG Official (Ep50 Last)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_last.pt",
            drive_cache_rel=None,
            color="#334155",
        ),
        eval_literature_final.ModelSpec(
            key="v6_1_ep50",
            label="HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#047857",
        ),
    ]
    class_names = ["person", "car"]
    id_to_seq = {}
    gts_ref = {}
    preds_all = {"8bit_jpg_1_ep50": {}, "v6_1_ep50": {}}
    dr_rows = []
    for v_idx in range(4):
        for f_idx in range(5):
            iid = v_idx * 10 + f_idx + 1
            fn = f"data/video-TST{v_idx:02d}-frame-{f_idx:06d}-z.jpg"
            id_to_seq[iid] = f"video-TST{v_idx:02d}"
            dr_rows.append(
                {
                    "val_pos": len(dr_rows),
                    "image_id": iid,
                    "file_name": fn,
                    "dr_full": float(1000 + 400 * v_idx + 50 * f_idx),
                    "dr_bits": 11.0,
                    "dr_robust": float(800 + 350 * v_idx + 40 * f_idx),
                    "hotspot_ratio": float(0.05 * (v_idx + 1) + 0.01 * f_idx),
                    "num_gt_boxes": 0 if f_idx == 4 else 1,
                }
            )
            if f_idx == 4:
                gts_ref[iid] = {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
            else:
                gts_ref[iid] = {
                    "boxes": np.array([[10.0, 10.0, 70.0, 90.0]], dtype=np.float32),
                    "labels": np.array([1], dtype=np.int64),
                }
            # v6_1_ep50: clean TP on non-empty, 0 FP on empty; 8bit_jpg_1_ep50: extra FP on empty frames
            preds_all["v6_1_ep50"][iid] = (
                {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
                if f_idx == 4
                else {
                    "boxes": np.array([[10.0, 10.0, 70.0, 90.0]], dtype=np.float32),
                    "scores": np.array([0.92], dtype=np.float32),
                    "labels": np.array([1], dtype=np.int64),
                }
            )
            preds_all["8bit_jpg_1_ep50"][iid] = {
                "boxes": np.array([[12.0, 12.0, 68.0, 88.0], [150.0, 150.0, 200.0, 200.0]], dtype=np.float32),
                "scores": np.array([0.85, 0.72], dtype=np.float32),
                "labels": np.array([1, 2], dtype=np.int64),
            }

    from eval_high_dr import build_dr_slices

    slices, cutoffs = build_dr_slices(dr_rows)
    sv_dist = eval_literature_final.compute_slice_video_distribution(slices, id_to_seq)
    assert sv_dist["all_val"]["total_frames"] == 20 and sv_dist["all_val"]["n_videos_present"] == 4

    pv_rows, va = eval_literature_final.compute_per_video_and_lovo_analysis(
        preds_all, gts_ref, id_to_seq, specs, class_names, [("v6_1_ep50", "8bit_jpg_1_ep50")]
    )
    assert len(pv_rows) == 4 * 2
    assert va["pairwise"]["v6_1_ep50_vs_8bit_jpg_1_ep50"]["sign_flip"]["uLRP_Score_050"]["wins_a"] == 4
    assert va["pairwise"]["v6_1_ep50_vs_8bit_jpg_1_ep50"]["lovo"]["uLRP_Score_050"]["folds_a_ahead"] == 4

    # Build minimal results structure and verify CSV/MD + all 5 figures render without hardcoded 1,465 errors
    results = {
        "meta": {
            "eval_split": "test",
            "split_display": "Test",
            "skip_empty": False,
            "n_eval_frames": 20,
            "n_empty_frames": 4,
            "n_sequences": 4,
            "boot_iters": 50,
            "primary_bootstrap_unit": "sequence",
            "time_block_size": 10,
        },
        "slice_video_distribution": sv_dist,
        "slices": {},
        "bootstrap": {"v6_1_ep50_vs_8bit_jpg_1_ep50": {}},
        "bootstrap_time_block": {"v6_1_ep50_vs_8bit_jpg_1_ep50": {}},
        "per_video_rows": pv_rows,
        "video_analysis": va,
    }
    for sl in eval_literature_final.SLICE_ORDER:
        oids = sorted(slices[sl])
        results["slices"][sl] = {}
        for sp in specs:
            ps = [preds_all[sp.key][i] for i in oids]
            gs = [gts_ref[i] for i in oids]
            results["slices"][sl][sp.key] = {
                "all_8": {
                    "frames": len(oids),
                    "coco": compute_map_metrics(ps, gs, 2),
                    "cls_025": compute_detection_classification_metrics(ps, gs, 2, class_names=class_names, conf_threshold=0.25),
                    "cls_050": compute_detection_classification_metrics(ps, gs, 2, class_names=class_names, conf_threshold=0.50),
                    "lrp": eval_literature_final.compute_lrp_metrics(ps, gs, class_names),
                    "tide": eval_literature_final.compute_tide_metrics(ps, gs, 2),
                    "coco_scale": eval_literature_final.compute_coco_scale_ap(ps, gs, 2),
                },
                "main_6": {
                    "coco": compute_map_metrics(ps, gs, 2),
                    "lrp": eval_literature_final.compute_lrp_metrics(ps, gs, class_names),
                },
                "vru_3": {
                    "coco": compute_map_metrics(ps, gs, 2),
                    "lrp": eval_literature_final.compute_lrp_metrics(ps, gs, class_names),
                },
                "adas_lamr": {
                    "person": eval_literature_final.compute_lamr_fppi(ps, gs, [1]),
                    "vru": eval_literature_final.compute_lamr_fppi(ps, gs, [1]),
                },
            }
    for sl in ("all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"):
        oids = sorted(slices[sl])
        ca = eval_literature_final._per_frame_lrp_counts(preds_all["v6_1_ep50"], gts_ref, oids, None)
        cb = eval_literature_final._per_frame_lrp_counts(preds_all["8bit_jpg_1_ep50"], gts_ref, oids, None)
        seqs = [id_to_seq[i] for i in oids]
        b_entry = eval_literature_final.run_paired_bootstrap(ca, cb, n_boot=50, cluster_ids=seqs)
        results["bootstrap"]["v6_1_ep50_vs_8bit_jpg_1_ep50"][sl] = {"all_8": b_entry, "vru_3": b_entry}
        results["bootstrap_time_block"]["v6_1_ep50_vs_8bit_jpg_1_ep50"][sl] = {"all_8": b_entry, "vru_3": b_entry}

    out_eval = tmp_path / "lit_out"
    out_eval.mkdir(parents=True, exist_ok=True)
    eval_literature_final.write_summary_outputs(results, specs, out_eval)
    eval_literature_final.save_fig1_lrp_vru(results, specs, out_eval / "fig1.png")
    eval_literature_final.save_fig2_tide(results, specs, out_eval / "fig2.png")
    eval_literature_final.save_fig3_vru_fppi(results, specs, out_eval / "fig3.png")
    eval_literature_final.save_fig4_bootstrap(results, out_eval / "fig4.png")
    eval_literature_final.save_fig5_coco_scale(results, specs, out_eval / "fig5.png")

    assert (out_eval / "per_video_summary.csv").exists()
    md_text = (out_eval / "final_literature_summary.md").read_text(encoding="utf-8")
    assert "1,465" not in md_text
    assert "TIDE-benzeri" in md_text and "FLIR-uyarlı MR⁻²" in md_text
    for i in range(1, 6):
        assert (out_eval / f"fig{i}.png").exists() and (out_eval / f"fig{i}.png").stat().st_size > 0
```

---
