# TermalHDR (HDR-IRNet v6.1) — Final Test Öncesi Son Denetim & Resmi Val Provası AI Danışma Paketi (Tur 3)

- **Tarih:** `2026-12-26`
- **Public GitHub Deposu:** `https://github.com/Cavvit/TermalHDR`
- **Referans Tag / Commit:** `pre-final-test-v1` (`5defa1a`, güncel `main` dalında)
- **Bağımsız Test Durumu:** Resmi Teledyne FLIR ADAS v2 **`video_thermal_test` (`3,749` kare, `8` video) HÂLÂ HİÇ KOŞULMADI**.
- **Bu Dosyanın Amacı:** 2. tur 3-AI hakem denetiminde (Claude, Gemini, ChatGPT) tespit edilen tüm kod bug'ları, doküman/iddia pürüzleri düzeltildikten ve `images_thermal_val` (`1,144` kare = `1,125` dolu + `19` boş kare, `17` video, `4 model × 3 checkpoint = 12 .pt`) üzerinde tam literatür provası koşulduktan sonra, **tek seferlik `video_thermal_test` final sınavına girmeden önce son GO / NO-GO hakem onayını almak**.

---

## 3-AI HAKEM KURULU İÇİN TUR 3 ÖZETİ: NELER DÜZELTİLDİ, VAL PROVASINDA NE ÇIKTI?

### 1. Kapatılan Tüm Kod Bug'ları & Eklenen Testler (`pytest`: `19 passed, 1 skipped [pycocotools]`)
1. **`total_gt == 0` Sessiz FP Silme Bug'ı Kapatıldı:** `src/termalhdr/eval/metrics.py` ve `scripts/eval_literature_final.py` içinde bir sınıfın GT kutusu `0` olduğunda `score >= fixed_conf` tahminler artık `micro_fp` (ve `is_vru` ise `vru_fp`) sayaçlarına ekleniyor.
2. **COCO Standardı Maskeli GT Eşleştirmesi (`~matched`):** `compute_map_metrics`, `compute_lrp_metrics` (her iki dosya), `compute_lamr_fppi`, `compute_coco_scale_ap` ve `compute_tide_metrics` fonksiyonları `_per_frame_lrp_counts` ile birebir uyumlu `ious_masked = np.where(matched, -1.0, ious)` standardında birleştirildi (`compute_map_metrics` ayrıca `(kare, sınıf)` IoU önbelleklemesiyle `16` ondalık basamak birebir aynı sonuçla `~13×` hızlandırıldı).
3. **`skip_empty=False` & Test Bütünlük Kilidi:** Değerlendirme yollarında varsayılan `skip_empty=False` yapıldı (`images_thermal_val`: `1,144` kare / `19` boş kare / `17` video; `video_thermal_test`: `3,749` kare / `256` boş yol karesi / `8` video). `--eval-split test` için `assert len(expected_ids) == 3749 and len(set(id_to_seq.values())) == 8` zorunlu kılındı (`--skip-empty` testte yasak).
4. **Önbellek & Registry Güvenliği:** `eval_literature_final.py` ve `eval_high_dr.py` tahmin önbelleklerine `expected_ids` + `meta` (`split`, `ckpt_sha256`, `skip_empty`, `n_frames`) doğrulaması ve checkpoint `SHA256` logu eklendi; `--registry official` iken eksik checkpoint artık `FileNotFoundError` fırlatıyor (`optional=False`). Sabit `1,465`/`293`/`Frames Resampling` metinleri, sabit `v51_resnet50.yaml` okuması ve eski Faz-1 grafik çizgi stilleri düzeltildi.
5. **Video Kırılımı, LOVO, Exact Sign-Flip & Gelişmiş Bootstrap:** `per_video_summary.csv`, `leave-one-video-out` (LOVO), video-düzeyi `exact sign-flip` (`2^V`), 7 DR diliminin video dağılımı ve `~125` ardışık karelik **zaman-bloklu bootstrap** (`time_block`) + **video-kümeli bootstrap** (`sequence`) eklendi (`<2` kümede sessizce `frame`'e düşmesi engellendi, açık uyarı ve `CI/p = None` döndürür). `boot_pairs`'e `v5_2_2_1` vs `8bit_minmax_1` ve `v6_1_best` vs `v5_2_2_1_best` eklendi.
6. **Küçük Pürüzler & Doküman Düzeltmeleri:** `hdr_layer.py` `<2 ms` → `~5.73 ms on GTX 1660 Ti`; `train_compare.py` `Tuple` import'u; `README.md`, `official_clean_val_results.md`, `v522_resnet50.yaml` içinde `17/20` liderlik, `ImageNet pretrained ResNet-50 backbone`, Ep 32 `.pt` yok + `Ep 41–50` ortalaması (`v6_1: 60.73 / 37.00`), `v5_2_2_1` dürüst yorum, `v6_1` `palette_max_delta=0.0035` / ~8–11 aktif iç parametre / `L4 ↔ A100` `0.01` dipnotu, `TIDE-benzeri (FP-Suppression ΔAP)`, `FLIR-uyarlı MR⁻²` ve `101-noktalı COCO-stili AP` adlandırmaları işlendi.

### 2. Resmi `images_thermal_val` Provası (`1,144` Kare, `19` Boş Kare Dahil, `17` Video) Öne Çıkan Bulgular
- **Birincil Ön-Kayıtlı Protokol (`*_last.pt`, Ep 50):**
  - `v6_1_ep50`: **`mAP@0.5 = 60.55`**, **`mAP@.5:.95 = 36.87`**, **`moLRP = 31.43`**, **`μLRP@0.50 = 38.90`**, **`VRU μLRP = 36.83`**, **`AP_S = 52.44`** (tüm çekirdek metriklerde 1.).
  - `8bit_jpg_1_ep50`: `59.08 / 35.41 / moLRP=30.41 / μLRP=38.52 / FP=3,412`
  - `8bit_minmax_1_ep50`: `59.45 / 35.27 / moLRP=30.84 / μLRP=38.28 / FP=3,348`
  - `v5_2_2_1_ep50`: `58.28 / 35.92 / moLRP=30.71 / μLRP=38.85 / FP=3,222`
  - **İstatistik (`v6_1_ep50` vs `8bit_jpg_1_ep50`):** Video-kümeli (`n=17`) bootstrap **`ΔμLRP@0.50 = +0.373 [+0.087, +0.705], p = 0.0260`** (zaman-bloklu `n=19`: **`p = 0.0100`**), **`ΔMicro-F1@0.50 = +0.523 [+0.307, +0.790]`**; LOVO'da 4 çekirdek metriğin dördünde **`17/17` katmanda önde**.
  - **İstatistik (`v6_1_ep50` vs `8bit_minmax_1_ep50`):** `all_val` **`ΔμLRP@0.50 = +0.613, p = 0.0140`**; `high_dr_top20` **`+1.596, p = 0.0100`**; `hotspot_top10` **`+2.452, p = 0.0360`**.
  - **İstatistik (`v6_1_ep50` vs `v5_2_2_1_ep50`):** LOVO'da `mAP@0.5` (`[+1.269, +2.605]`), `mAP@.5:.95` (`[+0.305, +1.273]`) ve `moLRP` (`[+0.366, +1.348]`) için **`17/17` katmanda önde**.
- **İkincil Eşiksiz Protokol (`*_best_molrp.pt`):**
  - `v6_1_molrp` **`62.14 / 37.76 / moLRP = 32.13`** ile eşiksiz metriklerde lider (LOVO'da `8bit_jpg_1_molrp`'a karşı `17/17` katmanda önde); beklendiği üzere erken epoch (`Ep 26`) nedeniyle sabit eşikli `μLRP@0.50` (`37.06`) düşük.
- **Dürüst Dikkat Noktası (Val Provasından Yeni Gözlem):**
  - `robust_hdr_top20` (`229` kare, yalnızca `6/17` video; 2 video %69.4 ağırlıkta) diliminde `mAP@0.5` bazında `8bit_minmax_1` (`51.95%` Ep 50) öne geçerken, `mAP@.5:.95` (`29.97%`), `moLRP` (`27.44`) ve `μLRP@0.50` (`39.57`) metriklerinde `v6_1_ep50` öndedir. Ayrıca video-düzeyi ağırlıksız `exact sign-flip` testinde küçük/nadir sınıflı kısa videolardaki gürültü nedeniyle `mAP50` sign-flip `p` değerleri yüksek çıkarken, toplam kutu ağırlıklı LOVO ve video-kümeli bootstrap `v6_1_ep50` lehine anlamlıdır.

### 3. Bu Turda Hakemlerden Beklediğimiz 3 Net Karar
1. **GO / NO-GO Kararı:** Kod, metrikler, istatistikler ve `val` provası açısından `video_thermal_test` (`3,749` kare, `8` video) final sınavına engel kalan **herhangi bir kritik hata** var mı?
2. **`v6_1_frozen_init` Ablasyonu:** Final teste girmeden önce `29` parametresi dondurulmuş `v6_1_frozen_init` 50-epoch eğitimini (5. model olarak) koşmalı mıyız, yoksa 4 modelle doğrudan `video_thermal_test`'e mi geçmeliyiz?
3. **Final Test & Raporlama Protokolü:** `video_thermal_test`'te `4 model × 2 checkpoint (last.pt + best_molrp.pt) = 8 ağırlık` planı ve yukarıdaki `robust_hdr_top20` / `sign-flip` vs `LOVO` yorumlaması tez savunması için sağlam mı?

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

## DOSYA: `results/official_literature_eval_val/final_literature_summary.md`

# TermalHDR — Final Literatür Değerlendirme Raporu (`Val`: 1,144 Kare, 17 Video)

- **Üretim Tarihi:** `2026-12-26 12:56:29`
- **Bölünme ve Bütünlük:** `val` (`1,144` ortak kare, `19` boş GT karesi dahil `skip_empty=False`, `17` ayrık video sekansı)
- **Değerlendirilen Model Sayısı:** `12` (`8bit_jpg_1_best, 8bit_jpg_1_molrp, 8bit_jpg_1_ep50, 8bit_minmax_1_best, 8bit_minmax_1_molrp, 8bit_minmax_1_ep50, v6_1_best, v6_1_molrp, v6_1_ep50, v5_2_2_1_best, v5_2_2_1_molrp, v5_2_2_1_ep50`)
- **Metrik Tanımları:** 101-noktalı COCO-stili AP (maskeli GT eşleştirmeli), LRP (Oksuz et al., ECCV 2018 / TPAMI 2021), TIDE-benzeri (FP-Suppression ΔAP), FLIR-uyarlı MR⁻² (`[10⁻², 10⁰]` FPPI, ignore/reasonable alt kümesiz), Video-Kümeli & Zaman-Bloklu Eşleştirilmiş Bootstrap.

## 1. Ana Karşılaştırma Tablosu — `all_val` (1,144 Kare, 17 Video, 8 Sınıf)

| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) | AP_S |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8bit_jpg_1_best** | 61.83 | 36.76 | 30.99 | 36.78 | 34.18 | 40.66% | 4,749 | 2,580 | 53.48 |
| **8bit_jpg_1_molrp** | 59.43 | 36.11 | 31.08 | 38.50 | 36.56 | 41.09% | 3,681 | 2,012 | 51.59 |
| **8bit_jpg_1_ep50** | 59.08 | 35.41 | 30.41 | 38.52 | 36.70 | 41.55% | 3,412 | 1,794 | 50.85 |
| **8bit_minmax_1_best** | 62.40 | 36.44 | 30.51 | 35.97 | 34.11 | 41.69% | 4,944 | 2,909 | 55.03 |
| **8bit_minmax_1_molrp** | 62.01 | 36.44 | 31.45 | 37.33 | 35.69 | 40.62% | 4,226 | 2,319 | 55.29 |
| **8bit_minmax_1_ep50** | 59.45 | 35.27 | 30.84 | 38.28 | 35.84 | 41.47% | 3,348 | 1,755 | 52.41 |
| **v6_1_best** | 63.05 | 36.98 | 30.59 | 36.94 | 34.56 | 39.83% | 4,800 | 2,780 | 54.71 |
| **v6_1_molrp** | 62.14 | 37.76 | 32.13 | 37.06 | 36.31 | 41.02% | 4,840 | 2,824 | 52.93 |
| **v6_1_ep50** | 60.55 | 36.87 | 31.43 | 38.90 | 36.83 | 41.48% | 3,409 | 1,800 | 52.44 |
| **v5_2_2_1_best** | 61.86 | 36.88 | 30.19 | 36.20 | 34.86 | 40.84% | 5,158 | 3,050 | 52.14 |
| **v5_2_2_1_molrp** | 60.64 | 37.02 | 30.95 | 37.98 | 36.09 | 40.58% | 4,158 | 2,319 | 53.12 |
| **v5_2_2_1_ep50** | 58.28 | 35.92 | 30.71 | 38.85 | 36.83 | 41.11% | 3,222 | 1,652 | 50.22 |

## 2. Yüksek Dinamik Aralık — `robust_hdr_top20` (229 Kare, 8 Sınıf)

| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8bit_jpg_1_best** | 51.60 | 31.09 | 27.14 | 36.80 | 25.79 | 45.21% | 816 | 433 |
| **8bit_jpg_1_molrp** | 45.52 | 28.02 | 25.44 | 37.82 | 28.97 | 44.83% | 653 | 339 |
| **8bit_jpg_1_ep50** | 45.24 | 27.64 | 25.09 | 38.19 | 29.09 | 44.21% | 576 | 287 |
| **8bit_minmax_1_best** | 55.07 | 32.01 | 28.41 | 36.09 | 27.29 | 45.20% | 904 | 537 |
| **8bit_minmax_1_molrp** | 54.44 | 30.13 | 26.83 | 38.50 | 29.16 | 43.41% | 669 | 369 |
| **8bit_minmax_1_ep50** | 51.95 | 29.62 | 27.27 | 38.98 | 29.23 | 45.64% | 566 | 291 |
| **v6_1_best** | 50.31 | 29.21 | 25.33 | 37.75 | 27.68 | 43.83% | 799 | 447 |
| **v6_1_molrp** | 48.48 | 30.31 | 26.79 | 37.10 | 29.10 | 44.02% | 884 | 527 |
| **v6_1_ep50** | 47.82 | 29.97 | 27.44 | 39.57 | 29.59 | 44.51% | 595 | 301 |
| **v5_2_2_1_best** | 53.39 | 32.77 | 27.92 | 36.74 | 27.60 | 43.75% | 916 | 556 |
| **v5_2_2_1_molrp** | 47.78 | 29.23 | 25.32 | 38.35 | 29.53 | 44.37% | 754 | 427 |
| **v5_2_2_1_ep50** | 44.34 | 27.50 | 24.42 | 39.84 | 30.45 | 45.26% | 565 | 289 |

## 3. DR Dilimlerinin Video Sekansı Dağılımı

| Dilim | Toplam Kare | Video Sayısı | Video Kırılımı (`video_id: kare (%)`) |
| :--- | ---: | :---: | :--- |
| `all_val` | 1,144 | 17/17 | `video-57kWWRyeqqHs3Byei`: 184 (16.1%), `video-JhYLiFCieHQHaY8o7`: 170 (14.9%), `video-Qk8msXvMopoYNDdco`: 132 (11.5%), `video-zp8ed5vPKfAJ2fKWh`: 129 (11.3%), `video-kBvcuDMtYv2Z4kmXi`: 111 (9.7%), `video-M3RnGhMTucGPeqziZ`: 88 (7.7%), `video-nMfT5vK8MfEEjQ44W`: 80 (7.0%), `video-YQpCvGJxowy9uhkCw`: 42 (3.7%), `video-AP7PvpujjZZGLnsJt`: 39 (3.4%), `video-k5bTJAiyEgHismN7Y`: 36 (3.1%), `video-mKfYgxHA8ZZmXvw56`: 36 (3.1%), `video-qymmXK6iWMStjBiLf`: 25 (2.2%), `video-u4wQrdwdNJzdq7pXY`: 18 (1.6%), `video-CcyAxT5682LqWZtBv`: 15 (1.3%), `video-KBSpgyBNLpCNTsqtG`: 15 (1.3%), `video-WcRvuoSJHRxDoTmaT`: 15 (1.3%), `video-zNdAaaFeDJs27cYb7`: 9 (0.8%) |
| `robust_hdr_top20` | 229 | 6/17 | `video-M3RnGhMTucGPeqziZ`: 87 (38.0%), `video-zp8ed5vPKfAJ2fKWh`: 72 (31.4%), `video-YQpCvGJxowy9uhkCw`: 39 (17.0%), `video-nMfT5vK8MfEEjQ44W`: 17 (7.4%), `video-57kWWRyeqqHs3Byei`: 10 (4.4%), `video-AP7PvpujjZZGLnsJt`: 4 (1.8%) |
| `high_dr_top20` | 229 | 13/17 | `video-57kWWRyeqqHs3Byei`: 68 (29.7%), `video-JhYLiFCieHQHaY8o7`: 48 (21.0%), `video-zp8ed5vPKfAJ2fKWh`: 40 (17.5%), `video-Qk8msXvMopoYNDdco`: 24 (10.5%), `video-AP7PvpujjZZGLnsJt`: 14 (6.1%), `video-kBvcuDMtYv2Z4kmXi`: 9 (3.9%), `video-mKfYgxHA8ZZmXvw56`: 6 (2.6%), `video-nMfT5vK8MfEEjQ44W`: 6 (2.6%), `video-YQpCvGJxowy9uhkCw`: 5 (2.2%), `video-WcRvuoSJHRxDoTmaT`: 3 (1.3%), `video-M3RnGhMTucGPeqziZ`: 2 (0.9%), `video-k5bTJAiyEgHismN7Y`: 2 (0.9%), `video-qymmXK6iWMStjBiLf`: 2 (0.9%) |
| `hotspot_top10` | 115 | 8/17 | `video-JhYLiFCieHQHaY8o7`: 62 (53.9%), `video-mKfYgxHA8ZZmXvw56`: 17 (14.8%), `video-kBvcuDMtYv2Z4kmXi`: 16 (13.9%), `video-Qk8msXvMopoYNDdco`: 11 (9.6%), `video-k5bTJAiyEgHismN7Y`: 6 (5.2%), `video-KBSpgyBNLpCNTsqtG`: 1 (0.9%), `video-WcRvuoSJHRxDoTmaT`: 1 (0.9%), `video-qymmXK6iWMStjBiLf`: 1 (0.9%) |

## 4. Video-Düzeyi Exact Sign-Flip & Leave-One-Video-Out (`n = 17` Video)

| Karşılaştırma | Metrik | Önde Video (`K/V`) | Ort. Video Farkı | Exact Sign-Flip `p` | LOVO `[min, max]` Fark | En Kritik Video |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `v6_1_best_vs_8bit_jpg_1_best` | `mAP50` | **8/17** (tie=0) | -0.580 | 0.63684 | [+0.487, +2.303] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_best_vs_8bit_jpg_1_best` | `mAP50_95` | **9/17** (tie=0) | -0.915 | 0.38533 | [-0.307, +1.630] (14/17) | `video-mKfYgxHA8ZZmXvw56` |
| `v6_1_best_vs_8bit_jpg_1_best` | `moLRP_Score` | **7/17** (tie=0) | -0.858 | 0.42155 | [-0.889, +0.901] (1/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_best_vs_8bit_jpg_1_best` | `uLRP_Score_050` | **9/17** (tie=0) | -0.602 | 0.79208 | [-0.143, +0.558] (16/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_best_vs_8bit_minmax_1_best` | `mAP50` | **7/17** (tie=0) | -0.878 | 0.61044 | [-0.271, +1.387] (15/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_best_vs_8bit_minmax_1_best` | `mAP50_95` | **7/17** (tie=0) | -0.773 | 0.48805 | [-0.293, +1.176] (16/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_best_vs_8bit_minmax_1_best` | `moLRP_Score` | **10/17** (tie=0) | -0.733 | 0.49789 | [-0.438, +0.348] (14/17) | `video-mKfYgxHA8ZZmXvw56` |
| `v6_1_best_vs_8bit_minmax_1_best` | `uLRP_Score_050` | **12/17** (tie=0) | +0.733 | 0.21590 | [+0.813, +1.139] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_best_vs_v5_2_2_1_best` | `mAP50` | **8/17** (tie=0) | -0.770 | 0.68350 | [+0.278, +1.971] (17/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_best_vs_v5_2_2_1_best` | `mAP50_95` | **6/17** (tie=0) | -1.127 | 0.38313 | [-0.546, +0.553] (13/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_best_vs_v5_2_2_1_best` | `moLRP_Score` | **9/17** (tie=0) | -0.990 | 0.43130 | [-0.211, +0.729] (14/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_best_vs_v5_2_2_1_best` | `uLRP_Score_050` | **11/17** (tie=0) | -0.034 | 0.98807 | [+0.446, +0.930] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50` | **13/17** (tie=0) | +0.889 | 0.72046 | [+2.434, +4.140] (17/17) | `video-M3RnGhMTucGPeqziZ` |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50_95` | **11/17** (tie=0) | +0.086 | 0.92854 | [+1.313, +2.830] (17/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `moLRP_Score` | **8/17** (tie=0) | -0.788 | 0.47095 | [+0.714, +2.327] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `uLRP_Score_050` | **2/17** (tie=0) | -1.305 | 0.01630 | [-1.721, -1.226] (0/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50` | **8/17** (tie=0) | +0.781 | 0.67340 | [-0.862, +0.957] (12/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50_95` | **9/17** (tie=0) | +0.370 | 0.77066 | [+0.778, +1.669] (17/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `moLRP_Score` | **8/17** (tie=0) | +0.362 | 0.73448 | [+0.354, +1.009] (17/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `uLRP_Score_050` | **7/17** (tie=0) | -1.129 | 0.11842 | [-0.483, +0.024] (1/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `mAP50` | **8/17** (tie=0) | +0.966 | 0.52180 | [+0.667, +2.788] (17/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `mAP50_95` | **8/17** (tie=0) | +0.039 | 0.96535 | [+0.305, +1.814] (17/17) | `video-JhYLiFCieHQHaY8o7` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `moLRP_Score` | **7/17** (tie=0) | -0.176 | 0.82097 | [+0.794, +2.379] (17/17) | `video-mKfYgxHA8ZZmXvw56` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `uLRP_Score_050` | **2/17** (tie=0) | -1.790 | 0.00015 | [-1.140, -0.756] (0/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50` | **11/17** (tie=0) | -0.408 | 0.89758 | [+0.629, +2.559] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50_95` | **9/17** (tie=0) | +0.039 | 0.96944 | [+0.866, +2.156] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `moLRP_Score` | **8/17** (tie=0) | -0.230 | 0.82916 | [+0.689, +1.362] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `uLRP_Score_050` | **12/17** (tie=0) | +0.426 | 0.14345 | [+0.282, +0.492] (17/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50` | **10/17** (tie=0) | +0.107 | 0.96001 | [-0.471, +1.710] (16/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50_95` | **10/17** (tie=0) | -0.074 | 0.95450 | [+1.177, +2.146] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `moLRP_Score` | **9/17** (tie=0) | +0.332 | 0.76961 | [+0.082, +1.000] (17/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `uLRP_Score_050` | **13/17** (tie=0) | +0.729 | 0.08624 | [+0.414, +0.773] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `mAP50` | **10/17** (tie=0) | +1.450 | 0.34628 | [+1.269, +2.605] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `mAP50_95` | **11/17** (tie=0) | +0.373 | 0.71109 | [+0.305, +1.273] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `moLRP_Score` | **9/17** (tie=0) | +0.228 | 0.76500 | [+0.366, +1.348] (17/17) | `video-Qk8msXvMopoYNDdco` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `uLRP_Score_050` | **4/17** (tie=0) | -1.088 | 0.09145 | [-0.168, +0.175] (15/17) | `video-Qk8msXvMopoYNDdco` |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `mAP50` | **8/17** (tie=0) | +0.191 | 0.88608 | [-0.357, +1.341] (8/17) | `video-M3RnGhMTucGPeqziZ` |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `mAP50_95` | **7/17** (tie=0) | +0.212 | 0.81860 | [-0.228, +1.265] (13/17) | `video-57kWWRyeqqHs3Byei` |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `moLRP_Score` | **6/17** (tie=0) | +0.132 | 0.88417 | [-0.965, +0.344] (1/17) | `video-57kWWRyeqqHs3Byei` |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `uLRP_Score_050` | **5/17** (tie=0) | -0.567 | 0.38496 | [-0.746, -0.227] (0/17) | `video-57kWWRyeqqHs3Byei` |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `mAP50` | **10/17** (tie=0) | -0.108 | 0.91228 | [-1.183, +0.110] (1/17) | `video-mKfYgxHA8ZZmXvw56` |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `mAP50_95` | **9/17** (tie=0) | +0.355 | 0.64355 | [+0.110, +0.821] (17/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `moLRP_Score` | **10/17** (tie=0) | +0.257 | 0.73021 | [-0.527, +0.115] (2/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `uLRP_Score_050` | **9/17** (tie=0) | +0.768 | 0.18591 | [+0.076, +0.367] (17/17) | `video-JhYLiFCieHQHaY8o7` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50` | **11/17** (tie=0) | -0.076 | 0.96216 | [+0.924, +2.010] (17/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50_95` | **9/17** (tie=0) | +0.047 | 0.95982 | [+0.794, +1.127] (17/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `moLRP_Score` | **8/17** (tie=0) | -0.613 | 0.50865 | [-0.361, +0.113] (2/17) | `video-k5bTJAiyEgHismN7Y` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `uLRP_Score_050` | **7/17** (tie=0) | +0.485 | 0.47176 | [-0.603, -0.358] (0/17) | `video-nMfT5vK8MfEEjQ44W` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50` | **9/17** (tie=0) | -0.185 | 0.92081 | [-3.650, -0.561] (0/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50_95` | **8/17** (tie=0) | +0.331 | 0.75722 | [-0.664, +0.975] (16/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `moLRP_Score` | **8/17** (tie=0) | +0.538 | 0.60205 | [-1.416, -0.027] (0/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `uLRP_Score_050` | **10/17** (tie=0) | +0.661 | 0.27873 | [+0.471, +0.814] (17/17) | `video-JhYLiFCieHQHaY8o7` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50` | **6/17** (tie=0) | -1.859 | 0.18135 | [-1.311, -0.046] (0/17) | `video-k5bTJAiyEgHismN7Y` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50_95` | **9/17** (tie=0) | -0.334 | 0.75554 | [+0.169, +0.883] (17/17) | `video-k5bTJAiyEgHismN7Y` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `moLRP_Score` | **9/17** (tie=0) | -0.458 | 0.67293 | [+0.014, +0.391] (17/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `uLRP_Score_050` | **14/17** (tie=0) | +1.514 | 0.00656 | [+0.192, +0.535] (17/17) | `video-zp8ed5vPKfAJ2fKWh` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50` | **4/17** (tie=0) | -1.343 | 0.47371 | [-3.076, -0.691] (0/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50_95` | **5/17** (tie=0) | -0.447 | 0.64235 | [-0.050, +1.049] (16/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `moLRP_Score` | **7/17** (tie=0) | +0.104 | 0.90427 | [-1.266, +0.075] (3/17) | `video-kBvcuDMtYv2Z4kmXi` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `uLRP_Score_050` | **14/17** (tie=0) | +1.817 | 0.00549 | [+0.492, +0.688] (17/17) | `video-k5bTJAiyEgHismN7Y` |

## 5. Birincil Eşleştirilmiş Bootstrap (`B = 1,000`, Birim: `sequence`, `%95 CI`)

| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Anlamlı? | ΔMicro-F1@0.50 [95% CI] |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `v6_1_best_vs_8bit_jpg_1_best` | `all_val` | `sequence` (`n=17`) | +0.154 [-0.816, +1.132] | 0.7500 | **HAYIR** | +0.491 [-0.807, +1.576] |
| `v6_1_best_vs_8bit_jpg_1_best` | `robust_hdr_top20` | `sequence` (`n=6`) | +0.951 [-0.530, +3.117] | 0.1540 | **HAYIR** | +1.354 [-0.064, +3.078] |
| `v6_1_best_vs_8bit_jpg_1_best` | `high_dr_top20` | `sequence` (`n=13`) | +0.564 [-0.283, +1.685] | 0.1960 | **HAYIR** | +1.172 [+0.116, +2.595] |
| `v6_1_best_vs_8bit_jpg_1_best` | `hotspot_top10` | `sequence` (`n=8`) | -0.744 [-1.626, +1.172] | 0.2900 | **HAYIR** | -0.388 [-1.440, +1.206] |
| `v6_1_best_vs_8bit_minmax_1_best` | `all_val` | `sequence` (`n=17`) | +0.969 [+0.445, +1.488] | 0.0000 | **EVET** | +0.561 [-0.027, +1.068] |
| `v6_1_best_vs_8bit_minmax_1_best` | `robust_hdr_top20` | `sequence` (`n=6`) | +1.656 [+0.861, +2.404] | 0.0120 | **EVET** | +1.459 [+0.031, +1.985] |
| `v6_1_best_vs_8bit_minmax_1_best` | `high_dr_top20` | `sequence` (`n=13`) | +1.761 [+0.722, +3.098] | 0.0020 | **EVET** | +1.569 [+0.312, +2.939] |
| `v6_1_best_vs_8bit_minmax_1_best` | `hotspot_top10` | `sequence` (`n=8`) | +2.121 [+0.985, +4.770] | 0.0020 | **EVET** | +1.492 [+0.033, +4.419] |
| `v6_1_best_vs_v5_2_2_1_best` | `all_val` | `sequence` (`n=17`) | +0.740 [+0.216, +1.530] | 0.0060 | **EVET** | +0.921 [+0.371, +1.679] |
| `v6_1_best_vs_v5_2_2_1_best` | `robust_hdr_top20` | `sequence` (`n=6`) | +1.004 [+0.408, +3.242] | 0.0000 | **EVET** | +0.849 [+0.154, +2.909] |
| `v6_1_best_vs_v5_2_2_1_best` | `high_dr_top20` | `sequence` (`n=13`) | +1.054 [+0.119, +2.311] | 0.0320 | **EVET** | +1.407 [+0.105, +2.754] |
| `v6_1_best_vs_v5_2_2_1_best` | `hotspot_top10` | `sequence` (`n=8`) | +1.007 [-1.400, +2.766] | 0.2480 | **HAYIR** | +1.495 [-0.808, +3.464] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `all_val` | `sequence` (`n=17`) | -1.439 [-2.130, -0.769] | 0.0000 | **EVET** | -1.251 [-2.138, -0.503] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `sequence` (`n=6`) | -0.722 [-4.012, +0.371] | 0.2880 | **HAYIR** | -0.284 [-2.761, +0.652] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `sequence` (`n=13`) | -0.954 [-2.337, +0.831] | 0.2960 | **HAYIR** | -0.511 [-2.497, +1.691] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `sequence` (`n=8`) | -1.369 [-3.203, +0.111] | 0.0620 | **HAYIR** | -1.934 [-3.602, +0.708] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `all_val` | `sequence` (`n=17`) | -0.271 [-1.282, +0.355] | 0.4700 | **HAYIR** | -0.446 [-1.303, +0.071] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `sequence` (`n=6`) | -1.400 [-4.864, -0.112] | 0.0300 | **EVET** | -1.256 [-4.081, +0.037] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `sequence` (`n=13`) | +1.156 [-0.018, +2.590] | 0.0520 | **HAYIR** | +1.157 [-0.170, +3.060] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `sequence` (`n=8`) | +2.022 [+0.847, +4.550] | 0.0360 | **EVET** | +1.238 [-0.385, +4.175] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `all_val` | `sequence` (`n=17`) | -0.923 [-1.681, -0.446] | 0.0000 | **EVET** | -0.866 [-1.514, -0.357] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `robust_hdr_top20` | `sequence` (`n=6`) | -1.246 [-2.977, -0.466] | 0.0000 | **EVET** | -1.231 [-3.163, -0.409] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `high_dr_top20` | `sequence` (`n=13`) | +0.135 [-0.952, +1.008] | 0.7160 | **HAYIR** | +0.558 [-0.573, +1.955] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `hotspot_top10` | `sequence` (`n=8`) | -0.020 [-2.445, +0.533] | 0.9960 | **HAYIR** | +0.033 [-1.714, +1.698] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `all_val` | `sequence` (`n=17`) | +0.373 [+0.087, +0.705] | 0.0260 | **EVET** | +0.523 [+0.307, +0.790] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `sequence` (`n=6`) | +1.377 [-0.273, +1.876] | 0.0860 | **HAYIR** | +1.126 [+0.292, +1.764] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `sequence` (`n=13`) | +0.632 [-0.170, +1.359] | 0.1400 | **HAYIR** | +0.424 [-0.378, +1.108] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `sequence` (`n=8`) | +0.268 [-2.310, +1.164] | 0.7380 | **HAYIR** | +0.260 [-3.134, +1.348] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `all_val` | `sequence` (`n=17`) | +0.613 [+0.092, +1.216] | 0.0140 | **EVET** | +0.375 [-0.238, +1.045] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `sequence` (`n=6`) | +0.585 [-0.095, +0.756] | 0.0640 | **HAYIR** | +0.448 [-0.045, +0.985] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `sequence` (`n=13`) | +1.596 [+0.484, +2.821] | 0.0100 | **EVET** | +1.183 [-0.202, +2.464] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `sequence` (`n=8`) | +2.452 [+0.970, +3.828] | 0.0360 | **EVET** | +2.005 [-0.047, +2.762] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `all_val` | `sequence` (`n=17`) | +0.046 [-0.567, +0.588] | 0.9720 | **HAYIR** | +0.153 [-0.524, +0.812] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `robust_hdr_top20` | `sequence` (`n=6`) | -0.277 [-0.670, +1.433] | 0.5680 | **HAYIR** | -0.605 [-1.269, +1.266] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `high_dr_top20` | `sequence` (`n=13`) | +0.366 [-0.896, +1.697] | 0.5660 | **HAYIR** | +0.199 [-1.217, +1.951] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `hotspot_top10` | `sequence` (`n=8`) | +0.969 [-1.994, +2.106] | 0.3500 | **HAYIR** | +1.273 [-1.782, +2.422] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `all_val` | `sequence` (`n=17`) | -0.586 [-1.426, +0.124] | 0.1200 | **HAYIR** | -0.430 [-1.632, +0.481] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `robust_hdr_top20` | `sequence` (`n=6`) | -0.052 [-1.837, +0.725] | 0.9180 | **HAYIR** | +0.505 [-1.743, +1.604] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `high_dr_top20` | `sequence` (`n=13`) | -0.490 [-1.828, +0.799] | 0.5300 | **HAYIR** | -0.235 [-1.807, +1.387] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `hotspot_top10` | `sequence` (`n=8`) | -1.751 [-2.550, +0.235] | 0.0800 | **HAYIR** | -1.883 [-2.898, +0.328] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `all_val` | `sequence` (`n=17`) | +0.229 [-0.323, +0.677] | 0.3960 | **HAYIR** | -0.359 [-0.877, +0.201] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `robust_hdr_top20` | `sequence` (`n=6`) | +0.652 [-1.190, +1.155] | 0.4220 | **HAYIR** | +0.610 [-1.455, +1.405] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `high_dr_top20` | `sequence` (`n=13`) | +0.708 [+0.201, +1.197] | 0.0240 | **EVET** | +0.163 [-0.875, +0.872] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `hotspot_top10` | `sequence` (`n=8`) | +1.114 [+0.305, +3.362] | 0.0100 | **EVET** | -0.003 [-0.906, +2.392] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `all_val` | `sequence` (`n=17`) | -0.516 [-0.845, -0.013] | 0.0440 | **EVET** | -0.385 [-0.957, +0.277] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `sequence` (`n=6`) | +0.524 [-1.335, +0.898] | 0.3740 | **HAYIR** | +0.947 [-0.447, +1.360] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `sequence` (`n=13`) | -1.089 [-2.078, -0.021] | 0.0440 | **EVET** | -1.069 [-2.704, +0.210] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `sequence` (`n=8`) | -1.349 [-2.072, +0.219] | 0.1040 | **HAYIR** | -1.967 [-2.837, -0.169] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `all_val` | `sequence` (`n=17`) | +0.652 [+0.098, +1.125] | 0.0180 | **EVET** | +0.420 [-0.082, +0.882] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `sequence` (`n=6`) | -0.154 [-2.301, +0.468] | 0.7500 | **HAYIR** | -0.025 [-2.214, +0.753] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `sequence` (`n=13`) | +1.021 [+0.591, +1.981] | 0.0000 | **EVET** | +0.599 [-0.154, +1.502] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `sequence` (`n=8`) | +2.042 [+0.960, +4.943] | 0.0000 | **EVET** | +1.205 [+0.069, +4.011] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `all_val` | `sequence` (`n=17`) | +0.327 [-0.202, +0.992] | 0.2040 | **HAYIR** | +0.370 [-0.372, +1.194] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `sequence` (`n=6`) | +1.653 [-0.648, +2.193] | 0.1500 | **HAYIR** | +1.730 [-0.348, +2.323] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `sequence` (`n=13`) | +0.266 [-0.766, +1.374] | 0.6260 | **HAYIR** | +0.225 [-1.129, +1.380] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `sequence` (`n=8`) | -0.701 [-1.794, +0.263] | 0.1140 | **HAYIR** | -1.013 [-2.612, -0.274] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `all_val` | `sequence` (`n=17`) | +0.567 [+0.252, +1.122] | 0.0000 | **EVET** | +0.222 [-0.225, +0.982] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `sequence` (`n=6`) | +0.861 [-1.000, +1.327] | 0.2920 | **HAYIR** | +1.053 [-1.017, +1.698] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `sequence` (`n=13`) | +1.229 [+0.745, +2.191] | 0.0000 | **EVET** | +0.984 [-0.063, +2.340] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `sequence` (`n=8`) | +1.483 [+0.635, +3.651] | 0.0020 | **EVET** | +0.732 [-0.321, +2.041] |

## 6. Zaman-Bloklu Eşleştirilmiş Bootstrap (`B = 1,000`, Blok Boyutu: `~125` Ardışık Kare)

| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Anlamlı? | ΔMicro-F1@0.50 [95% CI] |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `v6_1_best_vs_8bit_jpg_1_best` | `all_val` | `time_block` (`n=19`) | +0.154 [-0.706, +1.016] | 0.6980 | **HAYIR** | +0.491 [-0.579, +1.424] |
| `v6_1_best_vs_8bit_jpg_1_best` | `robust_hdr_top20` | `time_block` (`n=7`) | +0.951 [-0.807, +3.079] | 0.2200 | **HAYIR** | +1.354 [-0.239, +3.080] |
| `v6_1_best_vs_8bit_jpg_1_best` | `high_dr_top20` | `time_block` (`n=14`) | +0.564 [-0.288, +1.675] | 0.2300 | **HAYIR** | +1.172 [+0.171, +2.383] |
| `v6_1_best_vs_8bit_jpg_1_best` | `hotspot_top10` | `time_block` (`n=8`) | -0.744 [-1.626, +1.172] | 0.2900 | **HAYIR** | -0.388 [-1.440, +1.206] |
| `v6_1_best_vs_8bit_minmax_1_best` | `all_val` | `time_block` (`n=19`) | +0.969 [+0.483, +1.487] | 0.0000 | **EVET** | +0.561 [+0.035, +1.031] |
| `v6_1_best_vs_8bit_minmax_1_best` | `robust_hdr_top20` | `time_block` (`n=7`) | +1.656 [+0.696, +2.287] | 0.0200 | **EVET** | +1.459 [-0.212, +1.849] |
| `v6_1_best_vs_8bit_minmax_1_best` | `high_dr_top20` | `time_block` (`n=14`) | +1.761 [+0.724, +3.035] | 0.0000 | **EVET** | +1.569 [+0.214, +2.819] |
| `v6_1_best_vs_8bit_minmax_1_best` | `hotspot_top10` | `time_block` (`n=8`) | +2.121 [+0.985, +4.770] | 0.0020 | **EVET** | +1.492 [+0.033, +4.419] |
| `v6_1_best_vs_v5_2_2_1_best` | `all_val` | `time_block` (`n=19`) | +0.740 [+0.187, +1.434] | 0.0000 | **EVET** | +0.921 [+0.377, +1.585] |
| `v6_1_best_vs_v5_2_2_1_best` | `robust_hdr_top20` | `time_block` (`n=7`) | +1.004 [+0.377, +3.043] | 0.0040 | **EVET** | +0.849 [+0.087, +2.772] |
| `v6_1_best_vs_v5_2_2_1_best` | `high_dr_top20` | `time_block` (`n=14`) | +1.054 [+0.163, +2.149] | 0.0180 | **EVET** | +1.407 [+0.232, +2.622] |
| `v6_1_best_vs_v5_2_2_1_best` | `hotspot_top10` | `time_block` (`n=8`) | +1.007 [-1.400, +2.766] | 0.2480 | **HAYIR** | +1.495 [-0.808, +3.464] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `all_val` | `time_block` (`n=19`) | -1.439 [-2.079, -0.881] | 0.0000 | **EVET** | -1.251 [-2.089, -0.602] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `time_block` (`n=7`) | -0.722 [-4.297, +0.331] | 0.2500 | **HAYIR** | -0.284 [-2.899, +0.636] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `time_block` (`n=14`) | -0.954 [-2.270, +0.552] | 0.2260 | **HAYIR** | -0.511 [-2.489, +1.410] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `time_block` (`n=8`) | -1.369 [-3.203, +0.111] | 0.0620 | **HAYIR** | -1.934 [-3.602, +0.708] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `all_val` | `time_block` (`n=19`) | -0.271 [-1.188, +0.311] | 0.4140 | **HAYIR** | -0.446 [-1.226, +0.061] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `time_block` (`n=7`) | -1.400 [-4.940, -0.197] | 0.0120 | **EVET** | -1.256 [-4.208, -0.052] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `time_block` (`n=14`) | +1.156 [+0.032, +2.476] | 0.0400 | **EVET** | +1.157 [-0.190, +2.689] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `time_block` (`n=8`) | +2.022 [+0.847, +4.550] | 0.0360 | **EVET** | +1.238 [-0.385, +4.175] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `all_val` | `time_block` (`n=19`) | -0.923 [-1.555, -0.504] | 0.0000 | **EVET** | -0.866 [-1.465, -0.408] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `robust_hdr_top20` | `time_block` (`n=7`) | -1.246 [-3.116, -0.475] | 0.0000 | **EVET** | -1.231 [-3.554, -0.212] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `high_dr_top20` | `time_block` (`n=14`) | +0.135 [-0.980, +0.919] | 0.8120 | **HAYIR** | +0.558 [-0.900, +1.736] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `hotspot_top10` | `time_block` (`n=8`) | -0.020 [-2.445, +0.533] | 0.9960 | **HAYIR** | +0.033 [-1.714, +1.698] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `all_val` | `time_block` (`n=19`) | +0.373 [+0.081, +0.660] | 0.0100 | **EVET** | +0.523 [+0.315, +0.750] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `time_block` (`n=7`) | +1.377 [-0.539, +1.747] | 0.0920 | **HAYIR** | +1.126 [+0.124, +1.577] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `time_block` (`n=14`) | +0.632 [-0.245, +1.273] | 0.1340 | **HAYIR** | +0.424 [-0.605, +1.019] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `time_block` (`n=8`) | +0.268 [-2.310, +1.164] | 0.7380 | **HAYIR** | +0.260 [-3.134, +1.348] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `all_val` | `time_block` (`n=19`) | +0.613 [+0.132, +1.149] | 0.0180 | **EVET** | +0.375 [-0.173, +0.933] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `time_block` (`n=7`) | +0.585 [-0.167, +0.718] | 0.0820 | **HAYIR** | +0.448 [-0.058, +0.956] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `time_block` (`n=14`) | +1.596 [+0.498, +2.616] | 0.0060 | **EVET** | +1.183 [-0.184, +2.297] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `time_block` (`n=8`) | +2.452 [+0.970, +3.828] | 0.0360 | **EVET** | +2.005 [-0.047, +2.762] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `all_val` | `time_block` (`n=19`) | +0.046 [-0.467, +0.579] | 0.8820 | **HAYIR** | +0.153 [-0.448, +0.769] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `robust_hdr_top20` | `time_block` (`n=7`) | -0.277 [-0.679, +1.323] | 0.5840 | **HAYIR** | -0.605 [-1.280, +1.237] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `high_dr_top20` | `time_block` (`n=14`) | +0.366 [-1.328, +1.496] | 0.5880 | **HAYIR** | +0.199 [-1.801, +1.678] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `hotspot_top10` | `time_block` (`n=8`) | +0.969 [-1.994, +2.106] | 0.3500 | **HAYIR** | +1.273 [-1.782, +2.422] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `all_val` | `time_block` (`n=19`) | -0.586 [-1.286, +0.026] | 0.0620 | **HAYIR** | -0.430 [-1.455, +0.352] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `robust_hdr_top20` | `time_block` (`n=7`) | -0.052 [-1.887, +0.779] | 0.8860 | **HAYIR** | +0.505 [-1.820, +1.762] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `high_dr_top20` | `time_block` (`n=14`) | -0.490 [-1.615, +0.754] | 0.4720 | **HAYIR** | -0.235 [-1.635, +1.347] |
| `v5_2_2_1_best_vs_8bit_jpg_1_best` | `hotspot_top10` | `time_block` (`n=8`) | -1.751 [-2.550, +0.235] | 0.0800 | **HAYIR** | -1.883 [-2.898, +0.328] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `all_val` | `time_block` (`n=19`) | +0.229 [-0.227, +0.659] | 0.2860 | **HAYIR** | -0.359 [-0.927, +0.139] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `robust_hdr_top20` | `time_block` (`n=7`) | +0.652 [-1.395, +1.188] | 0.4380 | **HAYIR** | +0.610 [-1.621, +1.381] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `high_dr_top20` | `time_block` (`n=14`) | +0.708 [+0.200, +1.206] | 0.0240 | **EVET** | +0.163 [-0.676, +0.880] |
| `v5_2_2_1_best_vs_8bit_minmax_1_best` | `hotspot_top10` | `time_block` (`n=8`) | +1.114 [+0.305, +3.362] | 0.0100 | **EVET** | -0.003 [-0.906, +2.392] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `all_val` | `time_block` (`n=19`) | -0.516 [-0.861, -0.119] | 0.0120 | **EVET** | -0.385 [-0.892, +0.172] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `time_block` (`n=7`) | +0.524 [-1.626, +0.897] | 0.4140 | **HAYIR** | +0.947 [-0.920, +1.402] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `time_block` (`n=14`) | -1.089 [-2.003, -0.008] | 0.0480 | **EVET** | -1.069 [-2.425, +0.275] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `time_block` (`n=8`) | -1.349 [-2.072, +0.219] | 0.1040 | **HAYIR** | -1.967 [-2.837, -0.169] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `all_val` | `time_block` (`n=19`) | +0.652 [+0.159, +1.079] | 0.0160 | **EVET** | +0.420 [-0.091, +0.863] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `time_block` (`n=7`) | -0.154 [-2.457, +0.388] | 0.7160 | **HAYIR** | -0.025 [-2.486, +0.639] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `time_block` (`n=14`) | +1.021 [+0.393, +2.027] | 0.0000 | **EVET** | +0.599 [-0.235, +1.861] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `time_block` (`n=8`) | +2.042 [+0.960, +4.943] | 0.0000 | **EVET** | +1.205 [+0.069, +4.011] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `all_val` | `time_block` (`n=19`) | +0.327 [-0.169, +0.854] | 0.2140 | **HAYIR** | +0.370 [-0.293, +1.017] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `time_block` (`n=7`) | +1.653 [-0.922, +2.160] | 0.1740 | **HAYIR** | +1.730 [-0.631, +2.333] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `time_block` (`n=14`) | +0.266 [-0.687, +1.572] | 0.6520 | **HAYIR** | +0.225 [-0.937, +1.517] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `time_block` (`n=8`) | -0.701 [-1.794, +0.263] | 0.1140 | **HAYIR** | -1.013 [-2.612, -0.274] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `all_val` | `time_block` (`n=19`) | +0.567 [+0.176, +0.989] | 0.0060 | **EVET** | +0.222 [-0.287, +0.803] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `time_block` (`n=7`) | +0.861 [-1.016, +1.327] | 0.3280 | **HAYIR** | +1.053 [-1.112, +1.703] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `time_block` (`n=14`) | +1.229 [+0.553, +2.303] | 0.0000 | **EVET** | +0.984 [-0.166, +2.348] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `time_block` (`n=8`) | +1.483 [+0.635, +3.651] | 0.0020 | **EVET** | +0.732 [-0.321, +2.041] |

## 7. Üretilen Dosyalar ve Grafikler
- `final_literature_summary.csv` & `per_video_summary.csv`
- `fig1_lrp_vru_7slices.png`
- `fig2_tide_error_breakdown.png`
- `fig3_vru_fppi_missrate.png`
- `fig4_bootstrap_ci_significance.png`
- `fig5_coco_scale_ap_sml.png`

---

## DOSYA: `results/official_literature_eval_val/final_literature_summary.csv`

```csv
slice,model,label,frames,mAP50_all8,mAP50_95_all8,mAP50_main6,mAP50_95_main6,MacroF1_025,MicroF1_050,moLRP_all8,moLRP_Score_all8,oLRP_Loc,oLRP_FP,oLRP_FN,s_star,uLRP_Score_050_all8,TP_050,FP_050,FN_050,VRU_moLRP_Score,VRU_uLRP_Score_050,person_LAMR_pct,vru_LAMR_pct,AP50_S,AP50_M,AP50_L,TIDE_dAP_BG,TIDE_dAP_LOC,TIDE_dAP_CLS,TIDE_dAP_DUP,TIDE_dAP_MISS,Lite050_BG,Lite050_LOC,Lite050_CLS,Lite050_DUP,Lite050_MISS
all_val,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),1144,61.825,36.756,61.797,37.839,53.451,74.1,0.69012,30.988,0.18409,0.24206,0.42501,0.8096,36.782,12557,4749,3967,32.85,34.18,40.66,42.198,53.475,74.86,69.844,2.769,1.178,2.81,0.058,18.832,2580,1431,251,162,3967
all_val,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),1144,59.426,36.106,58.837,37.151,57.522,75.864,0.68916,31.084,0.18135,0.22288,0.4357,0.8128,38.5,12377,3681,4147,32.498,36.563,41.087,43.41,51.589,71.489,68.839,2.165,1.005,2.812,0.032,25.382,2012,1154,197,92,4147
all_val,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),1144,59.075,35.406,59.262,36.604,58.228,75.775,0.69591,30.409,0.18363,0.24123,0.43936,0.749,38.525,12188,3412,4336,31.364,36.699,41.545,43.501,50.852,72.638,68.86,2.09,0.949,2.619,0.034,25.875,1794,1092,201,105,4336
all_val,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),1144,62.403,36.437,62.886,38.163,55.474,74.048,0.69494,30.506,0.19427,0.23468,0.40696,0.7537,35.968,12653,4944,3871,31.991,34.111,41.691,43.446,55.032,76.907,68.313,3.222,1.168,3.407,0.054,18.713,2909,1409,219,150,3871
all_val,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),1144,62.011,36.437,62.711,38.02,57.454,75.043,0.68552,31.448,0.19229,0.21529,0.41232,0.8436,37.332,12495,4226,4029,31.873,35.687,40.615,42.811,55.288,75.541,69.446,2.981,1.19,2.415,0.036,21.608,2319,1304,209,138,4029
all_val,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),1144,59.445,35.267,60.086,36.741,59.299,75.891,0.69161,30.839,0.18694,0.22736,0.42591,0.8017,38.285,12187,3348,4337,30.844,35.839,41.474,43.748,52.41,73.642,67.642,2.431,1.136,2.593,0.024,24.455,1755,1102,183,89,4337
all_val,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",1144,63.054,36.977,62.986,38.228,53.411,74.568,0.69407,30.593,0.1887,0.23288,0.43987,0.8475,36.936,12720,4800,3804,30.511,34.562,39.827,42.648,54.708,77.247,66.605,3.954,1.233,2.238,0.051,16.732,2780,1352,235,136,3804
all_val,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",1144,62.139,37.755,61.858,39.024,56.434,74.624,0.67873,32.127,0.18099,0.19164,0.43016,0.8565,37.061,12743,4840,3781,31.911,36.306,41.02,43.679,52.933,76.912,70.475,2.805,1.293,1.867,0.034,21.924,2824,1399,232,115,3781
all_val,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",1144,60.552,36.867,60.59,38.284,60.914,76.267,0.68571,31.429,0.18492,0.23153,0.42443,0.7504,38.898,12322,3409,4202,32.217,36.831,41.478,43.757,52.443,73.256,69.368,1.998,1.125,1.945,0.029,25.538,1800,1125,186,89,4202
all_val,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",1144,61.859,36.875,62.089,38.365,52.372,73.696,0.69811,30.189,0.18864,0.25753,0.42651,0.7438,36.196,12681,5158,3843,30.58,34.861,40.835,42.524,52.137,76.942,70.834,3.486,1.12,2.118,0.052,18.823,3050,1414,213,147,3843
all_val,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",1144,60.641,37.024,60.818,38.575,56.896,75.457,0.69045,30.955,0.18191,0.21976,0.43969,0.8013,37.984,12566,4158,3958,31.613,36.085,40.578,42.344,53.116,75.629,65.626,3.11,0.901,1.883,0.036,22.515,2319,1227,231,126,3958
all_val,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",1144,58.282,35.923,58.481,37.518,57.483,76.138,0.69285,30.715,0.18065,0.23442,0.44733,0.7505,38.852,12167,3222,4357,31.005,36.826,41.107,42.969,50.215,72.636,65.876,2.229,0.866,1.636,0.034,27.307,1652,1067,185,98,4357
normal_dr_bottom50,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),572,64.115,38.114,65.057,39.714,55.085,73.819,0.68277,31.723,0.18525,0.20563,0.42823,0.8441,36.213,5839,2233,1879,36.006,36.65,36.915,37.75,52.069,79.512,97.524,2.669,0.73,3.468,0.067,17.344,1231,621,137,76,1879
normal_dr_bottom50,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),572,60.578,37.645,60.533,39.31,58.227,75.773,0.6756,32.44,0.17835,0.22808,0.4148,0.8031,38.137,5768,1720,1950,35.937,39.589,36.41,37.614,50.141,73.378,97.528,2.218,0.689,3.136,0.031,25.331,971,485,98,41,1950
normal_dr_bottom50,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),572,59.921,36.599,60.56,38.286,59.426,75.663,0.68415,31.585,0.17891,0.25287,0.41978,0.7438,38.241,5680,1600,2038,33.96,39.785,37.418,38.805,48.742,75.388,97.063,2.44,0.668,3.398,0.047,25.288,871,465,94,52,2038
normal_dr_bottom50,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),572,64.422,38.365,65.201,40.469,57.751,73.52,0.68052,31.948,0.19162,0.22927,0.38034,0.7487,35.406,5942,2477,1776,35.776,36.8,37.265,37.978,54.199,79.463,89.65,3.776,0.978,4.7,0.039,15.437,1532,618,112,72,1776
normal_dr_bottom50,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),572,62.752,38.365,63.881,40.508,60.031,74.586,0.6734,32.66,0.18517,0.21289,0.40711,0.7995,36.882,5839,2068,1879,35.625,38.903,35.928,37.103,53.754,75.124,94.62,2.493,0.816,3.652,0.039,21.283,1172,579,118,68,1879
normal_dr_bottom50,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),572,60.043,36.693,61.068,38.67,60.764,75.65,0.67884,32.116,0.183,0.24226,0.41082,0.737,37.896,5689,1599,2029,34.803,39.192,36.004,36.969,50.761,73.264,95.419,1.955,0.781,3.964,0.029,24.223,837,502,98,47,2029
normal_dr_bottom50,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",572,63.906,38.671,64.663,40.674,54.274,73.657,0.68762,31.238,0.18549,0.28124,0.40095,0.7379,36.01,5903,2364,1815,33.076,37.5,36.591,37.413,52.271,80.757,96.569,4.448,0.837,3.65,0.055,14.472,1393,618,128,71,1815
normal_dr_bottom50,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",572,62.455,38.504,62.997,40.288,56.897,74.157,0.67874,32.126,0.17903,0.22297,0.42091,0.8056,36.497,5940,2335,1778,34.263,39.65,36.79,38.095,51.464,78.494,97.478,3.008,0.933,2.609,0.038,19.911,1391,619,130,48,1778
normal_dr_bottom50,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",572,59.586,37.027,59.985,38.869,60.345,75.974,0.67992,32.008,0.1797,0.16989,0.42567,0.703,38.32,5717,1586,2001,34.891,40.322,36.421,37.394,48.219,74.779,96.503,2.141,0.865,2.362,0.033,25.721,858,491,90,40,2001
normal_dr_bottom50,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",572,60.784,36.912,61.004,38.48,51.091,72.73,0.69232,30.768,0.18056,0.25081,0.43388,0.7566,35.317,5871,2520,1847,34.086,37.979,37.175,38.316,48.165,77.548,97.236,3.774,1.313,2.572,0.051,17.284,1543,616,126,65,1847
normal_dr_bottom50,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",572,61.292,37.66,61.794,39.531,57.03,75.092,0.69036,30.964,0.18296,0.25386,0.43159,0.7909,37.338,5858,1989,1860,32.349,39.087,36.57,37.554,51.21,78.623,84.833,3.738,0.76,2.729,0.038,19.598,1130,542,127,64,1860
normal_dr_bottom50,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",572,57.307,35.919,57.319,37.603,57.54,75.689,0.69268,30.732,0.18517,0.28298,0.42296,0.6903,38.137,5655,1546,2063,31.723,39.86,37.144,38.406,48.056,72.026,85.806,2.513,0.645,2.541,0.042,26.531,806,479,105,41,2063
high_dr_top20,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),229,56.487,34.009,55.496,34.893,47.274,72.628,0.71155,28.845,0.18528,0.31685,0.40513,0.7125,35.046,2858,1146,989,27.476,31.229,47.179,50.09,49.544,68.358,78.14,3.746,1.478,2.135,0.042,15.481,647,336,46,41,989
high_dr_top20,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),229,54.909,33.812,53.486,34.495,52.841,74.261,0.70414,29.586,0.18681,0.27469,0.43967,0.7374,36.619,2819,910,1028,27.324,33.116,47.094,51.914,47.334,69.366,77.813,2.567,1.263,1.778,0.027,22.449,515,278,41,24,1028
high_dr_top20,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),229,54.687,32.979,53.806,33.841,53.01,74.22,0.70648,29.352,0.19561,0.29005,0.43253,0.6895,36.536,2766,827,1081,26.747,33.029,47.525,52.197,46.256,70.862,77.022,2.383,1.097,1.623,0.016,22.495,461,245,49,17,1081
high_dr_top20,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),229,58.018,34.554,59.211,36.95,49.172,72.304,0.69817,30.183,0.19802,0.29694,0.44,0.7412,33.849,2787,1064,1060,27.637,30.22,50.296,54.084,52.911,72.653,75.936,2.659,1.444,1.14,0.051,16.558,611,331,39,30,1060
high_dr_top20,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),229,59.239,33.932,60.404,35.8,51.44,72.647,0.69949,30.051,0.2085,0.28632,0.44521,0.7916,34.509,2786,1026,1061,25.533,30.596,48.934,54.125,53.289,73.304,76.988,2.882,1.294,0.778,0.031,15.927,598,303,29,28,1061
high_dr_top20,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),229,56.616,32.968,57.397,34.631,54.14,73.487,0.69816,30.184,0.20087,0.28599,0.45503,0.7873,35.573,2712,811,1135,25.227,30.861,51.878,57.738,48.791,72.86,76.624,1.988,1.201,0.986,0.015,19.104,452,260,24,16,1135
high_dr_top20,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",229,60.267,34.397,59.619,35.326,51.483,73.927,0.70061,29.939,0.20848,0.25852,0.45087,0.8607,35.61,2904,1100,943,25.812,30.858,45.789,52.548,53.744,79.193,72.788,4.483,1.418,1.479,0.037,15.31,679,287,40,27,943
high_dr_top20,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",229,58.108,34.868,56.474,35.587,53.113,73.806,0.69173,30.827,0.21009,0.18168,0.4453,0.8579,35.665,2902,1104,945,26.964,32.005,47.44,54.155,49.88,72.028,71.647,2.719,1.466,0.736,0.026,22.089,679,299,36,30,945
high_dr_top20,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",229,57.133,34.713,56.462,35.716,56.869,74.672,0.68884,31.116,0.21346,0.25934,0.41728,0.711,37.168,2790,825,1057,27.388,32.177,48.68,53.759,52.32,72.589,72.416,2.116,1.26,2.489,0.025,23.578,467,250,37,23,1057
high_dr_top20,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",229,57.056,33.683,56.763,35.077,51.803,72.496,0.7082,29.18,0.20376,0.27319,0.42474,0.7246,34.556,2876,1203,971,24.733,30.826,48.032,51.217,48.603,71.305,72.259,3.556,1.333,1.731,0.057,18.959,721,333,28,39,971
high_dr_top20,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",229,55.006,33.747,54.566,35.118,50.747,73.298,0.70785,29.215,0.18498,0.30142,0.45503,0.7097,35.53,2806,998,1041,27.429,31.828,47.678,50.814,47.026,66.72,72.011,2.447,1.405,0.576,0.033,21.715,587,287,37,27,1041
high_dr_top20,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",229,52.927,32.891,52.355,34.32,50.862,74.443,0.71376,28.624,0.18835,0.25842,0.50148,0.7522,36.802,2727,739,1120,26.497,32.775,47.892,51.196,42.057,66.193,72.043,1.96,1.366,0.344,0.035,23.996,402,235,30,26,1120
high_dr_top10,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),115,52.138,31.211,51.343,32.084,42.502,70.591,0.7344,26.56,0.1833,0.31738,0.4938,0.7613,32.914,1456,676,523,24.836,32.302,42.701,47.756,38.401,67.139,73.074,4.629,1.148,2.901,0.035,15.389,419,181,28,20,523
high_dr_top10,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),115,57.353,34.358,58.479,36.347,49.979,72.157,0.69443,30.557,0.19594,0.32068,0.37935,0.7338,34.168,1439,565,540,28.896,34.159,42.618,51.863,42.214,73.854,73.231,3.27,0.89,2.954,0.018,16.09,341,166,24,10,540
high_dr_top10,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),115,56.693,33.531,58.118,35.642,49.378,72.127,0.69935,30.065,0.19925,0.30971,0.40719,0.7515,34.281,1414,514,565,28.647,34.376,44.009,51.499,40.228,74.256,71.498,3.328,0.777,2.599,0.012,16.815,308,145,29,6,565
high_dr_top10,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),115,56.257,33.933,60.237,38.26,43.269,69.368,0.69565,30.435,0.21018,0.27366,0.46407,0.7061,31.152,1364,581,615,27.328,30.907,47.689,53.372,43.736,73.393,69.298,2.824,0.917,2.082,0.025,16.307,353,175,18,11,615
high_dr_top10,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),115,57.417,33.346,61.361,37.124,49.449,69.596,0.68842,31.158,0.22178,0.2906,0.42393,0.743,31.472,1397,630,582,28.053,31.752,46.288,54.15,44.753,71.207,70.774,2.945,0.885,1.45,0.027,17.185,402,164,15,13,582
high_dr_top10,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),115,55.667,32.889,58.93,36.335,48.651,70.665,0.69205,30.795,0.21317,0.31537,0.43488,0.7126,32.82,1352,487,627,25.571,31.42,50.956,59.203,42.728,72.69,70.774,2.622,0.752,1.074,0.005,17.199,294,146,12,3,627
high_dr_top10,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",115,60.53,34.945,61.805,37.177,47.717,71.336,0.69685,30.315,0.22095,0.28069,0.43627,0.8851,32.839,1482,694,497,29.245,31.446,41.041,52.987,42.554,79.957,72.224,4.326,0.866,1.842,0.033,14.966,463,157,20,12,497
high_dr_top10,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",115,59.944,35.869,61.02,38.275,50.238,70.617,0.68765,31.235,0.22009,0.22574,0.40497,0.85,32.771,1468,705,511,28.408,32.589,44.007,54.539,43.342,75.356,70.965,3.882,0.912,1.036,0.02,17.422,475,165,20,13,511
high_dr_top10,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",115,57.518,35.019,59.232,37.566,52.745,72.205,0.68316,31.684,0.21677,0.29084,0.41044,0.8241,34.618,1423,534,556,30.0,33.022,46.555,54.932,42.196,73.778,71.48,2.759,1.026,1.837,0.011,18.944,334,146,24,6,556
high_dr_top10,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",115,57.089,33.818,59.888,37.009,48.06,69.782,0.69695,30.305,0.20232,0.30403,0.41607,0.7004,31.869,1442,709,537,27.477,31.972,43.755,48.815,40.484,72.636,71.745,4.351,1.02,1.839,0.09,13.985,450,189,14,20,537
high_dr_top10,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",115,55.448,33.559,58.157,36.83,43.529,70.106,0.70673,29.327,0.19806,0.3157,0.46842,0.7377,32.354,1395,600,584,28.774,32.216,43.585,48.316,37.695,69.191,71.452,3.045,1.041,0.864,0.025,15.102,371,161,22,14,584
high_dr_top10,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",115,53.539,33.381,55.936,36.63,45.328,72.212,0.7005,29.95,0.20119,0.31605,0.47369,0.6683,34.135,1365,431,614,30.421,33.708,44.701,50.39,34.154,68.159,71.507,2.406,1.035,0.414,0.021,18.274,249,131,18,8,614
robust_hdr_top20,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),229,51.6,31.086,47.389,29.814,47.361,73.084,0.72861,27.139,0.19264,0.31798,0.47602,0.785,36.798,2072,816,702,19.847,25.794,45.209,50.476,49.968,64.47,58.416,3.249,1.72,2.189,0.068,21.496,433,236,43,32,702
robust_hdr_top20,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),229,45.522,28.018,40.417,26.322,44.544,74.073,0.74564,25.436,0.18281,0.37478,0.5057,0.6862,37.823,2019,653,755,19.575,28.971,44.832,52.025,48.735,58.222,50.155,2.568,1.675,3.303,0.047,26.276,339,207,44,23,755
robust_hdr_top20,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),229,45.243,27.641,40.229,26.025,45.796,74.551,0.74905,25.095,0.19436,0.41056,0.48635,0.5356,38.19,1994,576,780,18.165,29.091,44.212,52.245,47.015,61.467,58.412,2.35,1.521,2.677,0.043,24.093,287,178,48,23,780
robust_hdr_top20,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),229,55.07,32.013,52.335,31.709,48.91,72.981,0.71595,28.405,0.19268,0.24167,0.46094,0.7793,36.093,2118,904,656,22.106,27.29,45.201,52.493,50.221,70.957,62.411,3.412,1.464,1.998,0.065,20.146,537,254,35,28,656
robust_hdr_top20,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),229,54.435,30.134,51.427,28.852,54.034,75.082,0.73172,26.828,0.20616,0.28375,0.44085,0.8295,38.501,2071,669,703,18.528,29.162,43.41,51.369,48.93,69.602,58.572,2.838,1.863,1.525,0.032,25.314,369,204,30,15,703
robust_hdr_top20,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),229,51.949,29.625,49.152,28.463,52.638,75.229,0.72731,27.269,0.2007,0.21003,0.47374,0.8512,38.981,2017,566,757,18.878,29.235,45.636,54.232,47.292,67.033,50.158,1.505,1.771,1.388,0.026,32.975,291,193,27,12,757
robust_hdr_top20,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",229,50.311,29.208,45.182,27.211,47.155,74.438,0.74673,25.327,0.22281,0.36418,0.45907,0.7145,37.749,2123,799,651,15.799,27.675,43.826,54.243,51.347,62.57,58.409,2.666,2.397,1.006,0.123,15.705,447,232,42,20,651
robust_hdr_top20,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",229,48.485,30.312,42.608,28.509,46.449,73.793,0.73213,26.787,0.20184,0.31289,0.50472,0.7403,37.101,2142,884,632,16.561,29.096,44.025,53.448,52.838,58.41,58.576,2.166,2.131,1.559,0.029,22.986,527,249,36,20,632
robust_hdr_top20,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",229,47.82,29.972,42.705,28.275,53.746,75.567,0.72564,27.436,0.19451,0.34881,0.46502,0.6345,39.566,2054,595,720,18.503,29.589,44.514,53.474,47.774,59.32,72.382,1.421,1.949,2.842,0.019,24.196,301,210,39,9,720
robust_hdr_top20,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",229,53.393,32.769,48.737,31.818,45.266,73.592,0.72082,27.918,0.19277,0.24873,0.46363,0.6963,36.745,2153,916,621,18.544,27.596,43.747,49.148,49.092,65.632,66.496,3.798,1.674,0.755,0.062,21.073,556,234,33,28,621
robust_hdr_top20,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",229,47.778,29.227,41.95,27.25,46.072,74.987,0.74675,25.325,0.19335,0.25506,0.53716,0.8739,38.347,2121,754,653,17.472,29.53,44.372,51.341,43.45,59.658,58.406,2.883,1.363,0.777,0.036,30.234,427,217,45,21,653
robust_hdr_top20,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",229,44.335,27.501,37.977,25.11,43.629,76.282,0.75582,24.418,0.2094,0.38256,0.51183,0.5988,39.843,2062,565,712,16.293,30.455,45.258,51.573,41.467,55.491,58.406,2.029,1.304,0.348,0.027,26.599,289,184,33,19,712
hotspot_top20,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),229,60.734,35.024,60.938,35.988,53.237,73.368,0.6921,30.79,0.20154,0.2372,0.39664,0.7614,35.272,3006,1176,990,35.385,34.111,45.376,46.06,52.591,77.859,81.408,3.717,1.014,1.664,0.034,20.637,701,339,61,21,990
hotspot_top20,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),229,61.666,36.22,61.889,37.418,57.906,75.302,0.68187,31.813,0.19702,0.18302,0.40823,0.8094,36.957,2994,946,1002,36.524,35.645,45.278,45.586,52.879,80.23,80.22,2.845,0.847,0.997,0.022,25.429,574,270,42,16,1002
hotspot_top20,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),229,60.258,34.922,60.901,36.206,56.63,74.866,0.69184,30.816,0.20153,0.22324,0.39982,0.7253,36.661,2940,902,1056,35.67,35.612,45.875,46.139,50.73,80.332,79.065,2.494,0.898,1.503,0.017,24.897,530,266,45,14,1056
hotspot_top20,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),229,60.993,34.066,63.509,36.625,53.713,71.892,0.70993,29.007,0.20828,0.20017,0.43933,0.8054,33.028,2918,1187,1078,33.872,31.953,49.698,49.843,53.877,80.239,76.858,3.698,0.927,2.584,0.027,20.944,719,344,55,21,1078
hotspot_top20,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),229,61.848,34.928,64.396,37.433,54.523,72.988,0.68921,31.079,0.20236,0.19158,0.41127,0.8524,34.175,2956,1137,1040,35.57,33.537,47.657,48.017,55.126,79.278,77.794,3.616,0.896,1.319,0.026,22.232,685,326,49,30,1040
hotspot_top20,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),229,60.443,35.028,62.725,37.485,58.75,73.778,0.69186,30.814,0.19403,0.20573,0.42465,0.8505,35.183,2866,891,1130,33.053,33.107,50.524,51.618,52.537,78.759,79.467,3.101,0.811,1.727,0.016,26.308,521,261,46,22,1130
hotspot_top20,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",229,64.545,35.844,65.05,36.821,51.671,73.214,0.69075,30.925,0.21324,0.22802,0.38724,0.8217,34.749,3043,1260,953,33.901,32.305,44.512,45.33,55.374,82.79,79.213,5.052,0.951,1.491,0.026,16.375,790,326,53,22,953
hotspot_top20,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",229,64.731,37.796,65.3,39.215,56.493,73.349,0.6748,32.52,0.19749,0.16329,0.40272,0.8949,35.152,3017,1208,979,35.9,34.026,46.546,47.913,52.679,84.838,87.663,3.232,1.004,1.291,0.02,21.035,746,328,55,21,979
hotspot_top20,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",229,63.26,36.698,64.494,38.384,60.434,75.102,0.6719,32.81,0.20402,0.19766,0.37819,0.8014,36.816,2950,902,1046,38.183,34.822,47.615,48.476,54.84,79.309,81.302,3.033,1.041,1.27,0.021,24.49,508,278,47,18,1046
hotspot_top20,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",229,62.554,35.295,65.285,37.437,53.198,71.98,0.69704,30.296,0.20475,0.20089,0.42364,0.788,33.781,2978,1295,1018,33.857,32.878,45.866,46.238,51.427,82.514,88.417,3.847,0.896,1.781,0.036,20.406,785,355,49,27,1018
hotspot_top20,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",229,61.422,36.803,63.829,39.216,56.804,73.873,0.68234,31.766,0.19753,0.18917,0.41442,0.7984,35.757,2937,1005,1059,36.224,33.826,47.535,47.799,51.868,79.884,81.973,3.197,1.068,1.338,0.021,25.213,594,287,47,23,1059
hotspot_top20,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",229,61.112,36.997,63.996,39.767,57.092,74.478,0.67799,32.201,0.19101,0.15825,0.42526,0.7266,36.498,2844,781,1152,36.23,34.861,46.839,47.092,50.44,78.743,82.4,2.162,1.025,0.89,0.018,28.739,420,263,35,17,1152
hotspot_top10,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),115,56.36,31.415,55.558,31.454,47.477,71.694,0.70872,29.128,0.19496,0.30309,0.41096,0.728,33.13,1413,587,512,32.773,36.368,39.878,41.374,49.83,77.847,77.647,4.951,1.791,2.747,0.057,18.393,372,141,29,16,512
hotspot_top10,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),115,56.067,32.853,55.026,33.246,52.48,74.01,0.70432,29.568,0.19664,0.19253,0.44076,0.8157,34.618,1415,473,510,34.231,37.703,37.622,38.585,47.185,83.119,75.999,5.973,1.224,0.311,0.12,24.498,306,113,19,6,510
hotspot_top10,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),115,54.448,31.418,53.801,31.842,50.06,73.81,0.70798,29.202,0.1987,0.25709,0.42373,0.6853,34.624,1392,444,533,33.638,38.404,38.094,39.411,45.326,80.847,74.059,5.915,1.259,0.275,0.012,26.586,289,101,22,3,533
hotspot_top10,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),115,60.181,33.577,64.322,36.945,50.405,69.859,0.71021,28.979,0.22213,0.20181,0.42993,0.6976,30.265,1340,557,585,30.649,33.495,46.044,46.696,52.051,76.483,82.821,3.316,0.82,1.377,0.027,25.804,369,142,23,8,585
hotspot_top10,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),115,61.146,35.91,64.848,39.675,51.971,70.893,0.68801,31.199,0.20638,0.22788,0.40831,0.8003,31.228,1373,567,552,31.242,34.844,43.157,43.982,63.172,79.148,75.679,2.849,0.684,1.411,0.017,22.298,377,132,18,12,552
hotspot_top10,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),115,60.869,37.057,64.348,41.053,55.438,72.061,0.6731,32.69,0.18891,0.14345,0.42934,0.7965,32.44,1331,427,594,30.14,34.769,45.928,48.126,60.806,78.123,83.416,2.747,0.671,1.374,0.012,27.896,277,99,19,6,594
hotspot_top10,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",115,60.74,34.529,61.2,35.697,45.877,71.365,0.70373,29.627,0.21702,0.25019,0.35739,0.8017,32.386,1448,671,477,31.182,34.758,38.932,40.191,54.417,85.592,74.502,6.637,0.825,1.527,0.023,18.477,463,137,24,10,477
hotspot_top10,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",115,63.729,37.758,64.862,39.643,51.213,72.186,0.6733,32.67,0.20096,0.15344,0.40525,0.885,33.25,1445,628,480,33.802,36.493,41.964,43.393,49.189,83.983,83.253,4.025,0.674,1.087,0.023,19.872,432,130,24,11,480
hotspot_top10,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",115,63.215,35.706,64.977,37.349,55.624,74.125,0.68341,31.659,0.21061,0.18486,0.36931,0.8066,34.892,1411,463,514,35.343,37.564,43.961,44.716,56.869,79.976,78.486,4.161,1.002,0.911,0.01,24.684,296,116,21,4,514
hotspot_top10,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",115,61.871,34.672,66.161,37.573,50.668,70.066,0.70154,29.846,0.21015,0.19935,0.41341,0.7825,31.379,1375,622,550,32.071,34.764,40.585,41.429,48.935,83.584,85.333,4.101,1.059,1.777,0.032,22.378,390,158,18,14,550
hotspot_top10,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",115,59.931,36.293,63.258,39.269,51.934,72.094,0.6974,30.26,0.20522,0.18124,0.42583,0.8362,33.27,1358,476,567,33.555,36.175,41.277,42.11,50.382,74.549,84.821,3.993,1.015,1.326,0.02,24.735,301,116,20,10,567
hotspot_top10,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",115,59.889,37.11,63.855,40.723,52.311,72.788,0.68747,31.253,0.19442,0.17838,0.43792,0.7688,33.923,1316,364,609,34.106,37.489,39.465,40.231,49.995,72.255,84.121,2.345,1.013,0.726,0.016,28.601,215,105,16,7,609
```

---

## DOSYA: `results/official_literature_eval_val/per_video_summary.csv`

```csv
video_id,model,label,frames,empty_frames,gt_boxes,person_gt_boxes,num_classes_present,classes_present,mAP50,mAP50_95,moLRP,moLRP_Score,uLRP_050,uLRP_Score_050,person_F1_025,person_F1_050,person_MR2_pct,TP_050,FP_050,FN_050,FPPI_050
video-57kWWRyeqqHs3Byei,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),184,1,2450,547,4,person;bike;car;sign,79.532,47.084,0.59749,40.251,0.59477,40.523,68.81,74.6,35.982,1964,708,486,3.8478
video-57kWWRyeqqHs3Byei,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),184,1,2450,547,4,person;bike;car;sign,76.107,48.577,0.58933,41.067,0.56943,43.057,74.16,77.4,38.293,1904,500,546,2.7174
video-57kWWRyeqqHs3Byei,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),184,1,2450,547,4,person;bike;car;sign,75.386,46.855,0.59338,40.662,0.57054,42.946,75.42,77.07,37.619,1861,450,589,2.4457
video-57kWWRyeqqHs3Byei,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),184,1,2450,547,4,person;bike;car;sign,78.879,49.764,0.57587,42.413,0.58864,41.136,69.25,75.04,37.706,1986,646,464,3.5109
video-57kWWRyeqqHs3Byei,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),184,1,2450,547,4,person;bike;car;sign,76.821,49.472,0.57315,42.685,0.57582,42.418,73.15,76.34,35.3,1959,554,491,3.0109
video-57kWWRyeqqHs3Byei,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),184,1,2450,547,4,person;bike;car;sign,75.513,48.271,0.57853,42.147,0.56489,43.511,74.26,76.05,36.53,1921,438,529,2.3804
video-57kWWRyeqqHs3Byei,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",184,1,2450,547,4,person;bike;car;sign,75.875,48.323,0.59353,40.647,0.58924,41.076,68.52,74.1,37.548,1944,637,506,3.462
video-57kWWRyeqqHs3Byei,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",184,1,2450,547,4,person;bike;car;sign,76.792,48.416,0.58402,41.598,0.59629,40.371,71.73,75.42,40.597,1957,673,493,3.6576
video-57kWWRyeqqHs3Byei,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",184,1,2450,547,4,person;bike;car;sign,75.568,48.72,0.57599,42.401,0.56824,43.176,75.56,76.65,39.371,1894,452,556,2.4565
video-57kWWRyeqqHs3Byei,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",184,1,2450,547,4,person;bike;car;sign,79.81,50.057,0.56646,43.354,0.59114,40.886,69.05,74.63,36.806,2012,750,438,4.0761
video-57kWWRyeqqHs3Byei,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",184,1,2450,547,4,person;bike;car;sign,77.456,47.421,0.58187,41.813,0.57807,42.193,71.65,76.43,35.771,1981,619,469,3.3641
video-57kWWRyeqqHs3Byei,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",184,1,2450,547,4,person;bike;car;sign,75.102,46.905,0.58185,41.815,0.56744,43.256,73.74,76.34,37.293,1921,481,529,2.6141
video-AP7PvpujjZZGLnsJt,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),39,0,468,43,6,person;bike;car;bus;light;sign,77.616,51.69,0.54489,45.511,0.58083,41.917,70.27,77.55,19.229,398,140,70,3.5897
video-AP7PvpujjZZGLnsJt,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),39,0,468,43,6,person;bike;car;bus;light;sign,84.052,57.329,0.48803,51.197,0.54229,45.771,74.0,80.9,20.523,401,100,67,2.5641
video-AP7PvpujjZZGLnsJt,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),39,0,468,43,6,person;bike;car;bus;light;sign,66.781,44.44,0.60056,39.944,0.54675,45.325,78.72,78.65,21.507,397,98,71,2.5128
video-AP7PvpujjZZGLnsJt,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),39,0,468,43,6,person;bike;car;bus;light;sign,87.873,56.706,0.48613,51.387,0.57439,42.561,73.58,78.72,19.86,407,146,61,3.7436
video-AP7PvpujjZZGLnsJt,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),39,0,468,43,6,person;bike;car;bus;light;sign,68.42,45.461,0.59536,40.464,0.57014,42.986,77.08,79.57,18.392,400,125,68,3.2051
video-AP7PvpujjZZGLnsJt,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),39,0,468,43,6,person;bike;car;bus;light;sign,82.453,53.284,0.51827,48.173,0.55909,44.091,77.89,81.32,19.053,391,101,77,2.5897
video-AP7PvpujjZZGLnsJt,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",39,0,468,43,6,person;bike;car;bus;light;sign,71.234,46.232,0.58552,41.448,0.55153,44.847,78.72,84.09,18.276,408,118,60,3.0256
video-AP7PvpujjZZGLnsJt,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",39,0,468,43,6,person;bike;car;bus;light;sign,87.951,59.097,0.46047,53.953,0.56229,43.771,77.55,85.39,17.589,409,134,59,3.4359
video-AP7PvpujjZZGLnsJt,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",39,0,468,43,6,person;bike;car;bus;light;sign,70.733,47.245,0.5711,42.89,0.54112,45.888,76.77,81.72,17.636,399,94,69,2.4103
video-AP7PvpujjZZGLnsJt,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",39,0,468,43,6,person;bike;car;bus;light;sign,89.348,60.464,0.4487,55.13,0.55591,44.409,74.07,83.87,16.3,416,129,52,3.3077
video-AP7PvpujjZZGLnsJt,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",39,0,468,43,6,person;bike;car;bus;light;sign,86.991,55.785,0.50087,49.913,0.55075,44.925,80.43,84.09,19.488,406,126,62,3.2308
video-AP7PvpujjZZGLnsJt,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",39,0,468,43,6,person;bike;car;bus;light;sign,69.906,46.621,0.5747,42.53,0.53422,46.578,84.44,87.06,20.125,403,98,65,2.5128
video-CcyAxT5682LqWZtBv,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),15,4,15,0,2,car;sign,78.135,56.939,0.49567,50.433,0.60148,39.852,0.0,0.0,0.0,11,2,4,0.1333
video-CcyAxT5682LqWZtBv,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),15,4,15,0,2,car;sign,71.397,48.424,0.56278,43.722,0.71423,28.577,0.0,0.0,0.0,9,6,6,0.4
video-CcyAxT5682LqWZtBv,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),15,4,15,0,2,car;sign,71.181,47.097,0.56234,43.766,0.70239,29.761,0.0,0.0,0.0,9,5,6,0.3333
video-CcyAxT5682LqWZtBv,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),15,4,15,0,2,car;sign,79.663,53.042,0.54923,45.077,0.71776,28.224,0.0,0.0,0.0,10,6,5,0.4
video-CcyAxT5682LqWZtBv,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),15,4,15,0,2,car;sign,76.803,55.653,0.50894,49.106,0.64561,35.439,0.0,0.0,0.0,10,4,5,0.2667
video-CcyAxT5682LqWZtBv,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),15,4,15,0,2,car;sign,76.898,56.436,0.48761,51.239,0.6779,32.21,0.0,0.0,0.0,9,4,6,0.2667
video-CcyAxT5682LqWZtBv,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",15,4,15,0,2,car;sign,66.991,45.765,0.60621,39.379,0.77234,22.766,0.0,0.0,0.0,8,7,7,0.4667
video-CcyAxT5682LqWZtBv,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",15,4,15,0,2,car;sign,67.85,43.967,0.61068,38.932,0.73855,26.145,0.0,0.0,0.0,9,7,6,0.4667
video-CcyAxT5682LqWZtBv,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",15,4,15,0,2,car;sign,67.468,43.515,0.59033,40.967,0.70928,29.072,0.0,0.0,0.0,10,5,5,0.3333
video-CcyAxT5682LqWZtBv,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",15,4,15,0,2,car;sign,76.415,51.36,0.53684,46.316,0.66018,33.982,0.0,0.0,0.0,10,4,5,0.2667
video-CcyAxT5682LqWZtBv,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",15,4,15,0,2,car;sign,70.657,48.14,0.58638,41.362,0.69673,30.327,0.0,0.0,0.0,9,4,6,0.2667
video-CcyAxT5682LqWZtBv,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",15,4,15,0,2,car;sign,71.641,52.025,0.54861,45.139,0.6042,39.58,0.0,0.0,0.0,11,2,4,0.1333
video-JhYLiFCieHQHaY8o7,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),170,1,2306,860,6,person;bike;car;bus;light;sign,59.431,34.395,0.69864,30.136,0.68219,31.781,77.0,81.54,33.484,1679,768,627,4.5176
video-JhYLiFCieHQHaY8o7,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),170,1,2306,860,6,person;bike;car;bus;light;sign,56.955,33.717,0.70348,29.652,0.67215,32.785,81.02,83.48,31.547,1666,645,640,3.7941
video-JhYLiFCieHQHaY8o7,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),170,1,2306,860,6,person;bike;car;bus;light;sign,56.999,33.575,0.69798,30.202,0.66977,33.023,82.79,83.74,32.944,1641,607,665,3.5706
video-JhYLiFCieHQHaY8o7,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),170,1,2306,860,6,person;bike;car;bus;light;sign,54.123,30.534,0.72821,27.179,0.71745,28.255,74.37,79.29,36.748,1631,905,675,5.3235
video-JhYLiFCieHQHaY8o7,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),170,1,2306,860,6,person;bike;car;bus;light;sign,56.574,32.582,0.7128,28.72,0.70118,29.882,77.49,80.34,36.05,1630,810,676,4.7647
video-JhYLiFCieHQHaY8o7,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),170,1,2306,860,6,person;bike;car;bus;light;sign,57.945,34.153,0.6965,30.35,0.68113,31.887,78.1,80.7,37.712,1586,571,720,3.3588
video-JhYLiFCieHQHaY8o7,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",170,1,2306,860,6,person;bike;car;bus;light;sign,63.997,37.557,0.67586,32.414,0.69911,30.089,76.45,80.97,30.361,1704,982,602,5.7765
video-JhYLiFCieHQHaY8o7,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",170,1,2306,860,6,person;bike;car;bus;light;sign,61.803,36.816,0.67502,32.498,0.69272,30.728,78.48,82.31,32.34,1697,941,609,5.5353
video-JhYLiFCieHQHaY8o7,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",170,1,2306,860,6,person;bike;car;bus;light;sign,59.018,35.316,0.67566,32.434,0.66717,33.283,80.36,82.82,33.546,1647,608,659,3.5765
video-JhYLiFCieHQHaY8o7,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",170,1,2306,860,6,person;bike;car;bus;light;sign,55.617,32.437,0.71429,28.571,0.70777,29.223,76.38,81.23,31.831,1608,885,698,5.2059
video-JhYLiFCieHQHaY8o7,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",170,1,2306,860,6,person;bike;car;bus;light;sign,57.387,34.265,0.68845,31.155,0.68787,31.213,79.88,82.2,32.687,1597,665,709,3.9118
video-JhYLiFCieHQHaY8o7,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",170,1,2306,860,6,person;bike;car;bus;light;sign,54.302,33.249,0.70209,29.791,0.68039,31.961,81.32,83.08,32.694,1535,516,771,3.0353
video-KBSpgyBNLpCNTsqtG,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),15,3,98,5,3,person;car;sign,60.135,37.142,0.69661,30.339,0.63036,36.964,66.67,66.67,32.59,76,33,22,2.2
video-KBSpgyBNLpCNTsqtG,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),15,3,98,5,3,person;car;sign,64.523,40.115,0.63697,36.303,0.62423,37.577,80.0,88.89,20.0,71,26,27,1.7333
video-KBSpgyBNLpCNTsqtG,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),15,3,98,5,3,person;car;sign,55.714,38.731,0.64603,35.397,0.60684,39.316,54.55,66.67,40.0,71,21,27,1.4
video-KBSpgyBNLpCNTsqtG,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),15,3,98,5,3,person;car;sign,57.396,37.484,0.69072,30.928,0.65063,34.937,37.5,30.77,54.83,77,40,21,2.6667
video-KBSpgyBNLpCNTsqtG,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),15,3,98,5,3,person;car;sign,51.208,34.086,0.705,29.5,0.64923,35.077,30.77,36.36,57.357,74,39,24,2.6
video-KBSpgyBNLpCNTsqtG,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),15,3,98,5,3,person;car;sign,51.034,34.9,0.70837,29.163,0.61943,38.057,40.0,40.0,52.415,74,27,24,1.8
video-KBSpgyBNLpCNTsqtG,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",15,3,98,5,3,person;car;sign,64.335,42.449,0.63378,36.622,0.65756,34.244,60.0,66.67,40.0,79,41,19,2.7333
video-KBSpgyBNLpCNTsqtG,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",15,3,98,5,3,person;car;sign,60.035,40.319,0.6618,33.82,0.65624,34.376,44.44,57.14,50.106,77,41,21,2.7333
video-KBSpgyBNLpCNTsqtG,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",15,3,98,5,3,person;car;sign,54.249,36.175,0.66921,33.079,0.59966,40.034,50.0,57.14,60.0,76,24,22,1.6
video-KBSpgyBNLpCNTsqtG,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",15,3,98,5,3,person;car;sign,51.698,34.027,0.70227,29.773,0.65189,34.811,26.67,44.44,60.0,78,39,20,2.6
video-KBSpgyBNLpCNTsqtG,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",15,3,98,5,3,person;car;sign,46.137,31.21,0.71981,28.019,0.63585,36.415,30.77,50.0,60.0,78,34,20,2.2667
video-KBSpgyBNLpCNTsqtG,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",15,3,98,5,3,person;car;sign,45.71,30.899,0.70937,29.063,0.58915,41.085,40.0,44.44,60.0,78,21,20,1.4
video-M3RnGhMTucGPeqziZ,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),88,6,531,21,7,person;bike;car;motor;truck;light;sign,54.011,30.905,0.73178,26.822,0.62606,37.394,27.85,36.36,57.392,395,156,136,1.7727
video-M3RnGhMTucGPeqziZ,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),88,6,531,21,7,person;bike;car;motor;truck;light;sign,53.622,29.359,0.73793,26.207,0.62209,37.791,40.0,37.21,59.205,382,131,149,1.4886
video-M3RnGhMTucGPeqziZ,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),88,6,531,21,7,person;bike;car;motor;truck;light;sign,51.19,25.845,0.77724,22.276,0.6199,38.01,31.11,35.9,65.3,373,114,158,1.2955
video-M3RnGhMTucGPeqziZ,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),88,6,531,21,7,person;bike;car;motor;truck;light;sign,60.374,33.104,0.71686,28.314,0.65314,34.686,28.99,36.73,56.549,415,216,116,2.4545
video-M3RnGhMTucGPeqziZ,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),88,6,531,21,7,person;bike;car;motor;truck;light;sign,67.201,38.7,0.67061,32.939,0.61627,38.373,35.29,46.15,55.285,397,140,134,1.5909
video-M3RnGhMTucGPeqziZ,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),88,6,531,21,7,person;bike;car;motor;truck;light;sign,56.868,34.258,0.69844,30.156,0.61471,38.529,39.13,46.15,56.973,383,125,148,1.4205
video-M3RnGhMTucGPeqziZ,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",88,6,531,21,7,person;bike;car;motor;truck;light;sign,53.034,31.818,0.71357,28.643,0.63399,36.601,33.9,43.9,53.546,407,182,124,2.0682
video-M3RnGhMTucGPeqziZ,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",88,6,531,21,7,person;bike;car;motor;truck;light;sign,67.199,37.893,0.66907,33.093,0.64831,35.169,32.14,41.86,54.831,419,230,112,2.6136
video-M3RnGhMTucGPeqziZ,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",88,6,531,21,7,person;bike;car;motor;truck;light;sign,66.491,40.3,0.66469,33.531,0.60913,39.087,45.0,46.15,57.322,392,126,139,1.4318
video-M3RnGhMTucGPeqziZ,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",88,6,531,21,7,person;bike;car;motor;truck;light;sign,64.882,37.457,0.68618,31.382,0.64566,35.434,31.25,36.36,63.801,406,200,125,2.2727
video-M3RnGhMTucGPeqziZ,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",88,6,531,21,7,person;bike;car;motor;truck;light;sign,54.898,33.284,0.71975,28.025,0.61856,38.144,34.04,32.43,65.323,405,147,126,1.6705
video-M3RnGhMTucGPeqziZ,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",88,6,531,21,7,person;bike;car;motor;truck;light;sign,50.311,29.962,0.73365,26.635,0.60611,39.389,41.18,38.71,61.219,384,112,147,1.2727
video-Qk8msXvMopoYNDdco,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,62.032,41.141,0.64262,35.738,0.61642,38.358,70.72,75.26,41.321,2029,638,637,4.8333
video-Qk8msXvMopoYNDdco,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,60.492,39.1,0.66555,33.445,0.59153,40.847,75.51,78.77,42.899,2035,449,631,3.4015
video-Qk8msXvMopoYNDdco,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,59.54,39.014,0.67224,32.776,0.59437,40.563,77.38,78.02,43.737,2006,436,660,3.303
video-Qk8msXvMopoYNDdco,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,69.979,45.939,0.59981,40.019,0.61667,38.333,72.42,77.66,40.583,2091,645,575,4.8864
video-Qk8msXvMopoYNDdco,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,68.021,44.83,0.61481,38.519,0.61004,38.996,74.54,77.59,42.638,2051,561,615,4.25
video-Qk8msXvMopoYNDdco,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,65.809,43.371,0.63186,36.814,0.6057,39.43,75.61,77.48,41.332,1983,451,683,3.4167
video-Qk8msXvMopoYNDdco,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,69.217,46.016,0.58963,41.037,0.59752,40.248,73.64,77.85,40.916,2080,544,586,4.1212
video-Qk8msXvMopoYNDdco,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,65.438,42.419,0.6333,36.67,0.60074,39.926,75.88,79.83,40.04,2095,607,571,4.5985
video-Qk8msXvMopoYNDdco,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,64.452,42.432,0.63548,36.452,0.58869,41.131,75.53,78.46,39.504,2030,436,636,3.303
video-Qk8msXvMopoYNDdco,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,64.274,42.842,0.64445,35.555,0.62174,37.826,71.62,75.53,39.07,2028,639,638,4.8409
video-Qk8msXvMopoYNDdco,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,65.114,44.654,0.61872,38.128,0.59905,40.095,74.52,77.25,40.758,2040,509,626,3.8561
video-Qk8msXvMopoYNDdco,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",132,0,2666,604,8,person;bike;car;motor;bus;truck;light;sign,63.033,42.561,0.62977,37.023,0.60075,39.925,77.18,78.03,42.176,1952,406,714,3.0758
video-WcRvuoSJHRxDoTmaT,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),15,0,190,2,5,person;car;truck;light;sign,84.837,48.898,0.56091,43.909,0.58088,41.912,36.36,50.0,0.0,161,58,29,3.8667
video-WcRvuoSJHRxDoTmaT,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),15,0,190,2,5,person;car;truck;light;sign,82.517,53.317,0.51046,48.954,0.57035,42.965,40.0,50.0,0.0,158,48,32,3.2
video-WcRvuoSJHRxDoTmaT,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),15,0,190,2,5,person;car;truck;light;sign,82.597,51.156,0.50429,49.571,0.56997,43.003,57.14,66.67,0.0,155,40,35,2.6667
video-WcRvuoSJHRxDoTmaT,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),15,0,190,2,5,person;car;truck;light;sign,79.679,50.982,0.56714,43.286,0.61079,38.921,36.36,66.67,0.034,155,61,35,4.0667
video-WcRvuoSJHRxDoTmaT,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),15,0,190,2,5,person;car;truck;light;sign,76.707,47.003,0.60264,39.736,0.58792,41.208,50.0,66.67,0.034,157,52,33,3.4667
video-WcRvuoSJHRxDoTmaT,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),15,0,190,2,5,person;car;truck;light;sign,65.242,39.666,0.63818,36.182,0.60006,39.994,40.0,25.0,3.684,148,49,42,3.2667
video-WcRvuoSJHRxDoTmaT,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",15,0,190,2,5,person;car;truck;light;sign,87.432,49.748,0.53922,46.078,0.569,43.1,30.77,44.44,0.0,169,66,21,4.4
video-WcRvuoSJHRxDoTmaT,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",15,0,190,2,5,person;car;truck;light;sign,78.858,46.51,0.59028,40.972,0.59195,40.805,40.0,66.67,0.147,163,69,27,4.6
video-WcRvuoSJHRxDoTmaT,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",15,0,190,2,5,person;car;truck;light;sign,86.714,49.154,0.53544,46.456,0.55238,44.762,57.14,80.0,0.0,161,39,29,2.6
video-WcRvuoSJHRxDoTmaT,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",15,0,190,2,5,person;car;truck;light;sign,80.292,50.905,0.55447,44.553,0.5866,41.34,44.44,50.0,0.034,160,64,30,4.2667
video-WcRvuoSJHRxDoTmaT,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",15,0,190,2,5,person;car;truck;light;sign,82.194,50.884,0.56047,43.953,0.55916,44.084,66.67,80.0,0.034,161,47,29,3.1333
video-WcRvuoSJHRxDoTmaT,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",15,0,190,2,5,person;car;truck;light;sign,81.007,48.641,0.56681,43.319,0.53923,46.077,80.0,80.0,0.034,162,36,28,2.4
video-YQpCvGJxowy9uhkCw,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),42,0,281,12,5,person;car;bus;truck;sign,67.469,51.028,0.54777,45.223,0.5659,43.41,50.0,62.5,24.037,232,80,49,1.9048
video-YQpCvGJxowy9uhkCw,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),42,0,281,12,5,person;car;bus;truck;sign,56.826,42.63,0.63321,36.679,0.5535,44.65,64.29,64.29,28.005,228,69,53,1.6429
video-YQpCvGJxowy9uhkCw,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),42,0,281,12,5,person;car;bus;truck;sign,63.973,49.292,0.59031,40.969,0.54441,45.559,72.0,72.0,28.005,226,58,55,1.381
video-YQpCvGJxowy9uhkCw,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),42,0,281,12,5,person;car;bus;truck;sign,56.439,40.514,0.64001,35.999,0.5783,42.17,47.62,60.61,19.079,244,108,37,2.5714
video-YQpCvGJxowy9uhkCw,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),42,0,281,12,5,person;car;bus;truck;sign,56.682,41.974,0.63392,36.608,0.51945,48.055,64.52,71.43,19.079,239,61,42,1.4524
video-YQpCvGJxowy9uhkCw,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),42,0,281,12,5,person;car;bus;truck;sign,55.46,41.251,0.6337,36.63,0.53028,46.972,62.5,68.97,21.275,234,58,47,1.381
video-YQpCvGJxowy9uhkCw,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",42,0,281,12,5,person;car;bus;truck;sign,61.894,46.072,0.60649,39.351,0.55314,44.686,54.05,68.97,24.753,236,80,45,1.9048
video-YQpCvGJxowy9uhkCw,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",42,0,281,12,5,person;car;bus;truck;sign,60.265,43.428,0.63413,36.587,0.57654,42.346,71.43,72.0,24.753,248,107,33,2.5476
video-YQpCvGJxowy9uhkCw,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",42,0,281,12,5,person;car;bus;truck;sign,61.609,47.073,0.58324,41.676,0.52359,47.641,76.92,75.0,22.357,229,52,52,1.2381
video-YQpCvGJxowy9uhkCw,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",42,0,281,12,5,person;car;bus;truck;sign,64.995,48.188,0.56807,43.193,0.58436,41.564,42.55,64.52,19.442,236,108,45,2.5714
video-YQpCvGJxowy9uhkCw,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",42,0,281,12,5,person;car;bus;truck;sign,62.654,47.368,0.58164,41.836,0.55264,44.736,60.61,68.97,20.999,237,82,44,1.9524
video-YQpCvGJxowy9uhkCw,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",42,0,281,12,5,person;car;bus;truck;sign,62.457,47.026,0.58133,41.867,0.54324,45.676,66.67,71.43,20.999,230,63,51,1.5
video-k5bTJAiyEgHismN7Y,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),36,0,449,60,7,person;bike;car;bus;truck;light;sign,62.718,42.108,0.64055,35.945,0.62303,37.697,58.82,71.94,29.507,326,141,123,3.9167
video-k5bTJAiyEgHismN7Y,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),36,0,449,60,7,person;bike;car;bus;truck;light;sign,58.776,41.103,0.62869,37.131,0.60549,39.451,75.36,77.42,29.425,301,102,148,2.8333
video-k5bTJAiyEgHismN7Y,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),36,0,449,60,7,person;bike;car;bus;truck;light;sign,58.442,41.05,0.62773,37.227,0.60728,39.272,74.24,78.05,27.734,302,97,147,2.6944
video-k5bTJAiyEgHismN7Y,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),36,0,449,60,7,person;bike;car;bus;truck;light;sign,66.284,44.188,0.62175,37.825,0.63467,36.533,60.49,70.68,24.38,324,151,125,4.1944
video-k5bTJAiyEgHismN7Y,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),36,0,449,60,7,person;bike;car;bus;truck;light;sign,66.782,47.009,0.5974,40.26,0.62139,37.861,68.53,71.76,30.058,321,133,128,3.6944
video-k5bTJAiyEgHismN7Y,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),36,0,449,60,7,person;bike;car;bus;truck;light;sign,64.172,44.956,0.60491,39.509,0.62314,37.686,68.09,73.02,30.731,308,116,141,3.2222
video-k5bTJAiyEgHismN7Y,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",36,0,449,60,7,person;bike;car;bus;truck;light;sign,67.071,43.956,0.61899,38.101,0.63309,36.691,64.15,70.5,30.653,323,151,126,4.1944
video-k5bTJAiyEgHismN7Y,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",36,0,449,60,7,person;bike;car;bus;truck;light;sign,65.233,43.041,0.63091,36.909,0.62644,37.356,67.59,73.28,32.59,323,144,126,4.0
video-k5bTJAiyEgHismN7Y,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",36,0,449,60,7,person;bike;car;bus;truck;light;sign,59.16,40.787,0.64422,35.578,0.61383,38.617,67.65,72.0,33.654,303,106,146,2.9444
video-k5bTJAiyEgHismN7Y,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",36,0,449,60,7,person;bike;car;bus;truck;light;sign,67.16,45.247,0.61768,38.232,0.64489,35.511,62.2,73.91,30.879,333,193,116,5.3611
video-k5bTJAiyEgHismN7Y,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",36,0,449,60,7,person;bike;car;bus;truck;light;sign,65.303,44.117,0.63489,36.511,0.6072,39.28,67.11,73.53,34.147,331,132,118,3.6667
video-k5bTJAiyEgHismN7Y,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",36,0,449,60,7,person;bike;car;bus;truck;light;sign,62.369,44.537,0.61431,38.569,0.5911,40.89,67.65,73.6,36.08,313,94,136,2.6111
video-kBvcuDMtYv2Z4kmXi,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,60.911,35.954,0.6877,31.23,0.6482,35.18,71.55,75.21,60.821,2031,727,674,6.5495
video-kBvcuDMtYv2Z4kmXi,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,57.796,33.988,0.69528,30.472,0.63229,36.771,74.32,76.73,61.676,2034,599,671,5.3964
video-kBvcuDMtYv2Z4kmXi,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,57.894,32.967,0.70602,29.398,0.63573,36.427,74.4,76.27,63.296,2000,589,705,5.3063
video-kBvcuDMtYv2Z4kmXi,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,59.915,34.106,0.70179,29.821,0.66194,33.806,70.67,74.42,61.976,2008,722,697,6.5045
video-kBvcuDMtYv2Z4kmXi,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,58.728,33.243,0.70464,29.536,0.64814,35.186,73.75,76.05,57.953,2020,655,685,5.9009
video-kBvcuDMtYv2Z4kmXi,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,56.882,33.014,0.7107,28.93,0.63923,36.077,75.13,76.55,59.275,1979,515,726,4.6396
video-kBvcuDMtYv2Z4kmXi,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,59.466,33.444,0.70708,29.292,0.65642,34.358,70.13,73.54,59.801,2024,726,681,6.5405
video-kBvcuDMtYv2Z4kmXi,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,59.27,35.173,0.69056,30.944,0.64629,35.371,74.41,75.77,61.037,2022,658,683,5.9279
video-kBvcuDMtYv2Z4kmXi,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,56.377,33.877,0.70096,29.904,0.63837,36.163,75.2,76.14,61.239,1989,549,716,4.9459
video-kBvcuDMtYv2Z4kmXi,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,58.762,34.31,0.71338,28.662,0.65412,34.588,73.28,75.8,62.353,2023,745,682,6.7117
video-kBvcuDMtYv2Z4kmXi,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,61.123,36.733,0.6771,32.29,0.63856,36.144,73.77,75.99,62.378,2038,633,667,5.7027
video-kBvcuDMtYv2Z4kmXi,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",111,0,2705,1248,8,person;bike;car;motor;bus;truck;light;sign,57.76,35.557,0.68926,31.074,0.63213,36.787,74.41,76.14,61.169,1982,529,723,4.7658
video-mKfYgxHA8ZZmXvw56,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),36,0,418,20,6,person;car;motor;truck;light;sign,54.272,33.923,0.69886,30.114,0.64359,35.641,50.98,55.81,52.445,280,121,138,3.3611
video-mKfYgxHA8ZZmXvw56,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),36,0,418,20,6,person;car;motor;truck;light;sign,54.333,34.838,0.69606,30.394,0.63766,36.234,54.17,59.09,43.945,285,112,133,3.1111
video-mKfYgxHA8ZZmXvw56,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),36,0,418,20,6,person;car;motor;truck;light;sign,54.12,34.21,0.6932,30.68,0.6375,36.25,59.09,64.86,44.372,282,108,136,3.0
video-mKfYgxHA8ZZmXvw56,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),36,0,418,20,6,person;car;motor;truck;light;sign,56.151,33.78,0.70428,29.572,0.63619,36.381,56.52,63.41,43.189,290,108,128,3.0
video-mKfYgxHA8ZZmXvw56,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),36,0,418,20,6,person;car;motor;truck;light;sign,57.73,35.054,0.6882,31.18,0.64356,35.644,55.32,59.09,40.193,294,130,124,3.6111
video-mKfYgxHA8ZZmXvw56,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),36,0,418,20,6,person;car;motor;truck;light;sign,54.218,33.666,0.69231,30.769,0.6341,36.59,57.78,63.41,47.124,279,103,139,2.8611
video-mKfYgxHA8ZZmXvw56,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",36,0,418,20,6,person;car;motor;truck;light;sign,58.395,34.889,0.70153,29.847,0.64932,35.068,55.56,61.22,41.626,300,146,118,4.0556
video-mKfYgxHA8ZZmXvw56,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",36,0,418,20,6,person;car;motor;truck;light;sign,56.698,35.485,0.68902,31.098,0.6424,35.76,55.32,58.54,46.497,289,121,129,3.3611
video-mKfYgxHA8ZZmXvw56,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",36,0,418,20,6,person;car;motor;truck;light;sign,54.227,34.462,0.69891,30.109,0.63193,36.807,55.81,51.28,48.436,277,98,141,2.7222
video-mKfYgxHA8ZZmXvw56,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",36,0,418,20,6,person;car;motor;truck;light;sign,56.683,32.713,0.71047,28.953,0.66191,33.809,48.98,59.46,44.797,288,146,130,4.0556
video-mKfYgxHA8ZZmXvw56,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",36,0,418,20,6,person;car;motor;truck;light;sign,52.879,33.523,0.71143,28.857,0.64796,35.204,48.89,55.0,47.872,275,117,143,3.25
video-mKfYgxHA8ZZmXvw56,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",36,0,418,20,6,person;car;motor;truck;light;sign,50.308,32.841,0.70463,29.537,0.64847,35.153,60.0,64.86,46.822,262,93,156,2.5833
video-nMfT5vK8MfEEjQ44W,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),80,1,801,150,6,person;bike;car;motor;light;sign,74.954,43.287,0.6296,37.04,0.61047,38.953,62.87,70.11,34.831,640,253,161,3.1625
video-nMfT5vK8MfEEjQ44W,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),80,1,801,150,6,person;bike;car;motor;light;sign,60.458,37.335,0.66172,33.828,0.58322,41.678,67.49,71.29,40.47,619,168,182,2.1
video-nMfT5vK8MfEEjQ44W,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),80,1,801,150,6,person;bike;car;motor;light;sign,64.205,36.944,0.65731,34.269,0.58099,41.901,70.89,74.75,39.101,613,151,188,1.8875
video-nMfT5vK8MfEEjQ44W,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),80,1,801,150,6,person;bike;car;motor;light;sign,79.888,44.254,0.60076,39.924,0.59787,40.213,69.61,72.62,35.229,655,258,146,3.225
video-nMfT5vK8MfEEjQ44W,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),80,1,801,150,6,person;bike;car;motor;light;sign,77.723,41.617,0.65033,34.967,0.57953,42.047,73.27,79.87,32.384,640,190,161,2.375
video-nMfT5vK8MfEEjQ44W,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),80,1,801,150,6,person;bike;car;motor;light;sign,77.205,40.935,0.64538,35.462,0.56678,43.322,76.16,79.87,31.579,639,159,162,1.9875
video-nMfT5vK8MfEEjQ44W,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",80,1,801,150,6,person;bike;car;motor;light;sign,77.722,39.782,0.64808,35.192,0.5949,40.51,67.55,75.0,33.242,649,224,152,2.8
video-nMfT5vK8MfEEjQ44W,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",80,1,801,150,6,person;bike;car;motor;light;sign,62.845,37.361,0.66892,33.108,0.59101,40.899,73.78,81.03,32.88,652,226,149,2.825
video-nMfT5vK8MfEEjQ44W,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",80,1,801,150,6,person;bike;car;motor;light;sign,66.079,38.633,0.66262,33.738,0.5709,42.91,74.38,78.0,33.4,624,146,177,1.825
video-nMfT5vK8MfEEjQ44W,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",80,1,801,150,6,person;bike;car;motor;light;sign,73.991,40.413,0.65245,34.755,0.6108,38.92,65.33,72.99,32.878,669,288,132,3.6
video-nMfT5vK8MfEEjQ44W,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",80,1,801,150,6,person;bike;car;motor;light;sign,66.607,39.388,0.65571,34.429,0.57085,42.915,70.18,75.8,31.152,644,188,157,2.35
video-nMfT5vK8MfEEjQ44W,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",80,1,801,150,6,person;bike;car;motor;light;sign,66.091,38.404,0.66236,33.764,0.56347,43.653,71.25,74.27,34.264,626,145,175,1.8125
video-qymmXK6iWMStjBiLf,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),25,0,449,70,5,person;bike;car;light;sign,77.322,46.317,0.58533,41.467,0.57234,42.766,76.0,79.17,27.49,363,79,86,3.16
video-qymmXK6iWMStjBiLf,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),25,0,449,70,5,person;bike;car;light;sign,77.249,45.572,0.5906,40.94,0.55932,44.068,78.38,79.43,32.103,362,77,87,3.08
video-qymmXK6iWMStjBiLf,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),25,0,449,70,5,person;bike;car;light;sign,76.423,45.219,0.59257,40.743,0.55343,44.657,75.34,80.29,31.309,360,65,89,2.6
video-qymmXK6iWMStjBiLf,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),25,0,449,70,5,person;bike;car;light;sign,76.425,43.258,0.61458,38.542,0.57562,42.438,86.11,85.92,25.102,368,85,81,3.4
video-qymmXK6iWMStjBiLf,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),25,0,449,70,5,person;bike;car;light;sign,76.818,44.094,0.60486,39.514,0.55913,44.087,83.69,81.75,29.68,369,75,80,3.0
video-qymmXK6iWMStjBiLf,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),25,0,449,70,5,person;bike;car;light;sign,74.101,42.713,0.61696,38.304,0.55976,44.024,81.69,82.61,30.163,359,60,90,2.4
video-qymmXK6iWMStjBiLf,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",25,0,449,70,5,person;bike;car;light;sign,77.821,43.776,0.61436,38.564,0.5722,42.78,81.88,84.72,22.621,376,97,73,3.88
video-qymmXK6iWMStjBiLf,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",25,0,449,70,5,person;bike;car;light;sign,79.314,44.969,0.59623,40.377,0.5687,43.13,80.56,80.85,30.248,373,97,76,3.88
video-qymmXK6iWMStjBiLf,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",25,0,449,70,5,person;bike;car;light;sign,77.476,45.999,0.57578,42.422,0.56884,43.116,83.92,83.45,28.363,365,87,84,3.48
video-qymmXK6iWMStjBiLf,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",25,0,449,70,5,person;bike;car;light;sign,80.033,45.434,0.60228,39.772,0.56103,43.897,78.48,84.35,23.485,372,84,77,3.36
video-qymmXK6iWMStjBiLf,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",25,0,449,70,5,person;bike;car;light;sign,75.069,44.707,0.59607,40.393,0.5622,43.78,81.38,82.27,27.429,361,77,88,3.08
video-qymmXK6iWMStjBiLf,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",25,0,449,70,5,person;bike;car;light;sign,72.955,42.56,0.60422,39.578,0.54886,45.114,83.69,84.06,26.996,358,59,91,2.36
video-u4wQrdwdNJzdq7pXY,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),18,3,64,1,3,person;car;sign,55.793,32.471,0.70675,29.325,0.72491,27.509,18.18,33.33,0.215,41,34,23,1.8889
video-u4wQrdwdNJzdq7pXY,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),18,3,64,1,3,person;car;sign,75.563,41.248,0.6153,38.47,0.65236,34.764,100.0,100.0,0.0,40,18,24,1.0
video-u4wQrdwdNJzdq7pXY,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),18,3,64,1,3,person;car;sign,77.256,45.414,0.58598,41.402,0.63612,36.388,0.0,0.0,0.0,39,12,25,0.6667
video-u4wQrdwdNJzdq7pXY,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),18,3,64,1,3,person;car;sign,53.189,30.816,0.73363,26.637,0.71692,28.308,16.67,22.22,0.215,44,34,20,1.8889
video-u4wQrdwdNJzdq7pXY,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),18,3,64,1,3,person;car;sign,52.528,32.718,0.7179,28.21,0.65876,34.124,0.0,0.0,1.0,45,24,19,1.3333
video-u4wQrdwdNJzdq7pXY,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),18,3,64,1,3,person;car;sign,45.337,31.023,0.73455,26.545,0.65812,34.188,0.0,0.0,100.0,40,16,24,0.8889
video-u4wQrdwdNJzdq7pXY,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",18,3,64,1,3,person;car;sign,49.956,32.831,0.72428,27.572,0.67127,32.873,0.0,0.0,100.0,48,28,16,1.5556
video-u4wQrdwdNJzdq7pXY,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",18,3,64,1,3,person;car;sign,48.499,32.885,0.72998,27.002,0.67096,32.904,0.0,0.0,100.0,44,23,20,1.2778
video-u4wQrdwdNJzdq7pXY,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",18,3,64,1,3,person;car;sign,46.829,32.535,0.72545,27.455,0.65318,34.682,0.0,0.0,100.0,43,19,21,1.0556
video-u4wQrdwdNJzdq7pXY,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",18,3,64,1,3,person;car;sign,49.721,31.62,0.72667,27.333,0.66113,33.887,0.0,0.0,100.0,45,20,19,1.1111
video-u4wQrdwdNJzdq7pXY,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",18,3,64,1,3,person;car;sign,60.25,34.724,0.69472,30.528,0.61983,38.017,33.33,40.0,0.215,46,14,18,0.7778
video-u4wQrdwdNJzdq7pXY,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",18,3,64,1,3,person;car;sign,59.263,34.11,0.7015,29.85,0.62987,37.013,50.0,0.0,0.215,42,10,22,0.5556
video-zNdAaaFeDJs27cYb7,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),9,0,56,1,4,person;car;light;sign,91.086,53.068,0.51687,48.313,0.54185,45.815,40.0,50.0,0.0,47,9,9,1.0
video-zNdAaaFeDJs27cYb7,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),9,0,56,1,4,person;car;light;sign,87.638,55.052,0.4793,52.07,0.57061,42.939,50.0,50.0,0.0,46,9,10,1.0
video-zNdAaaFeDJs27cYb7,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),9,0,56,1,4,person;car;light;sign,87.152,55.177,0.48398,51.602,0.54885,45.115,50.0,66.67,0.0,45,6,11,0.6667
video-zNdAaaFeDJs27cYb7,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),9,0,56,1,4,person;car;light;sign,89.284,55.194,0.47031,52.969,0.53847,46.153,40.0,100.0,0.0,48,7,8,0.7778
video-zNdAaaFeDJs27cYb7,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),9,0,56,1,4,person;car;light;sign,89.82,52.136,0.50722,49.278,0.54457,45.543,66.67,100.0,0.0,47,6,9,0.6667
video-zNdAaaFeDJs27cYb7,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),9,0,56,1,4,person;car;light;sign,88.682,55.902,0.49303,50.697,0.54727,45.273,50.0,100.0,0.0,46,5,10,0.5556
video-zNdAaaFeDJs27cYb7,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",9,0,56,1,4,person;car;light;sign,89.202,49.963,0.55446,44.554,0.55399,44.601,40.0,66.67,0.0,44,6,12,0.6667
video-zNdAaaFeDJs27cYb7,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",9,0,56,1,4,person;car;light;sign,94.498,54.219,0.50767,49.233,0.51352,48.648,66.67,66.67,0.0,50,5,6,0.5556
video-zNdAaaFeDJs27cYb7,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",9,0,56,1,4,person;car;light;sign,88.943,52.265,0.51222,48.778,0.52485,47.515,50.0,50.0,0.0,48,5,8,0.5556
video-zNdAaaFeDJs27cYb7,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",9,0,56,1,4,person;car;light;sign,92.306,54.833,0.49835,50.165,0.54304,45.696,66.67,100.0,0.0,47,6,9,0.6667
video-zNdAaaFeDJs27cYb7,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",9,0,56,1,4,person;car;light;sign,90.473,55.502,0.46418,53.582,0.49197,50.803,66.67,66.67,0.0,48,4,8,0.4444
video-zNdAaaFeDJs27cYb7,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",9,0,56,1,4,person;car;light;sign,88.227,56.368,0.45516,54.484,0.49954,50.046,66.67,66.67,0.0,47,4,9,0.4444
video-zp8ed5vPKfAJ2fKWh,8bit_jpg_1_best,8-bit JPG Official (Best mAP@0.5),129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,52.901,31.516,0.72783,27.217,0.65729,34.271,68.36,74.07,44.388,1884,802,693,6.2171
video-zp8ed5vPKfAJ2fKWh,8bit_jpg_1_molrp,8-bit JPG Official (Best moLRP),129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,49.542,29.017,0.744,25.6,0.64638,35.362,74.88,76.78,43.98,1836,622,741,4.8217
video-zp8ed5vPKfAJ2fKWh,8bit_jpg_1_ep50,8-bit JPG Official (Ep50 Last),129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,47.606,28.444,0.75006,24.994,0.64311,35.689,75.52,77.56,44.289,1808,555,769,4.3023
video-zp8ed5vPKfAJ2fKWh,8bit_minmax_1_best,8-bit MinMax Official (Best mAP@0.5),129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,52.694,31.781,0.73004,26.996,0.65807,34.193,70.87,75.68,42.708,1900,806,677,6.2481
video-zp8ed5vPKfAJ2fKWh,8bit_minmax_1_molrp,8-bit MinMax Official (Best moLRP),129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,51.122,30.271,0.7465,25.35,0.64626,35.374,73.59,76.69,42.098,1842,667,735,5.1705
video-zp8ed5vPKfAJ2fKWh,8bit_minmax_1_ep50,8-bit MinMax Official (Ep50 Last),129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,49.874,29.553,0.7475,25.25,0.63779,36.221,75.49,77.29,45.143,1808,550,769,4.2636
video-zp8ed5vPKfAJ2fKWh,v6_1_best,"HDR-IRNet v6.1 Y-ChromaFast (Best mAP@0.5, 29p)",129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,49.661,29.69,0.74312,25.688,0.64826,35.174,70.18,76.21,41.937,1921,765,656,5.9302
video-zp8ed5vPKfAJ2fKWh,v6_1_molrp,"HDR-IRNet v6.1 Y-ChromaFast (Best moLRP, 29p)",129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,50.415,30.187,0.74067,25.933,0.64601,35.399,74.26,77.42,42.39,1916,757,661,5.8682
video-zp8ed5vPKfAJ2fKWh,v6_1_ep50,"HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,44.124,27.604,0.75905,24.095,0.63437,36.563,75.42,77.33,43.088,1835,563,742,4.3643
video-zp8ed5vPKfAJ2fKWh,v5_2_2_1_best,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best mAP@0.5, 27.7K)",129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,50.414,29.17,0.74437,25.563,0.65485,34.515,70.4,76.2,43.4,1950,858,627,6.6512
video-zp8ed5vPKfAJ2fKWh,v5_2_2_1_molrp,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Best moLRP, 27.7K)",129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,51.356,29.817,0.75083,24.917,0.64743,35.257,73.5,77.5,41.808,1909,760,668,5.8915
video-zp8ed5vPKfAJ2fKWh,v5_2_2_1_ep50,"HDR-IRNet v5.2.2.1 SpatialHDRUNet (Ep50 Last, 27.7K)",129,0,2577,826,8,person;bike;car;motor;bus;truck;light;sign,44.419,27.48,0.75946,24.054,0.63234,36.766,76.3,78.67,43.393,1861,553,716,4.2868
```

---

## DOSYA: `results/official_literature_eval_val/run.log`

```text
[11:23:49] === TermalHDR Final Literature Eval START | Device=cuda | Models=12 ===
[11:23:49] Models: 8bit_jpg_1_best, 8bit_jpg_1_molrp, 8bit_jpg_1_ep50, 8bit_minmax_1_best, 8bit_minmax_1_molrp, 8bit_minmax_1_ep50, v6_1_best, v6_1_molrp, v6_1_ep50, v5_2_2_1_best, v5_2_2_1_molrp, v5_2_2_1_ep50
[11:23:49] OutDir: C:\Users\cavit\TermalHDR\results\official_literature_eval_val
[11:23:50] Eval split (arg=val, resolved=val, skip_empty=False) ready: 1144 frames (19 empty frames, 17 sequences, 19 time-blocks @ ~125f) | classes=['person', 'bike', 'car', 'motor', 'bus', 'truck', 'light', 'sign']
[11:23:50] Computing 16-bit DR stats from raw TIFFs...
[11:24:15]   Slice all_val             : 1144 frames across 17/17 videos [video-57kWWRyeqqHs3Byei:184(16.1%), video-JhYLiFCieHQHaY8o7:170(14.9%), video-Qk8msXvMopoYNDdco:132(11.5%), video-zp8ed5vPKfAJ2fKWh:129(11.3%), video-kBvcuDMtYv2Z4kmXi:111(9.7%), video-M3RnGhMTucGPeqziZ:88(7.7%), video-nMfT5vK8MfEEjQ44W:80(7.0%), video-YQpCvGJxowy9uhkCw:42(3.7%), video-AP7PvpujjZZGLnsJt:39(3.4%), video-k5bTJAiyEgHismN7Y:36(3.1%), video-mKfYgxHA8ZZmXvw56:36(3.1%), video-qymmXK6iWMStjBiLf:25(2.2%), video-u4wQrdwdNJzdq7pXY:18(1.6%), video-CcyAxT5682LqWZtBv:15(1.3%), video-KBSpgyBNLpCNTsqtG:15(1.3%), video-WcRvuoSJHRxDoTmaT:15(1.3%), video-zNdAaaFeDJs27cYb7:9(0.8%)]
[11:24:15]   Slice normal_dr_bottom50  :  572 frames across 17/17 videos [video-JhYLiFCieHQHaY8o7:119(20.8%), video-kBvcuDMtYv2Z4kmXi:76(13.3%), video-Qk8msXvMopoYNDdco:74(12.9%), video-nMfT5vK8MfEEjQ44W:61(10.7%), video-zp8ed5vPKfAJ2fKWh:55(9.6%), video-57kWWRyeqqHs3Byei:33(5.8%), video-k5bTJAiyEgHismN7Y:29(5.1%), video-mKfYgxHA8ZZmXvw56:27(4.7%), video-u4wQrdwdNJzdq7pXY:18(3.1%), video-qymmXK6iWMStjBiLf:16(2.8%), video-CcyAxT5682LqWZtBv:15(2.6%), video-KBSpgyBNLpCNTsqtG:15(2.6%), video-YQpCvGJxowy9uhkCw:11(1.9%), video-zNdAaaFeDJs27cYb7:8(1.4%), video-WcRvuoSJHRxDoTmaT:7(1.2%), video-AP7PvpujjZZGLnsJt:6(1.1%), video-M3RnGhMTucGPeqziZ:2(0.3%)]
[11:24:15]   Slice high_dr_top20       :  229 frames across 13/17 videos [video-57kWWRyeqqHs3Byei:68(29.7%), video-JhYLiFCieHQHaY8o7:48(21.0%), video-zp8ed5vPKfAJ2fKWh:40(17.5%), video-Qk8msXvMopoYNDdco:24(10.5%), video-AP7PvpujjZZGLnsJt:14(6.1%), video-kBvcuDMtYv2Z4kmXi:9(3.9%), video-mKfYgxHA8ZZmXvw56:6(2.6%), video-nMfT5vK8MfEEjQ44W:6(2.6%), video-YQpCvGJxowy9uhkCw:5(2.2%), video-WcRvuoSJHRxDoTmaT:3(1.3%), video-M3RnGhMTucGPeqziZ:2(0.9%), video-k5bTJAiyEgHismN7Y:2(0.9%), video-qymmXK6iWMStjBiLf:2(0.9%)]
[11:24:15]   Slice high_dr_top10       :  115 frames across 11/17 videos [video-JhYLiFCieHQHaY8o7:46(40.0%), video-zp8ed5vPKfAJ2fKWh:28(24.4%), video-57kWWRyeqqHs3Byei:24(20.9%), video-mKfYgxHA8ZZmXvw56:5(4.3%), video-Qk8msXvMopoYNDdco:3(2.6%), video-AP7PvpujjZZGLnsJt:2(1.7%), video-k5bTJAiyEgHismN7Y:2(1.7%), video-qymmXK6iWMStjBiLf:2(1.7%), video-M3RnGhMTucGPeqziZ:1(0.9%), video-WcRvuoSJHRxDoTmaT:1(0.9%), video-kBvcuDMtYv2Z4kmXi:1(0.9%)]
[11:24:15]   Slice robust_hdr_top20    :  229 frames across 6/17 videos [video-M3RnGhMTucGPeqziZ:87(38.0%), video-zp8ed5vPKfAJ2fKWh:72(31.4%), video-YQpCvGJxowy9uhkCw:39(17.0%), video-nMfT5vK8MfEEjQ44W:17(7.4%), video-57kWWRyeqqHs3Byei:10(4.4%), video-AP7PvpujjZZGLnsJt:4(1.8%)]
[11:24:15]   Slice hotspot_top20       :  229 frames across 12/17 videos [video-JhYLiFCieHQHaY8o7:81(35.4%), video-kBvcuDMtYv2Z4kmXi:46(20.1%), video-Qk8msXvMopoYNDdco:31(13.5%), video-mKfYgxHA8ZZmXvw56:24(10.5%), video-57kWWRyeqqHs3Byei:22(9.6%), video-k5bTJAiyEgHismN7Y:12(5.2%), video-KBSpgyBNLpCNTsqtG:3(1.3%), video-WcRvuoSJHRxDoTmaT:3(1.3%), video-qymmXK6iWMStjBiLf:3(1.3%), video-AP7PvpujjZZGLnsJt:2(0.9%), video-CcyAxT5682LqWZtBv:1(0.4%), video-zNdAaaFeDJs27cYb7:1(0.4%)]
[11:24:15]   Slice hotspot_top10       :  115 frames across 8/17 videos [video-JhYLiFCieHQHaY8o7:62(53.9%), video-mKfYgxHA8ZZmXvw56:17(14.8%), video-kBvcuDMtYv2Z4kmXi:16(13.9%), video-Qk8msXvMopoYNDdco:11(9.6%), video-k5bTJAiyEgHismN7Y:6(5.2%), video-KBSpgyBNLpCNTsqtG:1(0.9%), video-WcRvuoSJHRxDoTmaT:1(0.9%), video-qymmXK6iWMStjBiLf:1(0.9%)]
[11:24:28] [1/12] 8bit_jpg_1_best  | ckpt=baselines_1_official_50ep/8bit_jpg_best.pt | sha256=f5232c963a99a919ebacb920179b306f64326359f07974f582541b6c75cf0e25
[11:24:28] [1/12] 8bit_jpg_1_best  | Running GPU inference (8bit_jpg_best.pt, sha256=f5232c963a99)...
[11:27:46] [1/12] 8bit_jpg_1_best  | SAVED 8bit_jpg_1_best.pt (sha256=f5232c963a99) | 5.8 FPS (197.8s)
[11:28:02] [2/12] 8bit_jpg_1_molrp | ckpt=baselines_1_official_50ep/8bit_jpg_best_molrp.pt | sha256=b287019f367dc5f7a520025a26b498f54279e180670701f5d19c37744f8355f8
[11:28:02] [2/12] 8bit_jpg_1_molrp | Running GPU inference (8bit_jpg_best_molrp.pt, sha256=b287019f367d)...
[11:31:11] [2/12] 8bit_jpg_1_molrp | SAVED 8bit_jpg_1_molrp.pt (sha256=b287019f367d) | 6.1 FPS (189.5s)
[11:31:26] [3/12] 8bit_jpg_1_ep50  | ckpt=baselines_1_official_50ep/8bit_jpg_last.pt | sha256=26d7849ea6c6e475dee1eb1e47510eadb889cc8da7e12fc74fe242aba67ac6a6
[11:31:26] [3/12] 8bit_jpg_1_ep50  | Running GPU inference (8bit_jpg_last.pt, sha256=26d7849ea6c6)...
[11:34:37] [3/12] 8bit_jpg_1_ep50  | SAVED 8bit_jpg_1_ep50.pt (sha256=26d7849ea6c6) | 6.1 FPS (190.6s)
[11:34:49] [4/12] 8bit_minmax_1_best | ckpt=baselines_1_official_50ep/8bit_minmax_best.pt | sha256=374dca377ff7c82932aeec10f2313e0e017494a3fef2f11a7212622cc3d70185
[11:34:49] [4/12] 8bit_minmax_1_best | Running GPU inference (8bit_minmax_best.pt, sha256=374dca377ff7)...
[11:38:06] [4/12] 8bit_minmax_1_best | SAVED 8bit_minmax_1_best.pt (sha256=374dca377ff7) | 5.9 FPS (196.8s)
[11:38:20] [5/12] 8bit_minmax_1_molrp | ckpt=baselines_1_official_50ep/8bit_minmax_best_molrp.pt | sha256=48fb6676dbc511bb2cd40152f40efb4a9ed96975398860929b8ebd64583f9147
[11:38:20] [5/12] 8bit_minmax_1_molrp | Running GPU inference (8bit_minmax_best_molrp.pt, sha256=48fb6676dbc5)...
[11:41:39] [5/12] 8bit_minmax_1_molrp | SAVED 8bit_minmax_1_molrp.pt (sha256=48fb6676dbc5) | 5.8 FPS (198.2s)
[11:41:53] [6/12] 8bit_minmax_1_ep50 | ckpt=baselines_1_official_50ep/8bit_minmax_last.pt | sha256=cd4dbc83128f5db9c156ced6a863567efba44d43e45c8f68cb5e4de64170bac6
[11:41:53] [6/12] 8bit_minmax_1_ep50 | Running GPU inference (8bit_minmax_last.pt, sha256=cd4dbc83128f)...
[11:45:11] [6/12] 8bit_minmax_1_ep50 | SAVED 8bit_minmax_1_ep50.pt (sha256=cd4dbc83128f) | 5.8 FPS (197.4s)
[11:45:11] [7/12] v6_1_best        | ckpt=run_v6_1_official_50ep/hdr_irnet_best.pt | sha256=b7ae69a22392bd6034503c2d67aaecadbd90249ecf70a7313dd34970f01510b9
[11:45:11] [7/12] v6_1_best        | Running GPU inference (hdr_irnet_best.pt, sha256=b7ae69a22392)...
[11:48:27] [7/12] v6_1_best        | SAVED v6_1_best.pt (sha256=b7ae69a22392) | 5.9 FPS (195.4s)
[11:48:27] [8/12] v6_1_molrp       | ckpt=run_v6_1_official_50ep/hdr_irnet_best_molrp.pt | sha256=9a0b220bb6e6f88bf1600188b1e62b66b1a7ce8315fca19d002878ac28467839
[11:48:27] [8/12] v6_1_molrp       | Running GPU inference (hdr_irnet_best_molrp.pt, sha256=9a0b220bb6e6)...
[11:51:43] [8/12] v6_1_molrp       | SAVED v6_1_molrp.pt (sha256=9a0b220bb6e6) | 5.9 FPS (195.6s)
[11:51:43] [9/12] v6_1_ep50        | ckpt=run_v6_1_official_50ep/hdr_irnet_last.pt | sha256=28329feafee6dbf45d1018ca9180c35d30749b5b24db2f27444c7c0bdb778bed
[11:51:43] [9/12] v6_1_ep50        | Running GPU inference (hdr_irnet_last.pt, sha256=28329feafee6)...
[11:54:59] [9/12] v6_1_ep50        | SAVED v6_1_ep50.pt (sha256=28329feafee6) | 5.9 FPS (196.0s)
[11:55:11] [10/12] v5_2_2_1_best    | ckpt=run_v5_2_2_1_clean_50ep/hdr_irnet_best.pt | sha256=bf7c9ebd8b463c157baa0f0d51c331e1132b65facc77d1b1c2ccc8123a395647
[11:55:11] [10/12] v5_2_2_1_best    | Running GPU inference (hdr_irnet_best.pt, sha256=bf7c9ebd8b46)...
[11:58:40] [10/12] v5_2_2_1_best    | SAVED v5_2_2_1_best.pt (sha256=bf7c9ebd8b46) | 5.5 FPS (209.4s)
[11:58:53] [11/12] v5_2_2_1_molrp   | ckpt=run_v5_2_2_1_clean_50ep/hdr_irnet_best_molrp.pt | sha256=b89021fbdc4e0fe7e9cce3424e9b8a6041f1ac38949fc053427446ef79f363dd
[11:58:53] [11/12] v5_2_2_1_molrp   | Running GPU inference (hdr_irnet_best_molrp.pt, sha256=b89021fbdc4e)...
[12:02:18] [11/12] v5_2_2_1_molrp   | SAVED v5_2_2_1_molrp.pt (sha256=b89021fbdc4e) | 5.6 FPS (205.9s)
[12:02:31] [12/12] v5_2_2_1_ep50    | ckpt=run_v5_2_2_1_clean_50ep/hdr_irnet_last.pt | sha256=79264f0d6bcf31ff20656894122a1f8525446e403d5e8538ce56d03efce5edd8
[12:02:31] [12/12] v5_2_2_1_ep50    | Running GPU inference (hdr_irnet_last.pt, sha256=79264f0d6bcf)...
[12:06:00] [12/12] v5_2_2_1_ep50    | SAVED v5_2_2_1_ep50.pt (sha256=79264f0d6bcf) | 5.5 FPS (209.0s)
[12:06:00] === STAGE B: Computing Literature Metrics (COCO, LRP, TIDE, LAMR, Bootstrap) ===
[12:11:41]   Scored slice all_val              (1144 frames) in 340.7s
[12:14:13]   Scored slice normal_dr_bottom50   ( 572 frames) in 152.2s
[12:15:27]   Scored slice high_dr_top20        ( 229 frames) in 74.2s
[12:16:08]   Scored slice high_dr_top10        ( 115 frames) in 40.5s
[12:17:00]   Scored slice robust_hdr_top20     ( 229 frames) in 52.3s
[12:18:20]   Scored slice hotspot_top20        ( 229 frames) in 80.0s
[12:18:59]   Scored slice hotspot_top10        ( 115 frames) in 39.4s
[12:55:50] Per-video breakdown & LOVO/sign-flip done (17 videos, 204 rows in 2210.9s)
[12:55:50]   [Video v6_1_best_vs_8bit_jpg_1_best] mAP50 wins=8/17 (Δ=-0.580, sign-flip p=0.63684) | uLRP@0.50 wins=9/17 (Δ=-0.602, sign-flip p=0.79208)
[12:55:50]   [Video v6_1_best_vs_8bit_minmax_1_best] mAP50 wins=7/17 (Δ=-0.878, sign-flip p=0.61044) | uLRP@0.50 wins=12/17 (Δ=+0.733, sign-flip p=0.2159)
[12:55:50]   [Video v6_1_best_vs_v5_2_2_1_best] mAP50 wins=8/17 (Δ=-0.770, sign-flip p=0.6835) | uLRP@0.50 wins=11/17 (Δ=-0.034, sign-flip p=0.98807)
[12:55:50]   [Video v6_1_molrp_vs_8bit_jpg_1_molrp] mAP50 wins=13/17 (Δ=+0.889, sign-flip p=0.72046) | uLRP@0.50 wins=2/17 (Δ=-1.305, sign-flip p=0.0163)
[12:55:50]   [Video v6_1_molrp_vs_8bit_minmax_1_molrp] mAP50 wins=8/17 (Δ=+0.781, sign-flip p=0.6734) | uLRP@0.50 wins=7/17 (Δ=-1.129, sign-flip p=0.11842)
[12:55:50]   [Video v6_1_molrp_vs_v5_2_2_1_molrp] mAP50 wins=8/17 (Δ=+0.966, sign-flip p=0.5218) | uLRP@0.50 wins=2/17 (Δ=-1.790, sign-flip p=0.00015)
[12:55:50]   [Video v6_1_ep50_vs_8bit_jpg_1_ep50] mAP50 wins=11/17 (Δ=-0.408, sign-flip p=0.89758) | uLRP@0.50 wins=12/17 (Δ=+0.426, sign-flip p=0.14345)
[12:55:50]   [Video v6_1_ep50_vs_8bit_minmax_1_ep50] mAP50 wins=10/17 (Δ=+0.107, sign-flip p=0.96001) | uLRP@0.50 wins=13/17 (Δ=+0.729, sign-flip p=0.08624)
[12:55:50]   [Video v6_1_ep50_vs_v5_2_2_1_ep50] mAP50 wins=10/17 (Δ=+1.450, sign-flip p=0.34628) | uLRP@0.50 wins=4/17 (Δ=-1.088, sign-flip p=0.09145)
[12:55:50]   [Video v5_2_2_1_best_vs_8bit_jpg_1_best] mAP50 wins=8/17 (Δ=+0.191, sign-flip p=0.88608) | uLRP@0.50 wins=5/17 (Δ=-0.567, sign-flip p=0.38496)
[12:55:50]   [Video v5_2_2_1_best_vs_8bit_minmax_1_best] mAP50 wins=10/17 (Δ=-0.108, sign-flip p=0.91228) | uLRP@0.50 wins=9/17 (Δ=+0.768, sign-flip p=0.18591)
[12:55:50]   [Video v5_2_2_1_molrp_vs_8bit_jpg_1_molrp] mAP50 wins=11/17 (Δ=-0.076, sign-flip p=0.96216) | uLRP@0.50 wins=7/17 (Δ=+0.485, sign-flip p=0.47176)
[12:55:50]   [Video v5_2_2_1_molrp_vs_8bit_minmax_1_molrp] mAP50 wins=9/17 (Δ=-0.185, sign-flip p=0.92081) | uLRP@0.50 wins=10/17 (Δ=+0.661, sign-flip p=0.27873)
[12:55:50]   [Video v5_2_2_1_ep50_vs_8bit_jpg_1_ep50] mAP50 wins=6/17 (Δ=-1.859, sign-flip p=0.18135) | uLRP@0.50 wins=14/17 (Δ=+1.514, sign-flip p=0.00656)
[12:55:50]   [Video v5_2_2_1_ep50_vs_8bit_minmax_1_ep50] mAP50 wins=4/17 (Δ=-1.343, sign-flip p=0.47371) | uLRP@0.50 wins=14/17 (Δ=+1.817, sign-flip p=0.00549)
[12:56:29] Paired Bootstrap done (15 pairs x 4 slices, B=1000, primary_unit=sequence + time_block@125f)
[12:56:29] Saved JSON, CSV, and Markdown summary.
[12:56:35] Saved fig1..fig5 in C:\Users\cavit\TermalHDR\results\official_literature_eval_val
[12:56:35] === ALL DONE in 3035.3s (Stage B) ===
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
