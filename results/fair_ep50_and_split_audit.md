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
