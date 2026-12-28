# TermalHDR — Final Literatür Değerlendirme Raporu (`Test`: 2,151 Kare, 6 Video)

- **Üretim Tarihi:** `2026-12-26 22:07:48`
- **Bölünme ve Bütünlük:** `test` (`2,151` ortak kare, `256` boş GT karesi dahil `skip_empty=False`, `6` ayrık video sekansı)
- **Değerlendirilen Model Sayısı:** `8` (`8bit_jpg_1_ep50, 8bit_minmax_1_ep50, v5_2_2_1_ep50, v6_1_ep50, 8bit_jpg_1_molrp, 8bit_minmax_1_molrp, v5_2_2_1_molrp, v6_1_molrp`)
- **Metrik Tanımları:** 101-noktalı COCO-stili AP (maskeli GT eşleştirmeli, score>=0.05), LRP (Oksuz et al., ECCV 2018 / TPAMI 2022), TIDE-benzeri (FP-Suppression ΔAP), FLIR-uyarlı MR⁻² (`[10⁻², 10⁰]` FPPI, ignore/reasonable alt kümesiz, 0 GT → N/A), Video-Kümeli & Zaman-Bloklu Eşleştirilmiş Bootstrap (%95 CI) + Eşleştirilmiş Küme Permütasyon `p`-değeri.

## 1. Ana Karşılaştırma Tablosu — `all_test` (2,151 Kare, 6 Video, 8 Eğitim / 5 Aktif Test Sınıfı)

| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) | AP_S |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8bit_jpg_1_ep50** | 38.40 | 23.98 | 22.30 | 26.23 | 45.76 | 21.59% | 3,490 | 1,959 | 38.46 |
| **8bit_minmax_1_ep50** | 39.93 | 24.80 | 22.88 | 26.82 | 48.04 | 22.21% | 3,673 | 2,221 | 39.81 |
| **v5_2_2_1_ep50** | 40.87 | 25.83 | 24.07 | 27.31 | 44.52 | 23.76% | 4,128 | 2,308 | 39.74 |
| **v6_1_ep50** | 38.84 | 25.07 | 23.02 | 27.78 | 45.92 | 23.78% | 3,633 | 2,131 | 39.69 |
| **8bit_jpg_1_molrp** | 38.95 | 24.27 | 22.13 | 26.02 | 45.46 | 21.16% | 3,711 | 2,141 | 38.89 |
| **8bit_minmax_1_molrp** | 42.35 | 25.84 | 23.07 | 25.81 | 45.77 | 22.19% | 5,142 | 3,281 | 41.95 |
| **v5_2_2_1_molrp** | 42.92 | 26.91 | 24.19 | 26.11 | 41.68 | 23.46% | 5,984 | 3,681 | 42.04 |
| **v6_1_molrp** | 41.83 | 26.24 | 23.20 | 25.91 | 42.42 | 22.66% | 5,675 | 3,264 | 39.84 |

## 2. Yüksek Dinamik Aralık — `robust_hdr_top20` (443 Kare, 8 Eğitim / 5 Aktif Test Sınıfı)

| Model | mAP@0.5 | mAP@0.5:0.95 | moLRP-Score (↑) | μLRP@0.50 (↑) | VRU μLRP (↑) | person MR⁻² (↓) | FP@0.50 (↓) | BG@0.50 (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8bit_jpg_1_ep50** | 38.47 | 22.52 | 20.38 | 18.46 | 39.15 | 17.66% | 1,438 | 938 |
| **8bit_minmax_1_ep50** | 41.28 | 25.34 | 21.98 | 19.59 | 46.41 | 8.68% | 1,432 | 993 |
| **v5_2_2_1_ep50** | 40.91 | 24.80 | 23.51 | 20.84 | 30.50 | 19.84% | 1,511 | 1,029 |
| **v6_1_ep50** | 34.13 | 21.76 | 19.84 | 18.72 | 37.24 | 21.91% | 1,548 | 1,086 |
| **8bit_jpg_1_molrp** | 38.17 | 22.37 | 19.95 | 17.84 | 38.85 | 16.91% | 1,510 | 986 |
| **8bit_minmax_1_molrp** | 41.09 | 25.01 | 21.98 | 16.87 | 37.71 | 12.32% | 2,157 | 1,572 |
| **v5_2_2_1_molrp** | 42.22 | 25.86 | 23.19 | 19.71 | 28.46 | 17.83% | 2,057 | 1,509 |
| **v6_1_molrp** | 37.51 | 23.36 | 20.78 | 16.55 | 32.42 | 19.61% | 2,244 | 1,574 |

## 3. DR Dilimlerinin Video Sekansı Dağılımı

| Dilim | Toplam Kare | Video Sayısı | Video Kırılımı (`video_id: kare (%)`) |
| :--- | ---: | :---: | :--- |
| `all_test` | 2,151 | 6/6 | `video-ePoikf5LyTTfqchga`: 540 (25.1%), `video-SCiKdG3MqZfiE292B`: 428 (19.9%), `video-5RSrbWYu9eokv5bvR`: 411 (19.1%), `video-4FRnNpmSmwktFJKjg`: 338 (15.7%), `video-6tLtjdkv5K5BuhB37`: 226 (10.5%), `video-vbrSzr4vFTm5QwuGH`: 208 (9.7%) |
| `robust_hdr_top20` | 443 | 3/6 | `video-ePoikf5LyTTfqchga`: 299 (67.5%), `video-4FRnNpmSmwktFJKjg`: 81 (18.3%), `video-SCiKdG3MqZfiE292B`: 63 (14.2%) |
| `high_dr_top20` | 431 | 2/6 | `video-ePoikf5LyTTfqchga`: 420 (97.5%), `video-SCiKdG3MqZfiE292B`: 11 (2.5%) |
| `hotspot_top10` | 216 | 2/6 | `video-ePoikf5LyTTfqchga`: 160 (74.1%), `video-SCiKdG3MqZfiE292B`: 56 (25.9%) |

## 4. Video-Düzeyi Exact Sign-Flip & Leave-One-Video-Out (`n = 6` Video)

| Karşılaştırma | Metrik | Önde Video (`K/V`) | Ort. Video Farkı | Exact Sign-Flip `p` | LOVO `[min, max]` Fark | En Kritik Video |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50` | **6/6** (tie=0) | +12.669 | 0.03125 | [+1.849, +4.073] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50_95` | **4/6** (tie=0) | +8.206 | 0.31250 | [+1.381, +2.310] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `moLRP_Score` | **4/6** (tie=0) | +5.730 | 0.34375 | [+0.458, +1.545] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `uLRP_Score_050` | **4/6** (tie=0) | +8.457 | 0.40625 | [-1.057, +1.507] (2/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50` | **4/6** (tie=0) | +1.244 | 0.34375 | [-1.163, +0.741] (2/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50_95` | **3/6** (tie=0) | +0.564 | 0.65625 | [-0.048, +0.846] (5/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `moLRP_Score` | **4/6** (tie=0) | +0.142 | 0.65625 | [-0.220, +0.993] (4/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `uLRP_Score_050` | **3/6** (tie=0) | +5.464 | 0.25000 | [-0.295, +0.595] (4/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `mAP50` | **1/6** (tie=0) | -1.232 | 0.34375 | [-4.706, +2.664] (1/6) | `video-SCiKdG3MqZfiE292B` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `mAP50_95` | **2/6** (tie=0) | -2.686 | 0.21875 | [-3.509, +0.963] (1/6) | `video-SCiKdG3MqZfiE292B` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `moLRP_Score` | **2/6** (tie=0) | -3.512 | 0.18750 | [-3.883, +0.972] (1/6) | `video-SCiKdG3MqZfiE292B` |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `uLRP_Score_050` | **4/6** (tie=0) | +7.026 | 0.21875 | [-2.584, +1.971] (1/6) | `video-SCiKdG3MqZfiE292B` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50` | **4/6** (tie=0) | +12.145 | 0.40625 | [-0.452, +3.547] (4/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50_95` | **3/6** (tie=0) | +9.718 | 0.46875 | [+0.426, +2.880] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `moLRP_Score` | **4/6** (tie=0) | +8.537 | 0.40625 | [+0.064, +2.466] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `uLRP_Score_050` | **3/6** (tie=0) | +9.493 | 0.25000 | [+0.481, +4.248] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50` | **3/6** (tie=0) | +0.324 | 0.93750 | [-1.643, +0.718] (2/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50_95` | **4/6** (tie=0) | +2.852 | 0.37500 | [-0.259, +1.560] (4/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `moLRP_Score` | **4/6** (tie=0) | +2.689 | 0.25000 | [-0.229, +2.206] (3/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `uLRP_Score_050` | **4/6** (tie=0) | +6.748 | 0.12500 | [+0.352, +2.798] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `mAP50` | **2/6** (tie=0) | -1.272 | 0.40625 | [-2.970, +0.358] (1/6) | `video-SCiKdG3MqZfiE292B` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `mAP50_95` | **3/6** (tie=0) | -0.242 | 0.75000 | [-1.304, +0.390] (1/6) | `video-SCiKdG3MqZfiE292B` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `moLRP_Score` | **5/6** (tie=0) | +0.275 | 0.78125 | [-1.952, +0.617] (1/6) | `video-SCiKdG3MqZfiE292B` |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `uLRP_Score_050` | **5/6** (tie=0) | +4.918 | 0.12500 | [+0.018, +1.715] (6/6) | `video-6tLtjdkv5K5BuhB37` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50` | **5/6** (tie=0) | +13.901 | 0.09375 | [+0.224, +8.779] (6/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `mAP50_95` | **3/6** (tie=0) | +10.891 | 0.25000 | [+1.075, +5.499] (6/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `moLRP_Score` | **3/6** (tie=0) | +9.242 | 0.34375 | [+0.151, +5.113] (6/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `uLRP_Score_050` | **3/6** (tie=0) | +1.431 | 0.59375 | [-0.477, +1.880] (3/6) | `video-4FRnNpmSmwktFJKjg` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50` | **5/6** (tie=0) | +2.476 | 0.21875 | [-2.028, +5.447] (3/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `mAP50_95` | **3/6** (tie=0) | +3.250 | 0.31250 | [-0.117, +3.799] (5/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `moLRP_Score` | **4/6** (tie=0) | +3.654 | 0.21875 | [-0.582, +4.876] (5/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `uLRP_Score_050` | **1/6** (tie=0) | -1.562 | 0.28125 | [-1.376, +3.004] (5/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50` | **4/6** (tie=0) | +13.417 | 0.12500 | [-0.126, +6.517] (5/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `mAP50_95` | **3/6** (tie=0) | +9.960 | 0.37500 | [+0.766, +4.184] (6/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `moLRP_Score` | **3/6** (tie=0) | +8.261 | 0.34375 | [+0.115, +4.418] (6/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `uLRP_Score_050` | **3/6** (tie=0) | +4.575 | 0.43750 | [+0.225, +3.970] (6/6) | `video-4FRnNpmSmwktFJKjg` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50` | **4/6** (tie=0) | +1.597 | 0.43750 | [+0.155, +3.688] (6/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `mAP50_95` | **3/6** (tie=0) | +3.093 | 0.40625 | [+0.433, +2.864] (6/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `moLRP_Score` | **4/6** (tie=0) | +2.414 | 0.21875 | [-0.207, +4.158] (5/6) | `video-ePoikf5LyTTfqchga` |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `uLRP_Score_050` | **4/6** (tie=0) | +1.830 | 0.28125 | [+0.019, +2.520] (6/6) | `video-ePoikf5LyTTfqchga` |

## 5. Tamamlayıcı Video-Kümeli Bootstrap Analizi (`μLRP` ve `Micro-F1`, `B = 10,000`, Birim: `sequence`, `%95 CI`)

| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Bootstrap GA 0'ı Dışlıyor mu? | ΔMicro-F1@0.50 [95% CI] |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `all_test` | `sequence` (`n=6`) | -0.114 [-3.961, +10.801] | 1.0000 | **HAYIR** | -0.188 [-6.440, +13.525] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `sequence` (`n=3`) | -1.291 [-2.368, +29.821] | 1.0000 | **HAYIR** | -4.869 [-9.424, +31.009] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `sequence` (`n=2`) | -2.197 [-2.224, +0.057] | 1.0000 | **HAYIR** | -7.621 [-7.979, -0.987] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `sequence` (`n=2`) | -2.570 [-3.723, -0.224] | 1.0000 | **EVET** | -6.430 [-11.252, -1.680] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `all_test` | `sequence` (`n=6`) | +0.097 [-0.822, +5.396] | 0.8750 | **HAYIR** | -0.397 [-1.859, +7.506] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `sequence` (`n=3`) | -0.311 [-1.574, +17.690] | 0.7500 | **HAYIR** | -1.776 [-3.402, +16.892] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `sequence` (`n=2`) | -0.852 [-0.852, -0.731] | 0.5000 | **EVET** | -2.831 [-2.831, -0.707] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `sequence` (`n=2`) | +0.411 [+0.151, +0.701] | 0.5000 | **EVET** | +0.168 [-0.484, +1.259] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `all_test` | `sequence` (`n=6`) | -0.201 [-3.925, +8.293] | 0.8750 | **HAYIR** | +0.120 [-7.979, +10.811] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `robust_hdr_top20` | `sequence` (`n=3`) | -3.154 [-4.217, +20.958] | 1.0000 | **HAYIR** | -6.523 [-11.805, +22.011] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `high_dr_top20` | `sequence` (`n=2`) | -4.280 [-4.397, -1.453] | 0.5000 | **EVET** | -11.159 [-11.743, -2.730] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `hotspot_top10` | `sequence` (`n=2`) | -2.602 [-4.369, +0.169] | 1.0000 | **HAYIR** | -3.225 [-8.394, +1.714] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `all_test` | `sequence` (`n=6`) | +1.546 [-0.312, +15.888] | 0.4375 | **HAYIR** | +1.366 [-1.207, +15.158] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `sequence` (`n=3`) | +0.262 [-1.272, +31.519] | 1.0000 | **HAYIR** | -1.458 [-3.856, +29.480] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `sequence` (`n=2`) | -0.592 [-3.887, -0.332] | 0.5000 | **EVET** | -2.622 [-11.381, -1.819] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `sequence` (`n=2`) | -1.346 [-2.040, -0.713] | 0.5000 | **EVET** | -3.886 [-5.390, -2.863] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `all_test` | `sequence` (`n=6`) | +0.965 [-0.272, +11.319] | 0.2812 | **HAYIR** | +0.132 [-1.953, +9.751] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `sequence` (`n=3`) | -0.862 [-3.313, +19.042] | 0.7500 | **HAYIR** | -3.691 [-6.050, +13.569] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `sequence` (`n=2`) | -1.036 [-4.779, -0.619] | 0.5000 | **EVET** | -4.225 [-8.561, -3.706] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `sequence` (`n=2`) | -0.888 [-1.269, +0.502] | 0.5000 | **HAYIR** | -2.860 [-2.860, -1.700] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `all_test` | `sequence` (`n=6`) | +0.470 [-1.676, +8.458] | 0.6562 | **HAYIR** | +0.424 [-2.874, +7.732] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `robust_hdr_top20` | `sequence` (`n=3`) | -2.113 [-2.917, +12.073] | 0.7500 | **HAYIR** | -4.179 [-7.070, +10.107] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `high_dr_top20` | `sequence` (`n=2`) | -2.319 [-2.319, -2.134] | 0.5000 | **EVET** | -5.477 [-6.826, -5.328] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `hotspot_top10` | `sequence` (`n=2`) | -3.483 [-4.367, -1.991] | 0.5000 | **EVET** | -4.972 [-8.229, -2.178] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `all_test` | `sequence` (`n=6`) | +0.087 [-2.032, +5.892] | 0.9375 | **HAYIR** | -0.308 [-2.293, +6.998] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `sequence` (`n=3`) | +1.863 [-0.405, +8.862] | 0.2500 | **HAYIR** | +1.654 [-1.299, +8.997] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `sequence` (`n=2`) | +2.083 [+1.510, +2.173] | 0.5000 | **EVET** | +3.538 [+1.743, +3.764] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `sequence` (`n=2`) | +0.032 [-0.393, +0.646] | 1.0000 | **HAYIR** | -3.205 [-3.395, -2.857] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `all_test` | `sequence` (`n=6`) | +0.299 [-2.931, +3.719] | 0.5625 | **HAYIR** | -0.517 [-4.217, +6.834] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `sequence` (`n=3`) | +2.843 [-3.269, +4.967] | 0.7500 | **HAYIR** | +4.748 [-5.120, +10.136] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `sequence` (`n=2`) | +3.428 [+0.717, +3.666] | 1.0000 | **EVET** | +8.328 [+2.023, +8.954] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `sequence` (`n=2`) | +3.013 [-0.018, +5.070] | 1.0000 | **HAYIR** | +3.393 [-2.198, +9.654] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `all_test` | `sequence` (`n=6`) | +1.076 [-0.933, +8.709] | 0.5000 | **HAYIR** | +0.941 [-1.658, +11.193] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `sequence` (`n=3`) | +2.375 [-1.121, +19.446] | 0.5000 | **HAYIR** | +2.721 [-2.434, +19.373] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `sequence` (`n=2`) | +1.727 [-1.753, +1.976] | 1.0000 | **HAYIR** | +2.856 [-4.555, +3.509] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `sequence` (`n=2`) | +2.137 [+1.278, +2.327] | 0.5000 | **EVET** | +1.087 [-0.685, +2.839] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `all_test` | `sequence` (`n=6`) | +0.494 [-0.747, +4.096] | 0.5312 | **HAYIR** | -0.293 [-1.795, +2.962] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `sequence` (`n=3`) | +1.252 [-3.426, +6.969] | 0.7500 | **HAYIR** | +0.488 [-5.537, +4.450] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `sequence` (`n=2`) | +1.283 [-2.645, +1.690] | 1.0000 | **HAYIR** | +1.252 [-1.735, +1.622] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `sequence` (`n=2`) | +2.596 [+0.723, +4.869] | 0.5000 | **EVET** | +2.112 [-0.580, +6.529] |

> **Küçük Küme Uyarı Notu (`n ≤ 3`):** `high_dr_top20` (`n=2`), `hotspot_top10` (`n=2`) ve `robust_hdr_top20` (`n=3`) alt dilimlerinde değerlendirme betiği `Anlamlı?` sütununu yalnızca `%95` bootstrap güven aralığının sıfırı dışlamasına göre otomatik işaretlemiştir. Ancak `n=2` videoda iki yönlü eşleştirilmiş küme tam permütasyon testinin teorik alt sınırı `p ≥ 0.50` olduğundan, `n=2` dilimlerindeki `EVET` etiketleri istatistiksel anlamlılık kanıtı olarak yorumlanmamalıdır.

## 6. Zaman-Bloklu Eşleştirilmiş Bootstrap (`B = 10,000`, Blok Boyutu: `~125` Ardışık Kare)

| Karşılaştırma | Dilim | Küme Birimi | ΔμLRP-Score@0.50 [95% CI] | p-değeri | Bootstrap GA 0'ı Dışlıyor mu? | ΔMicro-F1@0.50 [95% CI] |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `all_test` | `time_block` (`n=18`) | -0.114 [-2.289, +2.623] | 0.9269 | **HAYIR** | -0.188 [-3.732, +3.869] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `time_block` (`n=9`) | -1.291 [-3.399, +3.914] | 0.6328 | **HAYIR** | -4.869 [-10.396, +4.530] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `time_block` (`n=5`) | -2.197 [-3.310, -1.004] | 0.1250 | **EVET** | -7.621 [-12.389, -4.121] |
| `v6_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `time_block` (`n=6`) | -2.570 [-4.126, -0.318] | 0.3125 | **EVET** | -6.430 [-11.782, -1.717] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `all_test` | `time_block` (`n=18`) | +0.097 [-0.912, +1.661] | 0.8847 | **HAYIR** | -0.397 [-2.212, +2.218] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `time_block` (`n=9`) | -0.311 [-1.956, +1.744] | 0.7617 | **HAYIR** | -1.776 [-4.970, +2.187] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `time_block` (`n=5`) | -0.852 [-1.891, +0.509] | 0.3125 | **HAYIR** | -2.831 [-5.628, +0.935] |
| `v6_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `time_block` (`n=6`) | +0.411 [-1.539, +1.377] | 0.8125 | **HAYIR** | +0.168 [-4.258, +2.569] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `all_test` | `time_block` (`n=18`) | -0.201 [-2.457, +1.859] | 0.8445 | **HAYIR** | +0.120 [-4.073, +3.525] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `robust_hdr_top20` | `time_block` (`n=9`) | -3.154 [-4.247, +0.704] | 0.1211 | **HAYIR** | -6.523 [-10.496, +1.034] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `high_dr_top20` | `time_block` (`n=5`) | -4.280 [-4.658, -3.474] | 0.0625 | **EVET** | -11.159 [-12.738, -8.264] |
| `v6_1_molrp_vs_v5_2_2_1_molrp` | `hotspot_top10` | `time_block` (`n=6`) | -2.602 [-4.393, +0.098] | 0.2500 | **HAYIR** | -3.225 [-8.160, +1.531] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `all_test` | `time_block` (`n=18`) | +1.546 [+0.053, +4.952] | 0.0763 | **EVET** | +1.366 [-0.723, +5.651] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `time_block` (`n=9`) | +0.262 [-2.497, +5.738] | 0.8906 | **HAYIR** | -1.458 [-6.491, +6.564] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `time_block` (`n=5`) | -0.592 [-3.627, +1.060] | 0.6250 | **HAYIR** | -2.622 [-11.349, +1.830] |
| `v6_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `time_block` (`n=6`) | -1.346 [-2.993, -0.399] | 0.0312 | **EVET** | -3.886 [-6.953, -2.315] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `all_test` | `time_block` (`n=18`) | +0.965 [-0.114, +3.170] | 0.1265 | **HAYIR** | +0.132 [-1.541, +2.830] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `time_block` (`n=9`) | -0.862 [-2.809, +1.745] | 0.4531 | **HAYIR** | -3.691 [-6.504, +0.152] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `time_block` (`n=5`) | -1.036 [-2.789, +0.265] | 0.1875 | **HAYIR** | -4.225 [-7.923, -1.110] |
| `v6_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `time_block` (`n=6`) | -0.888 [-2.592, +1.173] | 0.3125 | **HAYIR** | -2.860 [-7.795, +0.807] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `all_test` | `time_block` (`n=18`) | +0.470 [-0.954, +2.101] | 0.4837 | **HAYIR** | +0.424 [-1.704, +2.397] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `robust_hdr_top20` | `time_block` (`n=9`) | -2.113 [-3.577, +0.650] | 0.1055 | **HAYIR** | -4.179 [-7.346, +0.689] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `high_dr_top20` | `time_block` (`n=5`) | -2.319 [-3.795, -1.065] | 0.0625 | **EVET** | -5.477 [-9.383, -2.976] |
| `v6_1_ep50_vs_v5_2_2_1_ep50` | `hotspot_top10` | `time_block` (`n=6`) | -3.483 [-5.877, -1.755] | 0.0312 | **EVET** | -4.972 [-9.455, -1.951] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `all_test` | `time_block` (`n=18`) | +0.087 [-1.383, +2.434] | 0.9110 | **HAYIR** | -0.308 [-2.256, +2.838] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `robust_hdr_top20` | `time_block` (`n=9`) | +1.863 [-0.467, +5.017] | 0.2461 | **HAYIR** | +1.654 [-2.906, +7.749] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `high_dr_top20` | `time_block` (`n=5`) | +2.083 [+0.277, +3.369] | 0.2500 | **EVET** | +3.538 [-3.026, +7.522] |
| `v5_2_2_1_molrp_vs_8bit_jpg_1_molrp` | `hotspot_top10` | `time_block` (`n=6`) | +0.032 [-1.042, +0.735] | 0.9688 | **HAYIR** | -3.205 [-6.602, -2.380] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `all_test` | `time_block` (`n=18`) | +0.299 [-1.264, +2.638] | 0.7558 | **HAYIR** | -0.517 [-3.107, +3.725] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `robust_hdr_top20` | `time_block` (`n=9`) | +2.843 [-1.153, +5.214] | 0.1680 | **HAYIR** | +4.748 [-2.342, +9.586] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `high_dr_top20` | `time_block` (`n=5`) | +3.428 [+1.846, +4.779] | 0.1250 | **EVET** | +8.328 [+5.098, +10.188] |
| `v5_2_2_1_molrp_vs_8bit_minmax_1_molrp` | `hotspot_top10` | `time_block` (`n=6`) | +3.013 [-0.123, +5.378] | 0.3125 | **HAYIR** | +3.393 [-2.461, +10.203] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `all_test` | `time_block` (`n=18`) | +1.076 [-0.468, +4.120] | 0.2159 | **HAYIR** | +0.941 [-1.049, +4.956] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `robust_hdr_top20` | `time_block` (`n=9`) | +2.375 [-0.059, +6.123] | 0.1523 | **HAYIR** | +2.721 [-1.022, +7.765] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `high_dr_top20` | `time_block` (`n=5`) | +1.727 [-0.428, +3.123] | 0.2500 | **HAYIR** | +2.856 [-1.966, +4.984] |
| `v5_2_2_1_ep50_vs_8bit_jpg_1_ep50` | `hotspot_top10` | `time_block` (`n=6`) | +2.137 [+1.257, +2.982] | 0.0312 | **EVET** | +1.087 [-0.669, +3.504] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `all_test` | `time_block` (`n=18`) | +0.494 [-0.479, +2.362] | 0.4179 | **HAYIR** | -0.293 [-1.613, +2.027] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `robust_hdr_top20` | `time_block` (`n=9`) | +1.252 [-2.082, +4.253] | 0.5547 | **HAYIR** | +0.488 [-4.414, +5.497] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `high_dr_top20` | `time_block` (`n=5`) | +1.283 [-0.671, +3.935] | 0.4375 | **HAYIR** | +1.252 [-1.548, +6.135] |
| `v5_2_2_1_ep50_vs_8bit_minmax_1_ep50` | `hotspot_top10` | `time_block` (`n=6`) | +2.596 [+0.457, +6.130] | 0.0312 | **EVET** | +2.112 [-1.966, +10.162] |

## 7. Üretilen Dosyalar ve Grafikler
- `final_literature_summary.csv` & `per_video_summary.csv`
- `fig1_lrp_vru_7slices.png`
- `fig2_tide_error_breakdown.png`
- `fig3_vru_fppi_missrate.png`
- `fig4_bootstrap_ci_significance.png`
- `fig5_coco_scale_ap_sml.png`
