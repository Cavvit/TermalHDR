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
