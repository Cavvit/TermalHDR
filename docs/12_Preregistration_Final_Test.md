# Ön-Kayıt (Preregistration): `video_thermal_test` Final Değerlendirmesi

> **Durum:** Dondurulmuş (`pre-final-test-v2`) — Bağımsız test kümesi (`video_thermal_test`) bu dosya commit ve tag edilmeden **hiç koşulmamıştır**. Test sonucu görüldükten sonra model, checkpoint, eşik veya birincil analiz kuralı değiştirilemez; zorunlu teknik sapmalar yalnızca ayrı bir `Sapmalar` bölümüne kaydedilir.

## 1. Veri Kümesi ve Bütünlük Kilidi
- **Bölünme:** Resmi FLIR ADAS v2 `video_thermal_test`
- **Boyut:** `3,749` ortak kare (`3,493` dolu + `256` boş GT karesi), `8` ayrık video sekansı, `8` sınıf (`person, bike, car, motor, bus, train, truck, light`)
- **Kilitler (`scripts/eval_literature_final.py`):**
  - `skip_empty = False` (`--skip-empty` test bölünmesinde hata fırlatır)
  - `assert len(expected_ids) == 3749 and len(set(id_to_seq.values())) == 8 and n_empty_frames == 256`
  - `split_manifest_sha256` ve tüm checkpoint SHA256 özetleri `run.log` + `final_literature_results.json` içine yazılır.
  - Final test koşusunda `--force-infer` ve yeni boş `--out-dir` kullanılır.

## 2. Tek Birincil Hipotez (Primary Confirmatory Analysis)
- **Birincil Kıyas:** `v6_1_ep50` − `8bit_jpg_1_ep50` (tam simetrik 50. epoch `last.pt` ağırlıkları)
- **Birincil Metrik:** `mAP@0.5:0.95` (101-noktalı, maskeli GT eşleştirmeli COCO-stili AP, `score >= 0.05`)
- **Belirsizlik ve Hipotez Testi:**
  - `%95 CI`: Eşleştirilmiş video-kümeli bootstrap (`n = 8` video, `B = 2,000`, `seed = 42`, `scripts/bootstrap_map_video.py`)
  - `p`-değeri: Eşleştirilmiş video-kümeli tam permütasyon (`2^8 = 256` olası A/B video takası; en küçük iki yönlü `p = 2/256 = 0.0078`)
- **Karar Kuralı:**
  - `%95 CI` tamamen `0`'ın üzerindeyse → *"v6_1, 8-bit JPG baseline'ına karşı birincil metrikte üstün."*
  - `%95 CI` `0`'ı içeriyorsa → *"Bu 8-videoluk test kümesinde istatistiksel üstünlük gösterilemedi."*
  - `%95 CI` tamamen `0`'ın altındaysa → *"v6_1, 8-bit JPG baseline'ının gerisinde."*
  - Her durumda 8 videonun bireysel kazanım sayısı (`x/8`) ve `n = 8` LOVO aralığı birlikte raporlanır.

## 3. İkincil (Secondary) ve Keşifsel (Exploratory) Hiyerarşi
- **İkincil Kıyaslar (betimsel; çoklu karşılaştırma düzeltmesi uygulanmaz, bağımsız "anlamlı üstünlük" iddiasında kullanılmaz):**
  - `v6_1_ep50 − 8bit_minmax_1_ep50` ve `v6_1_ep50 − v5_2_2_1_ep50`
  - Metrikler (`last.pt` Ep50): `mAP@0.5`, `moLRP-Score`, `uLRP-Score@0.50` (video-kümeli bootstrap `%95 CI` + exact cluster permutation `p`), `Micro-F1@0.50`, `FP@0.50`, `VRU uLRP@0.50`, `person MR⁻²` (`total_gt == 0 → N/A`), `AP_S`.
  - *"8-bit ön işlemeden üstün"* ifadesi yalnızca hem `8bit_jpg_1_ep50` hem `8bit_minmax_1_ep50` kıyasında `%95 CI > 0` ise kullanılır.
  - `best_molrp.pt` (4 model): **yalnızca eşiksiz metrikler** (`mAP@0.5`, `mAP@0.5:0.95`, `moLRP-Score`, `person/VRU MR⁻²`). Sabit eşikli `uLRP@0.50 / FP@0.50` kıyasları farklı epoch kalibrasyonu nedeniyle ana performans tablosuna alınmaz.
  - `best.pt`: Final testte **koşulmaz**.
- **Keşifsel Analizler:**
  - 7 DR dilimi (`robust_hdr_top20`, `high_dr_top20`, `hotspot_top10`, vb.) — her dilimde video dağılımı ve val/test kesim eşikleri yan yana raporlanır; `< 5` videolu dilimlerde `p`-değeri değil betimsel fark ve video kırılımı sunulur.
  - TIDE-benzeri hata ayrıştırması (`BG / LOC / CLS / DUP / MISS`) ve zaman-bloklu bootstrap (`~125` karelik bloklar).

## 4. Dondurulmuş 8 Ağırlık ve SHA256 Kilidi
Test `run.log` içindeki SHA256 değerleri aşağıdaki val provası özetleriyle birebir eşleşmelidir:

| Registry Anahtarı | Checkpoint Yolu | Doğrulanmış SHA256 | Rol |
| :--- | :--- | :--- | :--- |
| `8bit_jpg_1_ep50` | `baselines_1_official_50ep/8bit_jpg_last.pt` | `26d7849ea6c6e475dee1eb1e47510eadb889cc8da7e12fc74fe242aba67ac6a6` | Birincil (Ep50) |
| `8bit_minmax_1_ep50` | `baselines_1_official_50ep/8bit_minmax_last.pt` | `cd4dbc83128f5db9c156ced6a863567efba44d43e45c8f68cb5e4de64170bac6` | Birincil (Ep50) |
| `v5_2_2_1_ep50` | `run_v5_2_2_1_clean_50ep/hdr_irnet_last.pt` | `79264f0d6bcf31ff20656894122a1f8525446e403d5e8538ce56d03efce5edd8` | Birincil (Ep50) |
| `v6_1_ep50` | `run_v6_1_official_50ep/hdr_irnet_last.pt` | `28329feafee6dbf45d1018ca9180c35d30749b5b24db2f27444c7c0bdb778bed` | Birincil (Ep50) |
| `8bit_jpg_1_molrp` | `baselines_1_official_50ep/8bit_jpg_best_molrp.pt` | `b287019f367dc5f7a520025a26b498f54279e180670701f5d19c37744f8355f8` | İkincil (eşiksiz) |
| `8bit_minmax_1_molrp` | `baselines_1_official_50ep/8bit_minmax_best_molrp.pt` | `48fb6676dbc511bb2cd40152f40efb4a9ed96975398860929b8ebd64583f9147` | İkincil (eşiksiz) |
| `v5_2_2_1_molrp` | `run_v5_2_2_1_clean_50ep/hdr_irnet_best_molrp.pt` | `b89021fbdc4e0fe7e9cce3424e9b8a6041f1ac38949fc053427446ef79f363dd` | İkincil (eşiksiz) |
| `v6_1_molrp` | `run_v6_1_official_50ep/hdr_irnet_best_molrp.pt` | `9a0b220bb6e6f88bf1600188b1e62b66b1a7ce8315fca19d002878ac28467839` | İkincil (eşiksiz) |

## 5. Bilinen Sınırlılıklar ve Kapsam Dışı Ablasyon
- **`v6_1_frozen_init` (29 parametresi dondurulmuş ablasyon):** Kalan Colab hesaplama kotası (`38 CU`) 50-epoch A100 eğitimini (`~4.15 sa ≈ 46–50 CU`) karşılamadığı için final test öncesi 5. model eklenmemiştir. Bu ayrım tezde *Kısıtlamalar ve Gelecek Çalışma* bölümünde açıkça belirtilecek; `v6_1` katkısı *"uçtan-uca öğrenme tek başına"* değil *"29 parametreli fizik-tabanlı ön işleme + dedektör bileşimi"* olarak çerçevelenecektir.
- **Tek eğitim tohumu (`seed=42`) ve `n=8` test videosu:** 8 küme ile güven aralıkları dardır/kırılgandır; genellenebilirlik sınırı raporda açıkça belirtilecektir.

## 6. Tekrar Koşum Kuralı
- Colab bağlantısı koparsa aynı tag (`pre-final-test-v2`), aynı ağırlıklar ve Drive'a kaydedilmiş `predictions_cache/*.pt` dosyalarıyla `--stage-a-only` / `--stage-b-only` ayrımı üzerinden devam edilebilir.
- Final test tamamlandığında çıktılar (`results/official_literature_eval_test/`) yeni bir git etiketiyle (`final-test-v1`) dondurulur.
