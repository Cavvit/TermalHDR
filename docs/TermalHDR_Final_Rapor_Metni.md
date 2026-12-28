# TermalHDR — Revize Final Rapor Tam Metni (`.docx` Düz Metin Çıktısı)

> Kaynak: `Yuksek_Dinamik_Aralikli_Termal_Goruntuler_Icin_Ogrenilebilir_On_Katmanli_Nesne_Tespit_Sistemi_TermalHDR.docx` (Final Revizyon)

---

T.C.

ATATÜRK ÜNİVERSİTESİ

MÜHENDİSLİK FAKÜLTESİ

ELEKTRİK-ELEKTRONİK MÜHENDİSLİĞİ BÖLÜMÜ

ELEKTRİK-ELEKTRONİK MÜHENDİSLİĞİ SEÇMELİ TASARIM DERSİ I

YÜKSEK DİNAMİK ARALIKLI (14/16-BİT) TERMAL GÖRÜNTÜLER İÇİN 
ÖĞRENİLEBİLİR ÖN-KATMANLI NESNE TESPİT SİSTEMİ (TermalHDR)

HAZIRLAYAN

Cavit ÖZGEN  200705054

PROJE DANIŞMANI

Doç. Dr. Emin Argun ORAL

OCAK 2027

İÇİNDEKİLER

KISALTMALAR	3

ŞEKİLLER DİZİNİ	4

TABLOLAR DİZİNİ	5

ÖZET	6

GİRİŞ	8

LİTERATÜR ARAŞTIRMASI	12

MATERYAL ve YÖNTEM	15

İŞ PLANI	19

RİSK YÖNETİMİ	21

DEĞİŞİKLİK YÖNETİMİ	22

BULGULAR ve TARTIŞMA	24

SONUÇLAR ve ÖNERİLER	32

PROJENİN SÜRDÜRÜLEBİLİR KALKINMA İLE İLİŞKİSİ	35

PROJENİN ETİK AÇIDAN DEĞERLENDİRİLMESİ	37

PROJENİN HUKUKİ AÇIDAN DEĞERLENDİRİLMESİ	38

PROJENİN SAĞLIK, ÇEVRE ve GÜVENLİK ÜZERİNDEKİ ETKİLERİ	40

KAYNAKÇA	42

KISALTMALAR

ADAS: Gelişmiş Sürücü Destek Sistemleri (Advanced Driver-Assistance Systems)

AGC: Otomatik Kazanç Kontrolü (Automatic Gain Control)

AP / mAP: Ortalama Kesinlik / Ortalama Kesinlikler Ortalaması (Mean Average Precision)

CDF: Birikimli Dağılım Fonksiyonu (Cumulative Distribution Function)

CNN: Evrişimli Sinir Ağı (Convolutional Neural Network)

DR: Dinamik Aralık (Dynamic Range)

FPN: Özellik Piramit Ağı (Feature Pyramid Network)

HDR: Yüksek Dinamik Aralık (High Dynamic Range)

ISP: Görüntü Sinyal İşlemcisi (Image Signal Processor)

İSGK: 6331 Sayılı İş Sağlığı ve Güvenliği Kanunu

LRP: Konumlandırma–Geri Çağırma–Kesinlik Hatası (Localization Recall Precision)

LWIR: Uzun Dalga Kızılötesi (Long-Wave Infrared, 8–14 µm)

SDG / SKA: Birleşmiş Milletler Sürdürülebilir Kalkınma Amaçları

SMK: 6769 Sayılı Sınai Mülkiyet Kanunu

SOTIF: Amaçlanan İşlevin Güvenliği (Safety of the Intended Functionality, ISO 21448)

TSE: Türk Standardları Enstitüsü

VRU: Savunmasız Yol Kullanıcısı (Vulnerable Road User — yaya, bisikletli)

ŞEKİLLER DİZİNİ

Şekil 1. TermalHDR uçtan uca sistem mimarisi ve klasik 8-bit ISP akışı ile karşılaştırması	16

Şekil 2. Öğrenilebilir Termal HDR ön-katman mimarileri: v6.1 ve v5.2.2.1	17

Şekil 3. Simetrik Ep50 modellerinin resmi doğrulama ve bağımsız final test karşılaştırması	26

Şekil 4. Bağımsız final testte 7 dinamik aralık dilimi boyunca moLRP-Score ve μLRP@0.50 profili	28

Şekil 5. Bağımsız final testte TIDE-benzeri hata ayrıştırması ve yaya MR⁻² güvenlik eğrisi	29

Şekil 6. Bağımsız 6 test videosunda bireysel mAP@0.5:0.95 dağılımı ve bootstrap %95 güven aralıkları	30

TABLOLAR DİZİNİ

Tablo 1. TermalHDR Ön-Katman Bileşenlerinin Literatür Kökeni ve Entegrasyonu	13

Tablo 2. Resmi FLIR ADAS v2 Sızıntısız 3-Parçalı Veri Bölünmesi	15

Tablo 3. Adil 4-Model Deney Matrisi ve Temel Eğitim Hiperparametreleri	18

Tablo 4. İş Planı – Zaman Çizelgesi (14 Hafta)	19

Tablo 5. Proje Risk Yönetimi Matrisi ve Alınan Önlemler	21

Tablo 6. Proje Sürecinde Gerçekleştirilen Değişiklik Yönetimi Kayıtları	22

Tablo 7. Resmi Doğrulama Kümesi (Val: 1.144 Kare, 17 Video) Simetrik Ep50 Karşılaştırması	24

Tablo 8. Bağımsız Final Test (Test: 2.151 Gerçek 16-Bit Kare, 6 Video, 5 Aktif Sınıf) Simetrik Ep50 Karşılaştırması	25

Tablo 9. Bağımsız Final Test Eşikten Bağımsız En İyi moLRP (*_best_molrp) İkincil Karşılaştırması	26

Tablo 10. Bağımsız Final Testte Mimari Ödünleşim ve Ön-Kayıtlı İstatistiksel Doğrulama Özeti	31

Tablo 11. TermalHDR Projesinin BM Sürdürülebilir Kalkınma Amaçları (SDG) ile İlişkisi	35

Tablo 12. Turnitin Benzerlik Oranları Beyan Tablosu	37

ÖZET

Uzun dalga kızılötesi (LWIR, 8–14 µm) termal kameralar, tam karanlık, sis, duman ve karşı far parlaması gibi zorlayıcı çevre koşullarında harici aydınlatmaya ihtiyaç duymadan güvenilir algılama sağlamaktadır. Modern soğutmasız LWIR sensörler sahnedeki radyometrik ışınımı 14/16-bit dinamik aralıkta ham veri olarak üretmesine karşın, mevcut derin öğrenme tabanlı nesne tespit ağları 8-bit görüntüler için tasarlanmıştır. Ham termal verinin kapalı-kutu 8-bit kamera ISP/AGC algoritmalarıyla sıkıştırılması, özellikle aşırı sıcak-nokta (hotspot) içeren yüksek dinamik aralıklı (HDR) sahnelerde orta sıcaklık bandındaki yaya, bisikletli ve araç kontrastının bastırılmasına yol açan temel bir bilgi darboğazı oluşturmaktadır.

Bu çalışmada, 14/16-bit ham LWIR verisini nesne tespit kaybından geri yayılan gradyanlarla uçtan uca dönüştüren iki özgün öğrenilebilir HDR ön-katman mimarisi (TermalHDR) tasarlanmıştır: yalnızca 29 öğrenilebilir parametreye ve 6,33 ms ön-katman ileri geçiş süresine sahip fizik-esinli Y-ChromaFast mimarisi (v6.1 / v6_1) ile toplam 28.212 parametreli (27.722 SpatialHDRUNet + 490 ton/S-eğrisi) 8-bantlı öğrenilebilir S-eğrisi ve SpatialHDRUNet birleşimi (v5.2.2.1 / v5_2_2_1). Geliştirilen ön-katmanlar, kapalı-kutu 8-bit JPG ve parametresiz doğrusal min–max tabanlarıyla birlikte sabit Faster R-CNN ResNet-50 FPN v2 omurgası üzerinde, video sızıntısız resmi FLIR ADAS v2 bölünmesinde (9.767 ortak dolu eğitim karesi [10.742 toplam COCO havuzundan], 1.144 doğrulama karesi) özdeş 50-epoch protokolüyle eğitilmiş; 2 adet uint8-kirli test videosunun ayıklanmasıyla doğrulanan 2.151 gerçek 16-bit kare (6 bağımsız video, değerlendirilen 5 aktif sınıf) üzerinde tek seferlik nihai teste tabi tutulmuştur.

Resmi doğrulama kümesinde (1.144 kare, 17 video) 29 parametreli v6_1 modeli toplu havuz metriklerinde öne çıkmıştır (mAP@0.5:0.95 = %36,87; moLRP-Score = 31,43; μLRP@0.50 = 38,90; VRU μLRP'de v5_2_2_1 ile eşit 36,83; 17/17 LOVO pozitif; ancak ağırlıksız video-düzeyi sign-flip testinde fark anlamlı değildir, mAP@0.5:0.95: 9/17, p = 0,9694). Bağımsız gerçek 16-bit test kümesinde (2.151 kare, 6 video) ise birincil hipotez olan v6_1_ep50 − 8bit_jpg_1_ep50 farkı ΔmAP@0.5:0.95 = +1,084 (25,07 vs 23,98; LOVO 6/6 pozitif, bireysel video kazanımı 3/6; %95 GA [-0,308, +10,571]; p = 0,2188) olup istatistiksel olarak kesinleşmemiştir. Aynı testte v5_2_2_1_ep50 en yüksek genel sıralama metriklerini (mAP@0.5 = %40,87; mAP@0.5:0.95 = %25,83; moLRP-Score = 24,07) elde ederken, 0 parametreli doğrusal 8bit_minmax_1_ep50 tabanı genel mAP@0.5'te v6_1'in önünde (%39,93 vs %38,84) ve ekstrem HDR dilimlerinin (robust_hdr_top20 ve high_dr_top20) mAP değerlerinde birinci olmuştur. v6_1_ep50, 8bit_jpg_1_ep50'den 143 fazla (3.633 vs 3.490) ancak v5_2_2_1_ep50'den 495 daha az (3.633 vs 4.128) yanlış pozitif üreterek sabit eşikli μLRP@0.50 metriğinde (27,78 vs 27,31) birinci olmuştur.

Elde edilen bulgular, aşırı sıcak-nokta içeren ekstrem test sahnelerinde parametresiz min–max ve yerel uzamsal kapasiteli v5_2_2_1 mimarisinin sıralama avantajı koruduğunu; yalnızca 29 parametreli fizik-esinli v6_1 ön-işleme katmanının ise çok düşük ek gecikmeyle (6,33 ms ön-katman [GTX 1660 Ti, FP32, B=1]; Faster R-CNN tam sistem çıkarımı Colab GPU'da ~20,1 FPS) ve v5_2_2_1'e göre daha az yanlış alarmla çalıştığını göstermektedir. Bununla birlikte tek tohum, 6 gerçek 16-bit test videosu ve dondurulmuş-başlangıç ablasyonu eksikliği nedeniyle genel 16-bit üstünlüğü iddiası temkinli sınırda tutulmuştur.

Anahtar Kelimeler: Termal nesne tespiti, LWIR, yüksek dinamik aralık (HDR), 14/16-bit ham radyometrik görüntüleme, öğrenilebilir ön-katman, FLIR ADAS v2, Faster R-CNN, LRP.

GİRİŞ

1.1. Problemin Tanımı ve Termal Görüntülemenin Mühendislik Önemi

Otonom sürüş, gelişmiş sürücü destek sistemleri (ADAS), insansız hava aracı (İHA) tabanlı arama-kurtarma, çevre güvenliği ve kritik enerji altyapılarının denetimi gibi modern mühendislik uygulamalarında çevrenin yüksek doğrulukla algılanması hayati bir gereksinimdir. Görünür ışık bandında (RGB, 400–700 nm) çalışan geleneksel kameralar, yüksek uzamsal çözünürlük ve zengin doku bilgisi sunmalarına karşın çalışma performansları doğrudan ortam aydınlatmasına ve atmosferik geçirgenliğe bağlıdır. Gece sürüşü, karşıdan gelen far parlaması, yoğun sis, yağmur, duman veya ani gölge geçişleri gibi zorlayıcı çevre koşullarında görünür bant sensörlerinin algılama güvenilirliği keskin biçimde düşmekte; özellikle yaya ve bisikletli gibi savunmasız yol kullanıcılarının (VRU) geç tespit edilmesi ağır kaza risklerini doğurmaktadır.

Uzun dalga kızılötesi (LWIR, 8–14 µm) spektrumda çalışan pasif termal kameralar, nesnelerin harici bir ışık kaynağına ihtiyaç duymaksızın kendi mutlak sıcaklıkları ve yüzey emisiviteleri doğrultusunda yaydıkları ısıl ışınımı ölçer. Bu fiziksel özellik sayesinde termal görüntüleme sistemleri tam karanlıkta, duman veya ince sis arkasında ve şiddetli karşı ışık altında dahi canlı varlıklar ile ısıl imza taşıyan araç ve ekipmanları tutarlı biçimde ayırt edebilir. Son yıllarda soğutmasız mikrobolometre dizilerinin maliyetlerinin düşmesi ve gömülü yapay zekâ işlemcilerinin yaygınlaşmasıyla birlikte, LWIR termal sensörler yalnızca savunma sanayiinde değil; otomotiv güvenliği, akıllı ulaşım sistemleri, güneş enerjisi santrali denetimi ve endüstriyel iş güvenliği alanlarında da temel algılama bileşenlerinden biri hâline gelmiştir.

1.2. 14/16-Bit Ham Radyometrik Veri ile 8-Bit ISP Sıkıştırma Darboğazı

Modern soğutmasız LWIR termal sensörlerin analog-sayısal çevirici katmanları, sahnedeki radyometrik ışınım farklarını piksel başına 14-bit veya 16-bit derinliğinde (16.384 ile 65.536 arası ayrık sayısal seviye — DN) ham veri olarak üretir. Bu geniş dinamik aralık, aynı sahne içerisinde çok yüksek sıcaklıktaki bir araç egzozu, fren diski veya sıcak asfalt yüzeyi ile görece düşük sıcaklık kontrastına sahip uzak bir yayanın eşzamanlı olarak fiziksel kayıp olmaksızın sayısallaştırılmasına olanak tanır. Buna karşın, güncel derin öğrenme tabanlı nesne tespit mimarilerinin (Faster R-CNN, YOLO ailesi vb.) neredeyse tamamı görünür bant 8-bit (0–255) üç kanallı görüntüler için tasarlanmış ve bu uzayda ön-eğitilmiştir.

Uygulamada 14/16-bit ham termal verinin 8-bit dedektör girdisine dönüştürülmesi çoğunlukla kameranın dahili görüntü sinyal işlemcisi (ISP) ve otomatik kazanç kontrolü (AGC) algoritmalarıyla ya da basit küresel doğrusal ölçekleme (min–max) yöntemleriyle yapılmaktadır. Ancak bu yaklaşımlarda iki temel mühendislik darboğazı ortaya çıkmaktadır. Birincisi, ticari kamera ISP/AGC algoritmaları kapalı-kutu yapıdadır ve insan gözünün sahneyi estetik ve konforlu algılaması hedeflenerek ayarlanmıştır; bu dönüşüm, nesne tespit ağının ayrıştırıcı öznitelik çıkarımı için optimize edilmemiştir. İkincisi, sahnede aşırı sıcak noktaların (hotspot) veya çok geniş sıcaklık dağılımının bulunduğu yüksek dinamik aralıklı (HDR) karelerde, 16.384+ seviyenin doğrusal veya sabit kurallı bir histogram kırpmasıyla 256 seviyeye sıkıştırılması; orta sıcaklık bandındaki yaya, bisikletli ve küçük araçların yalnızca birkaç gri ton içine sıkışmasına, yerel kenar kontrastının kaybolmasına ve doygunluk kaynaklı bilgi kaybına yol açmaktadır.

Literatürde termal nesne tespit başarımını artırmaya yönelik çalışmaların büyük bir bölümü, girdideki bu bilgi kaybını gidermek yerine daha derin ve ağır omurga ağları tasarlamaya veya RGB–Termal çoklu sensör füzyonuna yönelmektedir. Çoklu sensör füzyonu donanım maliyetini, kalibrasyon karmaşıklığını ve güç tüketimini artırırken; ağır omurga ağları gerçek zamanlı gömülü sistemlerde çıkarım gecikmesini büyütmektedir. Oysa problemin kaynağı sensör çıkışından hemen sonraki ham-veri sıkıştırma aşamasında yatmakta ve çözümün bu dar katmanda, doğrudan tespit kaybı tarafından yönlendirilen uçtan uca öğrenilebilir bir ön-işleme modülüyle ele alınması çok daha verimli bir mühendislik yaklaşımı sunmaktadır.

1.3. Projenin Amacı, Önerilen Yaklaşım ve Özgün İnovatif Katkı

Bu projenin temel amacı, 14/16-bit ham LWIR termal görüntülerden kapalı-kutu kamera ISP katmanına bağımlı kalmaksızın doğrudan nesne tespit ağıyla birlikte uçtan uca eğitilebilen, türevlenebilir ve hafif bir Yüksek Dinamik Aralık (HDR) ön-katman sistemi (TermalHDR / HDR-IRNet) tasarlamak, geliştirmek ve bilimsel olarak adil koşullarda doğrulamaktır. Önerilen sistemde, standart Faster R-CNN ResNet-50 FPN v2 nesne tespit omurgasının girişine yerleştirilen öğrenilebilir ön-katman, geri yayılım (backpropagation) sırasında nesne tespit kaybından aldığı gradyanlarla ham radyometrik dağılımı doğrudan dedektörün en yüksek doğrulukla ayırt edebileceği 3-kanallı tensör uzayına dönüştürür.

Proje kapsamında iki farklı karmaşıklık ve mimari felsefeyi temsil eden özgün öğrenilebilir ön-katman geliştirilmiştir. Birinci yaklaşım olan v6.1 LearnableYChromaHDRv61 mimarisi, yalnızca 29 öğrenilebilir parametre ile çalışan ultra-hafif bir fizik-esinli sinyal işleme katmanıdır. Bu katman; vektörize edilmiş yığın histogram ve türevlenebilir birikimli dağılım fonksiyonu (γ-CDF) eşlemesi, dinamik aralık kapılı (DR-Gate) artık karışımı, çok-ölçekli yerel detay güçlendirme ve parlaklık–renklilik (Y-Cr-Cb) ayrıştırması aracılığıyla sıcak nokta kuyruklarını kırpmadan korur ve GTX 1660 Ti sınıfı orta seviye bir GPU üzerinde yalnızca ön-katman olarak kare başına 6,33 ms (medyan 6,31 ms; 157,9 FPS) ileri geçiş süresiyle çalışır (tam sistem çıkarımı Faster R-CNN ile Colab GPU'da ~20,1 FPS). İkinci yaklaşım olan v5.2.2.1 mimarisi ise 8-bantlı öğrenilebilir S-eğrisi ton eşleyici ile 27.722 parametreli hafif bir uzamsal düzeltme ağını (SpatialHDRUNet; toplam 28.212 ön-katman parametresi) birleştirerek bölgesel kontrast ve uzamsal bağlam adaptasyonu sağlar.

Girişimcilik ve ürün/metot inovasyonu perspektifinden bakıldığında, önerilen yaklaşım mevcut pazarda pahalı, üreticiye bağımlı kapalı-kutu ISP yongaları veya yüksek hesaplama maliyetli ağır ön-işleme ağları/omurga büyütme yerine; standart dedektör omurgası önünde ihmal edilebilir ek parametre (29 parametre) ve düşük ön-katman gecikmesiyle (6,33 ms) çalışan, yazılım tabanlı ve daha ekonomik bir algılama ön-katmanı ortaya koymaktadır. Bu yönüyle çalışma, mevcut donanımın bilgi kapasitesini yazılım inovasyonu ile açığa çıkaran özgün bir mühendislik modeli sunmaktadır.

1.4. Projenin Kapsamı, Metodolojik Doğrulama İlkeleri ve Çıktıları

Çalışma, otomotiv ve şehir içi gece/gündüz termal algılama alanında uluslararası referans kabul edilen Teledyne FLIR ADAS v2 veri setinin ham 16-bit TIFF ve eşlenik 8-bit ISP JPG görüntüleri üzerinde yürütülmüştür. Proje geliştirme sürecinde yapılan kapsamlı metodolojik denetimler sonucunda, rastgele kare bölünmesinin ardışık video kareleri arasında veri sızıntısına yol açarak metrikleri yapay biçimde şişirdiği tespit edilmiş; bu nedenle tüm nihai deneyler %0 video sekansı çakışması garanti edilen resmi FLIR ADAS v2 3-parçalı veri bölünmesine taşınmıştır. Bu kapsamda eğitim için 10.742 toplam COCO karesinden kesişim ve dolu kare filtresiyle elde edilen 9.767 ortak kare (133 video), doğrulama için 1.144 kare (17 video) ve eğitim sırasında hiç kullanılmayan bağımsız final testi için ham 3.749 karelik video_thermal_test (8 video) kümesi ele alınmış; test öncesi TIFF başlık denetiminde 2 videonun (1.598 kare) 8-bit (uint8) paketlendiği saptandığından nihai sınama doğrulanmış 2.151 gerçek 16-bit kare (6 video) üzerinde gerçekleştirilmiştir.

Adil ve tekrarlanabilir bilimsel kıyaslama sağlamak amacıyla dört model (8bit_jpg_1, 8bit_minmax_1, v6_1 ve v5_2_2_1) birebir aynı Faster R-CNN ResNet-50 FPN v2 omurgası, aynı hiperparametreler, aynı 50-epoch eğitim takvimi ve aynı model seçim kuralları altında eğitilmiştir. Performans değerlendirmesi yalnızca genel mAP@0.5 değeriyle sınırlandırılmamış; 7 farklı dinamik aralık ve zorluk diliminde (genel, yüksek dinamik aralık, aşırı sıcak nokta vb.) COCO metrikleri, eşikten bağımsız konumlandırma–geri çağırma–kesinlik hatası (moLRP ve uLRP@0.50), TIDE hata ayrıştırması, yaya sınıfı için log-ortalama kaçırma oranı (MR^-2) ve video kümesi düzeyinde eşleştirilmiş bootstrap istatistiksel anlamlılık testleri kapsama alınmıştır. Ayrıca geliştirilen tüm kod tabanı açık kaynak olarak yayımlanmış ve jüri/kullanıcı incelemesi için etkileşimli TermalHDR Live Studio uygulaması oluşturulmuştur.

1.5. Raporun Organizasyonu

Bu rapor, Atatürk Üniversitesi Mühendislik Fakültesi Seçmeli Tasarım I proje rapor şablonuna uygun olarak yapılandırılmıştır. İkinci bölümde termal nesne tespiti, ham 14/16-bit ton eşleme ve FLIR ADAS v2 literatürü özetlenmektedir. Üçüncü bölümde veri seti yapısı, önerilen öğrenilebilir ön-katmanların matematiksel formülasyonu, eğitim protokolü ve değerlendirme metrikleri açıklanmaktadır. Dördüncü, beşinci ve altıncı bölümlerde sırasıyla 14 haftalık iş planı, risk yönetimi ve proje sürecindeki kritik metodolojik değişiklik yönetimi sunulmaktadır. Yedinci ve sekizinci bölümlerde deneysel bulgular, istatistiksel karşılaştırmalar, sonuçlar ve gelecek önerileri ele alınmakta; dokuzuncu ila on ikinci bölümlerde ise projenin sürdürülebilir kalkınma, bilimsel etik (Turnitin beyanı dâhil), hukuki çerçeve ve sağlık–çevre–güvenlik boyutları değerlendirilmektedir.

LİTERATÜR ARAŞTIRMASI

2.1. Termal Kızılötesi Nesne Tespiti ve FLIR ADAS v2 Karşılaştırma Çerçevesi

Derin öğrenme tabanlı nesne tespiti son on yılda iki aşamalı bölge önerisi kullanan mimariler (Faster R-CNN) [2] ile tek aşamalı gerçek zamanlı dedektörler (YOLO ailesi) ekseninde hızla olgunlaşmıştır. Çok ölçekli nesnelerin (özellikle uzak yayaların ve küçük trafik unsurlarının) başarımını artırmak amacıyla Özellik Piramit Ağı (FPN) [3] standart bir omurga bileşeni hâline gelmiş; Li vd. [4] tarafından önerilen modernizasyonlarla geliştirilen Faster R-CNN ResNet-50 FPN v2 mimarisi hem yüksek konumlandırma doğruluğu hem de güçlü transfer öğrenme kararlılığı nedeniyle akademik kıyaslamalarda güvenilir bir referans omurga olarak yerleşmiştir.

Otonom sürüş ve gece algılaması alanında uzun dalga kızılötesi (LWIR) nesne tespitinin standart ölçütlerinden biri Teledyne FLIR ADAS v2 veri setidir [1]. Veri seti, eşzamanlı olarak kaydedilmiş ham 16-bit ön-AGC TIFF kareleri ile kameranın dahili 8-bit ISP çıkışlarını ve 15 sınıflı nesne etiketlerini barındırmaktadır. Literatürdeki çalışmalar incelenirken önemli bir metodolojik ayrım göze çarpmaktadır: FLIR ADAS v1/aligned alt kümesinde yalnızca 3 ana sınıf (yaya, araç, bisiklet) üzerinde raporlanan skorlar ile resmi çok-sınıflı (8 veya 15 sınıf) ve yalnızca termal FLIR ADAS v2 bölünmesi üzerinde elde edilen skorlar; sınıf sayısı, etiket kümesi ve bölme protokolü farklılıkları nedeniyle doğrudan kıyaslanamamaktadır. Ayrıca ardışık sürüş videolarından rastgele kare örneklemesi yapılması durumunda eğitim ve doğrulama kümeleri arasında sahne sızıntısı oluştuğu ve başarım değerlerinin yapay biçimde yükseldiği bilinmektedir; bu nedenle güncel çalışmalarda video sekanslarının kesin biçimde ayrıldığı resmi bölünmeler esas alınmaktadır.

2.2. Klasik Dinamik Aralık Sıkıştırma, Histogram Eşitleme ve Ton-Eşleme Yöntemleri

Ham 14/16-bit kızılötesi görüntülerin 8-bit dinamik aralığa indirgenmesi problemi, derin öğrenme öncesinde de kızılötesi kamera sinyal işleme (ISP/AGC) literatürünün temel konularından biri olmuştur. Standart küresel histogram eşitleme (HE), termal sahnelerde gökyüzü veya yol gibi geniş ve tekdüze arka plan piksellerinin histogramda yüksek tepecikler oluşturması nedeniyle gürültüyü aşırı büyütmekte ve düşük kontrastlı hedefleri bastırmaktadır. Bu sorunu çözmek üzere Zuiderveld [6] tarafından geliştirilen Kontrast Sınırlı Uyarlanabilir Histogram Eşitleme (CLAHE), görüntüyü yerel karolara bölerek histogram tepeciklerini belirli bir eşikle kırpmakta ve çift-doğrusal ara değerleme ile blok sınırlarını yumuşatmaktadır; CLAHE günümüzde tıbbi görüntülemeden hava görüntülerine kadar yaygın biçimde kullanılmaktadır.

Kızılötesi kameraların gerçek zamanlı donanım (FPGA/ISP) uygulamalarında ise Vickers [5] tarafından önerilen Plato Eşitleme (Plateau Equalization) algoritması temel referanslardan biri olmuştur. Plato eşitleme, histogram kutularına bir üst tavan (plato) uygulayarak baskın arka plan piksellerinin tüm dinamik aralığı tüketmesini engeller ve hem histogram eşitleme hem de histogram izdüşümünü tek bir çerçevede genelleştirir. Öte yandan fotoğrafçılık ve bilgisayar grafikleri alanında Reinhard vd. [7] tarafından geliştirilen fotografik ton üretimi (photographic tone reproduction) yaklaşımı, yüksek dinamik aralıklı (HDR) parlaklık değerlerini sigmoidal S-eğrisi benzeri doğrusal olmayan sıkıştırma operatörleriyle koruyarak aşırı parlak bölgelerde detay kaybını önler. Ancak bu klasik yöntemlerin tamamı sabit veya elle ayarlanan sezgisel parametrelere dayanmakta, türevlenebilir olmadıkları için derin nesne tespit ağının kayıp fonksiyonuyla birlikte optimize edilememektedir.

2.3. Ham 14/16-Bit Termal Görüntüler İçin Görev-Odaklı Öğrenilebilir Ton-Eşleme

Son yıllarda (2024–2025) ham radyometrik termal veriyi sabit ISP/AGC kurallarına hapsetmek yerine, alt görev (nesne tespiti, derinlik kestirimi) kaybıyla uçtan uca yönlendirilen öğrenilebilir ton-eşleme yaklaşımları öne çıkmaya başlamıştır. Lee vd. [8] tarafından önerilen Thermal Chameleon Network (TCNet), ham 14-bit radyometrik termal görüntüler için sabit sıcaklık ölçeklemesini terk ederek alt göreve uyarlanan öğrenilebilir bir ton-eşleme modülü geliştirmiş ve FLIR ADAS üzerinde belirgin kazanımlar göstermiştir. Benzer doğrultuda Javidnia [9] tarafından sunulan Görev-Odaklı Sinirsel Otomatik Kazanç Kontrolü (N-AGC), ham 16-bit termal kareleri piksel başına öğrenilen kazanç ve kaydırma haritalarıyla 8-bit dedektör girdisine dönüştüren hafif bir U-Net mimarisi önermiş; iki aşamalı eğitim (ton-eğrisi ön-ısınması ve ardından tespit kaybıyla ince ayar) ile FLIR ADAS üzerinde klasik AGC yaklaşımlarını geride bırakmıştır.

Bu proje (TermalHDR), literatürdeki bu yeni araştırma eksenini iki özgün yönde ileri taşımaktadır. İlk olarak, N-AGC benzeri hafif uzamsal U-Net yaklaşımını (SpatialHDRUNet, 27.722 parametre; toplam 28.212 ön-katman parametresi) 8-bantlı öğrenilebilir S-eğrisi ton eşleyici ile birleştiren v5.2.2.1 mimarisi geliştirilmiştir. İkinci ve daha özgün katkı olarak, derin konvolüsyonel bir ön-ağ yerine klasik kızılötesi fizik ve sinyal işleme ilkelerini tamamen türevlenebilir biçimde birleştiren yalnızca 29 parametreli v6.1 (LearnableYChromaHDRv61) katmanı tasarlanmıştır. Bu tasarım, aşırı uyum (overfitting) riskini minimize ederken 6,33 ms (medyan 6,31 ms) gibi çok düşük bir ön-katman gecikmesi ile gerçek zamanlı gömülü kullanım potansiyeli sunmaktadır.

2.4. TermalHDR Ön-Katman Bileşenlerinin Literatür Kökeni ve Entegrasyonu

Önerilen TermalHDR mimarisindeki her bir ön-katman bileşeni, görüntü işleme ve derin öğrenme literatüründe farklı problemler için kanıtlanmış yapı taşlarının ham 14/16-bit termal nesne tespiti problemine özel olarak uyarlanmasıyla oluşturulmuştur. Tablo 1, kullanılan temel bileşenlerin köken makalelerini, özgün kullanım alanlarını ve projeye entegrasyon biçimlerini özetlemektedir.

Tablo 1. TermalHDR Ön-Katman Bileşenlerinin Literatür Kökeni ve Entegrasyonu

2.5. Nesne Tespiti Değerlendirme Metrikleri ve Metodolojik Güvenilirlik

Nesne tespit sistemlerinin yalnızca MS-COCO standardındaki [12] ortalama kesinlik (mAP@0.5 ve mAP@0.5:0.95) değerleriyle değerlendirilmesi, özellikle güvenlik-kritik sürüş senaryolarında yanlış pozitif yükünü, konumlandırma sıkılığını ve güven eşiği kalibrasyonunu gizleyebilmektedir. Bu kısıtı aşmak için Oksuz vd. [13] tarafından geliştirilen Konumlandırma–Geri Çağırma–Kesinlik (LRP / moLRP) hatası, tek bir birleşik metrik içinde kutu örtüşme kalitesi ile yanlış pozitif ve yanlış negatif oranlarını birlikte ölçmektedir. Ayrıca Bolya vd. [14] tarafından sunulan TIDE hata ayrıştırma çerçevesi, toplam mAP kaybının ne kadarının sınıflandırma, konumlandırma, arka plan karışıklığı veya kaçırılan nesnelerden kaynaklandığını nicel olarak ortaya koyar. Yaya güvenliği odaklı değerlendirmelerde ise Dollár vd. [15] tarafından standartlaştırılan log-ortalama kaçırma oranı (MR^-2), düşük yanlış-alarm rejiminde yaya tespit güvenilirliğini doğrudan ölçmek üzere kullanılmaktadır. Bu projede dört metrik ailesi bir arada kullanılarak ve video kümesi düzeyinde eşleştirilmiş bootstrap uygulanarak literatürle uyumlu, yüksek güvenilirlikli bir değerlendirme protokolü benimsenmiştir.

MATERYAL ve YÖNTEM

3.1. Veri Seti, Sızıntısız 3-Parçalı Bölünme ve Dinamik Aralık Dilimleri

Deneysel çalışmalar, Teledyne FLIR tarafından otomotiv ve gece algılaması için yayımlanan resmi FLIR ADAS v2 veri seti [1] üzerinde yürütülmüştür. Veri setindeki her sahne, soğutmasız LWIR mikrobolometre sensöründen elde edilen 512×640 çözünürlüğünde ham 16-bit ön-AGC TIFF görüntüsü ile aynı karenin kamera dahili ISP'sinden geçmiş 8-bit JPG eşleniğinden oluşmaktadır. Modelleme kapsamında trafik güvenliği ve kentsel algılama açısından temel 8 nesne sınıfı (person, bike, car, motor, bus, truck, light, sign) hedeflenmiş ve eğitilmiştir; ancak bağımsız gerçek 16-bit test kümesinde (2.151 kare, 6 video) bike, motor ve bus sınıflarına ait yer-gerçeği (GT) kutusu bulunmadığından test değerlendirmesi fiilen 5 aktif sınıf (person, car, truck, light, sign; evaluated_classes=5) üzerinden hesaplanmıştır. Bu nedenle testteki savunmasız yol kullanıcıları (VRU) metriği yalnızca person sınıfını temsil etmektedir; ayrıca light ve truck sınıfları tekil videolarda yoğunlaşmıştır.

Ardışık video karelerinin rastgele bölünmesi sonucu oluşan veri sızıntısını tamamen ortadan kaldırmak amacıyla resmi FLIR ADAS v2 üçlü bölünmesi kullanılmış ve eğitim, doğrulama ile test kümeleri arasında video sekansı kesişiminin sıfır olduğu doğrulanmıştır (Tablo 2). Bağımsız test kümesi (video_thermal_test) eğitim ve hiperparametre seçimi sırasında kesinlikle kullanılmamış, yalnızca nihai değerlendirmeye ayrılmıştır. Ayrıca yüksek dinamik aralıklı (HDR) ve sıcak-noktalı sahnelerdeki başarım ayrışmasını ölçmek için tüm değerlendirme kareleri dinamik aralık (P99–P1), üst kuyruk doygunluğu ve yaya yoğunluğuna göre 7 alt dilime ayrılmıştır.

Tablo 2. Resmi FLIR ADAS v2 Sızıntısız 3-Parçalı Veri Bölünmesi

*Eğitim havuzundaki 10.742 toplam COCO karesinden 16-bit TIFF ∩ 8-bit JPG eşleşmesi ve boş-GT filtrelemesi sonrası fiilen 9.767 ortak dolu kare kullanılmıştır. Doğrulama kümesi (1.144 kare) 19 boş-GT karesini içerir. Test öncesi TIFF başlık denetiminde video_thermal_test/analyticsData altındaki 2 videonun (video-ZAtDSNuZZjkZFvMAo: 1.033 kare ve video-t3f7QC8hZr6zYXpEZ: 565 kare; toplam 1.598 kare, %42,6) gerçek 16-bit yerine uint8 (0–255) TIFF olarak paketlendiği saptanmıştır. Bu nedenle 14/16-bit modeller için bağımsız sınama yalnızca --only-high-bit filtresiyle doğrulanan 2.151 gerçek uint16 kare (6 video, 256 boş GT karesi dahil, 5 aktif değerlendirilen sınıf) üzerinde koşulmuştur.

3.2. Uçtan Uca Sistem Mimarisi ve Referans Dedektör Omurgası

Önerilen TermalHDR mimarisinin temel farkı, Şekil 1'de gösterildiği gibi klasik kapalı-kutu 8-bit ISP/AGC adımını devreden çıkararak 14/16-bit ham LWIR tensörünü doğrudan türevlenebilir bir HDR ön-katmanından geçirmesi ve elde edilen 3-kanallı tensörü Faster R-CNN ResNet-50 FPN v2 [2, 3, 4] nesne tespit omurgasına beslemesidir. Tüm modellerde ImageNet ön-eğitimli ResNet-50 omurgası (weights=None, weights_backbone='DEFAULT') kullanılmış; FPN, RPN ve ROI başlık katmanları sıfırdan (COCO ön-eğitimsiz) eğitilmiştir. Eğitim sırasında sınıflandırma, sınırlayıcı kutu regresyonu ve düzenlileştirme kayıplarından hesaplanan gradyanlar yalnızca dedektör ağırlıklarını değil, aynı zamanda HDR ön-katmanının parametrelerini de uçtan uca güncellemektedir. Tüm deneylerde dedektör giriş boyutlandırması min_size=640, max_size=800 ve trainable_backbone_layers=5 olarak sabitlenmiştir.

Şekil 1. TermalHDR uçtan uca sistem mimarisi ve klasik 8-bit ISP akışı ile karşılaştırması.

3.3. Öğrenilebilir Termal HDR Ön-Katman Mimarileri (v6.1 ve v5.2.2.1)

Proje kapsamında iki farklı karmaşıklık düzeyini temsil eden iki öğrenilebilir ön-katman geliştirilmiştir (Şekil 2). Birinci mimari olan v6.1 LearnableYChromaHDRv61, yalnızca 29 öğrenilebilir parametre içeren fizik-esinli bir sinyal işleme modülüdür. Girişteki 16-bit ham kare üzerinde 4×4 adımlı tek-geçişli çeyreklik kestirimi (q_low=0,01, q_high=0,99) ve 128 kutulu vektörize sert-kutulu yığın histogram (scatter_add_) üzerine türevlenebilir γ-CDF ve parçalı-doğrusal ara değerleme (pmf_plateau_max=0,05) uygulanır. Dar dinamik aralıklı temiz sahnelerin bozulmasını önlemek amacıyla dinamik aralık kapılı (DR-Gate, dr_gate_min_scale=0,15) artık karışım (1 − g)·x_lin + g·CDF uygulanır. Ardından yerel detay ve sıcak-nokta kuyruğu sinyalleri hem parlaklık (Y) hem renklilik (Cr, Cb) kanallarına aktarılarak 3-kanallı çıkış oluşturulur. Batched vektörizasyon sayesinde yalnızca ön-katman, GTX 1660 Ti GPU üzerinde tekrarlanabilir CUDA Event ölçümünde (sentetik 14-bit termal dağılım, FP32, B=1, 512×640, 30 ısınma + 100 ölçüm; results/latency_benchmark_gtx1660ti.log) ortalama 6,33 ms ileri geçiş süresine (medyan 6,31 ms; 157,9 FPS; ileri+geri ortalama 19,84 ms) ulaşmaktadır.

İkinci mimari olan v5.2.2.1 ise 8-bantlı öğrenilebilir S-eğrisi (bandpass) ton eşleyiciyi, 128 kutulu plato-tabanlı gamma-CDF normalizasyonu (pmf_plateau_max=0,08) ve 27.722 parametreli derinlik-ayrılabilir hafif uzamsal düzeltme ağı (SpatialHDRUNet; 16 kanal, 2× alt-örnekleme, artık bağlantı) ile birleştirmektedir. SpatialHDRUNet dışındaki sahne-uyarlamalı MLP (352), derinlik-ayrılabilir yerel kontrast (80), 1×1 projeksiyon (33), S-eğrisi (16) ve 9 adet DDE/DR-Gate/artık skaler parametresiyle birlikte toplam ön-katman parametre sayısı 28.212'dir. Bu sayede yalnızca küresel ton dağılımı değil, aynı zamanda yerel komşuluk bağlamı da uçtan uca öğrenilebilmektedir.

Şekil 2. Öğrenilebilir Termal HDR ön-katman mimarileri: v6.1 (29 parametre) ve v5.2.2.1 (28.212 toplam / 27.722 SpatialHDRUNet parametresi).

3.4. Adil Karşılaştırma Protokolü, Eğitim Hiperparametreleri ve Donanım

Ön-katmanın gerçek katkısını herhangi bir hiperparametre veya eğitim süresi yanlılığı olmadan ölçebilmek için dört model (8bit_jpg_1, 8bit_minmax_1, v6_1 ve v5_2_2_1) birebir aynı ImageNet ön-eğitimli Faster R-CNN ResNet-50 FPN v2 omurgası, aynı 50-epoch takvimi, AdamW optimize edicisi (weight_decay=1×10⁻⁴), ilk 2 epoch doğrusal ısınma (warmup) + kosinüs öğrenme oranı azalımı (cosine annealing), aynı yığın boyutu (batch_size=8), aynı veri artırma politikası ve otomatik karma duyarlılık (AMP) ile Google Colab GPU ortamında (NVIDIA L4 ve A100; v6_1 Ep 1–38 L4, Ep 39–50 A100 ile --resume; final test tam-sistem çıkarımı Colab GPU'da 512×640 girdiyle 18,6–20,8 FPS) eğitilmiş ve değerlendirilmiştir (Tablo 3). Yerel NVIDIA GTX 1660 Ti (6 GB VRAM) yalnızca kod doğrulama, tekrarlanabilir ön-katman gecikme ölçümü (sentetik 14-bit termal dağılım, FP32, B=1, 512×640; v6.1: 6,33 ms, v6.0: 11,21 ms, v5.2.2.1: 16,38 ms) ve Live Studio için kullanılmıştır. Tüm modellerde eğitim sırasında eşikten bağımsız en iyi moLRP kontrol noktası (*_best_molrp.pt) ile son epoch ağırlığı (*_last.pt) eşit kurallarla kaydedilmektedir.

Tablo 3. Adil 4-Model Deney Matrisi ve Temel Eğitim Hiperparametreleri

3.5. Değerlendirme Metrikleri ve Video-Bazlı İstatistiksel Doğrulama

Modellerin başarımı dört tamamlayıcı hakemli metrik ailesiyle ölçülmektedir: (i) MS-COCO standardı [12] 101-noktalı COCO-stili mAP@0.5 ve mAP@0.5:0.95 (score≥0,05); (ii) Oksuz vd. [13] tarafından önerilen konumlandırma, geri çağırma ve kesinlik hatasını birleştiren eşikten bağımsız moLRP ile 0,50 güven eşiğindeki μLRP@0.50; (iii) Bolya vd. [14] TIDE-benzeri hata ayrıştırması (sınıflandırma, konumlandırma, arka plan ve kaçırılan nesne payları); ve (iv) yaya güvenliği için Dollár vd. [15] log-ortalama kaçırma oranı (MR^-2, hiç yer-gerçeği kutusu olmayan videolarda tanımsızlık nedeniyle N/A). Ardışık video kareleri arasındaki istatistiksel bağımlılığı hesaba katmak amacıyla %95 güven aralıkları video kümesi düzeyinde eşleştirilmiş bootstrap (--sequence-bootstrap ve birincil mAP@0.5:0.95 için bootstrap_map_video.py), p-değerleri ise eşleştirilmiş küme tam permütasyon testiyle hesaplanmaktadır.

3.6. Yazılım Altyapısı, Doğrulama Testleri ve TermalHDR Live Studio

Tüm veri yükleme, öğrenilebilir HDR katmanları, eğitim ve değerlendirme modülleri Python 3 ve PyTorch tabanlı modüler bir paket (termalhdr) olarak geliştirilmiş ve açık kaynak GitHub deposunda sürüm kontrolüne alınmıştır. Ön-katman gradyan akışı, maskeli GT eşleştirmesi, boş-GT FP sayımı, sıfır-GT MR^-2 koruması, eşik ayrıştırması ve video sızıntısız bölme kuralları otomatik regresyon testleriyle (test_hdr_pipeline.py, pycocotools çapraz doğrulaması dahil 21/21 başarılı) doğrulanmıştır. Final test öncesi kod ve tek birincil hipotez ön-kaydı pre-final-test-v3 etiketiyle, test çıktıları ise final-test-v1 etiketiyle dondurulmuştur. Ayrıca yerel NVIDIA GTX 1660 Ti (6 GB VRAM) üzerinde modellerin canlı karşılaştırılması için web tabanlı TermalHDR Live Studio inceleme arayüzü oluşturulmuştur.

İŞ PLANI

Bu bölümde projenin 2026–2027 Güz Yarıyılı boyunca yürütülen 14 haftalık (28 Eylül 2026 – 3 Ocak 2027) iş planı, iş paketleri ve sorumluluk dağılımı sunulmaktadır. Proje bireysel olarak yürütüldüğünden tüm iş paketlerinde uygulama, doğrulama ve raporlama sorumluluğu iş paketi lideri olarak proje yürütücüsü tarafından üstlenilmiştir.

4.1. İş Planı – Zaman Çizelgesi

İlk üç hafta (28 Eylül – 18 Ekim 2026), bölüm tarafından düzenlenen İş Hukuku, Sınai Mülkiyet, Girişimcilik ve İnovasyon, TSE Standardizasyon, Sürdürülebilir Kalkınma, Araştırma Projesi Yazımı ve Bilimsel Etik seminerleri ile bunlara ait değerlendirme sınavlarının (Quiz 1–6; son sınav 15 Ekim 2026) tamamlanmasına ayrılmıştır. Dördüncü ve beşinci haftalarda danışman öğretim üyesi ile yapılan görüşmeler sonucunda çalışma alanına ve proje konusuna karar verilmiş, ardından derinleştirilmiş literatür araştırması, veri seti temini, danışman ön sunumu, derin öğrenme model eğitimleri, metodolojik denetim/hata giderme ve nihai test süreçleri sırasıyla yürütülmüştür.

Tablo 4. İş Planı – Zaman Çizelgesi (14 Hafta)

Takvim Açıklaması: Tablo 4'teki haftalar 2026–2027 Güz Dönemi akademik takvimine karşılık gelmektedir: 1–3. haftalar (28 Eylül–18 Ekim 2026) zorunlu ders seminerleri ve değerlendirme sınavları; 4–5. haftalar (19 Ekim–1 Kasım 2026) danışman görüşmesi ve konu belirleme; 6–7. haftalar (2–15 Kasım 2026) derinleştirilmiş araştırma ve veri seti seçimi; 8–10. haftalar (16 Kasım–6 Aralık 2026) danışman ön sunumu ve yazılım/eğitim altyapısı kurulumu; 11–12. haftalar (7–20 Aralık 2026) ilk model eğitimleri ve mimari iterasyonlar; 13. hafta (21–27 Aralık 2026) metodolojik denetim, hata giderme, resmi sızıntısız 4-model final eğitimi ve bağımsız test değerlendirmesi; 14. hafta (28 Aralık 2026–3 Ocak 2027) ise Turnitin benzerlik kontrolü, son revizyon ve rapor teslimi için planlanmıştır.

RİSK YÖNETİMİ

Derin öğrenme tabanlı kızılötesi nesne tespit projeleri; veri sızıntısı, donanım/bulut hesaplama kısıtları, optimizasyon kararsızlıkları ve değerlendirme yanlılıkları gibi çok boyutlu mühendislik riskleri barındırmaktadır. Bu bölümde TermalHDR projesinin tasarım, eğitim, doğrulama ve raporlama aşamalarında öngörülen temel riskler, olasılık–etki dereceleri ve bu riskleri yönetmek için oluşturulan önleyici/düzeltici eylem planları (Tablo 5) sunulmaktadır.

Tablo 5. Proje Risk Yönetimi Matrisi ve Alınan Önlemler

Risk matrisi 14 haftalık çalışma takvimi boyunca canlı olarak takip edilmiştir. Özellikle R1 (video sızıntısı) ve R4 (eşik/epoch yanlılığı) risklerinin gerçekleştiği deneysel denetim aşamasında tespit edilerek ilgili düzeltici eylemler derhâl devreye alınmış; bu sürecin ayrıntıları bir sonraki bölüm olan Değişiklik Yönetimi başlığında belgelenmiştir.

DEĞİŞİKLİK YÖNETİMİ

6.1. Öngörülmeyen Bulgular ve Çok-Katmanlı Metodolojik Denetim

Projenin ilk uygulama aşamalarında (11–12. haftalar) oluşturulan taban modeller ve v1–v6.0 ön-katman iterasyonları, başlangıçtaki rastgele kare bölünmesi (seed=42) üzerinde %77,75 mAP@0.5 düzeyine ulaşan yüksek sayısal skorlar üretmiştir. Ancak geliştirme sürecinde modeller arası kazanımların kararlılığını ve gerçek saha genelleme gücünü sorgulamak amacıyla, projenin tüm kaynak kodu ve deneysel çıktıları açık kaynak GitHub deposuna aktarılmış; üç farklı büyük dil modeli (Gemini, Claude ve ChatGPT) bağımsız hakem perspektifiyle üç tur kod ve metodoloji denetimine tabi tutulmuştur. Ardından işaret edilen her bulgu doğrudan kaynak kodda ve veri seti üzerinde satır satır doğrulanmış, öngörülmemiş altı temel teknik ve metodolojik değişiklik ihtiyacı kesinleştirilmiştir.

6.2. Uygulanan Mühendislik Değişiklikleri ve Doğrulama Kayıtları

Başlangıç proje planından farklı olarak ortaya çıkan değişiklik talepleri, kök nedenleri, uygulanan mühendislik çözümleri ve doğrulama çıktıları Tablo 6'da özetlenmiştir. Eski deneylere ait hiçbir ağırlık dosyası silinmemiş veya üzerine yazılmamış; tarihsel geliştirme kaydı olarak korunurken temiz koşular yeni klasör ve model adlarıyla (8bit_jpg_1, 8bit_minmax_1, v6_1, v5_2_2_1) ayrıştırılmıştır.

Tablo 6. Proje Sürecinde Gerçekleştirilen Değişiklik Yönetimi Kayıtları

6.3. Değişiklik Yönetiminin Proje Çıktılarına Etkisi

Gerçekleştirilen bu altı değişiklik, kısa vadede resmi veri seti üzerinde 4 modelin 50 epoch boyunca sıfırdan yeniden eğitilmesini gerektirmiş ve sayısal mAP@0.5 değerlerini sızıntılı %77 bandından resmi FLIR ADAS v2 literatür bandına (val'de ~%58–61, zorlu bağımsız testte ~%38–41) çekmiştir. Buna karşın söz konusu revizyonlar; projenin bilimsel dürüstlüğünü, uluslararası literatürle adil kıyaslanabilirliğini ve gömülü çalışma hızını (%43,5 ileri geçiş, %29,5 ileri+geri hızlanma) belirgin biçimde yükselterek mühendislik tasarım olgunluğunu güçlendirmiştir.

BULGULAR ve TARTIŞMA

Bu bölümde, resmi ve %0 video sızıntılı FLIR ADAS v2 veri bölünmesi üzerinde birebir aynı Faster R-CNN ResNet-50 FPN v2 omurgası ve 50-epoch eğitim takvimiyle eğitilen dört modelin (8bit_jpg_1, 8bit_minmax_1, v5_2_2_1 ve v6_1) deneysel başarımı sunulmakta ve istatistiksel sınırları içinde tartışılmaktadır. Değerlendirmeler önce 1.144 karelik resmi doğrulama kümesinde (17 video) prova edilmiş, ardından ön-kayıtlı tek birincil hipotez kilitlenerek eğitim ve hiperparametre seçiminde hiç kullanılmayan 2.151 gerçek 16-bit karelik bağımsız final test kümesinde (6 video) tek seferde sınanmıştır. Tüm sonuçlarda boş yer-gerçeği (GT) kareleri değerlendirmeden çıkarılmamış (skip_empty=False), böylece gerçek saha yanlış-alarm davranışı korunmuştur.

7.1. Resmi Doğrulama Provası (Val: 1.144 Kare, 17 Video)

Resmi doğrulama kümesi (images_thermal_val), 19 boş GT karesi dahil 1.144 ortak kare ve 17 ayrık video sekansı içermektedir. Modeller arasında hiperparametre veya erken durdurma yanlılığını ortadan kaldırmak amacıyla ana karşılaştırma simetrik 50. epoch son ağırlıkları (*_ep50) üzerinden yapılmıştır (Tablo 7). Genel doğrulama kümesinde (all_val) yalnızca 29 parametreli v6_1_ep50 modeli; mAP@0.5 (%60,55), mAP@0.5:0.95 (%36,87), eşikten bağımsız moLRP-Score (31,43), operasyonel μLRP@0.50 (38,90), VRU μLRP@0.50 (36,83, v5_2_2_1_ep50 ile eşit) ve küçük nesne AP_S (%52,44) metriklerinin tamamında birinci sırada yer almıştır. 8bit_jpg_1_ep50 tabanına kıyasla v6_1_ep50; mAP@0.5'te +1,47 puan, mAP@0.5:0.95'te +1,46 puan, moLRP-Score'da +1,02 puan ve μLRP@0.50'de +0,38 puan kazanım elde etmiştir.

Tablo 7. Resmi Doğrulama Kümesi (all_val: 1.144 Kare, 17 Video, 8 Sınıf) Simetrik Ep50 Performans Karşılaştırması

Bununla birlikte, doğrulama sonuçlarının bilimsel olarak dürüst yorumlanması için toplu havuz metriklerinin yanında video-düzeyi dağılım da incelenmiştir. v6_1_ep50 ile 8bit_jpg_1_ep50 karşılaştırmasında, bir videoyu dışarıda bırakma (Leave-One-Video-Out — LOVO) analizi dört temel metriğin tamamında 17/17 katmanda pozitif kalmıştır (mAP@0.5: [+0,629, +2,559]; mAP@0.5:0.95: [+0,866, +2,156]; moLRP-Score: [+0,689, +1,362]; μLRP@0.50: [+0,282, +0,492]). Ayrıca video-kümeli eşleştirilmiş bootstrap (n=17, B=1.000) ΔμLRP@0.50 = +0,373 (%95 CI [+0,087, +0,705], p=0,0260) ile pozitif fark üretmiştir. Ancak 17 videonun eşit ağırlıkla değerlendirildiği video-düzeyi exact sign-flip testinde (mAP@0.5: 11/17 önde, p=0,8976; mAP@0.5:0.95: 9/17 önde, p=0,9694; moLRP-Score: 8/17 önde, p=0,8292; μLRP@0.50: 12/17 önde, p=0,1435) istatistiksel anlamlılığa ulaşılamamıştır. Bu ayrışma, havuzlanmış kazanımın tüm kısa videolara homojen dağılmadığını, daha çok yüksek kare ve nesne yoğunluklu zorlu sürüş sekanslarında yoğunlaştığını göstermektedir.

Doğrulama kümesinin yüksek dinamik aralıklı robust_hdr_top20 diliminde (229 kare, 6/17 video) 8bit_jpg_1_ep50 belirgin biçimde gerilerken (mAP@0.5: 45,24; mAP@0.5:0.95: 27,64; moLRP-Score: 25,09; μLRP@0.50: 38,19), v6_1_ep50 modeli mAP@0.5:0.95 (%29,97, +2,33 puan) ve moLRP-Score (27,44, +2,35 puan) metriklerinde birinci, μLRP@0.50'de ise 39,57 (+1,38 puan; v5_2_2_1_ep50: 39,84) ile yüksek bir operasyonel denge kurmuştur. Yine de bu dilimin yalnızca 6 videodan oluşması (ilk iki video karelerin %69,4'ünü oluşturmaktadır) nedeniyle video-kümeli bootstrap güven aralığı sıfırı içermektedir (ΔμLRP@0.50 = +1,377, %95 CI [-0,273, +1,876], p=0,0860). Doğrulama provasının en önemli çıktısı, bağımsız test öncesi aşırı iyimser çıkarımlardan kaçınılarak tek bir birincil hipotezin (v6_1_ep50 − 8bit_jpg_1_ep50, mAP@0.5:0.95) önceden kilitlenmesi olmuştur.

7.2. Bağımsız Final Testi: Ep50 ve Eşiksiz moLRP Karşılaştırması (Test: 2.151 Kare, 6 Video)

Bağımsız final test değerlendirmesi, Bölüm 3.1'de açıklanan TIFF bit-derinliği denetimi sonucunda doğrulanan 2.151 gerçek 16-bit kare (256 boş GT karesi dahil, 6 ayrık video sekansı) üzerinde yalnızca bir kez çalıştırılmıştır. Simetrik Ep50 ana test sonuçları Tablo 8'de, doğrulama ve bağımsız test başarımlarının yan yana görsel kıyaslaması ise Şekil 3'te sunulmaktadır. Bağımsız test kümesinde her iki 16-bit öğrenilebilir ön-katman modeli (v5_2_2_1_ep50 ve v6_1_ep50), mAP@0.5, mAP@0.5:0.95, moLRP-Score, μLRP@0.50 ve AP_S metriklerinin tamamında 8-bit kamera ISP tabanını (8bit_jpg_1_ep50) geride bırakmıştır (buna karşın 0 parametreli doğrusal 8bit_minmax_1_ep50 tabanı genel mAP@0.5, VRU μLRP ve AP_S metriklerinde v6_1_ep50'nin önünde kalmıştır). Özellikle v5_2_2_1_ep50 genel sıralama ve eşiksiz konumlandırma metriklerinde lider olurken (mAP@0.5: %40,87, +2,47 puan; mAP@0.5:0.95: %25,83, +1,85 puan; moLRP-Score: 24,07, +1,77 puan), yalnızca 29 parametreli v6_1_ep50 operasyonel hata dengesinde (μLRP@0.50: 27,78, +1,55 puan vs 8-bit JPG; Micro-F1@0.50: %58,91) dört model arasında birinci sıraya yerleşmiştir.

Tablo 8. Bağımsız Final Test (all_test: 2.151 Gerçek 16-Bit Kare, 6 Video, 8 Eğitim / 5 Aktif Test Sınıfı) Simetrik Ep50 Performans Karşılaştırması

Şekil 3. Simetrik Ep50 modellerinin resmi doğrulama (Val: 1.144 kare, 17 video) ve bağımsız final test (Test: 2.151 gerçek 16-bit kare, 6 video) başarımlarının karşılaştırılması.

Eğitim sırasında doğrulama kümesinde en düşük eşiksiz moLRP hatasını üreten ikincil kontrol noktalarının (*_best_molrp) bağımsız test performansı Tablo 9'da verilmektedir. Eşikten bağımsız bu ikincil seçim kuralında her iki 16-bit öğrenilebilir model de sıralama kalitesini belirgin biçimde yükseltmiştir: v5_2_2_1_molrp mAP@0.5'te %42,92 (+3,97 puan vs 8bit_jpg_1_molrp), mAP@0.5:0.95'te %26,91 (+2,64 puan) ve moLRP-Score'da 24,19 (+2,06 puan) değerine; v6_1_molrp ise %41,83 mAP@0.5 (+2,88 puan), %26,24 mAP@0.5:0.95 (+1,97 puan) ve 23,20 moLRP-Score (+1,07 puan) düzeyine ulaşmıştır (0 parametreli 8bit_minmax_1_molrp de %42,35 mAP@0.5 ve %25,84 mAP@0.5:0.95 elde etmiştir). Ön-kayıt protokolü (pre-final-test-v3) gereği, farklı epoch'larda kaydedilen best_molrp ağırlıkları için sabit 0,50 güven eşiğine dayalı μLRP@0.50 ve FP/BG sütunları bu tabloya alınmamıştır; ham sabit-eşikli çıktılar açık kaynak depodaki final_literature_summary.csv dosyasında eksiksiz biçimde arşivlenmiştir.

Tablo 9. Bağımsız Final Test (all_test: 2.151 Kare, 6 Video, 5 Aktif Sınıf) Eşikten Bağımsız En İyi moLRP (*_best_molrp) İkincil Karşılaştırma Tablosu

7.3. 7 Dinamik Aralık Dilimi, Hata Ayrıştırması ve Yaya Güvenliği Analizi

Modellerin farklı ısıl sahne rejimlerindeki davranışını ayrıştırmak amacıyla bağımsız test kümesindeki 2.151 kare yedi dinamik aralık diliminde incelenmiştir (Şekil 4). Test kümesinin alt yarısını oluşturan normal dinamik aralıklı normal_dr_bottom50 diliminde (1.081 kare), 29 parametreli v6_1_ep50; mAP, moLRP, μLRP ve FP metriklerinde önde yer almıştır: mAP@0.5 = %44,25 (ikinci v5_2_2_1_ep50: %43,43; 8bit_minmax_1_ep50: %42,49), mAP@0.5:0.95 = %31,82, moLRP-Score = 30,77 ve özellikle μLRP@0.50 = 51,15 (v5_2_2_1_ep50: 44,96; 8bit_minmax_1_ep50: 43,06; 8bit_jpg_1_ep50: 41,72); buna karşılık yaya MR⁻² metriğinde 8bit_jpg_1_ep50 (%14,79) öndedir (v6_1_ep50: %15,64). Bu dilimde v6_1_ep50'nin yalnızca 364 yanlış pozitif üretmesi (8bit_jpg: 573; v5_2_2_1: 836), Bölüm 3.3'te tasarlanan ön-katmanın temiz sahnelerde düşük yanlış-alarm kararlılığı sunduğuna işaret etmektedir; ancak DR-Gate'siz ablasyon koşusu yapılmadığından bu etkinin ne kadarının DR-Gate'ten, ne kadarının üst sınıra dayanan span_floor_dn (2.486,7 DN) sönümlemesinden kaynaklandığı kesin olarak ayrıştırılamamaktadır.

Buna karşılık aşırı dinamik aralıklı ve yoğun sıcak-noktalı (hotspot) üst dilimlerde sıralama değişmekte; bu dilimlerde 0 parametreli doğrusal 8bit_minmax_1_ep50 ve 28.212 parametreli uzamsal v5_2_2_1_ep50 öne çıkmaktadır. robust_hdr_top20 diliminde (443 kare, 3/6 video) mAP ve yaya güvenliğinde 8bit_minmax_1_ep50 lider olurken (mAP@0.5 = %41,28, mAP@0.5:0.95 = %25,34, person MR⁻² = %8,68), moLRP ve μLRP@0.50 skorlarında v5_2_2_1_ep50 birinci çıkmıştır (23,51 ve 20,84); v6_1_ep50 ise mAP@0.5 = %34,13 ve mAP@0.5:0.95 = %21,76 ile dört modelin sonuncusunda kalmıştır. Benzer şekilde high_dr_top20 diliminde (431 kare, 2/6 video) de 8bit_minmax_1_ep50 (mAP@0.5:0.95 = %15,68) ve v5_2_2_1_ep50 (%13,10), v6_1_ep50 (%8,78) ve 8bit_jpg_1_ep50 (%9,96) modellerini geçmiştir. hotspot_top10 diliminde (216 kare, 2/6 video) v5_2_2_1_ep50 (mAP@0.5:0.95 = %23,07, moLRP = 21,53) öndedir. Ayrıca v6_1'in öğrenilen parametre analizi (results/learned_hdr_parameters.json), üç parametrenin sınırlara dayandığını (span_floor_dn = 2.486,7 / 2.500, dr_gate_tau_dn = 150,9 / 150, chroma_narrow = 0,2572 / 0,25) ve 18 palet parametresinin neredeyse sabit kaldığını (palette_max_delta = 0,0035) göstermektedir. DR-Gate eğim parametresi (dr_gate_alpha = 0,517) ile alt sınıra dayanan eşik değerinin (dr_gate_tau_dn = 150,9 DN) birleşimi nedeniyle, fiilî karışım ağırlığı mod_scale = 0,15 + 0,85·σ(α·(span−τ)/250) pratikte ~0,51 (gerçekçi span ≥ 151 DN sahnelerde ~0,58) altına inmemekte; dolayısıyla kapı tam kapanma moduna geçmemektedir. Ek olarak high_dr_top20 karelerinin %97,5'i (420/431), hotspot_top10 karelerinin %74,1'i (160/216) ve robust_hdr_top20 karelerinin %67,5'i (299/443) tek bir video sekansında (video-ePoikf5LyTTfqchga) toplandığından, bu alt dilimlerden güçlü genelleme çıkarılmamalıdır.

Şekil 4. Bağımsız final testte (2.151 kare, 6 video) yedi dinamik aralık (DR) dilimi boyunca moLRP-Score (sol) ve operasyonel μLRP@0.50 (sağ) profili.

Şekil 5'in sol panelinde sunulan TIDE-benzeri yanlış alarm kök-neden ayrıştırması (conf ≥ 0,50, all_test), iki öğrenilebilir ön-katman arasındaki hata mekanizmasını netleştirmektedir. Toplam yanlış pozitif sayıları 8bit_jpg_1_ep50 için 3.490 (1.959 BG, 508 LOC, 644 CLS, 357 BOTH, 22 DUP), v6_1_ep50 için 3.633 (2.131 BG, 481 LOC, 513 CLS, 487 BOTH, 21 DUP), 8bit_minmax_1_ep50 için 3.673 (2.221 BG, 638 LOC, 311 CLS, 488 BOTH, 15 DUP) ve v5_2_2_1_ep50 için 4.128 (2.308 BG, 821 LOC, 509 CLS, 460 BOTH, 30 DUP) olarak ölçülmüştür. v6_1_ep50 modeli, v5_2_2_1_ep50'den 495 daha az yanlış pozitif üretirken dört model arasında en düşük kayık kutu (LOC) hatasına (481 adet; TIDE ΔAP_LOC = 0,423; oLRP_Loc = 0,1978) ulaşmıştır. Ayrıca 8bit_jpg_1_ep50 ile karşılaştırıldığında v6_1_ep50, doğru tespit (TP) sayısını 8.135'ten 8.468'e (+333 TP) çıkarırken sınıf karışıklığı (CLS) hatalarını 644'ten 513'e düşürmüştür. Buna karşın v5_2_2_1_ep50 en yüksek doğru tespit (8.588 TP) ve en düşük kaçırılan nesne (7.922 FN) sayısıyla yüksek geri çağırma kazanımı sağlarken, uzamsal filtrelemenin ürettiği ek arka plan (2.308 BG) ve kayık kutu (821 LOC) alarmlarıyla daha agresif bir profil çizmektedir.

Şekil 5'in sağ panelindeki yaya (person) log-ortalama kaçırma oranı (MR⁻², [10⁻², 10⁰] FPPI, düşük daha iyi) değerlendirmesi ise güvenlik-kritik uygulamalarda dikkate alınması gereken dürüst bir ayrışmayı ortaya koymaktadır. Genel test kümesinde 8bit_jpg_1_ep50 (%21,59) ve 8bit_minmax_1_ep50 (%22,21), genel yaya MR⁻² değerinde v5_2_2_1_ep50 (%23,76) ve v6_1_ep50 (%23,78) modellerinin önünde yer almıştır (VRU μLRP@0.50 skorları ise sırasıyla 45,76; 48,04; 44,52 ve 45,92'dir). FPPI eğrisi incelendiğinde, FPPI = 0,01 düzeyinde dört modelin kaçırma oranları neredeyse eşitken (%30,0–30,7), ayrışma yüksek FPPI bölgesinde açılmaktadır (FPPI = 1,0 noktasında 8bit_jpg_1_ep50 %14,67 vs v6_1_ep50 %17,75); ayrıca test kümesindeki yaya kutularının %61,2'si (1.928/3.150) tek bir yoğun kentsel sekansta (video-SCiKdG3MqZfiE292B) toplanmıştır. Buna karşılık aşırı sıcak-nokta içeren hotspot_top10 diliminde v5_2_2_1_ep50 %21,06 ile en düşük yaya MR⁻² değerini yakalayarak 8bit_jpg_1_ep50'yi (%24,07) 3,01 puan geride bırakırken, v6_1_ep50 (%25,62) bu dilimde dört modelin sonuncusunda kalmıştır.

Şekil 5. Bağımsız final testte (simetrik Ep50) TIDE-benzeri yanlış alarm kök-neden ayrıştırması (sol) ve yaya (person) FPPI–kaçırma oranı güvenlik eğrisi (sağ).

7.4. Ön-Kayıtlı Birincil Hipotez ve Video-Kümeli İstatistiksel Doğrulama

Bağımsız test öncesinde pre-final-test-v3 etiketiyle ön-kayıt altına alınan tek birincil hipotezde (v6_1_ep50 − 8bit_jpg_1_ep50, mAP@0.5:0.95, 2.151 kare, 6 video, B=2.000, seed=42), nokta tahmini Δ = +1,084 puan (25,069 − 23,985) ile v6_1 lehine pozitif gerçekleşmiş ve LOVO duyarlılık analizinde 6/6 katmanın tamamında pozitif kalmıştır ([+0,426, +2,880]). Burada LOVO 6/6 sonucunun 'her videoda tek tek kazandı' anlamına gelmediği, birer video dışlandığında toplu farkın pozitif kaldığını gösterdiği vurgulanmalıdır; bireysel video kıyaslamasında v6_1_ep50 yalnızca 3/6 videoda önde, 3/6 videoda geridedir. Dahası, havuzlanmış (pooled) 2.151 karelik mAP@0.5:0.95 farkı üzerinde video-kümeli eşleştirilmiş bootstrap %95 güven aralığı [-0,308, +10,571] ve eşleştirilmiş küme tam permütasyon testi p = 0,2188 vermiştir (primary_map_bootstrap_v61_vs_jpg.json; 6 videonun ayrı mAP farklarının ağırlıksız ortalaması üzerinde yapılan tamamlayıcı exact sign-flip testi ise p = 0,46875; mAP@0.5 için Δ = +0,437, %95 CI [-1,646, +12,633], p = 0,8438, 4/6 LOVO). Dolayısıyla ön-kayıtlı kesin karar kuralı uyarınca birincil hipotezin sonucu istatistiksel olarak 'kesinleşmemiş — güven aralığı sıfırı içermektedir' (inconclusive_CI_includes_0) biçiminde raporlanmıştır. Benzer şekilde 0 parametreli doğrusal 8bit_minmax_1_ep50 tabanına (24,80) göre v6_1_ep50 farkı yalnızca +0,27 puan olup, 8bit_jpg'ye karşı gözlenen +1,084 puanlık farkın yaklaşık +0,82'lik kısmı zaten ham 16-bit verinin doğrusal ölçeklenmesinden gelmektedir.

Şekil 6'da gösterilen 6 bağımsız test videosundaki bireysel kırılım, geniş güven aralığının fiziksel kaynağını açıkça ortaya koymaktadır. Düşük kontrastlı gece/yol sahneleri içeren video-4FRnNpmSmwktFJKjg (338 kare) ve video-vbrSzr4vFTm5QwuGH (208 kare) sekanslarında 8bit_jpg_1_ep50 sırasıyla %53,65 ve %46,35 mAP@0.5:0.95 değerlerinde kalırken, v6_1_ep50 (%81,61 ve %77,66; +28,0 ve +31,3 puan; μLRP@0.50: 66,82 ve 59,02) ile v5_2_2_1_ep50 (%82,52 ve %79,00; +28,9 ve +32,7 puan) +28,0 ile +32,7 puan arasında çok büyük sıçramalar üretmiştir (aynı iki videoda parametresiz 8bit_minmax_1_ep50 de sırasıyla +17,1 ve +22,5 puan artış sağlamıştır). Öte yandan tek başına 11.005 GT kutusu barındıran yoğun kentsel sekans video-SCiKdG3MqZfiE292B (428 kare) üzerinde tüm modeller %28,60–29,78 bandında neredeyse eşitlenmiş; 256 boş GT karesi içeren video-5RSrbWYu9eokv5bvR sekansında ise v6_1_ep50 yalnızca 9 yanlış pozitif (FPPI=0,0219) ile en temiz kararlılığı göstermiştir. Yalnızca n=6 bağımsız video kümesinin bulunması (iki yönlü tam permütasyon testinde ulaşılabilecek teorik en küçük p-değeri 2/2^6 = 0,03125), bu yüksek sekanslar arası heterojenlik altında istatistiksel gücü sınırlayan temel yapısal faktördür.

Şekil 6. Bağımsız 6 gerçek 16-bit test videosunda bireysel mAP@0.5:0.95 dağılımı (sol) ve video-kümeli eşleştirilmiş bootstrap %95 güven aralıkları (sağ).

7.5. Mimari Ödünleşim ve Literatür Bağlamı

Deneysel bulgular bir bütün olarak değerlendirildiğinde, proje kapsamında geliştirilen iki özgün 16-bit öğrenilebilir ön-katmanın farklı operasyonel ödünleşim noktalarında konumlandığı, ancak ekstrem dinamik aralıklı test dilimlerinde parametresiz 8bit_minmax tabanının güçlü bir kıyas çıtası oluşturduğu görülmektedir (Tablo 10). v5_2_2_1 mimarisi (toplam 28.212 parametre: 27.722 SpatialHDRUNet + 490 8-bantlı S-eğrisi/ton eşleme), yerel uzamsal bağlamı işleyebilme kapasitesi sayesinde genel test sıralama/mAP (Ep50 mAP@0.5 = %40,87; mAP@0.5:0.95 = %25,83; best_molrp = %26,91) ve eşiksiz moLRP-Score (24,07) metriklerinde liderdir; hotspot_top10 diliminde (%23,07) de öndedir. Buna karşılık robust_hdr_top20 (%25,34) ve high_dr_top20 (%15,68) mAP değerlerinde 0 parametreli 8bit_minmax_1_ep50 birinci sıradadır.

Buna karşılık v6_1 mimarisi (LearnableYChromaHDRv61), yalnızca 29 öğrenilebilir parametre (v5_2_2_1'e kıyasla yaklaşık 973 kat daha az parametre) ve GTX 1660 Ti üzerinde kare başına 6,33 ms (medyan 6,31 ms; 157,9 FPS) ön-katman ileri geçiş maliyetiyle sabit güven eşiğinde operasyonel hata dengesinin lideridir (Test Ep50 μLRP@0.50 = 27,78; normal_dr_bottom50 μLRP@0.50 = 51,15). v5_2_2_1'e kıyasla 495 daha az yanlış pozitif (3.633 vs 4.128) ve en düşük kayık kutu (481 LOC) hatasını üretmekle birlikte, 8bit_jpg_1_ep50 tabanına göre toplam FP sayısı +143 daha yüksektir (3.633 vs 3.490) ve yaya kaçırma oranı daha yüksektir (%23,78 vs %21,59). Dolayısıyla v6_1'in yanlış alarm avantajı genel olarak JPG'ye değil, uzamsal v5_2_2_1 mimarisine karşıdır.

Tablo 10. Bağımsız Final Testte Mimari Ödünleşim ve Ön-Kayıtlı İstatistiksel Doğrulama Özeti (Ep50)

Literatür bağlamında değerlendirildiğinde, resmi ve sızıntısız 8-sınıflı FLIR ADAS v2 doğrulama sonuçlarımız (v6_1_ep50: %60,55; v6_1_molrp: %62,14 mAP@0.5 [skip_empty=False, 1.144 kare; boş kareler hariç 1.125 karelik eğitim logunda %62,19]), Bölüm 2.1'de açıklanan sınıf sayısı, dedektör omurgası ve bölme protokolü farklılıkları nedeniyle harici yayınlarla doğrudan sayısal sıralamaya sokulmamıştır. Bağımsız video_thermal_test kümesinde tüm modellerin mutlak mAP@0.5 düzeyinin ~%38,40–42,92 bandına inmesi; bu kümedeki alan kayması, 256 boş GT karesi ve yüksek nesne yoğunluklu zorlu gece sürüş sekanslarından kaynaklanmaktadır. Benzer görev-odaklı ham termal ton-eşleme çalışmaları olan TCNet [8] ve N-AGC [9] çoğunlukla uzamsal CNN/U-Net ön-ağları ve standart mAP raporlamasına odaklanırken, bu çalışma aynı sabit omurga altında hem 28.212 parametreli uzamsal yaklaşımın (v5_2_2_1) hem de yalnızca 29 parametreli fizik-esinli sinyal işleme yaklaşımının (v6_1) güçlü ve zayıf yönlerini 7 DR dilimi, LRP, TIDE, MR⁻² ve video-kümeli istatistiksel doğrulama çerçevesiyle şeffaf biçimde ortaya koymuştur. Mevcut çalışmanın başlıca sınırları; bağımsız test kümesinde yalnızca 6 gerçek 16-bit video bulunmasının istatistiksel gücü kısıtlaması, tek bir eğitim tohumu (seed) ve tek dedektör omurgasıyla (Faster R-CNN ResNet-50 FPN v2) sınama yapılmasıdır; bu başlıklar gelecek çalışmalar için somut geliştirme alanları olarak belirlenmiştir.

SONUÇLAR ve ÖNERİLER

8.1. Genel Değerlendirme ve Temel Çıkarımlar

Bu tasarım projesinde, uzun dalga kızılötesi (LWIR) 14/16-bit ham radyometrik termal görüntülerdeki yüksek dinamik aralık bilgisini klasik 8-bit kamera ISP/AGC sıkıştırmasına uğratmadan nesne tespit omurgasına aktarabilen iki öğrenilebilir ön-katman mimarisi (29 parametreli fizik-esinli v6_1 ve toplam 28.212 parametreli uzamsal v5_2_2_1) tasarlanmış, %0 video sızıntılı resmi FLIR ADAS v2 bölünmesi üzerinde dört model için özdeş 50-epoch eğitim ve çok-metrikli değerlendirme protokolüyle sınanmıştır.

Resmi doğrulama kümesi (1.144 kare, 17 video) ile eğitim ve hiperparametre seçiminde hiç kullanılmayan bağımsız gerçek 16-bit final test kümesi (2.151 kare, 6 video) birlikte değerlendirildiğinde, farklı ön-işleme stratejilerinin farklı metriklerde öne çıktığı görülmektedir. Doğrulama provasında 29 parametreli v6_1_ep50; mAP@0.5 (%60,55 vs %59,08), mAP@0.5:0.95 (%36,87 vs %35,41), moLRP-Score (31,43 vs 30,41) ve μLRP@0.50 (38,90 vs 38,52) havuz metriklerinin tamamında birinci olmuş ve 17/17 LOVO katmanında pozitif kalmıştır. Bağımsız gerçek 16-bit final testinde ise v5_2_2_1_ep50, genel mAP@0.5 (%40,87), mAP@0.5:0.95 (%25,83) ve moLRP-Score (24,07) metriklerinde lider olurken; 0 parametreli doğrusal 8bit_minmax_1_ep50 tabanı genel mAP@0.5'te v6_1'i geride bırakmış (%39,93 vs %38,84) ve VRU μLRP (48,04) ile ekstrem HDR dilimlerinde (robust_hdr_top20: %25,34; high_dr_top20: %15,68) birinci olmuştur. v6_1_ep50, mAP@0.5:0.95 = %25,07 (8bit_jpg'ye göre +1,084 puan; 8bit_minmax'e göre yalnızca +0,27 puan) ve μLRP@0.50 = 27,78 elde etmiş; v5_2_2_1_ep50'den 495 daha az yanlış pozitif (3.633 vs 4.128), ancak 8bit_jpg_1_ep50'den 143 fazla (3.633 vs 3.490) yanlış pozitif üretmiştir.

Bilimsel dürüstlük ve ön-kayıt disiplini gereği, bağımsız test öncesi kilitlenen tek birincil hipotez (v6_1_ep50 − 8bit_jpg_1_ep50, mAP@0.5:0.95) için elde edilen istatistiksel sınırın açıkça vurgulanması gerekmektedir: nokta tahmini Δ = +1,084 puan ve LOVO duyarlılığı 6/6 pozitif ([+0,426, +2,880]) gerçekleşmesine karşın, bireysel video kazanımı yalnızca 3/6'dır (kazanç iki videoda yoğunlaşmıştır: 4FRn ve vbrS). Video-kümeli eşleştirilmiş bootstrap %95 güven aralığı [-0,308, +10,571] ve eşleştirilmiş küme tam permütasyon testi p = 0,2188 vermiştir. Dolayısıyla bu bulgu, n=6 bağımsız video kümesi üzerinde v6_1'in 8-bit JPG veya parametresiz 16-bit min–max dönüşümüne karşı üstünlüğünü kanıtlamamaktadır (inconclusive_CI_includes_0). Bununla birlikte, çalışma boyunca gerçekleştirilen 3-turlu bağımsız kod/metodoloji denetimi, 21/21 birim testli (pycocotools çapraz doğrulamalı) açık kaynak termalhdr değerlendirme paketi ve test verisindeki uint8 paketleme kusurunun çıkarım öncesi doğrulanması, projenin yinelenebilir mühendislik olgunluğunu ortaya koymaktadır.

8.2. Çalışmanın Kısıtları

Elde edilen deneysel bulguların sağlıklı genellenebilmesi için projenin mevcut dört temel yapısal kısıtı şeffaf biçimde tanımlanmıştır:

(i) Bağımsız 16-Bit Test Verisi Boyutu ve uint8 Kirlenmesi: İncelenen Teledyne FLIR ADAS v2 resmi video_thermal_test/analyticsData arşivindeki 8 videodan 2'sinin (1.598/3.749 kare; %42,6) gerçek 16-bit yerine uint8 (0–255) TIFF olarak paketlendiği test öncesi bağımsız denetimle doğrulanmıştır (bu dışlama, TCNet [8] çalışmasının FLIR ADAS v2 test kümesinde 2.151 görüntü kullanmasıyla da tutarlıdır). Bu nedenle bağımsız 16-bit değerlendirme yalnızca 6 gerçek uint16 videoya (2.151 kare, evaluated_classes=5) indirgenmiş; n=6 küme büyüklüğü iki yönlü eşleştirilmiş küme tam permütasyon testinde ulaşılabilecek teorik en küçük p-değerini 2/2^6 = 0,03125 ile sınırlandırırken ekstrem HDR/sıcak-nokta alt dilimlerinin 2–3 videoda yoğunlaşmasına yol açmıştır.

(ii) Tek Eğitim Tohumu (seed=42): Adil 4-model karşılaştırmasındaki tüm 50-epoch eğitimler tek bir sabit rastgele tohum (seed=42) ile yürütülmüştür. Bu yaklaşım modeller arası birebir eşleştirilebilirliği sağlasa da, ağırlık ilklendirme ve yığın sıralama kaynaklı stokastik varyans aralığının ayrıca ölçülmesini kapsam dışında bırakmıştır.

(iii) v6_1_frozen_init Ablasyonu ve CLAHE Baseline Eksikliği: v6_1 mimarisindeki 29 parametrenin uçtan uca gradyan güncellemesiyle sağladığı saf katkıyı, aynı fizik-esinli sinyal işleme akışının başlangıç değerinde dondurulmuş hâlinden (v6_1_frozen_init) ayıran ablasyon koşusu ve kod tabanında hazır bulunan 8bit_clahe baseline koşusu mevcut Colab hesaplama bütçesi kısıtı (kalan 38 CU vs gereken ~46–50 CU/koşu) nedeniyle bir sonraki aşamaya ertelenmiştir. Bu nedenle çalışmanın katkısı 'uçtan uca öğrenme tek başına' değil 'ön-katman + dedektör bileşimi' olarak çerçevelenmiştir.

(iv) Tek Dedektör Omurgası Kapsamı: Tüm deneyler, adil ön-katman kıyaslamasını izole etmek amacıyla tek bir iki-aşamalı dedektör omurgası olan Faster R-CNN ResNet-50 FPN v2 üzerinde gerçekleştirilmiştir. Bu nedenle öğrenilebilir 16-bit ön-katmanların tek-aşamalı veya dönüştürücü tabanlı dedektör mimarileri üzerindeki davranışı bu aşamada doğrudan ölçülmemiştir.

8.3. Gelecek Çalışmalar ve Uygulama Önerileri

Bu çalışmanın ulaştığı teknik temel ve belirlenen kısıtlar doğrultusunda, mühendislik uygulaması ve akademik ilerleme için dört somut çalışma ekseni önerilmektedir:

1. v6_1_frozen_init Ablasyonunun Tamamlanması ve Yaya Odaklı Kalibrasyon: Yeni hesaplama bütçesiyle ilk öncelik olarak v6_1_frozen_init ablasyon eğitimi ile 8bit_clahe / percentile kırpma (P1–P99) baseline koşularının tamamlanması önerilmektedir. Bu kontrol deneyleri, 29 parametreli ön-katmandaki kazanımın ne kadarının 16-bit sabit ön-işleme yapısından, ne kadarının ise dedektör kaybından geri yayılan uçtan uca gradyan optimizasyonundan kaynaklandığını kesin biçimde ayrıştıracaktır. Ek olarak, yaya (person) MR⁻² kaçırma oranını (özellikle ayrışmanın açıldığı 0,1–1,0 FPPI bandında) iyileştirmek amacıyla yaya sınıfı odaklı kayıp ağırlıklandırması ve DR-Gate eşik kalibrasyonu incelenmelidir.

2. Çoklu Tohum ve Modern Dedektör Omurgalarına (YOLO / RT-DETR) Genelleme: Sonuçların stokastik kararlılığını doğrulamak için modellerin çoklu eğitim tohumlarıyla (örneğin 3–5 farklı seed) yeniden eğitilmesi; mimari bağımsızlığı kanıtlamak için ise v6_1 ve v5_2_2_1 ön-katmanlarının modern gerçek-zamanlı tek-aşamalı dedektörlere (YOLO ailesi) ve uçtan uca dönüştürücü tabanlı mimarilere (RT-DETR) tak-çalıştır biçiminde entegre edilerek kıyaslanması önerilmektedir.

3. Jetson Orin / TensorRT FP16 Uç (Edge) Dağıtımı ve Hedef Saha Doğrulaması: Yalnızca 29 öğrenilebilir parametreye ve NVIDIA GTX 1660 Ti üzerinde 6,33 ms (medyan 6,31 ms) ileri geçiş süresine sahip v6_1 ön-katmanının, ONNX/TensorRT FP16 derleme hattıyla NVIDIA Jetson Orin serisi gömülü uç (edge) cihazlara taşınarak gerçek-zamanlı güç tüketimi (Watt), kare hızı (FPS) ve uçtan uca gecikme ölçümlerinin yapılması önerilmektedir. Mevcut bulgular (n=6 otomotiv test videosu, yaya MR⁻²'de 8-bit JPG üstünlüğü ve high_dr_top20 mAP'te 8bit_minmax liderliği) uygulamaya özgü kesin bir mimari önerisi yapmak için yeterli değildir; ADAS, İHA, yangın çevresi veya endüstriyel/GES senaryolarında mimari seçimi, hedef sahanın kendi radyometrik verisiyle ayrıca doğrulanmalıdır.

4. TÜBİTAK 2209-A Projesi ve Akademik Yayın Yol Haritası: Bağımsız 16-bit video kümesi sayısını (n=6) genişleterek istatistiksel gücü yükseltmek amacıyla, farklı termal sensörlerden ve zorlu gece/sıcak-nokta sahnelerinden toplanacak ek 16-bit radyometrik video sekanslarıyla çalışmanın bir TÜBİTAK 2209-A (Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı) başvurusu kapsamında derinleştirilmesi hedeflenmektedir. Bu aşamanın tamamlanmasıyla birlikte, FLIR ADAS v2 video_thermal_test veri kümesinde tespit edilen uint8 paketleme kusurunun, video-kümeli istatistiksel değerlendirme protokolünün ve v6_1/v5_2_2_1 mimari ödünleşiminin uluslararası hakemli bir konferans veya dergi makalesi olarak yayımlanması önerilmektedir.

PROJENİN SÜRDÜRÜLEBİLİR KALKINMA İLE İLİŞKİSİ

Sürdürülebilir kalkınma, bugünün gereksinimlerini gelecek kuşakların kendi gereksinimlerini karşılama yeteneğinden ödün vermeden karşılamayı hedefleyen ve ekonomik büyüme, toplumsal refah ile çevresel koruma boyutlarını bir arada ele alan bütüncül bir yaklaşımdır. Birleşmiş Milletler tarafından 2015 yılında kabul edilen 17 Sürdürülebilir Kalkınma Amacı (SDG) ve 169 alt hedef, mühendislik tasarımlarının yalnızca teknik başarım ölçütleriyle değil; insan güvenliği, kaynak verimliliği ve iklim etkisi açısından da değerlendirilmesini gerektirmektedir. Birleşmiş Milletler 2024 Sürdürülebilir Kalkınma İlerleme Raporu'nda küresel hedeflerin ciddi biçimde gerisinde kalındığı ve küresel ortalama sıcaklık artışının sanayi öncesi dönemin yaklaşık 1,45°C üzerine çıktığı vurgulanmaktadır. Bu tablo, elektrik-elektronik ve yapay zekâ mühendisliği projelerinde hem yüksek güvenlik üreten hem de düşük hesaplama/enerji ayak izine sahip çözümler geliştirilmesini zorunlu kılmaktadır.

TermalHDR projesi, pahalı donanım değişimi veya yüksek güç tüketen devasa derin öğrenme omurgaları yerine mevcut 14/16-bit ham LWIR sensör verisini yalnızca 29 parametreli (v6.1, 6,33 ms) hafif bir öğrenilebilir ön-katmanla işleyerek sürdürülebilir kalkınmanın çevresel, sosyal ve ekonomik eksenlerine doğrudan katkı sağlamayı hedeflemektedir. Projenin ilgili BM Sürdürülebilir Kalkınma Amaçları ile somut eşleşmesi Tablo 11'de özetlenmiştir.

Tablo 11. TermalHDR Projesinin BM Sürdürülebilir Kalkınma Amaçları (SDG) ile İlişkisi

Özetle TermalHDR yaklaşımı; (i) ekonomik boyutta kapalı-kutu yüksek maliyetli ISP bağımlılığını ortadan kaldırarak erişilebilir bir yazılım modeli sunmakta, (ii) sosyal boyutta düşük görünürlüklü koşullarda yaya ve işçi güvenliğini öncelemekte, (iii) çevresel boyutta ise 'Yeşil Yapay Zekâ' (Green AI) ilkelerine uygun olarak ihmal edilebilir parametre ve enerji maliyetiyle yüksek algılama verimliliği sağlamaktadır. Bu yönüyle proje, sürdürülebilir kalkınmanın üç temel direğiyle doğrudan örtüşmektedir.

PROJENİN ETİK AÇIDAN DEĞERLENDİRİLMESİ

Mühendislik tasarımı ve bilimsel araştırma süreçlerinde teknik başarım kadar bilimsel dürüstlük, mesleki sorumluluk, veri şeffaflığı ve toplumsal mahremiyet ilkelerine bağlılık da temel bir gerekliliktir. TermalHDR projesinin yürütülmesi ve bu raporun hazırlanması sürecinde Yükseköğretim Kurumları Bilimsel Araştırma ve Yayın Etiği Yönergesi ile ders kapsamında işlenen Mesleki ve Etik Sorumluluk ilkeleri eksiksiz olarak gözetilmiştir.

Öncelikle deneysel doğruluk ve şeffaflık açısından kritik bir etik duruş sergilenmiştir: Geliştirme aşamasında ilk rastgele veri bölünmesinde video sekansı sızıntısı ve kodda beş teknik hata tespit edildiğinde, yapay biçimde yüksek görünen (%77,75 mAP@0.5) sonuçların sunulması yerine tüm bulgular şeffaf biçimde belgelenmiş, hatalar kaynak kodda giderilmiş ve tüm modeller %0 video sızıntılı resmi FLIR ADAS v2 bölünmesi üzerinde sıfırdan adil koşullarda yeniden eğitilmiştir. Tekrarlanabilirlik ilkesi gereği tüm kaynak kodlar, konfigürasyon dosyaları ve birim testleri kamuya açık GitHub deposunda paylaşılmıştır.

Kod geliştirme, hata ayıklama, metodoloji/literatür çapraz denetimi ve rapor metninin yapılandırılması süreçlerinde yardımcı araç olarak yapay zekâ sistemlerinden yararlanılmıştır; üretilen her teknik bulgu ve sayısal değer doğrudan kaynak kod ve resmi deney çıktıları üzerinde proje yürütücüsü tarafından doğrulanmış, tüm nihai kararlar ve bilimsel sorumluluk öğrenciye aittir. Veri mahremiyeti açısından, çalışma yalnızca akademik araştırma kullanımına açık Teledyne FLIR ADAS v2 veri setiyle yürütülmüş olup uzun dalga kızılötesi (LWIR) sensörlerin biyometrik yüz ve plaka detayı üretmemesi sayesinde kişisel veri mahremiyeti doğal olarak korunmaktadır.

Bu Seçmeli Tasarım I proje raporunun bilimsel etik ilkelere uyularak özgün biçimde hazırlandığını ve yararlanılan tüm eserlerin metin içinde ve kaynakçada eksiksiz gösterildiğini beyan ederim. Aşağıdaki Tablo 12, nihai teslim aşamasında danışman kontrolünde gerçekleştirilecek Turnitin benzerlik taraması sonuçlarının girilmesi için şablon olarak bırakılmıştır.

Tablo 12. Turnitin Benzerlik Oranları Beyan Tablosu

PROJENİN HUKUKİ AÇIDAN DEĞERLENDİRİLMESİ

Mühendislik tasarımlarının akademik ortamdan endüstriyel uygulamaya taşınabilmesi, yalnızca teknik doğrulamaya değil; fikri ve sınai mülkiyet, lisans uyumu, iş ve sorumluluk hukuku, zorunlu teknik düzenlemeler ile kişisel verilerin korunması mevzuatına tam uyum sağlanmasına bağlıdır. TermalHDR projesi, ders kapsamında ele alınan Sınai Mülkiyet, İş Hukuku ve TSE Standardizasyon çerçeveleri doğrultusunda dört temel hukuki eksende değerlendirilmiştir.

Fikri ve Sınai Mülkiyet Hakları (6769 Sayılı SMK ve 5846 Sayılı FSEK)

Gayrimaddi malvarlığı üzerindeki haklar fikri mülkiyet (telif hakları) ve sınai mülkiyet olmak üzere iki ana kategoride düzenlenmektedir. Proje kapsamında geliştirilen kaynak kodlar, yazılım mimarisi ve bu rapor 5846 sayılı Fikir ve Sanat Eserleri Kanunu (FSEK) kapsamında bilgisayar programı ve bilim eseri olarak telif korumasına tabidir. Sınai mülkiyet boyutunda ise 6769 sayılı Sınai Mülkiyet Kanunu (SMK) m.82–83 hükümleri uyarınca yalnızca soyut matematiksel yöntemler ve tek başına bilgisayar programları patentlenememekle birlikte; önerilen 29 parametreli LearnableYChromaHDRv61 ön-katmanı ham 14/16-bit LWIR kamera donanımı ve gömülü nesne tespit hattıyla bütünleşerek teknik bir problemi çözen ve teknik etki yaratan bir sistem/usul buluşu niteliği taşıması hâlinde yenilik, buluş basamağı ve sanayiye uygulanabilirlik şartlarıyla 20 yıl süreli patent korumasına (uzatılamaz, SMK m.101) konu olabilecektir. SMK uyarınca usuller ve usuller sonucu elde edilen ürünler 10 yıl süreli faydalı model kapsamı dışında kaldığından, olası tescil stratejisi patent ekseninde değerlendirilmelidir. Ayrıca projenin bir yükseköğretim kurumunda yürütülen bilimsel tasarım çalışması olması sebebiyle, olası bir buluş bildirimi durumunda SMK m.121 hükümleri (yükseköğretim kurumunun hak sahipliği talebi ve kurumun talepte bulunmaması hâlinde SMK m.121/3 uyarınca serbest buluş niteliği) geçerli olacaktır.

Açık Kaynak Yazılım ve Veri Seti Lisans Uyumu

Geliştirilen yazılım deposu açık kaynak MIT Lisansı ile paylaşılmış olup kullanılan temel üçüncü parti kütüphaneler (PyTorch ve Torchvision BSD-3, NumPy BSD, OpenCV Apache 2.0) hem akademik araştırma hem de gelecekteki ticarileşme adımlarıyla uyumlu izinli lisanslara sahiptir. Deneylerde kullanılan Teledyne FLIR ADAS v2 veri seti ise üreticinin belirlediği ticari olmayan akademik araştırma ve algoritma geliştirme kullanım koşullarına tam bağlı kalınarak işlenmiş; ham görüntüler üçüncü taraflarla yeniden dağıtılmamış ve lisans sınırları dışına çıkılmamıştır.

İş Hukuku, İş Sağlığı Güvenliği ve Ürün Sorumluluğu (6331 Sayılı İSGK ve TBK m.417)

6331 sayılı İş Sağlığı ve Güvenliği Kanunu (İSGK m.3–4), Türk Borçlar Kanunu (TBK m.417/2) ve İş Kanunu m.2/4 hükümleri uyarınca işverenler ve geçerli yetki devriyle görevlendirilen işveren vekilleri; iş kazalarına karşı önlem alma, gözetme borcunu yerine getirme ve olası ihlallerde hukuki (maddi/manevi tazminat), idari (para cezası) ve cezai (taksirle yaralama veya öldürme) sorumluluk taşıma yükümlülüğü altındadır. TermalHDR sistemi endüstriyel sahalarda (maden, şantiye, enerji santrali) veya araçlarda kullanıldığında, çalışanların ve yayaların erken tespitine destek vererek işverenin koruyucu tedbir yükümlülüğüne teknik katkı sunar. Bununla birlikte yapay zekâ tabanlı her algılama sisteminde belirli bir yanlış negatif (kaçırma) ve yanlış pozitif oranı bulunduğundan, sistem hukuken 'otonom nihai karar verici' değil 'sürücü/operatör karar destek bileşeni' olarak konumlandırılmalı ve sistem sınırları kullanıcı dokümantasyonunda açıkça belirtilmelidir.

Standartlar, Zorunlu Teknik Düzenlemeler ve 6698 Sayılı KVKK Uyumu

TSE standardizasyon ilkeleri çerçevesinde gönüllülük ve uzlaşma esasına dayanan standartlar (TS EN ISO/IEC, ISO 26262 otomotiv fonksiyonel güvenliği, ISO 21448 SOTIF) ile yasama organlarınca çıkarılan ve uyulması mecburi olan teknik düzenlemeler (CE uygunluk mevzuatı, BM/ECE araç tip onayı yönetmelikleri) arasında kesin bir hukuki ayrım bulunmaktadır. TermalHDR'ın prototip aşamasından ticari araç veya gömülü güvenlik ürününe geçmesi durumunda ilgili zorunlu teknik düzenlemelere uygunluk belgelendirmesi gerekecektir. Son olarak 6698 sayılı Kişisel Verilerin Korunması Kanunu (KVKK) açısından, projede kamuya açık akademik veri seti kullanıldığı için herhangi bir kişisel veri ihlali söz konusu değildir; gerçek saha kurulumlarında ise LWIR termal sensörlerin yüz biyometrisi ve plaka karakteri üretmemesi KVKK'nın veri minimizasyonu ilkesiyle yüksek uyum sağlamakta, kayıt tutulan senaryolarda ise aydınlatma metni ve veri saklama sürelerine uyulması öngörülmektedir.

PROJENİN SAĞLIK, ÇEVRE ve GÜVENLİK ÜZERİNDEKİ ETKİLERİ

Elektrik-elektronik ve yapay zekâ temelli algılama sistemlerinin gerçek dünyada güvenle kullanılabilmesi için insan sağlığı, doğal çevre ve operasyonel/fonksiyonel güvenlik üzerindeki etkilerinin bütüncül biçimde analiz edilmesi gerekmektedir. TermalHDR projesi, bu üç boyutta hem doğrudan koruyucu katkılar hem de düşük riskli bir mühendislik profili sunmaktadır.

Sağlık ve İş Sağlığı–Güvenliği (İSG) Üzerindeki Etkiler

Projenin temel algılama katmanını oluşturan uzun dalga kızılötesi (LWIR, 8–14 µm) termal kameralar tamamen pasif sensörlerdir; ortama yüksek enerjili lazer (LiDAR), elektromanyetik dalga (radar) veya iyonlaştırıcı ışınım yaymazlar. Bu nedenle sistem, insanlar ve canlılar üzerinde herhangi bir aktif radyasyon veya göz güvenliği riski oluşturmaz. Toplumsal sağlık ve İSG perspektifinden bakıldığında ise ders kapsamında sunulan ILO (yılda 395 milyon iş kazası) ve 2025 SGK verileri (766.039 iş kazası, 1.931 ölüm) iş kazalarının %98'inin emniyetsiz çalışma (%88) ve emniyetsiz durumlardan (%10) kaynaklandığını, yani önlenebilir olduğunu ortaya koymaktadır. TermalHDR sistemi; gece sürüşünde, sisli/dumanlı ortamlarda ve sıcak makine veya araç egzozu gibi yüksek dinamik aralıklı (HDR) arka planların önünde yaya ve saha çalışanlarının (VRU) görünürlüğünü koruma potansiyeli sunarak hem ölümlü trafik kazalarının hem de şantiye, maden ve enerji tesislerindeki önlenebilir iş kazalarının azaltılmasına katkı sağlamayı hedeflemektedir.

Çevre Üzerindeki Etkiler

Derin öğrenme projelerinin başlıca çevresel etkisi, yüksek parametreli modellerin eğitimi ve sürekli çıkarımı sırasında tüketilen elektrik enerjisi ile buna bağlı dolaylı karbon salımıdır. TermalHDR mimarisinde başarımı artırmak için ağır ve güç tüketen omurgalara geçmek yerine yalnızca 29 parametreli (6,33 ms ileri geçiş) fizik-esinli v6.1 ön-katmanı tercih edilmiş; eğitimlerde otomatik karma duyarlılık (AMP) kullanılarak hesaplama süresi ve enerji tüketimi sınırlandırılmıştır. Ayrıca mevcut 14/16-bit termal kameraların yeni donanım satın alımına gerek kalmadan yazılım katmanıyla iyileştirilmesi, donanım ömrünü uzatarak elektronik atık (e-atık) oluşumunu azaltmayı hedeflemektedir. Bunun yanında geliştirilen ham HDR ön-katmanı, insansız hava araçlarıyla (İHA) güneş enerjisi santrallerinde (GES) sıcak-nokta arıza denetimi (IEC 62446-3) ve orman yangınlarının erken tespiti gibi doğrudan çevre korumaya yönelik görevlere de uyarlanabilir niteliktedir.

Fonksiyonel Güvenlik, Algoritmik Dayanıklılık ve Bilgi Güvenliği

Otomotiv ve otonom sistemlerde güvenlik yalnızca donanım arızalarının önlenmesini (ISO 26262) değil, aynı zamanda sensör ve yapay zekâ algoritmalarının zorlu sınır koşullarında (aşırı sıcak nokta, gece karanlığı, düşük kontrast) güvenli çalışmasını kapsayan Amaçlanan İşlevin Güvenliği (ISO 21448 — SOTIF) ilkesini de içerir. TermalHDR'ın v6.1 tasarımındaki dinamik aralık kapılı (DR-Gate) artık karışım dar-DR sahnelerde kontrast bozulmasını sınırlandırmayı hedefler (öğrenilen eğim dr_gate_alpha=0,517 ve alt sınır eşiği dr_gate_tau_dn=150,9 DN birleşimi nedeniyle fiilî karışım ağırlığı mod_scale pratikte tam kapanma yerine ~0,51 tabanında [gerçekçi sahnelerde ~0,58] hibrit davranış sergiler); 7 farklı dinamik aralık diliminde moLRP, TIDE ve yaya MR^-2 metrikleriyle yapılan çok-boyutlu değerlendirme ise kaçırılan hedef ve yanlış alarm risklerini şeffaf biçimde ölçer. Bilgi ve siber güvenlik açısından sistem, bulut bağlantısına ihtiyaç duymaksızın yerel GPU/gömülü donanım üzerinde çalışabildiğinden veri sızıntısı ve ağ gecikmesi kaynaklı güvenlik zafiyetlerini en aza indirmektedir.

KAYNAKÇA

[1] Teledyne FLIR. (2022). FLIR Thermal Dataset for Algorithm Training (FLIR ADAS v2), Teledyne FLIR LLC, https://oem.flir.com/solutions/automotive/adas-dataset-form/.

[2] Ren, S., He, K., Girshick, R. ve Sun, J. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks, Advances in Neural Information Processing Systems (NeurIPS), 28, 91–99.

[3] Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B. ve Belongie, S. (2017). Feature Pyramid Networks for Object Detection, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Honolulu, HI, USA, 2117–2125.

[4] Li, Y., Xie, S., Chen, X., Dollár, P., He, K. ve Girshick, R. (2021). Benchmarking Detection Transfer Learning with Vision Transformers, arXiv:2111.11429, doi:10.48550/arXiv.2111.11429.

[5] Vickers, V. E. (1996). Plateau equalization algorithm for real-time display of high-quality infrared imagery, Optical Engineering, 35(7), 1921–1926, doi:10.1117/1.601006.

[6] Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization, Graphics Gems IV, Academic Press, San Diego, USA, 474–485.

[7] Reinhard, E., Stark, M., Shirley, P. ve Ferwerda, J. (2002). Photographic Tone Reproduction for Digital Images, ACM Transactions on Graphics (SIGGRAPH), 21(3), 267–276, doi:10.1145/566654.566575.

[8] Lee, D.-G., Kim, J., Cho, Y. ve Kim, A. (2024). Thermal Chameleon: Task-Adaptive Tone-mapping for Radiometric Thermal-Infrared Images, IEEE Robotics and Automation Letters (RA-L), arXiv:2410.18340.

[9] Javidnia, H. (2025). Task-Driven Neural Adaptive Gain Control: 16-bit-to-8-bit Thermal Tone Mapping for Superior Object Detection, IEEE/CVF International Conference on Computer Vision (ICCV) Workshops (MIRA), 2204–2212.

[10] Ronneberger, O., Fischer, P. ve Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation, Medical Image Computing and Computer-Assisted Intervention (MICCAI), LNCS 9351, 234–241.

[11] He, K., Zhang, X., Ren, S. ve Sun, J. (2016). Deep Residual Learning for Image Recognition, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Las Vegas, NV, USA, 770–778.

[12] Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P. ve Zitnick, C. L. (2014). Microsoft COCO: Common Objects in Context, European Conference on Computer Vision (ECCV), LNCS 8693, 740–755.

[13] Oksuz, K., Cam, B. C., Kalkan, S. ve Akbas, E. (2022). One Metric to Measure Them All: Localisation Recall Precision (LRP) for Evaluating Visual Detection Tasks, IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 44(12), 9446–9463.

[14] Bolya, D., Foley, C., Hays, J. ve Hoffman, J. (2020). TIDE: A General Toolbox for Identifying Object Detection Errors, European Conference on Computer Vision (ECCV), LNCS 12348, 558–573.

[15] Dollár, P., Wojek, C., Schiele, B. ve Perona, P. (2012). Pedestrian Detection: An Evaluation of the State of the Art, IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 34(4), 743–761, doi:10.1109/TPAMI.2011.155.

---

## Tablolar (Düz Markdown Dökümü)

### Tablo #1

| TermalHDR Bileşeni | Esas Alınan Kaynak | Özgün Kullanım Alanı | TermalHDR Entegrasyonu |
|---|---|---|---|
| 8-Bant Öğrenilebilir S-Eğrisi (v5.2.2.1) | Reinhard vd. (2002) [7] | HDR fotoğrafçılıkta yüksek dinamik aralıklı sahneleri ekranlar için ton-eşlemek | 16-bit ham LWIR veriyi 8 sıcaklık bandında dedektör kaybıyla türevlenebilir biçimde sıkıştırmak |
| SpatialHDRUNet (v5.2.2.1; 27.722 U-Net / 28.212 toplam) | Ronneberger vd. (2015) [10] | Biyomedikal görüntülerde piksel-düzeyli semantik segmentasyon yapmak | 27.722 parametreli hafif kodlayıcı-çözücü artık uzamsal kontrast iyileştirme modülüne (490 ton/S-eğrisi parametresiyle toplam 28.212) indirgemek |
| Vektörize Histogram / Türevlenebilir γ-CDF (v6.1) | Vickers (1996) [5]; Zuiderveld (1994) [6] | Kızılötesi AGC ve tıbbi görüntülemede sabit kurallı kontrast/plato eşitleme | Sert-kutulu vektörize histogram (scatter_add_) üzerine türevlenebilir γ-CDF ve parçalı-doğrusal ara değerleme kurarak parametreleri geri yayılımla öğrenmek |
| DR-Gate Artık Karışımı (v6.1) | He vd. (2016) [11] | Derin sinir ağlarında gradyan kaybolmasını önleyen kimlik (identity) kısa devresi | Sahnenin dinamik aralığına koşullu kimlik-koruyucu karışım ile dar-DR sahneleri bozmamak |
| Y-Cr-Cb Ayrıştırma ve Görev-Uyarlamalı 3-Kanal Üretimi (v6.1) | Klasik Y-Cr-Cb renk uzayı; görev-odaklı ton-eşleme bağlamında Lee vd. [8] ve Javidnia [9] | Video/görüntü işlemede parlaklık–renklilik ayrıştırması; ham termal veride görev-odaklı ton-eşleme | 29 parametre ile sıcak-nokta kuyruğunu koruyan 3-kanallı (Y, Cr, Cb) tensörü üretmek |
| Faster R-CNN ResNet-50 FPN v2 | Ren vd. [2]; Lin vd. [3]; Li vd. [4] | Görünür bant (COCO) görüntülerde çok-ölçekli iki aşamalı nesne tespiti | Tüm 4 modelde sabit referans omurga olarak tutup yalnızca ön-katman katkısını adil ölçmek |

### Tablo #2

| Veri Kümesi | Klasör Adı | Kare Sayısı | Video Sayısı | Kesişim / Rol |
|---|---|---|---|---|
| Eğitim (Train) | images_thermal_train | 9.767* (10.742 ham) | 133 | Model eğitimi (16-bit ∩ 8-bit dolu kare) |
| Doğrulama (Val) | images_thermal_val | 1.144 | 17 | train ∩ val = 0 (Eğitim hakemi) |
| Final Test | video_thermal_test | 2.151* (3.749 ham) | 6* (8 ham) | train ∩ test = 0, val ∩ test = 0 (yalnız uint16) |

### Tablo #3

| Model Adı | Girdi / Ön-Katman | Ek Param. | Epoch / Batch | Öğrenme Oranı (HDR / Det.) |
|---|---|---|---|---|
| 8bit_jpg_1 | Kamera 8-bit ISP JPG (Taban) | 0 | 50 / 8 | — / 2×10⁻⁴ |
| 8bit_minmax_1 | 16-bit → Doğrusal Min-Max (Taban) | 0 | 50 / 8 | — / 2×10⁻⁴ |
| v6_1 | 16-bit → LearnableYChromaHDRv61 | 29 | 50 / 8 | 5×10⁻³ / 2×10⁻⁴ |
| v5_2_2_1 | 16-bit → 8-Bant S + SpatialHDRUNet | 28.212 (U-Net: 27.722) | 50 / 8 | 5×10⁻³ (U-Net: 1×10⁻³) / 2×10⁻⁴ |

### Tablo #4

| İP No | İş Paketi Adı | Kimler Tarafından Gerçekleştirildiği | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar | Haftalar |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| İP No | İş Paketi Adı | Kimler Tarafından Gerçekleştirildiği | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
| 1 | Zorunlu ders seminerlerine katılım (Hukuk, Sınai Mülkiyet, Girişimcilik, TSE, SDG, Etik) ve değerlendirme sınavlarının (Quiz 1–6) tamamlanması | Cavit ÖZGEN (İş Paketi Lideri) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 2 | Danışman görüşmesi ile çalışma alanına karar verilmesi, proje konusunun belirlenmesi ve ön literatür araştırması | Cavit ÖZGEN (İş Paketi Lideri) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 3 | Seçilen konu üzerine derinleştirilmiş araştırma, çalışma planlaması ve FLIR ADAS v2 (16-bit/8-bit) veri setinin temini | Cavit ÖZGEN (İş Paketi Lideri) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 4 | Proje amacı ve ilerleyişine ilişkin danışman ön sunumu, yol haritasının kesinleştirilmesi ve yazılım/eğitim altyapısının kurulması | Cavit ÖZGEN (İş Paketi Lideri) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 5 | Taban modellerin (8bit_jpg, 8bit_minmax) ve öğrenilebilir TermalHDR ön-katman iterasyonlarının (v1–v5.2.2) eğitilmesi | Cavit ÖZGEN (İş Paketi Lideri) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 6 | Metodolojik denetim, video sızıntısı ve kod hatalarının giderilmesi (v6.1), resmi sızıntısız FLIR ADAS v2 4-model final eğitimi | Cavit ÖZGEN (İş Paketi Lideri) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 7 | Bağımsız test kümesi (video_thermal_test) değerlendirmesi, istatistiksel doğrulama, Turnitin kontrolü, raporlama ve teslim | Cavit ÖZGEN (İş Paketi Lideri) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

### Tablo #5

| Kod | Risk Tanımı | Olasılık / Etki | Önleyici ve Düzeltici Tedbirler (B Planı) |
|---|---|---|---|
| R1 | Veri bölünmesinde ardışık video karelerinin eğitim ve doğrulama kümelerine sızarak metrikleri yapay şişirmesi | Yüksek / Kritik | Resmi FLIR ADAS v2 video-ayrık 3-parçalı bölünmesine (train/val/test, %0 çakışma) geçilmesi ve kodda overlap==0 doğrulama koşulu eklenmesi |
| R2 | Google Colab L4/A100 GPU oturum kopması veya hesaplama birimi (CU) bütçesinin 4×50 epoch eğitimde tükenmesi | Yüksek / Yüksek | Her epoch sonunda Drive'a *_resume.pt kaydı, AMP karma duyarlılık kullanımı ve final test çıkarımının predictions_cache ile aşamalı Colab GPU koşusu |
| R3 | Öğrenilebilir ön-katman parametrelerinin sınır değerlere dayanması, gradyan kaybolması veya aşırı uyum (overfitting) | Orta / Yüksek | Yalnızca 29 parametreli fizik-esinli v6.1 tasarımı, genişletilmiş parametre sınırları, DR-Gate artık karışımı ve 11/11 aktif gradyan birim testi |
| R4 | Farklı epoch veya güven eşiği nedeniyle modeller arasında adil olmayan kıyaslama yapılması | Orta / Kritik | Tüm 4 modelde özdeş 50-epoch takvimi, eşikten bağımsız *_best_molrp.pt ve *_last.pt seçim kuralı, lrp_conf_threshold=0.50 ayrımı |
| R5 | Yüksek dinamik aralıklı (HDR/hotspot) sahneleri iyileştirirken dar-DR normal sahnelerde kontrast kaybı oluşması | Orta / Orta | DR-Gate kimlik-koruyucu artık karışımı (1−g)·x_lin + g·CDF kullanımı ve 7 ayrı dinamik aralık diliminde performans izleme |
| R6 | Eğitim sürelerinin uzaması sonucu rapor yazımı ve Turnitin benzerlik kontrolünün teslim tarihine sıkışması | Orta / Yüksek | Sayısal sonuç gerektirmeyen tüm rapor bölümlerinin eğitimle paralel tamamlanması, şablon-uyumlu otomatik .docx üretimi ve erken Turnitin taraması |
| R7 | Yerel bilgisayar, Google Drive ve Colab ortamları arasında kod/ağırlık sürüm tutarsızlığı veya veri kaybı | Düşük / Orta | GitHub sürüm kontrolü (Cavvit/TermalHDR), sürüm etiketli kod yamaları ve eski deney ağırlıklarının ayrı klasörlerde salt-okunur arşivlenmesi |

### Tablo #6

| Değişiklik | Ortaya Çıkan Öngörülmemiş Sorun | Uygulanan Mühendislik Çözümü ve Doğrulama |
|---|---|---|
| D1. Veri Bölünmesi | Rastgele kare bölünmesinde doğrulama kümesindeki 117/117 video sekansının (1.465/1.465 kare) eğitim kümesiyle çakıştığı ve skorları yapay şişirdiği doğrulandı. | Teledyne FLIR resmi sunucusundan eksik images_thermal_val (1.144 kare) ve video_thermal_test (3.749 kare) CRC32 doğrulamasıyla indirildi; %0 video sızıntılı 3-split ve split_mode='sequence' zorunluluğu getirildi. |
| D2. v6.0 → v6.1 Mimari Revizyon | v6.0 analizinde 31×31 yerel bloğun ölü kaldığı (0,0237), üç parametrenin üst/alt sınıra dayandığı ve sondaki y_sharp germesinin dar-DR sahneleri bozduğu saptandı. | LearnableYChromaHDRv61 (29 param) tasarlandı: ölü blok ve y_sharp kaldırıldı, DR-Gate kimlik-koruyucu artık karışımı ve batched vektörize CDF eklendi. GTX 1660 Ti tekrarlanabilir ölçümünde (FP32, B=1, 512×640, sentetik 14-bit dağılım) ileri geçiş 11,21 ms'den 6,33 ms'ye (%43,5 ileri geçiş hızlanması; ileri+geri 28,16 → 19,84 ms, %29,5) indi. |
| D3. LRP Eşiği ve Adil Seçim | evaluate_detector() içinde 0,25 güven eşiğinin uLRP@0.50 olarak etiketlendiği ve farklı epoch/cooldown karşılaştırmalarının yanıltıcı olduğu görüldü. | lrp_conf_threshold=0.50 parametresi ayrıldı, eşikten bağımsız *_best_molrp.pt checkpoint kaydı eklendi ve 4 modelin tamamı soğutmasız özdeş 50-epoch takvimine alındı. |
| D4. Düzenlileştirme Hatası | Palet düzenlileştirme kaybının hem katman içinde hem eğitim döngüsünde çift çarpıldığı (0,02×0,01=0,0002) kod incelemesinde tespit edildi. | train_compare.py içine reg_loss_is_prescaled=True bayrağı eklenerek çift ölçekleme hatası kapatıldı. |
| D5. İstatistiksel Test | Kare-bazlı bootstrap analizinin ardışık video kareleri arasındaki otokorelasyonu ihmal ettiği; ayrıca ilk bootstrap p-değerinin sıfır hipotezi altında permütasyon testi olmadığı ve sıfır-GT videolarda MR^-2 değerinin 0,0 yazıldığı belirlendi. | eval_literature_final.py içine video kümesi düzeyinde eşleştirilmiş bootstrap (--sequence-bootstrap), eşleştirilmiş küme tam permütasyon p-değeri ve sıfır-GT için N/A koruması eklendi; tüm düzeltmeler test_hdr_pipeline.py (21/21 başarılı, pycocotools dahil) ile doğrulandı. |
| D6. Test Verisi 8-Bit Kusuru | Final test öncesi require_high_bit=True koruması, Teledyne FLIR ADAS v2 video_thermal_test/analyticsData içindeki 2/8 videonun (1.598/3.749 kare = %42,6) gerçek 16-bit yerine uint8 (0–255) TIFF olarak paketlendiğini yakaladı. | eval_literature_final.py ve eval_high_dr.py içine TIFF başlık tabanlı --only-high-bit filtresi ile 2.151 kare / 6 video bütünlük kilidi eklendi; ön-kayıt belgesi (pre-final-test-v3) güncellenerek test sıfır sızıntıyla donduruldu. |

### Tablo #7

| Model (Ep50) | mAP @0.5 | mAP @50:95 | moLRP Score ↑ | μLRP @0.50 ↑ | VRU μLRP ↑ | person MR⁻² ↓ | FP @0.50 ↓ | BG @0.50 ↓ | AP_S |
|---|---|---|---|---|---|---|---|---|---|
| 8bit_jpg_1_ep50 | 59,08 | 35,41 | 30,41 | 38,52 | 36,70 | %41,55 | 3.412 | 1.794 | 50,85 |
| 8bit_minmax_1_ep50 | 59,45 | 35,27 | 30,84 | 38,28 | 35,84 | %41,47 | 3.348 | 1.755 | 52,41 |
| v5_2_2_1_ep50 | 58,28 | 35,92 | 30,71 | 38,85 | 36,83 | %41,11 | 3.222 | 1.652 | 50,22 |
| v6_1_ep50 | 60,55 | 36,87 | 31,43 | 38,90 | 36,83 | %41,48 | 3.409 | 1.800 | 52,44 |

### Tablo #8

| Model (Ep50) | mAP @0.5 | mAP @50:95 | moLRP Score ↑ | μLRP @0.50 ↑ | VRU μLRP ↑ | person MR⁻² ↓ | FP @0.50 ↓ | BG @0.50 ↓ | AP_S |
|---|---|---|---|---|---|---|---|---|---|
| 8bit_jpg_1_ep50 | 38,40 | 23,98 | 22,30 | 26,23 | 45,76 | %21,59 | 3.490 | 1.959 | 38,46 |
| 8bit_minmax_1_ep50 | 39,93 | 24,80 | 22,88 | 26,82 | 48,04 | %22,21 | 3.673 | 2.221 | 39,81 |
| v5_2_2_1_ep50 | 40,87 | 25,83 | 24,07 | 27,31 | 44,52 | %23,76 | 4.128 | 2.308 | 39,74 |
| v6_1_ep50 | 38,84 | 25,07 | 23,02 | 27,78 | 45,92 | %23,78 | 3.633 | 2.131 | 39,69 |

### Tablo #9

| Model (moLRP) | mAP @0.5 | mAP @50:95 | moLRP Score ↑ | person MR⁻² ↓ | AP_S |
|---|---|---|---|---|---|
| 8bit_jpg_1_molrp | 38,95 | 24,27 | 22,13 | %21,16 | 38,89 |
| 8bit_minmax_1_molrp | 42,35 | 25,84 | 23,07 | %22,19 | 41,95 |
| v5_2_2_1_molrp | 42,92 | 26,91 | 24,19 | %23,46 | 42,04 |
| v6_1_molrp | 41,83 | 26,24 | 23,20 | %22,66 | 39,84 |

### Tablo #10

| Model / Karşılaştırma | Ek Param. | Test mAP @50:95 | moLRP / μLRP@0.50 | Test FP @0.50 ↓ | Mühendislik Rolü ve İstatistiksel Durum |
|---|---|---|---|---|---|
| 8bit_jpg_1_ep50 (Kapalı-kutu ISP) | 0 | 23,98 | 22,30 / 26,23 | 3.490 | Referans kamera ISP tabanı; en düşük genel FP (3.490) ve genel person MR⁻² (%21,59), ancak zorlu düşük-kontrastlı videolarda ciddi düşüş. |
| 8bit_minmax_1_ep50 (Doğrusal 16→8) | 0 | 24,80 | 22,88 / 26,82 | 3.673 | Parametresiz ham 16-bit taban; genel mAP@0.5'te 2. (%39,93, v6_1'in önünde), VRU μLRP (48,04) ve robust_hdr/high_dr_top20 mAP lideri. |
| v5_2_2_1_ep50 (8-Bant + UNet) | 28.212 | 25,83 | 24,07 / 27,31 | 4.128 | Genel mAP@0.5 (%40,87), mAP@50:95 (+1,85 vs JPG), moLRP ve hotspot_top10 lideri (best_molrp: 26,91); bedeli +495 ek FP (vs v6_1). |
| v6_1_ep50 (Y-ChromaFast) | 29 | 25,07 | 23,02 / 27,78 | 3.633 | Operasyonel μLRP@0.50 (27,78), normal_dr (51,15) ve en düşük LOC hatası (481) lideri; 6,33 ms ileri geçiş, ~973× daha hafif. |
| Birincil Hipotez: v6_1 − 8bit_jpg | 29 vs 0 | +1,084 | +0,720 / +1,546 | +143 (+333 TP) | LOVO: 6/6 pozitif (bireysel: 3/6); %95 CI [-0,308, +10,571]; havuzlanmış permütasyon p=0,2188 (ağırlıksız sign-flip p=0,46875) → inconclusive. |

### Tablo #11

| BM SDG Amacı | İlgili Alt Hedef | TermalHDR Projesinin Somut Katkısı |
|---|---|---|
| SDG 3: Sağlıklı ve Kaliteli Yaşam | Hedef 3.6 (Trafik kazası ölümlerinin azaltılması) | Gece, sis, duman ve sıcak-noktalı (HDR) sürüş koşullarında yaya ve bisikletli (VRU) tespit güvenilirliğini koruma potansiyeli sunarak önlenebilir trafik ölümleri ve yaralanmaların azaltılmasına katkı sağlamayı hedefler. |
| SDG 9: Sanayi, Yenilikçilik ve Altyapı | Hedef 9.4 ve 9.5 (Kaynak-verimli yenilikçi teknoloji) | Ağır omurga büyütme veya kapalı-kutu ISP yongası yerine 29 parametreli açık kaynak yazılım ön-katmanı ile düşük maliyetli, yüksek verimli bir algılama inovasyonu sunar. |
| SDG 11: Sürdürülebilir Şehirler ve Topluluklar | Hedef 11.2 (Güvenli ve erişilebilir ulaşım sistemleri) | Akıllı şehir ulaşımı, toplu taşıma ve sürücü destek sistemlerinde (ADAS) düşük görünürlükte savunmasız yol kullanıcılarının tespitine destek olarak kentsel ulaşım güvenliğini güçlendirmeyi hedefler. |
| SDG 12: Sorumlu Üretim ve Tüketim | Hedef 12.2 (Doğal kaynakların verimli kullanımı) | Mevcut LWIR kameralardan ve orta seviye gömülü GPU'lardan yazılım katmanıyla ek bilgi çıkarma potansiyeli sunarak donanım yenileme ihtiyacını ve elektronik atık (e-atık) oluşumunu azaltmayı hedefler. |
| SDG 13: İklim Eylemi | Hedef 13.1 ve 13.2 (Düşük karbon ve iklim direnci) | Hafif ön-katman yapısı (6,33 ms, 29 param), hesaplama kaynaklarının verimli kullanılması açısından potansiyel sunar; enerji tüketimi ve karbon ayak izi üzerindeki gerçek etkinin ayrıca ölçülmesi gerekir. İHA tabanlı güneş santrali (GES) sıcak-nokta denetimi ve orman yangını erken tespiti, hedef saha doğrulaması gerektiren potansiyel kullanım alanlarıdır. |

### Tablo #12

| Tez Bölümleri | Tezin Benzerlik Oranı (%) | Maksimum Oran (%) |
|---|---|---|
| Giriş | [Turnitin sonrası yazılacak] | 30 |
| Kuramsal Temeller | [Turnitin sonrası yazılacak] | 30 |
| Materyal ve Metot | [Turnitin sonrası yazılacak] | 35 |
| Araştırma Bulguları ve Tartışma | [Turnitin sonrası yazılacak] | 20 |
| Sonuçlar | [Turnitin sonrası yazılacak] | 20 |
| Tezin Geneli | [Turnitin sonrası yazılacak] | 25 |
