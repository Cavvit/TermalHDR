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

GİRİŞ	7

LİTERATÜR ARAŞTIRMASI	10

MATERYAL ve YÖNTEM	13

İŞ PLANI	17

RİSK YÖNETİMİ	19

DEĞİŞİKLİK YÖNETİMİ	20

BULGULAR ve TARTIŞMA	22

SONUÇLAR ve ÖNERİLER	29

PROJENİN SÜRDÜRÜLEBİLİR KALKINMA İLE İLİŞKİSİ	32

PROJENİN ETİK AÇIDAN DEĞERLENDİRİLMESİ	33

PROJENİN HUKUKİ AÇIDAN DEĞERLENDİRİLMESİ	34

PROJENİN SAĞLIK, ÇEVRE ve GÜVENLİK ÜZERİNDEKİ ETKİLERİ	36

KAYNAKÇA	38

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

Şekil 1. TermalHDR uçtan uca sistem mimarisi ve klasik 8-bit ISP akışı ile karşılaştırması	14

Şekil 2. Öğrenilebilir Termal HDR ön-katman mimarileri: v6.1 ve v5.2.2.1	15

Şekil 3. Simetrik Ep50 modellerinin resmi doğrulama ve bağımsız final test karşılaştırması	23

Şekil 4. Bağımsız final testte 7 dinamik aralık dilimi boyunca moLRP-Score ve μLRP@0.50 profili	25

Şekil 5. Bağımsız final testte TIDE-benzeri hata ayrıştırması ve yaya MR⁻² güvenlik eğrisi	26

Şekil 6. Bağımsız 6 test videosunda bireysel mAP@0.5:0.95 dağılımı ve bootstrap %95 güven aralıkları	27

TABLOLAR DİZİNİ

Tablo 1. TermalHDR Ön-Katman Bileşenlerinin Literatür Kökeni ve Entegrasyonu	11

Tablo 2. Resmi FLIR ADAS v2 Sızıntısız 3-Parçalı Veri Bölünmesi	13

Tablo 3. Adil 4-Model Deney Matrisi ve Temel Eğitim Hiperparametreleri	15

Tablo 4. İş Planı – Zaman Çizelgesi (14 Hafta)	17

Tablo 5. Proje Risk Yönetimi Matrisi ve Alınan Önlemler	19

Tablo 6. Proje Sürecinde Gerçekleştirilen Değişiklik Yönetimi Kayıtları	20

Tablo 7. Resmi Doğrulama Kümesi (Val: 1.144 Kare, 17 Video) Simetrik Ep50 Karşılaştırması	22

Tablo 8. Bağımsız Final Test (Test: 2.151 Gerçek 16-Bit Kare, 6 Video, 5 Aktif Sınıf) Simetrik Ep50 Karşılaştırması	23

Tablo 9. Bağımsız Final Test Eşikten Bağımsız En İyi moLRP (*_best_molrp) İkincil Karşılaştırması	24

Tablo 10. Bağımsız Final Testte Mimari Ödünleşim ve Ön-Kayıtlı İstatistiksel Doğrulama Özeti	27

Tablo 11. TermalHDR Projesinin BM Sürdürülebilir Kalkınma Amaçları (SDG) ile İlişkisi	32

Tablo 12. Turnitin Benzerlik Oranları Beyan Tablosu	33

ÖZET

Uzun dalga kızılötesi (LWIR, 8–14 µm) termal kameralar, karanlık, sis, duman ve karşı far parlaması gibi koşullarda harici ışık olmadan görüntü alabilir. Soğutmasız LWIR sensörler sahnedeki ısıl ışınımı 14 veya 16-bit ham veri olarak üretir. Buna karşın yaygın derin öğrenme tabanlı nesne tespit ağları 8-bit görüntüler için geliştirilmiştir. Ham verinin kapalı-kutu 8-bit kamera ISP/AGC algoritmalarıyla sıkıştırılması, özellikle aşırı sıcak noktalar içeren yüksek dinamik aralıklı (HDR) sahnelerde yaya, bisikletli ve araç kontrastının zayıflamasına yol açar.

Bu çalışmada, 14/16-bit ham termal görüntüleri nesne tespit kaybından gelen gradyanlarla uçtan uca dönüştüren iki öğrenilebilir HDR ön-katmanı (TermalHDR) tasarlanmıştır. İlk model olan v6.1 (Y-ChromaFast), 29 parametre ve 6,33 ms ön-katman ileri geçiş süresine sahip fizik-esinli bir modüldür. İkinci model olan v5.2.2.1 ise 8-bantlı öğrenilebilir S-eğrisini 27.722 parametreli hafif bir uzamsal ağ (SpatialHDRUNet) ile birleştirir ve toplam 28.212 ön-katman parametresi içerir. Bu iki model ile 8-bit kamera JPG ve parametresiz doğrusal min–max tabanları aynı Faster R-CNN ResNet-50 FPN v2 omurgasıyla eğitilmiştir. Eğitim, video sızıntısız resmi FLIR ADAS v2 bölünmesinde (9.767 eğitim, 1.144 doğrulama karesi) 50 epoch sürmüştür. Bağımsız final testi, 8-bit kaydedildiği saptanan iki videonun elenmesiyle doğrulanan 2.151 gerçek 16-bit kare (6 video, 5 aktif sınıf) üzerinde tek seferde yapılmıştır.

Resmi doğrulama kümesinde (1.144 kare, 17 video) v6.1 modeli havuz metriklerinde öne çıkmıştır (mAP@0.5:0.95 = %36,87; moLRP = 31,43; μLRP@0.50 = 38,90; VRU μLRP'de v5.2.2.1 ile eşit 36,83). Ancak 17 videonun eşit ağırlıkla sınandığı sign-flip testinde fark anlamlı çıkmamıştır (9/17, p = 0,9694). Bağımsız 16-bit testte ise ön-kayıtlı birincil karşılaştırma olan v6_1_ep50 − 8bit_jpg_1_ep50 farkı +1,084 mAP@0.5:0.95 puanıdır (25,07'ye karşı 23,98). LOVO analizinde 6/6 pozitif kalınmasına rağmen bireysel video kazanımı 3/6'dır. Video-kümeli %95 güven aralığı [-0,308, +10,571] ve permütasyon p-değeri 0,2188 olduğu için fark istatistiksel olarak kesinleşmemiştir.

Aynı bağımsız testte genel sıralama lideri v5_2_2_1_ep50 olmuştur (mAP@0.5 = %40,87; mAP@0.5:0.95 = %25,83; moLRP = 24,07). Parametresiz 8bit_minmax_1_ep50 tabanı genel mAP@0.5'te v6.1'i geçmiş (%39,93'e karşı %38,84) ve aşırı HDR dilimlerinde (robust_hdr_top20, high_dr_top20) birinci olmuştur. v6_1_ep50 ise sabit eşikli μLRP@0.50'de (27,78) en iyi skoru almıştır. Bu modelin yanlış pozitif sayısı v5.2.2.1'den 495 azdır (3.633'e karşı 4.128; JPG: 3.490) ve ön-katman gecikmesi düşüktür (GTX 1660 Ti: 6,33 ms; Colab tam sistem: ~20,1 FPS). Tek eğitim tohumu, 6 test videosu ve eksik dondurulmuş-başlangıç ablasyonu göz önüne alındığında genel bir 16-bit üstünlüğü iddia edilmez.

Anahtar Kelimeler: Termal nesne tespiti, LWIR, yüksek dinamik aralık (HDR), 14/16-bit ham radyometrik görüntüleme, öğrenilebilir ön-katman, FLIR ADAS v2, Faster R-CNN, LRP.

GİRİŞ

1.1. Problemin Tanımı ve Termal Görüntülemenin Mühendislik Önemi

Sürücü destek sistemleri (ADAS), otonom araçlar, arama-kurtarma amaçlı insansız hava araçları (İHA) ve tesis denetiminde çevreyi doğru algılamak temel bir mühendislik problemidir. Görünür ışık bandında (RGB, 400–700 nm) çalışan kameralar yüksek çözünürlük ve ayrıntılı doku bilgisi verir. Ancak performansları doğrudan ortam ışığına ve hava koşullarına bağlıdır. Gece sürüşü, karşıdan gelen far parlaması, sis, yağmur, duman veya sert gölge geçişlerinde RGB kameraların tespit doğruluğu hızla düşer. Bu koşullarda yaya ve bisikletli gibi savunmasız yol kullanıcılarının (VRU) geç fark edilmesi ciddi kaza riski doğurur.

Uzun dalga kızılötesi (LWIR, 8–14 µm) termal kameralar pasif çalışır ve harici bir ışık kaynağına ihtiyaç duymaz. Nesnelerin kendi sıcaklıkları ve yüzey emisiviteleri doğrultusunda yaydıkları ısıl ışınımı ölçerler. Bu özellik sayesinde tam karanlıkta, duman veya ince sis arkasında ve şiddetli karşı ışıkta bile canlıları ve sıcak araç parçalarını ayırt edebilirler. Soğutmasız mikrobolometre sensörlerinin ucuzlaması ve gömülü yapay zekâ kartlarının yaygınlaşmasıyla LWIR kameralar savunma alanının dışına çıkıp otomotiv güvenliği, güneş santrali denetimi ve iş güvenliği uygulamalarında da kullanılmaya başlanmıştır.

1.2. 14/16-Bit Ham Radyometrik Veri ile 8-Bit ISP Sıkıştırma Darboğazı

Soğutmasız LWIR sensörler, sahnedeki ışınım farklarını piksel başına 14-bit veya 16-bit derinliğinde (16.384 ile 65.536 arası ayrık seviye — DN) ham veri olarak kaydeder. Bu geniş dinamik aralık sayesinde aynı karede çok sıcak bir araç egzozu veya fren diski ile düşük kontrastlı uzak bir yaya bilgi kaybı olmadan temsil edilebilir. Buna karşın Faster R-CNN ve YOLO gibi yaygın derin nesne tespit mimarilerinin neredeyse tamamı 8-bit (0–255) üç kanallı görüntüler için geliştirilmiştir.

Pratikte 14/16-bit ham termal veriyi 8-bit dedektör girdisine dönüştürmek için kameranın dahili görüntü sinyal işlemcisi (ISP) ve otomatik kazanç kontrolü (AGC) ya da basit doğrusal min–max ölçeklemesi kullanılır. Bu aşamada iki temel sorun ortaya çıkar. İlk olarak, ticari kamera ISP/AGC algoritmaları kapalı-kutu çalışır. Bu algoritmalar nesne tespit ağının öznitelik çıkarımına göre değil, insan gözünün rahat izlemesine göre ayarlanmıştır. İkinci olarak, aşırı sıcak noktalar (hotspot) veya çok geniş sıcaklık aralığı içeren karelerde 16.384+ seviyenin sabit kurallarla 256 seviyeye sıkıştırılması orta sıcaklık bandındaki yaya, bisikletli ve araçları birkaç gri tona hapseder. Sonuçta yerel kenar kontrastı düşer ve detay kaybı oluşur.

Termal nesne tespitini iyileştirmeye çalışan çalışmaların çoğu, girdideki bu kaybı düzeltmek yerine daha ağır dedektör omurgaları kullanmaya veya RGB–Termal sensör füzyonuna yönelir. Çoklu sensör füzyonu donanım maliyetini, kalibrasyon yükünü ve güç tüketimini artırır. Ağır omurgalar ise gömülü cihazlarda gecikmeyi büyütür. Oysa bilgi kaybı doğrudan ham verinin sıkıştırıldığı giriş aşamasında oluşur. Bu katmanı tespit kaybıyla uçtan uca eğitilebilir hafif bir ön-işleme modülü olarak tasarlamak daha doğrudan ve düşük maliyetli bir yaklaşımdır.

1.3. Projenin Amacı ve Önerilen Yaklaşım

Bu projenin amacı, 14/16-bit ham LWIR termal görüntüler için hafif bir HDR ön-katmanı (TermalHDR / HDR-IRNet) geliştirmektir. Ön-katman, kapalı-kutu kamera ISP katmanına bağlı kalmadan nesne tespit ağıyla birlikte uçtan uca eğitilir ve mevcut 8-bit tabanlarla aynı koşullarda karşılaştırılır. Önerilen yapıda, Faster R-CNN ResNet-50 FPN v2 omurgasının girişine yerleştirilen ön-katman, geri yayılım sırasında tespit kaybından aldığı gradyanlarla ham radyometrik dağılımı dedektöre uygun 3-kanallı tensöre dönüştürür.

Çalışmada iki farklı karmaşıklık düzeyinde ön-katman tasarlanmıştır. İlk yaklaşım olan v6.1 (Y-ChromaFast), 29 öğrenilebilir parametre içeren fizik-esinli bir sinyal işleme katmanıdır. Bu katman vektörize histogram ve türevlenebilir birikimli dağılım fonksiyonu (γ-CDF) eşlemesi, dinamik aralık kapılı (DR-Gate) artık karışımı, çok-ölçekli detay güçlendirme ve parlaklık–renklilik (Y-Cr-Cb) ayrıştırmasıyla sıcak-nokta kuyruklarını kırpmadan korur. Yerel GTX 1660 Ti GPU üzerinde ön-katman ileri geçişi ortalama 6,33 ms sürer (medyan 6,31 ms; 157,9 FPS). İkinci yaklaşım olan v5.2.2.1 ise 8-bantlı öğrenilebilir S-eğrisi ton eşleyiciyi 27.722 parametreli hafif bir uzamsal düzeltme ağıyla (SpatialHDRUNet; toplam 28.212 ön-katman parametresi) birleştirir.

Maliyet ve uygulanabilirlik açısından bakıldığında, özel ISP yongaları satın almak veya dedektör omurgasını büyütmek yerine mevcut bir dedektörün önüne 29 parametreli ve 6,33 ms gecikmeli bir yazılım katmanı eklemek ekonomik bir çözümdür. Böylece mevcut 14/16-bit termal kameraların ham dinamik aralığı ek donanım gerektirmeden kullanılabilir.

1.4. Projenin Kapsamı ve Değerlendirme İlkeleri

Deneyler, otomotiv ve gece algılamasında yaygın referans olarak kullanılan Teledyne FLIR ADAS v2 veri setinin ham 16-bit TIFF ve eşlenik 8-bit JPG görüntüleri üzerinde yürütülmüştür. Çalışma sırasında yapılan denetimlerde rastgele kare bölünmesinin ardışık video kareleri arasında veri sızıntısına yol açtığı ve skorları yapay olarak şişirdiği görülmüştür. Bu nedenle tüm nihai deneyler video sızıntısız resmi FLIR ADAS v2 bölünmesine taşınmıştır. Eğitim için 10.742 COCO karesinden kesişim ve dolu kare filtresiyle elde edilen 9.767 ortak kare (133 video), doğrulama için 1.144 kare (17 video) kullanılmıştır. Bağımsız final testi için ham 3.749 karelik video_thermal_test kümesi (8 video) alınmıştır. Test öncesi TIFF başlık kontrolünde 2 videonun (1.598 kare) 8-bit kaydedildiği görüldüğü için nihai değerlendirme, doğrulanan 2.151 gerçek 16-bit kare (6 video) üzerinde yapılmıştır.

Adil bir karşılaştırma için dört model (8bit_jpg_1, 8bit_minmax_1, v6_1 ve v5_2_2_1) aynı Faster R-CNN ResNet-50 FPN v2 omurgası, aynı hiperparametreler, aynı 50-epoch takvimi ve aynı kontrol noktası seçim kurallarıyla eğitilmiştir. Değerlendirme yalnızca genel mAP@0.5 ile sınırlı tutulmamıştır. 7 farklı dinamik aralık diliminde COCO metrikleri, konumlandırma–geri çağırma–kesinlik hatası (moLRP ve μLRP@0.50), TIDE hata ayrıştırması, yaya log-ortalama kaçırma oranı (MR⁻²) ve video kümesi düzeyinde eşleştirilmiş bootstrap analizi birlikte kullanılmıştır. Tüm kaynak kodlar açık kaynak olarak paylaşılmış, ayrıca etkileşimli TermalHDR Live Studio arayüzü geliştirilmiştir.

1.5. Raporun Organizasyonu

Bu rapor, Atatürk Üniversitesi Mühendislik Fakültesi Seçmeli Tasarım I şablonuna göre hazırlanmıştır. İkinci bölümde termal nesne tespiti, ham 14/16-bit ton eşleme ve FLIR ADAS v2 literatürü özetlenir. Üçüncü bölümde veri seti, önerilen ön-katman mimarileri, eğitim protokolü ve metrikler açıklanır. Dördüncü, beşinci ve altıncı bölümler sırasıyla 14 haftalık iş planı, risk yönetimi ve süreç içindeki teknik değişiklikleri kapsar. Yedinci ve sekizinci bölümlerde deneysel bulgular, istatistiksel sınırlar, sonuçlar ve gelecek çalışmalar ele alınır. Dokuzuncu ila on ikinci bölümlerde ise sürdürülebilir kalkınma, etik (Turnitin tablosu dâhil), hukuki çerçeve ve sağlık–çevre–güvenlik boyutları incelenir.

LİTERATÜR ARAŞTIRMASI

2.1. Termal Kızılötesi Nesne Tespiti ve FLIR ADAS v2 Karşılaştırma Çerçevesi

Derin öğrenme tabanlı nesne tespiti son on yılda iki aşamalı bölge önerili mimariler (Faster R-CNN) [2] ile tek aşamalı hızlı dedektörler (YOLO ailesi) ekseninde gelişmiştir. Uzak yayalar ve küçük trafik unsurları gibi çok ölçekli nesneleri daha iyi yakalamak için Özellik Piramit Ağı (FPN) [3] yaygın bir bileşen hâline gelmiştir. Li vd. [4] tarafından önerilen iyileştirmelerle güncellenen Faster R-CNN ResNet-50 FPN v2 mimarisi, yüksek konumlandırma doğruluğu ve kararlı transfer öğrenme davranışı nedeniyle akademik kıyaslamalarda sıkça tercih edilen bir referans omurgadır.

Otonom sürüş ve gece algılamasında uzun dalga kızılötesi (LWIR) nesne tespiti için temel ölçütlerden biri Teledyne FLIR ADAS v2 veri setidir [1]. Veri seti, eşzamanlı kaydedilmiş ham 16-bit ön-AGC TIFF kareleri ile kameranın 8-bit ISP çıktılarını ve 15 sınıflı etiketleri içerir. Literatürdeki skorlar karşılaştırılırken bir ayrıma dikkat etmek gerekir. FLIR ADAS v1/aligned alt kümesinde 3 ana sınıf (yaya, araç, bisiklet) için raporlanan skorlar, resmi çok-sınıflı (8 veya 15 sınıf) ve yalnızca termal FLIR ADAS v2 bölünmesindeki skorlarla doğrudan kıyaslanamaz. İki durumda sınıf sayısı ve bölme protokolü farklıdır. Ayrıca ardışık sürüş videolarından rastgele kare örneklemesi yapıldığında eğitim ve doğrulama kümeleri arasında sahne sızıntısı oluşur ve skorlar yapay olarak yükselir. Bu nedenle güncel çalışmalarda video sekanslarının ayrı tutulduğu resmi bölünmeler esas alınır.

2.2. Klasik Dinamik Aralık Sıkıştırma, Histogram Eşitleme ve Ton-Eşleme Yöntemleri

Ham 14/16-bit kızılötesi görüntülerin 8-bit aralığa indirilmesi, derin öğrenme öncesinde de kamera sinyal işleme (ISP/AGC) literatürünün başlıca konularından biri olmuştur. Standart küresel histogram eşitleme (HE), termal sahnelerde gökyüzü veya asfalt gibi geniş arka plan alanlarının histogramda yüksek tepecikler oluşturması yüzünden gürültüyü büyütür ve düşük kontrastlı hedefleri bastırır. Zuiderveld [6] tarafından geliştirilen Kontrast Sınırlı Uyarlanabilir Histogram Eşitleme (CLAHE), görüntüyü yerel karolara bölüp histogram tepeciklerini bir eşikle kırpar ve blok sınırlarını çift-doğrusal ara değerleme ile yumuşatır. CLAHE bugün tıbbi görüntülemeden hava görüntülerine kadar geniş bir alanda kullanılır.

Kızılötesi kameraların gerçek zamanlı donanım (FPGA/ISP) uygulamalarında ise Vickers [5] tarafından önerilen Plato Eşitleme (Plateau Equalization) temel bir referans olmuştur. Plato eşitleme, histogram kutularına üst tavan koyarak baskın arka plan piksellerinin tüm dinamik aralığı tüketmesini engeller ve histogram eşitleme ile histogram izdüşümünü tek çerçevede birleştirir. Fotoğrafçılık ve bilgisayar grafikleri tarafında Reinhard vd. [7] tarafından önerilen fotografik ton üretimi yaklaşımı, yüksek dinamik aralıklı (HDR) parlaklık değerlerini sigmoidal S-eğrisi benzeri sıkıştırma operatörleriyle koruyarak parlak bölgelerde detay kaybını azaltır. Ancak bu klasik yöntemlerin tamamı sabit veya elle ayarlanan parametrelere dayanır. Türevlenebilir olmadıkları için nesne tespit ağının kayıp fonksiyonuyla birlikte optimize edilemezler.

2.3. Ham 14/16-Bit Termal Görüntüler İçin Görev-Odaklı Öğrenilebilir Ton-Eşleme

Son yıllarda (2024–2025) ham radyometrik termal veriyi sabit ISP/AGC kurallarına bırakmak yerine, nesne tespiti veya derinlik kestirimi gibi alt görevlerin kaybıyla uçtan uca eğitilen ton-eşleme modülleri öne çıkmıştır. Lee vd. [8] tarafından önerilen Thermal Chameleon Network (TCNet), ham 14-bit radyometrik veride sabit sıcaklık ölçeklemesi yerine alt göreve uyarlanan bir ton-eşleme modülü geliştirmiş ve FLIR ADAS üzerinde performans artışı bildirmiştir. Javidnia [9] tarafından sunulan Görev-Odaklı Sinirsel Otomatik Kazanç Kontrolü (N-AGC) ise hafif bir U-Net kullanır. Bu ağ, ham 16-bit kareleri piksel başına öğrenilen kazanç ve kaydırma haritalarıyla 8-bit girdiye dönüştürür. Çalışmada iki aşamalı eğitimle klasik AGC yöntemlerinden daha iyi sonuç alınmıştır.

TermalHDR projesi bu araştırma hattında iki farklı tasarımı karşılaştırır. İlk tasarım olan v5.2.2.1, N-AGC benzeri hafif uzamsal U-Net yapısını (SpatialHDRUNet, 27.722 parametre; toplam 28.212 ön-katman parametresi) 8-bantlı öğrenilebilir S-eğrisi ton eşleyici ile birleştirir. İkinci tasarım olan v6.1 ise derin bir konvolüsyonel ön-ağ yerine klasik kızılötesi sinyal işleme adımlarını türevlenebilir biçimde birleştiren 29 parametreli bir katmandır. Bu yapı, aşırı uyum (overfitting) riskini sınırlarken 6,33 ms (medyan 6,31 ms) ön-katman gecikmesiyle düşük maliyetli bir alternatif sunar.

2.4. TermalHDR Ön-Katman Bileşenlerinin Literatür Kökeni ve Entegrasyonu

TermalHDR mimarisindeki her ön-katman bileşeni, görüntü işleme ve derin öğrenme literatüründe bilinen yapı taşlarının ham 14/16-bit termal nesne tespiti problemine uyarlanmasıyla oluşturulmuştur. Tablo 1, bu bileşenlerin dayandığı makaleleri, ilk kullanım alanlarını ve projeye nasıl entegre edildiğini özetler.

Tablo 1. TermalHDR Ön-Katman Bileşenlerinin Literatür Kökeni ve Entegrasyonu

2.5. Nesne Tespiti Değerlendirme Metrikleri ve Metodolojik Güvenilirlik

Nesne tespit modellerini yalnızca MS-COCO standardındaki [12] ortalama kesinlik (mAP@0.5 ve mAP@0.5:0.95) değerleriyle ölçmek yeterli değildir. Özellikle güvenlik odaklı sürüş senaryolarında bu metrikler yanlış pozitif yükünü, kutu konumlandırma sıkılığını ve güven eşiği davranışını gizleyebilir. Bu nedenle Oksuz vd. [13] tarafından geliştirilen Konumlandırma–Geri Çağırma–Kesinlik (LRP / moLRP) hatası, kutu örtüşme kalitesi ile yanlış pozitif ve yanlış negatif oranlarını tek bir ölçütte birleştirir. Bolya vd. [14] tarafından sunulan TIDE hata ayrıştırması ise toplam mAP kaybının sınıflandırma, konumlandırma, arka plan karışıklığı ve kaçırılan nesneler arasında nasıl dağıldığını gösterir. Yaya güvenliği için Dollár vd. [15] tarafından standartlaştırılan log-ortalama kaçırma oranı (MR⁻²) kullanılır. Bu çalışmada dört metrik grubu birlikte değerlendirilmiş ve video kümesi düzeyinde eşleştirilmiş bootstrap uygulanmıştır.

MATERYAL ve YÖNTEM

3.1. Veri Seti, Sızıntısız 3-Parçalı Bölünme ve Dinamik Aralık Dilimleri

Deneyler, Teledyne FLIR tarafından otomotiv ve gece algılaması için yayımlanan resmi FLIR ADAS v2 veri seti [1] üzerinde yürütülmüştür. Veri setindeki her sahne, soğutmasız LWIR mikrobolometre sensöründen alınan 512×640 çözünürlüğünde ham 16-bit TIFF görüntüsü ile aynı karenin dahili kamera ISP'sinden geçmiş 8-bit JPG eşleniğinden oluşur. Eğitimde trafik güvenliği açısından temel 8 nesne sınıfı (person, bike, car, motor, bus, truck, light, sign) kullanılmıştır. Ancak bağımsız gerçek 16-bit test kümesinde (2.151 kare, 6 video) bike, motor ve bus sınıflarına ait yer-gerçeği (GT) kutusu yoktur. Bu yüzden test sonuçları fiilen 5 aktif sınıf (person, car, truck, light, sign) üzerinden hesaplanmıştır. Dolayısıyla testteki savunmasız yol kullanıcısı (VRU) metriği yalnızca person sınıfını kapsar. Light ve truck sınıfları da belirli videolarda yoğunlaşmıştır.

Ardışık video karelerinin rastgele bölünmesinden doğan veri sızıntısını önlemek için resmi FLIR ADAS v2 üçlü bölünmesi kullanılmıştır. Eğitim, doğrulama ve test kümeleri arasında video sekansı kesişiminin sıfır olduğu doğrulanmıştır (Tablo 2). Bağımsız test kümesi (video_thermal_test) eğitim ve hiperparametre seçimi sırasında kullanılmamış, yalnızca final değerlendirmesine ayrılmıştır. Yüksek dinamik aralıklı (HDR) ve sıcak-noktalı sahnelerdeki farkları görmek için değerlendirme kareleri dinamik aralık (P99–P1), üst kuyruk doygunluğu ve yaya yoğunluğuna göre 7 alt dilime ayrılmıştır.

Tablo 2. Resmi FLIR ADAS v2 Sızıntısız 3-Parçalı Veri Bölünmesi

*Eğitim havuzundaki 10.742 COCO karesinden 16-bit TIFF ve 8-bit JPG eşleşmesi ile boş-GT filtresi sonrası 9.767 ortak dolu kare kullanılmıştır. Doğrulama kümesi (1.144 kare) 19 boş-GT karesini içerir. Test öncesi TIFF başlık kontrolünde test klasöründeki 2 videonun (1.033 kare ve 565 kare; toplam 1.598 kare, %42,6) gerçek 16-bit yerine 8-bit (0–255) TIFF olarak kaydedildiği görülmüştür. Bu nedenle bağımsız test, yalnızca yüksek bit derinliği doğrulanan 2.151 gerçek 16-bit kare (6 video, 256 boş GT karesi dahil, 5 aktif sınıf) üzerinde çalıştırılmıştır.

3.2. Uçtan Uca Sistem Mimarisi ve Referans Dedektör Omurgası

Önerilen TermalHDR yapısında, Şekil 1'de görüldüğü gibi kapalı-kutu 8-bit ISP/AGC adımı çıkarılarak 14/16-bit ham LWIR görüntüsü doğrudan türevlenebilir bir HDR ön-katmanına verilir. Bu katmandan çıkan 3-kanallı tensör Faster R-CNN ResNet-50 FPN v2 [2, 3, 4] omurgasına beslenir. Tüm modellerde ImageNet ön-eğitimli ResNet-50 omurgası kullanılmış, FPN, RPN ve ROI başlık katmanları ise COCO ön-eğitimi olmadan sıfırdan eğitilmiştir. Eğitim sırasında sınıflandırma, kutu regresyonu ve düzenlileştirme kayıplarından gelen gradyanlar hem dedektör ağırlıklarını hem de HDR ön-katmanının parametrelerini birlikte günceller. Tüm deneylerde giriş yeniden boyutlandırma sınırları kısa kenar 640 piksel, uzun kenar en fazla 800 piksel (min_size=640, max_size=800) ve eğitilebilir omurga katman sayısı 5 olarak sabitlenmiştir.

Şekil 1. TermalHDR uçtan uca sistem mimarisi ve klasik 8-bit ISP akışı ile karşılaştırması.

3.3. Öğrenilebilir Termal HDR Ön-Katman Mimarileri (v6.1 ve v5.2.2.1)

Çalışmada iki farklı karmaşıklık düzeyinde öğrenilebilir ön-katman geliştirilmiştir (Şekil 2). İlk mimari olan v6.1 (Y-ChromaFast), 29 öğrenilebilir parametre içeren fizik-esinli bir modüldür ve kodda LearnableYChromaHDRv61 sınıfı olarak uygulanmıştır. Girişteki 16-bit kare üzerinde 4×4 adımlı çeyreklik kestirimi (q_low=0,01, q_high=0,99) ve 128 kutulu vektörize yığın histogramı üzerine türevlenebilir γ-CDF ile parçalı-doğrusal ara değerleme (plato sınırı 0,05) uygulanır. Dar dinamik aralıklı temiz sahnelerin bozulmasını azaltmak için dinamik aralık kapılı (DR-Gate, alt sınır 0,15) artık karışım (1 − g)·x_lin + g·CDF kullanılır. Ardından yerel detay ve sıcak-nokta kuyruğu sinyalleri parlaklık (Y) ve renklilik (Cr, Cb) kanallarına aktarılarak 3-kanallı tensör oluşturulur. Ön-katman gecikmesi GTX 1660 Ti üzerinde CUDA Event ile tekrarlanabilir biçimde ölçülmüştür (sentetik 14-bit dağılım, FP32, B=1, 512×640, 30 ısınma + 100 ölçüm). İleri geçiş ortalama 6,33 ms (medyan 6,31 ms, 157,9 FPS), ileri+geri geçiş ise ortalama 19,84 ms sürer.

İkinci mimari olan v5.2.2.1 ise 8-bantlı öğrenilebilir S-eğrisi ton eşleyiciyi, 128 kutulu plato-tabanlı γ-CDF normalizasyonu (plato sınırı 0,08) ve 27.722 parametreli hafif bir uzamsal düzeltme ağıyla (SpatialHDRUNet: 16 kanal, 2× alt-örnekleme, artık bağlantı) birleştirir. SpatialHDRUNet dışındaki sahne-uyarlamalı MLP (352), derinlik-ayrılabilir yerel kontrast (80), 1×1 projeksiyon (33), S-eğrisi (16) ve 9 adet DDE/DR-Gate/artık parametresi eklendiğinde toplam ön-katman parametre sayısı 28.212 olur. Bu yapı küresel ton dağılımının yanında yerel komşuluk bilgisini de öğrenebilir.

Şekil 2. Öğrenilebilir Termal HDR ön-katman mimarileri: v6.1 (29 parametre) ve v5.2.2.1 (28.212 toplam / 27.722 SpatialHDRUNet parametresi).

3.4. Adil Karşılaştırma Protokolü, Eğitim Hiperparametreleri ve Donanım

Ön-katman katkısını hiperparametre veya eğitim süresi farkı olmadan ölçebilmek için dört modelin tamamı (8bit_jpg_1, 8bit_minmax_1, v6_1 ve v5_2_2_1) aynı koşullarda eğitilmiştir (Tablo 3). Metinde mimariler v6.1 ve v5.2.2.1 biçiminde, belirli eğitim koşuları ve ağırlıkları ise tablolardaki adlarıyla (ör. v6_1_ep50, v6_1_molrp) anılır. Tüm modellerde ImageNet ön-eğitimli Faster R-CNN ResNet-50 FPN v2 omurgası, 50-epoch takvimi ve AdamW optimize edicisi (weight_decay=1×10⁻⁴) kullanılmıştır. Öğrenme oranı ilk 2 epoch doğrusal ısınmayla artırılmış, ardından kosinüs eğrisiyle azaltılmıştır. Yığın boyutu 8'dir ve eğitimlerde otomatik karma duyarlılık (AMP) açıktır. Eğitimler ve final test çıkarımı Google Colab GPU ortamında (NVIDIA L4 ve A100) yapılmıştır. v6_1 koşusu Ep 1–38 arasında L4, Ep 39–50 arasında A100 üzerinde sürmüştür. Final testte tam sistem çıkarımı 512×640 girdiyle 18,6–20,8 FPS hızındadır. Yerel NVIDIA GTX 1660 Ti (6 GB VRAM) yalnızca kod doğrulama, ön-katman gecikme ölçümü (sentetik 14-bit dağılım, FP32, B=1, 512×640; v6.1: 6,33 ms, v6.0: 11,21 ms, v5.2.2.1: 16,38 ms) ve Live Studio için kullanılmıştır. Eğitim sonunda her model için en iyi eşiksiz moLRP ağırlığı ve 50. epoch son ağırlığı eşit kurallarla kaydedilmiştir.

Tablo 3. Adil 4-Model Deney Matrisi ve Temel Eğitim Hiperparametreleri

3.5. Değerlendirme Metrikleri ve Video-Bazlı İstatistiksel Doğrulama

Modeller literatürde yaygın dört değerlendirme metrik grubuyla ölçülmüştür. İlk grup, MS-COCO standardındaki [12] 101-noktalı mAP@0.5 ve mAP@0.5:0.95 metrikleridir (güven skoru ≥ 0,05). İkinci grupta Oksuz vd. [13] tarafından önerilen eşikten bağımsız moLRP ile 0,50 eşiğindeki μLRP@0.50 yer alır. Bunlara Bolya vd. [14] TIDE-benzeri hata ayrıştırması ve Dollár vd. [15] yaya log-ortalama kaçırma oranı (MR⁻², yer-gerçeği olmayan videolarda N/A) eklenmiştir. Ardışık video kareleri arasındaki bağımlılığı hesaba katmak için %95 güven aralıkları video kümesi düzeyinde eşleştirilmiş bootstrap ile, p-değerleri ise eşleştirilmiş küme tam permütasyon testiyle hesaplanmıştır.

3.6. Yazılım Altyapısı, Doğrulama Testleri ve TermalHDR Live Studio

Veri yükleme, HDR katmanları, eğitim ve değerlendirme kodları Python 3 ve PyTorch tabanlı modüler bir paket (termalhdr) olarak hazırlanmış ve açık kaynak GitHub deposunda paylaşılmıştır. Ön-katman gradyan akışı, maskeli GT eşleştirmesi, boş-GT yanlış pozitif sayımı, sıfır-GT MR⁻² koruması, eşik ayrımı ve video sızıntısız bölme kuralları 21 otomatik birim testiyle (pycocotools çapraz kontrolü dahil, 21/21 başarılı) doğrulanmıştır. Final testi öncesinde kod tabanı ve tek birincil hipotez ön-kayıt belgesi git sürüm etiketiyle kilitlenmiş, test çıktıları da ayrı bir etiketle arşivlenmiştir. Ayrıca yerel GTX 1660 Ti üzerinde modelleri görsel olarak karşılaştırmak için web tabanlı TermalHDR Live Studio arayüzü geliştirilmiştir.

İŞ PLANI

Bu bölümde projenin 2026–2027 Güz Yarıyılı boyunca yürütülen 14 haftalık (28 Eylül 2026 – 3 Ocak 2027) iş planı, iş paketleri ve sorumluluk dağılımı sunulur. Proje bireysel olarak yürütüldüğünden tüm iş paketlerinde uygulama, doğrulama ve raporlama sorumluluğu iş paketi lideri olarak proje yürütücüsü tarafından üstlenilmiştir.

4.1. İş Planı – Zaman Çizelgesi

İlk üç hafta (28 Eylül – 18 Ekim 2026) bölümün düzenlediği zorunlu seminerlere ayrılmıştır. Bu seminerler İş Hukuku, Sınai Mülkiyet, Girişimcilik ve İnovasyon, TSE Standardizasyon, Sürdürülebilir Kalkınma, Araştırma Projesi Yazımı ve Bilimsel Etik konularını kapsamış, değerlendirme sınavları (Quiz 1–6, son sınav 15 Ekim 2026) da bu dönemde tamamlanmıştır. Dördüncü ve beşinci haftalarda danışman öğretim üyesiyle yapılan görüşmelerde çalışma alanı ve proje konusu belirlenmiştir. Sonraki haftalarda sırasıyla derinleştirilmiş literatür araştırması, veri seti temini, danışman ön sunumu, derin öğrenme model eğitimleri, metodolojik denetim/hata giderme ve nihai test süreçleri yürütülmüştür.

Tablo 4. İş Planı – Zaman Çizelgesi (14 Hafta)

Takvim Açıklaması: Tablo 4'teki haftalar 2026–2027 Güz Dönemi akademik takvimine karşılık gelir. 1–3. haftalar (28 Eylül–18 Ekim 2026) zorunlu ders seminerleri ve değerlendirme sınavlarına, 4–5. haftalar (19 Ekim–1 Kasım 2026) danışman görüşmesi ve konu belirlemeye ayrılmıştır. 6–7. haftalarda (2–15 Kasım 2026) derinleştirilmiş araştırma ve veri seti seçimi, 8–10. haftalarda (16 Kasım–6 Aralık 2026) danışman ön sunumu ve yazılım/eğitim altyapısı kurulumu yapılmıştır. 11–12. haftalar (7–20 Aralık 2026) ilk model eğitimleri ve mimari iterasyonlarla geçmiştir. 13. haftada (21–27 Aralık 2026) metodolojik denetim, hata giderme, resmi sızıntısız 4-model final eğitimi ve bağımsız test değerlendirmesi tamamlanmıştır. 14. hafta (28 Aralık 2026–3 Ocak 2027) ise Turnitin benzerlik kontrolü, son revizyon ve rapor teslimi için planlanmıştır.

RİSK YÖNETİMİ

TermalHDR projesinde veri bölünmesi, Colab GPU bütçesi, ön-katman kararlılığı ve değerlendirme protokolü kaynaklı başlıca teknik riskler ile uygulanan önleyici ve düzeltici tedbirler Tablo 5'te özetlenmiştir.

Tablo 5. Proje Risk Yönetimi Matrisi ve Alınan Önlemler

Risk matrisi 14 haftalık çalışma takvimi boyunca canlı olarak takip edilmiştir. Özellikle R1 (video sızıntısı) ve R4 (eşik/epoch yanlılığı) riskleri deneysel denetim aşamasında gerçekleşmiş, ilgili düzeltici eylemler hemen devreye alınmıştır. Bu sürecin ayrıntıları sonraki bölümde (Değişiklik Yönetimi) verilmiştir.

DEĞİŞİKLİK YÖNETİMİ

6.1. Öngörülmeyen Bulgular ve Kod–Metodoloji Denetimi

Projenin ilk uygulama aşamalarında (11–12. haftalar) eğitilen taban modeller ve v1–v6.0 ön-katman denemeleri, rastgele kare bölünmesi (seed=42) üzerinde %77,75 mAP@0.5 düzeyine ulaşan yüksek skorlar üretmiştir. Ancak bu kazanımların gerçek saha genellemesini yansıtıp yansıtmadığını kontrol etmek için kaynak kod ve deney çıktıları GitHub deposuna aktarılmış, üç farklı büyük dil modeli (Gemini, Claude ve ChatGPT) ile kod ve metodoloji denetimi yapılmıştır. İşaret edilen her bulgu doğrudan kaynak kodda ve veri seti üzerinde tek tek doğrulanmış, bunun sonucunda altı teknik değişiklik uygulanmıştır.

6.2. Uygulanan Mühendislik Değişiklikleri ve Doğrulama Kayıtları

Süreç içinde ortaya çıkan sorunlar, kök nedenleri ve uygulanan çözümler Tablo 6'da özetlenmiştir. İlk denemelere ait ağırlık dosyaları silinmemiş, ayrı klasörlerde arşivlenmiştir. Temiz resmi bölünme koşuları ise yeni model adlarıyla (8bit_jpg_1, 8bit_minmax_1, v6_1, v5_2_2_1) ayrıştırılmıştır.

Tablo 6. Proje Sürecinde Gerçekleştirilen Değişiklik Yönetimi Kayıtları

6.3. Değişiklik Yönetiminin Proje Çıktılarına Etkisi

Bu altı değişiklik nedeniyle 4 modelin tamamı resmi veri seti üzerinde 50 epoch boyunca sıfırdan yeniden eğitilmiştir. Sayısal mAP@0.5 değerleri sızıntılı %77 bandından gerçekçi düzeye (doğrulamada ~%58–61, zorlu bağımsız testte ~%38–41) inmiştir. Bu revizyonlar eğitim süresini uzatsa da deneylerin karşılaştırılabilirliğini artırmış ve ön-katman çalışma hızını (%43,5 ileri geçiş, %29,5 ileri+geri hızlanma) iyileştirmiştir.

BULGULAR ve TARTIŞMA

Bu bölümde, video sızıntısız resmi FLIR ADAS v2 bölünmesi üzerinde aynı Faster R-CNN ResNet-50 FPN v2 omurgası ve 50-epoch takvimiyle eğitilen dört modelin (8bit_jpg_1, 8bit_minmax_1, v5_2_2_1 ve v6_1) deneysel sonuçları incelenir. Değerlendirmeler önce 1.144 karelik resmi doğrulama kümesinde (17 video) yapılmıştır. Ardından ön-kayıtlı tek birincil hipotez kilitlenerek eğitimde hiç kullanılmayan 2.151 gerçek 16-bit karelik bağımsız final test kümesinde (6 video) tek seferde sınanmıştır. Tüm sonuçlarda boş yer-gerçeği (GT) kareleri değerlendirmede tutulmuş, böylece yanlış-alarm davranışı gerçekçi biçimde korunmuştur.

7.1. Resmi Doğrulama Provası (Val: 1.144 Kare, 17 Video)

Resmi doğrulama kümesi (images_thermal_val), 19 boş GT karesi dahil 1.144 ortak kare ve 17 ayrı video sekansı içerir. Erken durdurma farklarından kaçınmak için ana karşılaştırma 50. epoch son ağırlıkları (*_ep50) üzerinden yapılmıştır (Tablo 7). Genel doğrulama kümesinde 29 parametreli v6_1_ep50 modeli mAP@0.5 (%60,55), mAP@0.5:0.95 (%36,87), moLRP-Score (31,43), μLRP@0.50 (38,90), VRU μLRP@0.50 (36,83; v5_2_2_1_ep50 ile eşit) ve küçük nesne AP_S (%52,44) metriklerinde birinci olmuştur. 8bit_jpg_1_ep50 tabanına göre mAP@0.5'te +1,47, mAP@0.5:0.95'te +1,46 ve moLRP-Score'da +1,02 puan öndedir.

Tablo 7. Resmi Doğrulama Kümesi (all_val: 1.144 Kare, 17 Video, 8 Sınıf) Simetrik Ep50 Performans Karşılaştırması

Havuz metriklerinin yanında video bazlı dağılım da incelenmiştir. v6_1_ep50 ile 8bit_jpg_1_ep50 karşılaştırmasında, bir videoyu dışarıda bırakma (LOVO) analizi dört temel metriğin tamamında 17/17 katmanda pozitif kalmıştır (mAP@0.5: [+0,629, +2,559]; mAP@0.5:0.95: [+0,866, +2,156]; moLRP-Score: [+0,689, +1,362]; μLRP@0.50: [+0,282, +0,492]). Video-kümeli bootstrap (n=17, B=1.000) ΔμLRP@0.50 = +0,373 (%95 CI [+0,087, +0,705], p=0,0260) vermiştir. Ancak 17 videonun eşit ağırlıkla değerlendirildiği exact sign-flip testinde fark anlamlı değildir (mAP@0.5: 11/17, p=0,8976; mAP@0.5:0.95: 9/17, p=0,9694; moLRP: 8/17, p=0,8292; μLRP@0.50: 12/17, p=0,1435). Bu durum, kazanımın tüm kısa videolara eşit dağılmadığını ve yoğun sürüş sekanslarında toplandığını gösterir.

Doğrulama kümesinin yüksek dinamik aralıklı robust_hdr_top20 diliminde (229 kare, 6/17 video) 8bit_jpg_1_ep50 gerilemiştir (mAP@0.5: 45,24; mAP@0.5:0.95: 27,64; moLRP: 25,09). Bu dilimde v6_1_ep50 mAP@0.5:0.95 (%29,97) ve moLRP-Score (27,44) değerlerinde birinci, μLRP@0.50'de ise 39,57 (v5_2_2_1_ep50: 39,84; 8bit_minmax_1_ep50: 38,98; 8bit_jpg_1_ep50: 38,19) ile ikinci olmuştur. Dilim yalnızca 6 videodan oluştuğu ve ilk iki video karelerin %69,4'ünü kapsadığı için bootstrap güven aralığı sıfırı içerir (ΔμLRP@0.50 = +1,377, %95 CI [-0,273, +1,876], p=0,0860). Bu doğrulama sonuçlarının ardından bağımsız test için tek bir birincil hipotez (v6_1_ep50 − 8bit_jpg_1_ep50, mAP@0.5:0.95) önceden sabitlenmiştir.

7.2. Bağımsız Final Testi: Ep50 ve Eşiksiz moLRP Karşılaştırması (Test: 2.151 Kare, 6 Video)

Bağımsız final testi, bit-derinliği doğrulanan 2.151 gerçek 16-bit kare (256 boş GT karesi dahil, 6 ayrı video) üzerinde tek seferde çalıştırılmıştır. Simetrik Ep50 sonuçları Tablo 8'de, doğrulama ve test başarımlarının yan yana karşılaştırması ise Şekil 3'te verilmiştir. Her iki 16-bit öğrenilebilir model (v5_2_2_1_ep50 ve v6_1_ep50), mAP@0.5, mAP@0.5:0.95, moLRP-Score, μLRP@0.50 ve AP_S değerlerinde 8bit_jpg_1_ep50 tabanını geçmiştir. Ancak parametresiz doğrusal 8bit_minmax_1_ep50 modeli genel mAP@0.5, VRU μLRP ve AP_S'te v6_1_ep50'nin önünde kalmıştır. Genel sıralamada v5_2_2_1_ep50 lider olurken (mAP@0.5: %40,87; mAP@0.5:0.95: %25,83; moLRP: 24,07), 29 parametreli v6_1_ep50 sabit eşikli μLRP@0.50 metriğinde (27,78; Micro-F1@0.50: %58,91) birinci sıraya yerleşmiştir.

Tablo 8. Bağımsız Final Test (all_test: 2.151 Gerçek 16-Bit Kare, 6 Video, 8 Eğitim / 5 Aktif Test Sınıfı) Simetrik Ep50 Performans Karşılaştırması

Şekil 3. Simetrik Ep50 modellerinin resmi doğrulama (Val: 1.144 kare, 17 video) ve bağımsız final test (Test: 2.151 gerçek 16-bit kare, 6 video) başarımlarının karşılaştırılması.

Doğrulamada en düşük eşiksiz moLRP hatasını veren ikincil ağırlıkların (*_best_molrp) bağımsız test sonuçları Tablo 9'da verilmiştir. Bu seçim kuralında v5_2_2_1_molrp %42,92 mAP@0.5 (+3,97 puan vs 8bit_jpg_1_molrp), %26,91 mAP@0.5:0.95 ve 24,19 moLRP-Score değerine ulaşmıştır. v6_1_molrp %41,83 mAP@0.5 ve %26,24 mAP@0.5:0.95 üretirken, 0 parametreli 8bit_minmax_1_molrp de %42,35 mAP@0.5 ve %25,84 mAP@0.5:0.95 almıştır. Ön-kayıt kuralı gereği farklı epoch'larda seçilen bu ağırlıklar için sabit 0,50 eşiğine bağlı μLRP@0.50 ve FP/BG sütunları Tablo 9'a alınmamıştır. İlgili ham kayıtlar depodaki CSV dosyasında arşivlidir.

Tablo 9. Bağımsız Final Test (all_test: 2.151 Kare, 6 Video, 5 Aktif Sınıf) Eşikten Bağımsız En İyi moLRP (*_best_molrp) İkincil Karşılaştırma Tablosu

7.3. 7 Dinamik Aralık Dilimi, Hata Ayrıştırması ve Yaya Güvenliği Analizi

Modellerin farklı ısıl sahnelerdeki davranışını görmek için test kümesindeki 2.151 kare yedi dinamik aralık diliminde incelenmiştir (Şekil 4). Alt yarıyı oluşturan normal_dr_bottom50 diliminde (1.081 kare) v6_1_ep50 mAP, moLRP, μLRP ve FP metriklerinde öndedir. Bu dilimde mAP@0.5 %44,25 (ikinci v5_2_2_1_ep50: %43,43; 8bit_minmax_1_ep50: %42,49), mAP@0.5:0.95 %31,82, moLRP-Score 30,77 ve μLRP@0.50 51,15 (v5.2.2.1: 44,96; minmax: 43,06; JPG: 41,72) olarak ölçülmüştür. Yaya MR⁻² metriğinde ise 8bit_jpg_1_ep50 (%14,79) v6_1_ep50'nin (%15,64) önündedir. v6_1_ep50 bu dilimde 364 yanlış pozitif üretmiştir (JPG: 573; v5.2.2.1: 836). Ancak DR-Gate olmadan ayrı bir ablasyon yapılmadığı için bu düşük yanlış-alarm davranışının ne kadarının DR-Gate'ten, ne kadarının üst sınıra dayanan span_floor_dn (2.486,7 DN) sönümlemesinden geldiği kesin olarak ayrıştırılamaz.

Aşırı dinamik aralıklı ve sıcak-noktalı üst dilimlerde ise sıralama değişir ve 8bit_minmax_1_ep50 ile v5_2_2_1_ep50 öne çıkar. robust_hdr_top20 diliminde (443 kare, 3/6 video) mAP ve yaya güvenliğinde 8bit_minmax_1_ep50 liderdir (mAP@0.5: %41,28; mAP@0.5:0.95: %25,34; person MR⁻²: %8,68). Aynı dilimde moLRP (23,51) ve μLRP@0.50 (20,84) skorlarında v5_2_2_1_ep50 birinci, v6_1_ep50 ise mAP@0.5 (%34,13) ve mAP@0.5:0.95 (%21,76) değerlerinde sonuncudur. high_dr_top20 diliminde (431 kare, 2/6 video) 8bit_minmax_1_ep50 (%15,68) ve v5_2_2_1_ep50 (%13,10), v6_1_ep50 (%8,78) ile 8bit_jpg_1_ep50'yi (%9,96) geçmiştir. hotspot_top10 diliminde (216 kare, 2/6 video) v5_2_2_1_ep50 (mAP@0.5:0.95: %23,07; moLRP: 21,53) öndedir.

v6.1'in öğrenilen parametre kayıtları incelendiğinde üç parametrenin sınırlara dayandığı (span_floor_dn = 2.486,7 / 2.500, dr_gate_tau_dn = 150,9 / 150, chroma_narrow = 0,2572 / 0,25) ve 18 palet parametresinin neredeyse değişmediği (palette_max_delta = 0,0035) görülür. DR-Gate eğimi (dr_gate_alpha = 0,517) ile eşik değerinin (dr_gate_tau_dn = 150,9 DN) birleşimi yüzünden karışım ağırlığı mod_scale = 0,15 + 0,85·σ(α·(span−τ)/250) pratikte ~0,51'in (gerçekçi span ≥ 151 DN sahnelerde ~0,58'in) altına inmez. Yani kapı tam kapanma moduna geçmez. Ayrıca high_dr_top20 karelerinin %97,5'i (420/431), hotspot_top10 karelerinin %74,1'i (160/216) ve robust_hdr_top20 karelerinin %67,5'i (299/443) tek bir videoda (video-ePoikf5LyTTfqchga) toplandığı için bu alt dilimlerden genel bir hüküm çıkarılmamalıdır.

Şekil 4. Bağımsız final testte (2.151 kare, 6 video) yedi dinamik aralık (DR) dilimi boyunca moLRP-Score (sol) ve operasyonel μLRP@0.50 (sağ) profili.

Şekil 5'in sol panelindeki TIDE-benzeri hata ayrıştırması (conf ≥ 0,50, all_test), modellerin yanlış alarm kaynaklarını gösterir. Toplam yanlış pozitif sayıları 8bit_jpg_1_ep50 için 3.490 (1.959 BG, 508 LOC, 644 CLS, 357 BOTH, 22 DUP) ve v6_1_ep50 için 3.633 (2.131 BG, 481 LOC, 513 CLS, 487 BOTH, 21 DUP) olmuştur. 8bit_minmax_1_ep50 3.673 (2.221 BG, 638 LOC, 311 CLS, 488 BOTH, 15 DUP), v5_2_2_1_ep50 ise 4.128 (2.308 BG, 821 LOC, 509 CLS, 460 BOTH, 30 DUP) yanlış pozitif üretmiştir. v6_1_ep50, v5.2.2.1'den 495 daha az yanlış pozitif verirken en düşük konumlandırma (481 LOC; TIDE ΔAP_LOC = 0,423; oLRP_Loc = 0,1978) hatasını yakalamıştır. 8-bit JPG tabanına kıyasla doğru tespit (TP) sayısını 8.135'ten 8.468'e (+333 TP) çıkarmış, sınıf karışıklığını (CLS) 644'ten 513'e indirmiştir. v5_2_2_1_ep50 ise en yüksek doğru tespit (8.588 TP) ve en düşük kaçırılan nesne (7.922 FN) değerine ulaşsa da uzamsal filtreleme yüzünden daha fazla arka plan ve konumlandırma alarmı üretmiştir.

Şekil 5'in sağ panelindeki yaya (person) MR⁻² eğrisi ([10⁻², 10⁰] FPPI, düşük daha iyi) bir kısıtı ortaya koyar. Genel test kümesinde 8bit_jpg_1_ep50 (%21,59) ve 8bit_minmax_1_ep50 (%22,21), v5_2_2_1_ep50 (%23,76) ile v6_1_ep50'nin (%23,78) önündedir. FPPI = 0,01 noktasında dört model neredeyse eşitken (%30,0–30,7), fark yüksek FPPI tarafında açılır (FPPI = 1,0'da JPG %14,67, v6.1 %17,75). Test kümesindeki yaya kutularının %61,2'si (1.928/3.150) tek bir kentsel videoda (video-SCiKdG3MqZfiE292B) toplanmıştır. Sıcak-noktalı hotspot_top10 diliminde ise v5_2_2_1_ep50 %21,06 ile 8bit_jpg_1_ep50'yi (%24,07) 3,01 puan geride bırakırken, v6_1_ep50 (%25,62) sonuncu olmuştur.

Şekil 5. Bağımsız final testte (simetrik Ep50) TIDE-benzeri yanlış alarm kök-neden ayrıştırması (sol) ve yaya (person) FPPI–kaçırma oranı güvenlik eğrisi (sağ).

7.4. Ön-Kayıtlı Birincil Hipotez ve Video-Kümeli İstatistiksel Doğrulama

Bağımsız test öncesinde ön-kayıt altına alınan tek birincil hipotezde (v6_1_ep50 − 8bit_jpg_1_ep50, mAP@0.5:0.95, 2.151 kare, 6 video, B=2.000, seed=42), nokta tahmini Δ = +1,084 puandır (25,069'a karşı 23,985). LOVO analizinde 6/6 katmanın tamamında pozitif kalınmıştır ([+0,426, +2,880]). Ancak LOVO 6/6 sonucu her videoda kazanıldığı anlamına gelmez. Bireysel video kıyaslamasında v6_1_ep50 3/6 videoda önde, 3/6 videoda geridedir. Havuzlanmış 2.151 kare üzerindeki video-kümeli %95 güven aralığı [-0,308, +10,571], eşleştirilmiş küme tam permütasyon p-değeri ise 0,2188 çıkmıştır. Altı videonun ayrı mAP farklarının ağırlıksız ortalamasındaki exact sign-flip testi de p = 0,46875 vermiştir (mAP@0.5 için Δ = +0,437, %95 CI [-1,646, +12,633], p = 0,8438, 4/6 LOVO). Güven aralığı sıfırı içerdiği için birincil hipotez istatistiksel olarak kesinleşmemiştir. Ayrıca 8bit_minmax_1_ep50 (24,80) ile v6_1_ep50 arasındaki fark yalnızca +0,27 puandır. Buna göre JPG'ye karşı görülen +1,084 puanlık farkın yaklaşık +0,82 puanı parametresiz doğrusal 16-bit ölçeklemeden gelir.

Şekil 6'daki video kırılımı, güven aralığının neden bu kadar geniş çıktığını açıklar. Düşük kontrastlı gece sahneleri içeren video-4FRnNpmSmwktFJKjg (338 kare) ve video-vbrSzr4vFTm5QwuGH (208 kare) videolarında 8bit_jpg_1_ep50 %53,65 ve %46,35 mAP@0.5:0.95 değerlerinde kalmıştır. Aynı iki videoda v6_1_ep50 (%81,61 ve %77,66; +28,0 ve +31,3 puan; μLRP@0.50: 66,82 ve 59,02) ile v5_2_2_1_ep50 (%82,52 ve %79,00; +28,9 ve +32,7 puan) belirgin artışlar kaydetmiştir. Parametresiz 8bit_minmax_1_ep50 de bu iki videoda +17,1 ve +22,5 puan artış göstermiştir. Buna karşılık 11.005 GT kutusu içeren yoğun kentsel video-SCiKdG3MqZfiE292B (428 kare) sekansında tüm modeller %28,60–29,78 bandında neredeyse eşitlenmiştir. 256 boş GT karesi bulunan video-5RSrbWYu9eokv5bvR sekansında ise v6_1_ep50 yalnızca 9 yanlış pozitif (FPPI=0,0219) üretmiştir. Bağımsız küme sayısının n=6 ile sınırlı kalması (iki yönlü tam permütasyonda teorik alt sınır p = 2/2^6 = 0,03125), bu yüksek sekanslar arası fark altında istatistiksel gücü kısıtlar.

Şekil 6. Bağımsız 6 gerçek 16-bit test videosunda bireysel mAP@0.5:0.95 dağılımı (sol) ve video-kümeli eşleştirilmiş bootstrap %95 güven aralıkları (sağ).

7.5. Mimari Ödünleşim ve Literatür Bağlamı

Tablo 10'a göre iki öğrenilebilir ön-katman farklı ödünleşimler sunar. Aşırı HDR dilimlerinde ise parametresiz doğrusal min–max tabanı güçlü bir çıta oluşturur. v5.2.2.1 (toplam 28.212 parametre: 27.722 SpatialHDRUNet + 490 S-eğrisi/ton eşleme), uzamsal bağlam kapasitesi sayesinde genel mAP@0.5 (%40,87), mAP@0.5:0.95 (%25,83; best_molrp: %26,91), moLRP-Score (24,07) ve hotspot_top10 (%23,07) metriklerinde liderdir. Buna karşılık robust_hdr_top20 (%25,34) ve high_dr_top20 (%15,68) mAP değerlerinde 0 parametreli 8bit_minmax_1_ep50 birinci sıradadır.

v6.1 mimarisi ise 29 parametreyle v5.2.2.1'den ~973 kat daha hafiftir ve GTX 1660 Ti'da ön-katman ileri geçişi 6,33 ms sürer (medyan 6,31 ms; 157,9 FPS). Sabit eşikli operasyonel dengede öne çıkan model de budur (Test μLRP@0.50: 27,78; normal_dr_bottom50 μLRP@0.50: 51,15). v5.2.2.1'e göre 495 daha az yanlış pozitif (3.633 vs 4.128) ve en düşük konumlandırma hatasını (481 LOC) üretir. Ancak 8-bit JPG tabanına kıyasla +143 fazla yanlış pozitif (3.633 vs 3.490) ve daha yüksek yaya kaçırma oranı (%23,78 vs %21,59) verir. Yani v6.1'in yanlış alarm avantajı JPG'ye değil, uzamsal v5.2.2.1 modeline karşıdır.

Tablo 10. Bağımsız Final Testte Mimari Ödünleşim ve Ön-Kayıtlı İstatistiksel Doğrulama Özeti (Ep50)

Resmi 8-sınıflı FLIR ADAS v2 doğrulama sonuçları (v6_1_ep50: %60,55; v6_1_molrp: %62,14 mAP@0.5 [1.144 kare; boş kareler hariç 1.125 karelik eğitim logunda %62,19]) harici yayınlarla doğrudan sıralanmamıştır. Bunun nedeni, Bölüm 2.1'de açıklanan sınıf sayısı, omurga ve bölme farklarıdır. Bağımsız test kümesinde tüm modellerin %38,40–42,92 mAP@0.5 aralığına inmesi alan kayması, 256 boş GT karesi ve yoğun gece sürüş sahnelerinden kaynaklanır. Literatürdeki TCNet [8] ve N-AGC [9] çalışmaları çoğunlukla uzamsal ön-ağlara ve standart mAP raporlamasına odaklanır. Bu çalışma ise aynı omurga altında hem 28.212 parametreli uzamsal yaklaşımın (v5.2.2.1) hem de 29 parametreli fizik-esinli yaklaşımın (v6.1) avantaj ve sınırlarını 7 DR dilimi, LRP, TIDE, MR⁻² ve video-kümeli istatistiklerle incelemiştir.

SONUÇLAR ve ÖNERİLER

8.1. Genel Değerlendirme ve Temel Çıkarımlar

Bu projede 14/16-bit ham LWIR termal görüntüleri klasik 8-bit kamera ISP/AGC sıkıştırmasına sokmadan nesne tespit omurgasına aktarabilen iki öğrenilebilir ön-katman tasarlanmıştır. Bunlar 29 parametreli fizik-esinli v6.1 ile toplam 28.212 parametreli uzamsal v5.2.2.1 modelleridir. Dört model (iki ön-katman ve iki 8-bit taban), video sızıntısız resmi FLIR ADAS v2 bölünmesi üzerinde aynı 50-epoch takvimi ve çok-metrikli değerlendirme protokolüyle karşılaştırılmıştır.

Resmi doğrulama (1.144 kare, 17 video) ve bağımsız gerçek 16-bit test (2.151 kare, 6 video) sonuçları birlikte incelendiğinde, her yöntemin farklı metriklerde öne çıktığı görülür. Doğrulama kümesinde v6_1_ep50 havuz metriklerinin tamamında birinci olmuş (mAP@0.5: %60,55; mAP@0.5:0.95: %36,87; moLRP: 31,43; μLRP@0.50: 38,90) ve 17/17 LOVO katmanında pozitif kalmıştır. Bağımsız testte ise genel sıralama lideri v5_2_2_1_ep50 olmuştur (mAP@0.5: %40,87; mAP@0.5:0.95: %25,83; moLRP: 24,07). Parametresiz 8bit_minmax_1_ep50 tabanı genel mAP@0.5'te v6.1'i geçmiş (%39,93'e karşı %38,84) ve VRU μLRP (48,04) ile ekstrem HDR dilimlerinde (robust_hdr_top20: %25,34; high_dr_top20: %15,68) birinci olmuştur. v6_1_ep50 ise mAP@0.5:0.95 = %25,07 (+1,084 vs JPG; +0,27 vs minmax) ve μLRP@0.50 = 27,78 elde etmiştir. Bu modelin yanlış pozitif sayısı v5.2.2.1'den 495 az (3.633'e karşı 4.128), JPG'den ise 143 fazladır (3.633'e karşı 3.490).

Bağımsız test öncesinde belirlenen birincil hipotezde (v6_1_ep50 − 8bit_jpg_1_ep50, mAP@0.5:0.95) nokta farkı +1,084 puan ve LOVO sonucu 6/6 pozitif ([+0,426, +2,880]) çıkmıştır. Buna karşın bireysel video kazanımı 3/6'dır ve artış ağırlıklı olarak iki videoda (4FRn ve vbrS) toplanmıştır. Video-kümeli bootstrap %95 güven aralığı [-0,308, +10,571] ve tam permütasyon p-değeri 0,2188 olduğu için fark istatistiksel olarak kesinleşmemiştir. Bu nedenle mevcut 6 videoluk test kümesi üzerinde v6.1'in 8-bit JPG veya doğrusal min–max dönüşümüne üstün olduğu kanıtlanmamıştır. Üç turlu kod denetimi, 21/21 birim testli açık kaynak değerlendirme paketi ve test verisindeki 8-bit kayıt sorununun çıkarımdan önce yakalanması, sonuçların tekrarlanabilir biçimde raporlanmasına yardımcı olmuştur.

8.2. Çalışmanın Kısıtları

Deneysel bulguların sınırlarını netleştirmek için çalışmanın dört temel kısıtı aşağıda özetlenmiştir:

(i) Bağımsız 16-Bit Test Verisi Boyutu ve 8-Bit Kayıt Sorunu: FLIR ADAS v2 resmi test arşivindeki 8 videodan 2'sinin (1.598/3.749 kare; %42,6) gerçek 16-bit yerine 8-bit (0–255) TIFF olarak kaydedildiği test öncesi başlık kontrolüyle saptanmıştır. Bu dışlama, TCNet [8] çalışmasının FLIR ADAS v2 testinde 2.151 görüntü kullanmasıyla da uyumludur. Bu nedenle bağımsız 16-bit test 6 videoya (2.151 kare, 5 aktif sınıf) inmiştir. Küme sayısının n = 6 olması iki yönlü permütasyon testinde ulaşılabilecek en küçük p-değerini 2/2^6 = 0,03125 ile sınırlar ve ekstrem HDR alt dilimlerinin 2–3 videoda toplanmasına yol açar.

(ii) Tek Eğitim Tohumu (seed = 42): Dört modelin 50-epoch eğitimlerinin tamamı tek bir sabit rastgele tohumla (seed = 42) yürütülmüştür. Bu seçim modelleri birebir eşleştirmeyi kolaylaştırsa da ağırlık ilklendirme ve yığın sırasından doğan rastgele varyans ayrıca ölçülmemiştir.

(iii) Dondurulmuş-Başlangıç Ablasyonu ve CLAHE Deneyi Eksikliği: Dondurulmuş-başlangıç ablasyonu (v6_1_frozen_init), v6.1 modelindeki 29 parametrenin gradyanla öğrenilmesinden gelen saf etkiyi ölçecekti. Bu deney ve kod tabanında hazır bulunan 8bit_clahe referans deneyi, Colab hesaplama bütçesi kısıtı (kalan 38 CU'ya karşı gereken ~46–50 CU/koşu) nedeniyle tamamlanamamıştır. Bu yüzden gözlenen etki tek başına uçtan uca öğrenmeye değil, ön-katman ile dedektör bileşimine atfedilmiştir.

(iv) Tek Dedektör Omurgası Kapsamı: Tüm deneyler, ön-katman farkını izole etmek için tek bir iki-aşamalı dedektör omurgası (Faster R-CNN ResNet-50 FPN v2) üzerinde yapılmıştır. Ön-katmanların tek-aşamalı veya dönüştürücü tabanlı dedektörlerdeki davranışı bu çalışmada ölçülmemiştir.

8.3. Gelecek Çalışmalar ve Uygulama Önerileri

Deney bulguları ve mevcut kısıtlar doğrultusunda sonraki adımlar dört başlıkta toplanmıştır:

1. Dondurulmuş-Başlangıç Ablasyonu ve Yaya Odaklı Ayarlama: Yeni hesaplama bütçesi sağlandığında ilk olarak v6_1_frozen_init ablasyonu ile 8bit_clahe ve yüzdelik kırpma (P1–P99) referans deneyleri tamamlanmalıdır. Bu deneyler, 29 parametreli ön-katmandaki etkinin ne kadarının sabit 16-bit işleme yapısından, ne kadarının uçtan uca gradyan güncellemesinden geldiğini netleştirecektir. Ayrıca yaya (person) MR⁻² kaçırma oranını (özellikle ayrışmanın açıldığı 0,1–1,0 FPPI bandında) düşürmek için yaya sınıfı odaklı kayıp ağırlıklandırması ve DR-Gate eşik ayarı incelenmelidir.

2. Çoklu Tohum ve Farklı Dedektör Omurgaları (YOLO / RT-DETR): Sonuçların rastgele değişime karşı kararlılığını ölçmek için eğitimlerin 3–5 farklı tohumla tekrarlanması önerilir. Mimari bağımsızlığı sınamak için de v6.1 ve v5.2.2.1 ön-katmanları YOLO ve RT-DETR gibi modern tek-aşamalı veya dönüştürücü tabanlı dedektörlere doğrudan entegre edilip karşılaştırılmalıdır.

3. Gömülü Uç Cihaz Ölçümleri ve Hedef Saha Doğrulaması: v6.1 ön-katmanı 29 parametreye ve GTX 1660 Ti'da 6,33 ms (medyan 6,31 ms) ileri geçiş süresine sahiptir. Bu katman ONNX/TensorRT FP16 ile NVIDIA Jetson Orin sınıfı gömülü uç cihazlara taşınarak güç tüketimi (Watt), FPS ve uçtan uca gecikme açısından ölçülebilir. Mevcut bulgular (n = 6 otomotiv test videosu, yaya MR⁻²'de 8-bit JPG üstünlüğü ve high_dr_top20 mAP'te doğrusal min–max tabanının liderliği) belirli bir uygulama alanı için kesin mimari tavsiyesi vermeye yeterli değildir. ADAS, İHA, yangın veya GES senaryolarında mimari seçimi, hedef sahanın kendi radyometrik verisiyle ayrıca doğrulanmalıdır.

4. TÜBİTAK 2209-A Projesi ve Yayın Planı: Bağımsız 16-bit video sayısını (n = 6) artırarak istatistiksel gücü yükseltmek için farklı termal sensörlerden ve zorlu gece/sıcak-nokta sahnelerinden ek veriler toplanması hedeflenir. Çalışmanın bir TÜBİTAK 2209-A başvurusu kapsamında genişletilmesi ve ardından FLIR ADAS v2 test kümesindeki 8-bit kayıt sorunu ile video-kümeli değerlendirme bulgularının akademik yayın hâline getirilmesi planlanır.

PROJENİN SÜRDÜRÜLEBİLİR KALKINMA İLE İLİŞKİSİ

Birleşmiş Milletler'in 2015'te kabul ettiği 17 Sürdürülebilir Kalkınma Amacı (SDG), mühendislik tasarımlarının teknik başarım yanında insan güvenliği ve kaynak kullanımı açısından da değerlendirilmesini gerektirir. BM 2024 SDG Raporu [16], küresel hedeflerin gerisinde kalındığını ve ortalama sıcaklık artışının sanayi öncesi dönemin yaklaşık 1,45°C üzerine çıktığını bildirir. Bu nedenle görüntü işleme ve yapay zekâ çalışmalarında daha hafif, düşük kaynak tüketimli çözümler geliştirmek önem kazanır.

TermalHDR projesinde ağır dedektör omurgalarına geçmek veya kamera donanımını yenilemek yerine, mevcut 14/16-bit ham LWIR verisini 29 parametreli (v6.1, 6,33 ms) hafif bir ön-katmanla işlemek hedeflenmiştir. Projenin ilgili BM Sürdürülebilir Kalkınma Amaçları ile eşleşmesi Tablo 11'de özetlenmiştir.

Tablo 11. TermalHDR Projesinin BM Sürdürülebilir Kalkınma Amaçları (SDG) ile İlişkisi

TermalHDR, kapalı-kutu ISP bağımlılığını azaltan bir yazılım katmanıyla düşük görünürlükte yaya ve çalışan güvenliğine destek olmayı amaçlar. Ek parametre sayısı çok düşük olduğu için tasarım, hesaplama maliyetini sınırlı tutmayı öneren 'Yeşil Yapay Zekâ' (Green AI) yaklaşımıyla da uyumludur.

PROJENİN ETİK AÇIDAN DEĞERLENDİRİLMESİ

Mühendislik projelerinde teknik sonuçlar kadar bilimsel dürüstlük, veri şeffaflığı ve mahremiyet kurallarına uymak da gereklidir. Bu proje ve rapor, Yükseköğretim Kurumları Bilimsel Araştırma ve Yayın Etiği Yönergesi ile ders kapsamında işlenen Mesleki ve Etik Sorumluluk ilkelerine uygun biçimde hazırlanmıştır.

Geliştirme sürecinde ilk rastgele veri bölünmesinde video sızıntısı ve kodda beş teknik hata saptandığında, yapay olarak yüksek çıkan (%77,75 mAP@0.5) skorlar kullanılmamıştır. Bunun yerine bulgular açıkça belgelenmiş, kod hataları düzeltilmiş ve dört modelin tamamı video sızıntısız resmi FLIR ADAS v2 bölünmesi üzerinde sıfırdan yeniden eğitilmiştir. Tekrarlanabilirlik için tüm kaynak kodlar, ayar dosyaları ve birim testleri kamuya açık GitHub deposunda paylaşılmıştır.

Projenin kod geliştirme, hata ayıklama, literatür taraması ve rapor düzenleme aşamalarında yapay zekâ araçlarından yardımcı olarak yararlanılmıştır. Bu araçlardan elde edilen tüm teknik içerik ve sayısal değerler kaynak kod ve deney çıktıları üzerinden kontrol edilmiş, çalışmanın nihai kararları ve sorumluluğu öğrenci tarafından üstlenilmiştir. Veri mahremiyeti açısından çalışma yalnızca akademik araştırmaya açık Teledyne FLIR ADAS v2 veri setiyle yürütülmüştür. LWIR termal görüntüler standart RGB kameralardaki gibi doğrudan yüz detayı veya okunabilir plaka karakteri üretmediğinden kişisel veri mahremiyeti riski belirgin biçimde azalır; sahada kullanımda ise mahremiyet değerlendirmesi uygulama koşullarına göre ayrıca yapılmalıdır.

Bu Seçmeli Tasarım I proje raporunun bilimsel etik ilkelere uyularak hazırlandığını ve yararlanılan literatür kaynaklarının metin içinde ve kaynakçada eksiksiz gösterildiğini beyan ederim. Rapor, Atatürk Üniversitesi DBS Turnitin sistemi üzerinden 30.12.2026 tarihinde taranmıştır (Turnitin Yazılı Ödev Numarası: 3121057020; alıntılar, kaynakça ve 5 kelimeden kısa eşleşmeler hariç). Raporun geneli için Turnitin benzerlik endeksi %2 (internet kaynakları %2, yayınlar %1, öğrenci ödevleri %1) olarak elde edilmiş; bölüm bazlı dağılım Turnitin Orijinallik Raporu eşleşmelerinden hesaplanarak Tablo 12'de sunulmuştur.

Tablo 12. Turnitin Benzerlik Oranları Beyan Tablosu

PROJENİN HUKUKİ AÇIDAN DEĞERLENDİRİLMESİ

Bir mühendislik tasarımının akademik çalışmadan saha kullanımına geçebilmesi için fikri ve sınai mülkiyet, yazılım/veri lisansları, iş güvenliği sorumluluğu ve kişisel veri mevzuatı dikkate alınmalıdır. Bu bölümde TermalHDR projesi, ders kapsamındaki Sınai Mülkiyet, İş Hukuku ve TSE Standardizasyon seminerlerinde işlenen temel çerçeveye göre dört başlıkta değerlendirilmiştir.

Fikri ve Sınai Mülkiyet Hakları (6769 Sayılı SMK ve 5846 Sayılı FSEK)

Proje kapsamında yazılan kaynak kodlar, yazılım tasarımı ve bu rapor 5846 sayılı Fikir ve Sanat Eserleri Kanunu (FSEK) kapsamında telif korumasına tabidir. Sınai mülkiyet açısından ise 6769 sayılı Sınai Mülkiyet Kanunu (SMK) uyarınca soyut matematiksel yöntemler ve tek başına bilgisayar programları patentlenemez. Önerilen 29 parametreli ön-katman ileride patent başvurusuna konu olacaksa, önce ham 14/16-bit LWIR donanımıyla birlikte teknik bir problemi çözen bir sistem buluşu sayılıp sayılmayacağı incelenmelidir. Yenilik, buluş basamağı ve sanayiye uygulanabilirlik şartları da ayrıca değerlendirilmelidir. Usuller faydalı model kapsamı dışında kaldığı için olası bir tescil süreci patent üzerinden yürütülmelidir. Çalışma üniversite bünyesinde yapıldığından olası bir buluş bildirimi durumunda yükseköğretim kurumlarına ilişkin SMK m.121 hükümleri dikkate alınır.

Açık Kaynak Yazılım ve Veri Seti Lisans Uyumu

Geliştirilen yazılım deposu MIT Lisansı ile paylaşılmıştır. Projede kullanılan temel kütüphaneler (PyTorch ve Torchvision BSD-3, NumPy BSD, OpenCV Apache 2.0) hem akademik kullanım hem de ilerideki ürünleştirme çalışmalarıyla uyumlu açık lisanslara sahiptir. Teledyne FLIR ADAS v2 veri seti ise üreticinin ticari olmayan akademik araştırma koşullarına bağlı kalınarak kullanılmış, ham görüntüler üçüncü taraflarla yeniden dağıtılmamıştır.

İş Hukuku, İş Sağlığı Güvenliği ve Ürün Sorumluluğu (6331 Sayılı İSGK)

6331 sayılı İş Sağlığı ve Güvenliği Kanunu ve Türk Borçlar Kanunu uyarınca işverenler, iş kazalarına karşı gerekli önlemleri almakla yükümlüdür ve ihmal hâlinde hukuki, idari ve cezai sorumluluk taşır. TermalHDR benzeri bir sistem maden, şantiye, enerji santrali veya araçlarda kullanıldığında çalışanların ve yayaların erken fark edilmesine destek verebilir. Ancak yapay zekâ tabanlı her algılama sisteminde kaçırma ve yanlış alarm olasılığı vardır. Bu nedenle sistem hukuken tek başına nihai karar verici değil, sürücü veya operatör için karar destek bileşeni olarak konumlandırılmalı ve sınırları kullanıcı belgelerinde açıkça yazılmalıdır.

Standartlar, Teknik Düzenlemeler ve 6698 Sayılı KVKK Uyumu

TSE standardizasyon çerçevesinde gönüllülük esasına dayanan standartlar (TS EN ISO/IEC, ISO 26262 otomotiv fonksiyonel güvenliği, ISO 21448 SOTIF) ile uyulması zorunlu teknik düzenlemeler (CE mevzuatı, araç tip onayı yönetmelikleri) birbirinden ayrılır. TermalHDR'ın prototip aşamasından ticari bir güvenlik bileşenine dönüşmesi durumunda ilgili zorunlu düzenlemelere uygunluk belgelendirmesi gerekecektir. 6698 sayılı Kişisel Verilerin Korunması Kanunu (KVKK) bakımından projede kamuya açık akademik veri seti kullanıldığı için kişisel veri ihlali oluşmamıştır. Gerçek saha kullanımlarında ise LWIR termal kameraların yüz detayı ve plaka karakteri üretmemesi veri minimizasyonu ilkesiyle uyumludur. Görüntü kaydı alınan kurulumlarda aydınlatma metni hazırlanmalı ve saklama sürelerine uyulmalıdır.

PROJENİN SAĞLIK, ÇEVRE ve GÜVENLİK ÜZERİNDEKİ ETKİLERİ

TermalHDR yaklaşımının saha kullanımına yönelik etkileri aşağıda insan sağlığı ve İSG, çevre ve fonksiyonel güvenlik başlıklarıyla ele alınmıştır.

Sağlık ve İş Sağlığı–Güvenliği (İSG) Üzerindeki Etkiler

Projenin kullandığı uzun dalga kızılötesi (LWIR, 8–14 µm) termal kameralar pasif sensörlerdir. Ortama lazer (LiDAR), elektromanyetik dalga (radar) veya iyonlaştırıcı ışınım yaymazlar. Bu nedenle insan sağlığı veya göz güvenliği açısından aktif radyasyon riski oluşturmazlar. ILO verileri [17] (2019 yılı için yılda yaklaşık 395 milyon ölümcül olmayan iş yaralanması) ve SGK 2025 istatistikleri [18] (4/a kapsamındaki sigortalılarda 766.039 iş kazası, 1.931 ölüm) iş kazalarının boyutunu ortaya koyar. İş güvenliği literatüründe tarihsel bir yaklaşım olarak bilinen Heinrich sınıflandırması [19] da kazaların önemli bir bölümünün önlenebilir insan davranışı ve ortam koşullarından kaynaklandığına işaret eder (1931 tarihli çalışmada %88 emniyetsiz davranış, %10 emniyetsiz durum olarak raporlanmıştır). TermalHDR sistemi, gece sürüşünde, sisli/dumanlı ortamlarda ve sıcak makine veya egzoz gibi yüksek dinamik aralıklı arka planların önünde yaya ve çalışan görünürlüğünü korumaya yardımcı olarak trafik ve iş kazalarını azaltmayı hedefler.

Çevre Üzerindeki Etkiler

Derin öğrenme sistemlerinin temel çevresel etkisi, büyük modellerin eğitimi ve sürekli çıkarımı sırasında harcanan elektrik enerjisi ile buna bağlı dolaylı karbon salımıdır. Bu çalışmada ağır dedektör omurgalarına geçmek yerine 29 parametreli (6,33 ms ileri geçiş) v6.1 ön-katmanı tercih edilmiş ve eğitimlerde otomatik karma duyarlılık (AMP) kullanılarak hesaplama süresi sınırlandırılmıştır. Mevcut 14/16-bit termal kameraların yeni donanım almadan yazılım katmanıyla iyileştirilmesi, donanım ömrünü uzatarak elektronik atık (e-atık) oluşumunu azaltmayı hedefler. Geliştirilen ham HDR ön-katmanı, İHA tabanlı güneş santrali (GES) sıcak-nokta denetimi (IEC 62446-3) ve orman yangını erken tespiti gibi çevre koruma görevlerine de uyarlanabilir. Ancak bu alanlarda da hedef saha doğrulaması gerekir.

Fonksiyonel Güvenlik, Algoritmik Dayanıklılık ve Bilgi Güvenliği

Otomotiv ve otonom sistemlerde güvenlik yalnızca donanım arızalarıyla (ISO 26262) sınırlı değildir. Amaçlanan İşlevin Güvenliği (ISO 21448 — SOTIF) ilkesi, sensör ve algoritmaların zorlu sınır koşullarında (aşırı sıcak nokta, karanlık, düşük kontrast) da güvenli davranmasını ister. v6.1 tasarımındaki dinamik aralık kapılı (DR-Gate) artık karışım, dar-DR sahnelerde kontrast bozulmasını sınırlandırmayı hedefler. Öğrenilen eğim (dr_gate_alpha = 0,517) ve alt eşik (dr_gate_tau_dn = 150,9 DN) birleşimi nedeniyle fiilî karışım ağırlığı (mod_scale) pratikte tam kapanmak yerine ~0,51 tabanında (gerçekçi sahnelerde ~0,58) hibrit davranış gösterir. Yedi dinamik aralık diliminde moLRP, TIDE ve yaya MR⁻² ile yapılan değerlendirme ise kaçırılan hedef ve yanlış alarm risklerini ölçer. Bilgi güvenliği açısından sistem bulut bağlantısına ihtiyaç duymadan yerel GPU veya gömülü donanımda çalışabildiği için veri sızıntısı ve ağ gecikmesi risklerini azaltır.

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

[16] United Nations. (2024). The Sustainable Development Goals Report 2024, United Nations Department of Economic and Social Affairs (UN DESA), New York, https://unstats.un.org/sdgs/report/2024/.

[17] International Labour Organization (ILO). (2023). A Call for Safer and Healthier Working Environments, International Labour Office, Geneva.

[18] Sosyal Güvenlik Kurumu (SGK). (2025). SGK İstatistik Yıllıkları: İş Kazası ve Meslek Hastalıkları İstatistikleri (4/a Kapsamındaki Sigortalılar), T.C. Sosyal Güvenlik Kurumu, Ankara, https://www.sgk.gov.tr/.

[19] Heinrich, H. W. (1931). Industrial Accident Prevention: A Scientific Approach, McGraw-Hill, New York.

---

## TABLOLAR (Düz Metin Özeti)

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
| Doğrulama (Val) | images_thermal_val | 1.144 | 17 | train ∩ val = 0 (Doğrulama ve model seçimi) |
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
| D1. Veri Bölünmesi | Rastgele kare bölünmesinde doğrulama kümesindeki 117/117 video sekansının (1.465/1.465 kare) eğitim kümesiyle çakıştığı ve skorları yapay şişirdiği doğrulandı. | Teledyne FLIR resmi sunucusundan eksik images_thermal_val (1.144 kare) ve video_thermal_test (3.749 kare) CRC32 doğrulamasıyla indirildi; video sızıntısız 3-split ve sekans-bazlı bölme zorunluluğu getirildi. |
| D2. v6.0 → v6.1 Mimari Revizyon | v6.0 analizinde 31×31 yerel bloğun etkisiz kaldığı (0,0237), üç parametrenin üst/alt sınıra dayandığı ve sondaki y_sharp germesinin dar-DR sahneleri bozduğu saptandı. | LearnableYChromaHDRv61 (29 param) tasarlandı: etkisiz blok ve y_sharp kaldırıldı, DR-Gate artık karışımı ve vektörize CDF eklendi. GTX 1660 Ti ölçümünde (FP32, B=1, 512×640, sentetik 14-bit dağılım) ileri geçiş 11,21 ms'den 6,33 ms'ye (%43,5 hızlanma; ileri+geri 28,16 → 19,84 ms, %29,5) indi. |
| D3. LRP Eşiği ve Adil Seçim | Değerlendirme kodunda 0,25 güven eşiğinin uLRP@0.50 olarak etiketlendiği ve farklı epoch/cooldown karşılaştırmalarının yanıltıcı olduğu görüldü. | lrp_conf_threshold=0.50 parametresi ayrıldı, eşikten bağımsız en iyi moLRP kaydı eklendi ve 4 modelin tamamı cooldown eklenmeden özdeş 50-epoch takvimine alındı. |
| D4. Düzenlileştirme Hatası | Palet düzenlileştirme kaybının hem katman içinde hem eğitim döngüsünde çift çarpıldığı (0,02×0,01=0,0002) kod incelemesinde tespit edildi. | Eğitim döngüsüne ön-ölçekleme kontrolü eklenerek çift ölçekleme hatası kapatıldı. |
| D5. İstatistiksel Test | Kare-bazlı bootstrap analizinin ardışık video kareleri arasındaki bağımlılığı ihmal ettiği, ilk p-değerinin permütasyon testi olmadığı ve sıfır-GT videolarda MR⁻² değerinin 0,0 yazıldığı belirlendi. | Video kümesi düzeyinde eşleştirilmiş bootstrap, eşleştirilmiş küme tam permütasyon p-değeri ve sıfır-GT için N/A koruması eklendi; düzeltmeler 21/21 birim testiyle doğrulandı. |
| D6. Test Verisi 8-Bit Kusuru | Final testi öncesi bit-derinliği kontrolü, Teledyne FLIR ADAS v2 test arşivindeki 2/8 videonun (1.598/3.749 kare = %42,6) gerçek 16-bit yerine 8-bit (0–255) TIFF olarak kaydedildiğini yakaladı. | TIFF başlık tabanlı yüksek-bit filtresi ve 2.151 kare / 6 video doğrulama kontrolü eklendi; ön-kayıt belgesi güncellenerek test sıfır sızıntıyla donduruldu. |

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
| Birincil Hipotez: v6_1 − 8bit_jpg | 29 vs 0 | +1,084 | +0,720 / +1,546 | +143 (+333 TP) | LOVO: 6/6 pozitif (bireysel: 3/6); %95 CI [-0,308, +10,571]; havuzlanmış permütasyon p=0,2188 (ağırlıksız sign-flip p=0,46875) → kesinleşmemiş. |

### Tablo #11

| BM SDG Amacı | İlgili Alt Hedef | TermalHDR Projesinin Somut Katkısı |
|---|---|---|
| SDG 3: Sağlıklı ve Kaliteli Yaşam | Hedef 3.6 (Trafik kazası ölümlerinin azaltılması) | Gece, sis, duman ve sıcak-noktalı (HDR) sürüş koşullarında yaya ve bisikletli (VRU) tespit güvenilirliğini koruma potansiyeli sunarak önlenebilir trafik ölümleri ve yaralanmaların azaltılmasına katkı sağlamayı hedefler. |
| SDG 9: Sanayi, Yenilikçilik ve Altyapı | Hedef 9.4 ve 9.5 (Kaynak-verimli yenilikçi teknoloji) | Ağır omurga büyütme veya kapalı-kutu ISP yongası yerine 29 parametreli açık kaynak yazılım ön-katmanıyla ek donanım gerektirmeyen düşük maliyetli bir algılama katmanı sağlar. |
| SDG 11: Sürdürülebilir Şehirler ve Topluluklar | Hedef 11.2 (Güvenli ve erişilebilir ulaşım sistemleri) | Toplu taşıma ve sürücü destek sistemlerinde (ADAS) düşük görünürlüklü koşullarda yaya ve bisikletli tespitini destekleyerek şehir içi yol güvenliğine katkı sunmayı amaçlar. |
| SDG 12: Sorumlu Üretim ve Tüketim | Hedef 12.2 (Doğal kaynakların verimli kullanımı) | Mevcut LWIR kameralardan ve orta seviye gömülü GPU'lardan yazılım katmanıyla ek bilgi çıkarma potansiyeli sunarak donanım yenileme ihtiyacını ve elektronik atık (e-atık) oluşumunu azaltmayı hedefler. |
| SDG 13: İklim Eylemi | Hedef 13.1 ve 13.2 (Düşük karbon ve iklim direnci) | Hafif ön-katman yapısı (6,33 ms, 29 param) hesaplama kaynaklarını verimli kullanma potansiyeli taşır. Enerji tüketimi ve karbon ayak izi üzerindeki gerçek etkinin ise ayrıca ölçülmesi gerekir. İHA tabanlı güneş santrali (GES) sıcak-nokta denetimi ve orman yangını erken tespiti, hedef saha doğrulaması gerektiren olası kullanım alanlarıdır. |

### Tablo #12

| Rapor Bölümleri | Raporun Benzerlik Oranı (%) | Maksimum Oran (%) |
|---|---|---|
| Giriş | 0 | 30 |
| Kuramsal Temeller | <1 (0,3) | 30 |
| Materyal ve Metot | 1,4 | 35 |
| Araştırma Bulguları ve Tartışma | <1 (0,4) | 20 |
| Sonuçlar | 0 | 20 |
| Raporun Geneli (Turnitin #3121057020) | 2 | 25 |
