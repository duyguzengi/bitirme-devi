# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi — Teknik Rapor

> Tüm sayılar ölçüm dosyalarından alınmıştır: `output/market_benchmark_clip_en.json` (varsayılan model),
> `output/market_benchmark_mclip.json` (çok dilli model), `output/ablation_report.json`.
> Ayrıntılı anlatım: `docs/PROJE_ANLATIMI.md`; yöntem gerekçeleri ve jüri hazırlığı: `docs/OGRENME_REHBERI.md`.

## 1. Problem
Kayıp kişi vakalarında farklı güvenlik kameralarından gelen saatlerce kaydı insan gözüyle izlemek hem
yavaş hem de dikkat yorgunluğu nedeniyle hataya açıktır. Tanık genellikle kişiyi **sözle tarif eder**
(*"uzun saçlı, kısa kollu beyaz tişörtlü, siyah etekli kadın"*); bazen de elde bir **fotoğraf** vardır.

Bu proje, çoklu kamera arşivini bir kez indeksleyip, Türkçe (veya İngilizce) doğal dil tarifine ve/veya
referans fotoğrafa uyan kişileri **hangi kamerada, hangi zaman aralığında** görüldüğüyle birlikte güven
skoruna göre sıralar ve kameralar arası **olası rotayı** kronolojik olarak çıkarır.

## 2. Sistem Mimarisi

```
Video ─► MOG2 hareket kapısı ─► Gray World + CLAHE ─► YOLO11s + ByteTrack ─► kişi izleri (Track ID)
                                                                              │  + çanta sahipliği
                                                                              ▼
                                         Her iz için en net K kesit (Laplacian) ─► CLIP ViT-B/32 vektörü
Türkçe tarif ─► kural tabanlı ayrıştırıcı ─► {üst renk, alt tip, kol, saç, şapka, çanta, cinsiyet, ...}
                                                                              ▼
           Öznitelik olasılıkları (CLIP linear probe + HSV füzyonu) ─► ağırlıklı geometrik ortalama
                                                                              ▼
                              Kameralar arası Re-ID yayılımı ─► sıralı adaylar + kronolojik rota
```

İndeksleme videolar için bir kez yapılır; her yeni tarif yalnızca vektör işlemleri olduğundan
milisaniyeler sürer (`MultiCameraSearcher.index_videos()` / `search()`).

### 2.1 Klasik görüntü işleme katmanı (`src/preprocessing/`)
| Yöntem | Amaç |
|---|---|
| MOG2 arka plan çıkarımı + morfolojik açma/genişletme | Hareketsiz kareleri tespit aşamasına sokmadan atlamak (hız) |
| Gray World beyaz dengesi + CIELAB CLAHE | Sarı sokak lambası ve gölge kaynaklı renk sapmasını azaltmak |
| HSV doygunluk yüzdeliği | Gece IR (siyah-beyaz) kayıtları algılayıp renk kısıtlarını devre dışı bırakmak |
| Laplacian varyansı | Her iz için en net kesitleri seçmek |
| HSV + CIELAB bölge renk analizi | CLIP renk tahminine tamamlayıcı sinyal (füzyon) |

### 2.2 Tespit ve takip (`src/tracking/`)
YOLO11s kişi ve çanta sınıflarını (`backpack`, `handbag`, `suitcase`) tespit eder; ByteTrack her kişiye
video boyunca tekil bir Track ID verir. Çantalar, kutu kesişimi ve normalize merkez mesafesiyle sahibine
bağlanır. Çantası görünmeyen izlerde kişi kutusuna yakınlaştırılmış ikinci bir tespit (ROI-zoom) yapılır.

### 2.3 Öznitelik çıkarımı ve puanlama (`src/matching/`, `src/search/`)
- **Ayrıştırıcı (`query_parser.py`):** Türkçe/İngilizce tariften üst/alt renk, alt giyim tipi
  (pantolon/şort/etek), kol boyu, saç boyu, şapka (ve rengi), ayakkabı rengi, çanta (tipi ve rengi),
  cinsiyet çıkarır; "şapkasız" gibi olumsuzlukları tanır.
- **CLIP linear probe (`clip_attributes.py`):** Dondurulmuş CLIP görüntü vektörleri üzerinde
  Market-1501-Attribute'un **gerçek etiketleriyle** eğitilmiş 9 lojistik regresyon başlığı.
  Hiperparametreler eğitim bölümünde, kimlik bazlı ayrımla seçildi; nadir sınıflarda (şapka)
  `class_weight="balanced"` ve dengeli doğrulukla model seçimi kullanıldı.
- **Füzyon:** Renk olasılıkları `α·probe + (1−α)·HSV` (üstte α=0.8, altta α=0.4; eğitim bölümünde seçildi).
- **Puan:** Her kısıt için olasılıkların, ölçülmüş güvenilirliğe göre ağırlıklandırılmış **geometrik
  ortalaması**. Geometrik ortalama, tek bir kısıtı çok kötü tutan adayı (ör. renk tamamen yanlış) aritmetik
  ortalamadan daha sert cezalandırır.

### 2.4 Kameralar arası Re-ID ve rota (`src/search/video_searcher.py`)
- Referans fotoğraf verilirse CLIP vektörü kosinüs benzerliğiyle puana katılır.
- Fotoğraf yoksa en güçlü adayın görünümüne çok benzeyen (cos ≥ 0.94) diğer kameralardaki izler,
  tarifin bir kısmı görünmese de (ör. çanta arkada kaldı) yukarı çekilir.
- **Rota:** Her kameradaki en iyi aday, hem mutlak eşiği (0.45) hem de genel en iyi adayın %70'ini
  geçiyorsa rotaya girer; sonra zamana göre sıralanır. Göreli eşik, kişinin hiç geçmediği bir kameradaki
  "en iyi ama yanlış" adayın rotaya karışmasını engeller (`select_route`, birim testli).

## 3. Değerlendirme

### 3.1 Veri ve protokol
**Market-1501**: 6 kamera, 1.501 kimlik; test bölümü 750 kimlik, 3.368 sorgu ve 19.732 galeri görüntüsü.
**Market-1501-Attribute**: her kimlik için 27 öznitelik etiketi. Tüm seçimler eğitim bölümünde yapıldı;
test bölümüne yalnızca raporlama için bakıldı.

Metrikler: doğruluk ve **dengeli doğruluk** (dengesiz sınıflarda yanıltıcı yüksek doğruluğu önlemek
için), **çoğunluk tabanı** (herkese en sık sınıfı söylemenin başarısı), **mAP**, **Rank-1 / Rank-5**.

### 3.2 Öznitelik doğruluğu (test, İngilizce CLIP)
Renkler için doğruluk; diğerleri için dengeli doğruluk (sınıflar dengesiz olduğundan).

| Öznitelik | Çoğunluk tabanı | Yalnız HSV | CLIP sıfır-atış | CLIP probe | Probe + HSV |
|---|---|---|---|---|---|
| Üst renk (8 sınıf, doğruluk) | %30.8 | %59.2 | %70.8 | %75.0 | **%76.9** |
| Alt renk (9 sınıf, doğruluk) | %39.9 | %49.2 | %30.2 | %59.3 | **%61.7** |
| Alt giyim tipi | %33.3 | – | %74.1 | **%87.6** | – |
| Kol boyu | %50 | – | %82.3 | **%83.9** | – |
| Saç boyu | %50 | – | %65.6 | **%85.4** | – |
| Şapka | %50 | – | %76.4 | **%86.5** | – |
| Çanta var mı | %50 | – | %58.1 | **%76.4** | – |
| Sırt çantası | %50 | – | %65.8 | **%79.5** | – |
| Cinsiyet | %50 | – | %87.6 | **%90.5** | – |

Okuma: Gerçek etiketle eğitilen probe her öznitelikte sıfır-atış CLIP'ten iyidir; özellikle alt renkte
sıfır-atış tabanın bile altındayken (%30.2) probe %59.3'e çıkar. Klasik HSV, renklerde CLIP'e
tamamlayıcı bilgi katar ve füzyon her iki renkte en iyi sonucu verir.

### 3.3 Türkçe tarifle kişi arama (750 sorgu × 750 kimlik)
Sorgular test kimliklerinin gerçek etiketlerinden şablonla üretilen zengin Türkçe tariflerdir
(ör. *"kısa kollu kırmızı üstlü, gri şortlu, kısa saçlı kişi"*). Ayrıştırıcı 750/750 sorguyu doğru çözdü.

| Yöntem | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Yalnız tam cümle eşleştirme — İngilizce CLIP | 0.101 | %11.7 | %35.3 |
| Yalnız tam cümle eşleştirme — çok dilli CLIP | 0.253 | %33.3 | %65.7 |
| **Öznitelik puanlaması — İngilizce CLIP (varsayılan)** | 0.599 | **%76.9** | %91.3 |
| Öznitelik puanlaması — çok dilli CLIP | **0.607** | %73.9 | %92.7 |

Doğru kişi, sorguların %77'sinde ilk sırada, %91'inde ilk 5'te. Cümlenin tamamını tek vektöre
sıkıştırmak "hangi renk hangi giysiye ait" bilgisini kaybettirdiği için yapılandırılmış öznitelik
puanlaması belirgin şekilde üstündür.

### 3.4 Kameralar arası Re-ID (Market standart protokolü)

| Yöntem | Rank-1 | Rank-5 | mAP |
|---|---|---|---|
| HSV şerit tanımlayıcı (klasik) | %12.0 | %22.2 | 0.043 |
| CLIP görüntü vektörü — çok dilli | %13.0 | – | – |
| CLIP görüntü vektörü — İngilizce (varsayılan) | %19.4 | %33.6 | 0.058 |

CLIP kimlik ayırt etmek için eğitilmediğinden bu sinyal zayıftır (Re-ID'ye özel modeller bu veride %90+
Rank-1 alır). Sistemde Re-ID **yardımcı** sinyaldir; asıl arama öznitelik tabanlıdır. İngilizce CLIP'in
varsayılan seçilmesinin nedeni de budur.

### 3.5 Ablasyon (demo kameraları, `src/eval/ablation_benchmark.py`)
- **MOG2 hareket kapısı:** 114 örneklenen karenin 34'ü (%29.8) boş kare olarak elendi; işleme süresi
  6.66 sn → 3.95 sn (%41 kısalma).
- **Renk sabitliği (sarı ışıklı kamera):** Gray World + CLAHE ile en yüksek eşleşme skoru 0.420 → 0.443.
  Etki küçük ve tek videoda ölçüldü; genelleme için daha fazla veri gerekir.

### 3.6 Gerçek videolarda uçtan uca çalıştırma
Sistem `data/street_cameras` (11 sokak videosu), Mall AVM koridor kayıtları ve AllenAI Charades
videoları üzerinde uçtan uca çalıştırıldı (`output/*_search_report.json`). Bu videolarda kimlik
etiketi olmadığından nicel başarım ölçülemez; çıktılar görsel olarak incelendi.

## 4. Projenin gelişimi: dairesel değerlendirmeden gerçek ölçüme
İlk sürümde öznitelik ağı (`PedestrianAttributeCNN`), etiketleri projenin kendi HSV kuralından üretilen
verilerle eğitildi ve %93 civarı doğruluk raporlandı. Bu **dairesel değerlendirmedir**: model kuralı
taklit etmeyi öğrenir, ölçülen şey "kurala benzerlik"tir. Aynı model Market-1501'in gerçek etiketlerinde
üst renkte %33.4, çanta varlığında %40.1 aldı (çoğunluk tabanı %59.6'nın altında). Bunun üzerine:

1. Öznitelik ağı yerine CLIP + gerçek etiketli linear probe kullanıldı,
2. Bilimsel dayanağı olmayan "renk doygunluğundan cinsiyet" sezgisi (ölçülen %55.3 = çoğunluk tabanı) kaldırıldı,
3. Tüm kararlar aynı protokolle ölçülerek verildi (ör. çok dilli CLIP denendi, Re-ID'de geride kaldığı
   için varsayılan yapılmadı).

Bu süreç `docs/OGRENME_REHBERI.md` Bölüm 2'de ayrıntılı anlatılmıştır.

## 5. Sınırlılıklar
- Kameralar arası Re-ID zayıf (Rank-1 %19.4).
- Alt giyim rengi en zayıf öznitelik (%61.7).
- Değerlendirme şablonla üretilen tariflerle yapıldı; serbest insan tarifleriyle kullanıcı çalışması yapılmadı.
- Market-1501 sabit kesitlerden oluşur; video üzerinde kimlik etiketli nicel ölçüm yapılmadı.
- Çok uzak kişilerde (< 80 px) çanta tespiti zoom ile de kaçabilir.
- Ayakkabı rengi, şapka rengi ve etiket sözlüğü dışı renkler (ör. turuncu) yalnızca sıfır-atış CLIP ile tahmin edilir.
- Gece IR kayıtlarında renk bilgisi yoktur; diğer öznitelikler çalışmaya devam eder.

## 6. Gelecek Çalışmalar
- Re-ID'ye özel bir model (ör. OSNet) ya da CLIP üzerinde metrik öğrenme ile kameralar arası eşleştirmeyi güçlendirmek.
- Kimlik etiketli çok kameralı **video** veri setinde (ör. MARS, DukeMTMC-VideoReID) uçtan uca ölçüm.
- Gerçek tanık tarifleriyle küçük bir kullanıcı çalışması.
- Kamera konumları ve yürüme süreleriyle rota olasılığını kısıtlamak (fiziksel olarak imkânsız geçişleri elemek).

## 7. Yeniden Üretme
```bash
python3 -m unittest discover -s tests           # 18 birim testi
python3 src/train/train_clip_probe.py           # linear probe eğitimi
python3 src/eval/market_benchmark.py            # Market-1501 değerlendirmesi
python3 src/eval/ablation_benchmark.py          # ablasyon
streamlit run app.py                            # web arayüzü
```
