# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi — Teknik Rapor

> Tüm sayılar ölçüm dosyalarından alınmıştır: `output/market_benchmark_clip_en.json` (varsayılan model),
> `output/demo_check.json` (uçtan uca demo), `output/ablation_report.json`. Çok dilli CLIP satırları
> bölgesel vektör ve LDA'dan önceki sürümde ölçülmüştür (`output/market_benchmark_mclip.json`).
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
         Her iz için en net 5 kesit (Laplacian) ─► CLIP ViT-B/32 (tüm vücut + üst + alt) ─► 1536 boyutlu vektör
Türkçe tarif ─► kural tabanlı ayrıştırıcı ─► {üst renk, alt tip, kol, saç, şapka, çanta, cinsiyet, ...}
                                                                              ▼
           Öznitelik olasılıkları (CLIP linear probe + HSV füzyonu) ─► ağırlıklı geometrik ortalama
                                                                              ▼
            Öğrenilmiş Re-ID (LDA izdüşümü, kalibre eşikler) ─► sıralı adaylar + kronolojik rota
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
- **Bölgesel CLIP vektörü:** Her kesit CLIP'e üç kez verilir: tüm vücut, üst bölge (%0–55) ve alt bölge
  (%45–100). Üç 512'lik vektör yan yana eklenerek 1536 boyutlu kişi vektörü oluşur; alt giysi rengini
  üst giysiden ayırmak bu sayede kolaylaşır.
- **CLIP linear probe (`clip_attributes.py`):** Dondurulmuş CLIP vektörleri üzerinde
  Market-1501-Attribute'un **gerçek etiketleriyle** eğitilmiş 9 lojistik regresyon başlığı. Her başlık
  için tüm vücut (512) ya da bölgesel (1536) girdiden doğrulamada iyi olanı seçilir.
  Hiperparametreler eğitim bölümünde, kimlik bazlı ayrımla seçildi; nadir sınıflarda (şapka)
  `class_weight="balanced"` ve dengeli doğrulukla model seçimi kullanıldı.
- **Füzyon:** Renk olasılıkları `α·probe + (1−α)·HSV`. α eğitim bölümünde seçilir: üst renkte α=1.0
  (bölgesel probe tek başına en iyi), alt renkte α=0.6 (HSV hâlâ katkı sağlıyor).
- **Gece IR:** Renk doğrulanamadığı için renk terimleri nötr olasılık (0.5) alır; diğer öznitelikler çalışır.
- **Puan:** Her kısıt için olasılıkların, ölçülmüş güvenilirliğe göre ağırlıklandırılmış **geometrik
  ortalaması**. Geometrik ortalama, tek bir kısıtı çok kötü tutan adayı (ör. renk tamamen yanlış) aritmetik
  ortalamadan daha sert cezalandırır.

### 2.4 Öğrenilmiş Re-ID ve rota (`src/train/train_clip_probe.py`, `src/search/video_searcher.py`)
- **LDA (Fisher) izdüşümü:** Ham CLIP "ne" olduğunu bilir, "kim" olduğunu bilmez: Market'te doğru ve
  yanlış eşleşmelerin benzerlik medyanı neredeyse aynıdır (0.905 / 0.904). Market eğitim bölümündeki
  751 kimlikle, 1536 boyutlu kişi vektörünü aynı kişiyi yaklaştıran, farklı kişileri uzaklaştıran 64
  boyutlu bir uzaya taşıyan doğrusal izdüşüm öğrenildi (büzülme 0.3; boyut ve büzülme doğrulama
  kimliklerinde seçildi; `weights/reid_proj_clip_en.npz`).
- **Kalibrasyon:** Doğrulama kimliklerinin farklı kameralardaki çiftlerinden eşikler ölçülür; kosinüs
  benzerliği `p_aynı ∈ [0,1]` olasılığına çevrilir.
- **Referans fotoğraf** verilirse `p_aynı` skora girer. Fotoğraf yoksa tarife güçlü uyan, gece IR olmayan
  adaylar **çapa** olur; diğer kameralarda çapaya kalibre eşiği geçecek kadar benzeyen izler yukarı çekilir
  (ör. çanta arkada kaldığı için tarifin bir kısmı görünmeyen kişi).
- **Rota (`select_route`, birim testli):** En iyi aday alt sınırın (0.45) altındaysa rota boş döner ("emin
  değilim" demek yanlış kişiyi göstermekten iyidir). Her kamerada; çapanın kendisi, tarife güçlü uyan
  (≥ 0.45 ve en iyinin %70'i) ya da çapayla aynı kişi (`p_aynı ≥ 0.5`) olan aday seçilir ve mutlak saate
  göre sıralanır. Gece IR adayları çapa olamaz; doğrulanmamış bir eşleşmeden yayılım yanlışı diğer
  kameralara taşır.

## 3. Değerlendirme

### 3.1 Veri ve protokol
**Market-1501**: 6 kamera, 1.501 kimlik; test bölümü 750 kimlik, 3.368 sorgu ve 19.732 galeri görüntüsü.
**Market-1501-Attribute**: her kimlik için 27 öznitelik etiketi. Tüm seçimler eğitim bölümünde yapıldı;
test bölümüne yalnızca raporlama için bakıldı.

Metrikler: doğruluk ve **dengeli doğruluk** (dengesiz sınıflarda yanıltıcı yüksek doğruluğu önlemek
için), **çoğunluk tabanı** (herkese en sık sınıfı söylemenin başarısı), **mAP**, **Rank-1 / Rank-5**.

### 3.2 Öznitelik doğruluğu (test, İngilizce CLIP, bölgesel vektör)
Renklerde doğruluk; diğerlerinde dengeli doğruluk (sınıflar dengesiz olduğundan).

| Öznitelik | Çoğunluk tabanı | Yalnız HSV | CLIP sıfır-atış | **CLIP probe (+HSV)** |
|---|---|---|---|---|
| Üst renk (8 sınıf, doğruluk) | %30.8 | %59.2 | %70.8 | **%78.0** |
| Alt renk (9 sınıf, doğruluk) | %39.9 | %49.2 | %30.2 | **%66.1** (probe %63.5 + HSV) |
| Alt giyim tipi | %33.3 | – | %74.1 | **%88.6** |
| Kol boyu | %50 | – | %82.3 | **%83.9** |
| Saç boyu | %50 | – | %65.6 | **%85.4** |
| Şapka | %50 | – | %76.4 | **%86.5** |
| Çanta var mı | %50 | – | %58.1 | **%76.7** |
| Sırt çantası | %50 | – | %65.8 | **%80.9** |
| Cinsiyet | %50 | – | %87.6 | **%91.5** |

Okuma: Gerçek etiketle eğitilen probe her öznitelikte sıfır-atış CLIP'ten iyidir; alt renkte sıfır-atış
tabanın bile altındayken (%30.2) probe + HSV %66.1'e çıkar. Klasik HSV alt renge hâlâ tamamlayıcı bilgi
katar; üst renkte bölgesel vektör HSV katkısını gereksiz kılmıştır (α=1.0 seçildi).

### 3.3 Türkçe tarifle kişi arama (750 sorgu × 750 kimlik)
Sorgular test kimliklerinin gerçek etiketlerinden şablonla üretilen zengin Türkçe tariflerdir
(ör. *"kısa kollu kırmızı üstlü, gri şortlu, kısa saçlı kişi"*). Ayrıştırıcı 750/750 sorguyu doğru çözdü.

| Yöntem | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Yalnız tam cümle eşleştirme — İngilizce CLIP | 0.101 | %11.7 | %35.2 |
| Yalnız tam cümle eşleştirme — çok dilli CLIP (önceki sürüm) | 0.253 | %33.3 | %65.7 |
| Öznitelik puanlaması — çok dilli CLIP (önceki sürüm) | 0.607 | %73.9 | %92.7 |
| **Öznitelik puanlaması — İngilizce CLIP, bölgesel vektör (son sistem)** | **0.651** | **%78.3** | **%96.4** |

Doğru kişi sorguların %78'inde ilk sırada, %96'sında ilk 5'te. Tam cümle teriminin ağırlığı eğitim
bölümünde **0** seçildi: cümlenin tamamını tek vektöre sıkıştırmak "hangi renk hangi giysiye ait"
bilgisini kaybettiriyor, yapılandırılmış öznitelik puanlaması tek başına en iyisi.

### 3.4 Kameralar arası Re-ID (Market standart protokolü, 3.368 sorgu × 19.732 galeri)

| Yöntem | Rank-1 | Rank-5 | Rank-10 | mAP |
|---|---|---|---|---|
| HSV şerit tanımlayıcı (klasik) | %12.0 | %22.2 | %28.0 | 0.043 |
| Ham CLIP görüntü vektörü | %19.4 | %33.6 | %40.9 | 0.058 |
| **Bölgesel CLIP + LDA izdüşümü (son sistem)** | **%71.1** | **%86.9** | **%91.5** | **0.487** |

Derin bir Re-ID ağı eğitmeden, saniyeler süren tek bir doğrusal adımla Rank-1 3.7 kat, mAP 8.4 kat arttı.
Uçtan uca eğitilmiş derin Re-ID ağları (ör. OSNet) bu veride %90'ın üzerine çıkar; aradaki fark doğrusal
izdüşüm ile derin ince ayar arasındaki farktır.

### 3.5 Uçtan uca demo (bilinen doğru cevapla, `src/eval/demo_check.py`)
Market-1501 kişilerinden üretilmiş 3 kameralı demo (`data/demo_cameras/`): gündüz dış alan, sarı
sodyum ışıklı depo ve gece IR koridor; 8 iz; hedef *"kırmızı tişörtlü, siyah pantolonlu, sırt çantalı
kadın"*. Hangi kişinin hangi kamerada hangi saniyelerde geçtiği `ground_truth.json`'da bilinir.

| Mod | Kamerada ilk sıra doğru | Rota kesinliği | Rota kapsaması |
|---|---|---|---|
| Yalnız tarif | 2/3 | 2/2 | 2/3 |
| Tarif + referans fotoğraf | **3/3** | 2/2 | 2/3 |

Rotaya giren her adım doğru kişidir. Hedef gece IR kamerasında da bulunur (fotoğrafla ilk sırada), ama
IR'de renk doğrulanamadığı için skoru rota alt sınırının altında kalır ve rotaya eklenmez. Bu bilinçli
bir **güvenli hata**dır: belirsiz bir adımı rotaya koymak yerine dışarıda bırakmak.

### 3.6 Ablasyon (demo kameraları, `src/eval/ablation_benchmark.py`)
- **MOG2 hareket kapısı:** Demoda kişiler videonun tamamında yürüdüğü için 225 örneklenen karenin yalnızca
  5'i (%2.2) boş kare olarak elendi; ısınma turu sonrası süreler kapı kapalı/açık 12.7 sn / 14.4 sn, yani
  **bu demoda ölçülebilir hız kazancı yok**. Kapının yararı boş sahnenin oranıyla doğru orantılıdır;
  saatlerce kimsenin geçmediği gerçek güvenlik kayıtlarında belirginleşmesi beklenir, ancak bu projede
  öyle bir kayıtta ölçülmedi. (Önceki sürümdeki "%29.8 elendi, 6.7 sn → 3.9 sn" sonucu silinen yapay
  videolarda ve ısınma etkisi ayrılmadan ölçülmüştü; geçerli sayılmamalıdır.)
- **Renk sabitliği (sarı ışıklı kamera, 3 kamerada arama):** Gray World + CLAHE kapalı / açık: hedef iki
  durumda da ilk sırada; en güçlü yanlış adaya fark 0.073 / 0.069. **Bu demoda ölçülebilir katkı yok.**
  Probe'lar ham Market görüntüleriyle eğitildiği için, ışık bozulmasını düzeltme işini büyük ölçüde
  öğrenilmiş öznitelikler üstleniyor olabilir.

### 3.7 Gerçek videolarda uçtan uca çalıştırma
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
   için varsayılan yapılmadı; tam cümle terimi eğitimde katkı vermediği için ağırlığı 0 seçildi),
4. Ham CLIP'in kimlik ayırt edemediği ölçülünce (Re-ID Rank-1 %19.4) LDA izdüşümü eğitildi (%71.1),
5. Ablasyon yapay videolar yerine doğru cevabı bilinen Market tabanlı demoda tekrarlandı ve klasik ön
   işleme adımlarının bu demoda ölçülebilir katkısı olmadığı dürüstçe raporlandı.

Bu süreç `docs/OGRENME_REHBERI.md` Bölüm 2'de ayrıntılı anlatılmıştır.

## 5. Sınırlılıklar
- Re-ID (Rank-1 %71.1) derin Re-ID ağlarının (%90+) gerisinde.
- Alt giyim rengi en zayıf öznitelik (%66.1).
- Gece IR'de renk doğrulanamadığından hedef IR kamerasında bulunsa da rotaya giremeyebilir (demoda kapsama 2/3).
- MOG2 ve renk sabitliğinin katkısı demoda ölçülemedi; uzun, boş sahneli gerçek kayıtta ölçülmedi.
- Değerlendirme şablonla üretilen tariflerle yapıldı; serbest insan tarifleriyle kullanıcı çalışması yapılmadı.
- Uçtan uca demo küçüktür (3 kamera, 8 iz); kimlik etiketli büyük bir video veri setinde ölçülmedi.
- Çok uzak kişilerde (< 80 px) çanta tespiti zoom ile de kaçabilir.
- Ayakkabı rengi, şapka rengi ve etiket sözlüğü dışı renkler (ör. turuncu) yalnızca sıfır-atış CLIP ile tahmin edilir.

## 6. Gelecek Çalışmalar
- OSNet gibi derin bir Re-ID ağını Market'te ince ayarlamak (LDA'nın %71'inden %90+'ya).
- Kimlik etiketli çok kameralı **video** veri setinde (ör. MARS, DukeMTMC-VideoReID) uçtan uca ölçüm.
- IR kamerada renk dışı özniteliklere ve Re-ID'ye dayanarak rotaya güvenle adım ekleyen bir kural.
- MOG2 kapısının uzun, boş sahneli gerçek güvenlik kayıtlarında ölçülmesi.
- Gerçek tanık tarifleriyle küçük bir kullanıcı çalışması.
- Kamera konumları ve yürüme süreleriyle rotayı kısıtlamak (fiziksel olarak imkânsız geçişleri elemek).

## 7. Yeniden Üretme
```bash
python3 -m unittest discover -s tests           # 22 birim testi
python3 src/train/train_clip_probe.py           # linear probe eğitimi
python3 src/eval/market_benchmark.py            # Market-1501 değerlendirmesi
python3 src/eval/demo_check.py                  # uçtan uca demo, bilinen doğru cevapla
python3 src/eval/ablation_benchmark.py          # ablasyon
streamlit run app.py                            # web arayüzü
```
