# Öğrenme Rehberi — Projeyi Nasıl Tamamladık?

Bu rehber, projede **neyin yanlış olduğunu**, **neyi neden değiştirdiğimizi** ve her tekniğin
**nasıl çalıştığını** anlatır. Jüri karşısında her satırı savunabilmen için yazıldı.
Okurken ilgili dosyayı yanında aç.

---

## 1. Sistem bir bakışta

```
 Video ──► MOG2 hareket kapısı ──► Gray World + CLAHE ──► YOLO11 + ByteTrack ──► İzler (track)
           (boş kareyi atla)        (renk düzeltme)         (kişi + çanta, ID)        │
                                                                                     ▼
                                              ROI-zoom çanta tespiti (2. aşama, sadece çantasız izler)
                                                                                     │
                                                                                     ▼
                Her iz için Top-5 en net kesit ──► CLIP (tüm vücut + üst + alt) ──► 1536 boyutlu vektör
                                                                                     │
 "kırmızı sırt çantalı, siyah ceketli" ──► Türkçe ayrıştırıcı ──► {bag:backpack, bag_color:red, upper:black}
                                                                                     │
                                                                                     ▼
              Her kısıt için olasılık (CLIP probe + HSV füzyonu) ──► Geometrik ortalama ──► Sıralama
                                                                                     │
                              Öğrenilmiş Re-ID (LDA, kalibre) + kameralar arası yayılım ──► Kronolojik rota
```

İndeksleme (videoları işleme) **bir kez** yapılır; her yeni tarif sadece vektör çarpımı
olduğundan milisaniyeler sürer. Bu yüzden `MultiCameraSearcher.index_video()` ve `search()` ayrıdır.

---

## 2. Eski projede ne yanlıştı?

| # | Sorun | Neden ciddi | Kanıt |
|---|---|---|---|
| 1 | Öznitelik CNN'i **sahte etiketle** eğitilmiş | Etiketleri projenin kendi HSV kuralı (`dominant_color`) üretmiş. CNN kuralı taklit etmeyi öğrenmiş; raporlanan %93 doğruluk "kurala ne kadar benziyor" demek, gerçek doğruluk değil. Buna **dairesel değerlendirme** (circular evaluation) denir. | `src/train/train_attribute_model.py` satır 103–111 |
| 2 | Cinsiyet/yaş başlıkları **hiç eğitilmemiş** ama skorun %75'i oradan | Rastgele başlatılmış ağırlık = rastgele çıktı | `output/merged_training_report.json`: `gender_acc: 0.0` |
| 3 | Cinsiyet sezgisi: "renk doygunluğu yüksekse kadın" | Bilimsel dayanağı yok; ölçünce şans düzeyinde | Bölüm 6, tablo A |
| 4 | ByteTrack ID vermeyince **ID uyduruluyordu** (`10000+i`) | Farklı kişiler aynı ize karışıyordu (demo'da `Track #10000`) | eski `person_tracker.py` |
| 5 | Gerçek etiketli **hiçbir arama ölçümü yok** | "Sistem ne kadar iyi?" sorusunun cevabı yoktu | — |
| 6 | Skor = aritmetik ortalama | "Siyah ceket %88" tek başına çanta uymasa da üst sıraya taşıyordu | eski `street_11_search_report.json`: ilk 8'in hepsi sadece siyah ceket |

> **Ders:** Bir modelin doğruluğunu, onu eğittiğin etiketleri üreten yöntemle ölçemezsin.
> Etiketler bağımsız (tercihen insan eliyle verilmiş) olmalı.

---

## 3. Katman katman teknikler

### 3.1 MOG2 hareket kapısı — `src/preprocessing/motion_gate.py`
Her piksel için arka planı bir **Gauss karışım modeli** (Mixture of Gaussians) ile modeller.
Yeni piksel bu dağılımlara uymuyorsa ön plandır. Gölgeler 127, ön plan 255 değeri alır; biz
sadece 255'i tutarız. Ardından **morfolojik açma** (erozyon→genişleme) tek piksellik gürültüyü
siler, **genişleme** parçalı insan lekesini birleştirir. Ön plan oranı eşiğin altındaysa kare
YOLO'ya hiç gönderilmez → hız kazancı.

### 3.2 Gray World + CLAHE — `src/preprocessing/color_constancy.py`
- **Gray World varsayımı:** bir sahnenin ortalama rengi gridir. Sarı sokak lambası altında
  R ve G ortalaması yükselir; her kanalı `gri_ortalama / kanal_ortalaması` ile çarparak dengeleriz.
  Kazanç `[0.6, 1.65]` ile sınırlı ki tek renkli sahnelerde patlamasın.
- **CLAHE (LAB'da):** sadece parlaklık (L) kanalında, küçük karolarda histogram eşitler.
  A/B (renk) kanallarına dokunmadığı için ton bozulmaz.
- **Gece IR tespiti:** HSV doygunluğunun 95. yüzdeliği çok düşükse görüntü siyah-beyazdır →
  renk kısıtları skora katılmaz. Ortalama yerine yüzdelik kullanmamızın sebebi: gri sahnede tek
  bir kırmızı çanta varsa ortalama düşük kalır ama 95. yüzdelik yükselir.

### 3.3 Laplacian keskinlik
Laplacian ikinci türevdir; keskin kenarlarda büyük, bulanıkta küçük değer verir. **Varyansı**
keskinlik ölçüsüdür. Her iz için en keskin K kesit (`top_k_frames=5`) saklanır.

### 3.4 YOLO11 + ByteTrack — `src/tracking/person_tracker.py`
- YOLO her karede kişi (COCO sınıf 0) ve çanta (24 sırt, 26 el, 28 valiz) kutuları verir.
- **ByteTrack** kutuları kareler arasında eşleştirir: önce yüksek güvenli tespitleri Kalman
  tahminiyle IoU üzerinden eşler, sonra düşük güvenlileri kalan izlerle eşler (kısmen örtülen
  kişiyi kaybetmemek için).
- **Düzeltme:** `boxes.id is None` ise artık kimlik uydurmuyoruz; o karedeki kişi tespitleri atlanır.

### 3.5 Çanta–kişi ilişkilendirme ve ROI-zoom (yeni)
Çanta kutusu, kesişimi ve merkez uzaklığı en uygun kişiye atanır (`associate_bags_to_persons`).

**Sorun:** CCTV'de kişi 60–120 px boyunda; çanta 10–20 px'e düşer ve tam karede YOLO kaçırır.
**Çözüm (iki aşamalı tespit):** çantası bulunamayan her izin en net karesinde kişi kutusunu
yanlardan %35 genişletip kırpıyoruz, 320 px'e büyütüp YOLO'yu **sadece bu kesitte** çanta için
çalıştırıyoruz (`zoom_bag_detection`). Bulunan kutu tekrar tam kare koordinatlarına çevrilir.
Takip durumunu bozmamak için ikinci, ayrı bir YOLO örneği kullanılır.

> **Dürüst sınırlılık:** TownCentre gibi çok uzak kameralarda zoom bile yetmiyor; orada çanta
> bilgisini ağırlıkla CLIP veriyor (Bölüm 3.6).

### 3.6 CLIP sıfır-atış (zero-shot) sınıflandırma — `src/matching/clip_attributes.py`
CLIP 400 milyon görüntü–metin çiftiyle eğitilmiş; görüntüyü ve metni **aynı 512 boyutlu uzaya**
taşır. Benzer anlamlar birbirine yakın düşer (kosinüs benzerliği).

Üst giyim rengini bulmak için:
1. Her renk için cümleler: *"a photo of a person wearing a red shirt"*, *"... red jacket"*, ...
2. Her cümleyi kodla, **ortalamasını** al (**prompt ensemble** — tek cümleye bağımlılığı azaltır).
3. Görüntü vektörü ile 11 renk vektörünün benzerliklerini `logit_scale` (~100) ile çarp, **softmax**.

Sonuç "kırmızı mı?" değil, **"11 rengin hangisi?"** sorusunun olasılık dağılımıdır; bu yüzden
kalibrasyonu iyidir. Eski kod tek bir pozitif ve tek bir "alakasız kişi" cümlesi arasında softmax
yapıyordu; o skor her zaman 0.5 civarında kalır ve ayırt edici değildir.

**Letterbox:** CLIP'in standart ön işlemesi kare *merkez kırpma* yapar. Kişi kesiti 2:1 olduğu
için baş ve ayaklar kesilir — alt giyim rengi tamamen kaybolabilir! Kesiti gri dolguyla kareye
tamamlayıp öyle küçültüyoruz (`letterbox_rgb`, testi: `test_letterbox_keeps_whole_person`).

### 3.7 Linear probe — gerçek etiketle "model eğitimi" — `src/train/train_clip_probe.py`
Sıfır-atış CLIP'in zayıf yanı: tüm kişiye tek vektör verdiği için **alt rengi üst renkle
karıştırır** (deneyde gördük: "kırmızı üst, siyah alt" kişiye "kırmızı alt" dedi).

Çözüm: CLIP'i **dondurup** (ağırlıklarına dokunmadan) vektörlerinin üstüne her öznitelik için bir
**lojistik regresyon** eğitiyoruz. Etiketler Market-1501-Attribute'un **insan eliyle verilmiş**
etiketleri. Model, 512 boyutlu uzayda "alt giyim rengi bilgisi hangi yönde" sorusunu öğrenir.

Neden tüm CLIP'i ince ayar (fine-tune) yapmadık?
- 12.936 görüntü 150 milyon parametreyi ince ayar için az; aşırı öğrenme riski yüksek.
- Linear probe Mac'te saniyeler sürer, GPU/Colab gerekmez.
- Literatürde (Radford ve ark., 2021) standart değerlendirme yöntemidir.

**Önemli detay — kimlik bazlı doğrulama ayrımı:** Düzenlileştirme parametresi `C`'yi seçmek için
*kimliklerin* %20'sini ayırdık. Görüntüleri rastgele ayırsaydık aynı kişinin farklı kamera
görüntüleri iki tarafa düşerdi ve doğrulama başarısı şişerdi (**veri sızıntısı**).

### 3.8 HSV + CLIP füzyonu
`p = α · p_CLIP + (1 − α) · p_HSV`. α'yı **eğitim bölümünde** taradık, en iyisini seçip **test
bölümünde** raporladık. Test verisine bakarak α seçseydik sonuç iyimser olurdu.

### 3.9 Olasılıksal skor: ağırlıklı geometrik ortalama — `src/search/video_searcher.py`
```
skor = exp( Σ wᵢ · log pᵢ  /  Σ wᵢ )
```
Bir **yumuşak VE**'dir. Tarif "siyah ceket VE kırmızı sırt çantası" diyorsa, çanta olasılığı
0.02 olan kişi siyah ceketi %90 olsa bile düşük skor alır. Aritmetik ortalamada
(0.9+0.02)/2 = 0.46 olurdu; geometrikte √(0.9·0.02) = 0.13.
Testi: `test_geometric_mean_rewards_full_match`.

### 3.10 Re-ID ve kameralar arası yayılım
Her izin Top-K kesitinin CLIP vektörlerinin ortalaması kimlik vektörüdür. Referans fotoğraf
verilirse kosinüs benzerliği `[reid_sim_low, reid_sim_high]` aralığında `[0,1]`'e çevrilir.
Fotoğraf yoksa, en güçlü adayın vektörüne çok benzeyen (≥ `cross_cam_min_sim`) diğer kamera
izleri yukarı çekilir — kişi çantasını arkaya almış olsa da yakalanır.
**Rota:** her kamerada en iyi aday (skor ≥ 0.45), zamana göre sıralı.

---

## 4. Değerlendirme nasıl yapıldı? — `src/eval/market_benchmark.py`

**Veri:** Market-1501 — 6 kamera, 1.501 kimlik, kişi kutuları. Test: 750 kimlik, 3.368 sorgu,
19.732 galeri görüntüsü. **Market-1501-Attribute** her kimliğe 27 öznitelik verir.

**Metrikler:**
- **Doğruluk + çoğunluk tabanı:** "Herkese en sık sınıfı söyleseydik" başarısı. Bir yöntem bunun
  altındaysa işe yaramıyordur. (Örn. bayanların oranı %45 → "hep erkek" demek %55 doğruluk verir.)
- **mAP (ortalama kesinlik):** Sıralamadaki her doğru sonucun konumunu ödüllendirir. 1.0 = tüm
  doğrular en üstte.
- **Rank-1 / Rank-5:** İlk 1 / ilk 5 sonuç içinde en az bir doğru var mı?

**Üç deney:** (A) öznitelik doğruluğu, (B) Türkçe tarifle kimlik arama, (C) kameralar arası Re-ID
(standart protokol: aynı kimliğin *aynı kameradaki* görüntüleri galeriden çıkarılır).

---

## 5. Sonuçlar

Tüm sayılar `output/market_benchmark_clip_en.json` dosyasından (son sistem: bölgesel CLIP + LDA Re-ID).
Seçimler (α, C, LDA boyutu, cümle ağırlığı) **eğitim** bölümünde yapıldı; aşağıdakiler **test** bölümü
(eğitimde hiç görülmemiş 750 kimlik). "Eski" sütunlar ilk sürümde aynı protokolle ölçülen değerlerdir.

### A) Öznitelik doğruluğu (3.368 test sorgu görüntüsü)

| Öznitelik | Çoğunluk tabanı | Eski HSV kuralı | Eski CNN (sahte etiket) | Eski sezgi | CLIP sıfır-atış | **Son sistem** |
|---|---|---|---|---|---|---|
| Üst renk (8 sınıf) | %30.8 | %59.2 | %33.4 | – | %70.8 | **%78.0** |
| Alt renk (9 sınıf) | %39.9 | %49.2 | %45.2 | – | %30.2 | **%66.1** |
| Çanta var mı | %59.6 | – | %40.1 | – | %50.2 | **%76.8** |
| Sırt çantası | %74.9 | – | – | – | %80.0 | **%80.8** |
| Cinsiyet | %55.4 | – | – | %55.3 | %87.5 | **%91.6** |

(Ham doğruluk. Sırt çantasında taban yüksek olduğundan dengeli doğruluğa da bak: sıfır-atış %65.8 → son sistem %80.9.)

**Okuma:**
- Eski CNN'in raporda %93 yazan renk doğruluğu gerçek etiketlerde **%33 / %45**; çanta için **%40**, yani
  "hep çanta yok" demekten (%59.6) bile kötü. Dairesel eğitimin somut kanıtı.
- Eski cinsiyet sezgisi **%55.3** = çoğunluk tabanı (%55.4). Yani hiçbir bilgi taşımıyor.
- Sıfır-atış CLIP alt renkte **%30** — tabanın bile altında, çünkü üst rengi alta yansıtıyor.
  Gerçek etiketle eğitilen probe ve **bölgesel vektör** (alt bölge ayrı kodlanıyor) bunu **%66.1**'e çıkarıyor.
- Klasik HSV alt renkte hâlâ tamamlayıcı (α=0.6); üst renkte bölgesel probe tek başına en iyisi (α=1.0).

### B) Türkçe tarifle kimlik arama (750 zengin sorgu, 750 kimlik)
Sorgular: *"kısa kollu kırmızı üstlü, gri şortlu, kısa saçlı kişi"* gibi. Türkçe ayrıştırıcı **750/750** doğru.
Ayrıntılı karşılaştırma Bölüm 5.1'de; son sistem: **mAP 0.651, Rank-1 %78.3, Rank-5 %96.4**.
Doğru kişi 4 sorgudan 3'ünde ilk sırada, 25 sorgudan 24'ünde ilk 5'te.

### C) Kameralar arası Re-ID (standart Market protokolü, 3.368 sorgu × 19.732 galeri)

| Yöntem | Rank-1 | Rank-5 | mAP |
|---|---|---|---|
| Eski HSV şerit tanımlayıcı | %12.0 | %22.2 | 0.043 |
| Ham CLIP görüntü vektörü | %19.4 | %33.6 | 0.058 |
| **Bölgesel CLIP + LDA izdüşümü (son sistem)** | **%71.1** | **%86.9** | **0.487** |

**Neden ham CLIP zayıftı:** Doğru eşleşmelerin benzerlik medyanı 0.905, yanlışlarınki 0.904 — CLIP iki farklı
insanı da "tişörtlü yaya" diye aynı yere koyuyor; *ne* olduğunu biliyor, *kim* olduğunu değil.
**LDA ne yaptı:** Market eğitim bölümünün 751 kimliğini sınıf sayıp, aynı kişiyi yaklaştıran / farklı kişileri
uzaklaştıran 64 boyutlu doğrusal izdüşümü öğrendi (Fisher ölçütü: sınıf içi saçılma küçük, sınıflar arası büyük).
Benzerlik doğrulama kimliklerinde ölçülen eşiklerle `p_aynı` olasılığına çevrilir (`docs/PROJE_ANLATIMI.md` Aşama 16).
Derin Re-ID ağları (OSNet vb.) bu veride %90+ alır; fark, tek doğrusal katman ile uçtan uca eğitim arasındaki farktır.

### D) Uçtan uca demo ve ablasyon
Market kişilerinden üretilmiş 3 kameralı demoda (`src/eval/demo_check.py`) doğru cevap bilinir: yalnız tarifle
kamerada ilk sıra 2/3, tarif + fotoğrafla 3/3; rotadaki adımların hepsi doğru kişi (2/2). Gece IR kamerasında
renk doğrulanamadığı için hedef rotaya alınmıyor (güvenli hata). Aynı demoda MOG2 kapısı ve renk sabitliğinin
**ölçülebilir katkısı çıkmadı** (`docs/PROJE_RAPORU.md` §3.6) — bunu saklamıyoruz.

---

## 5.1 Güncelleme: çanta odaklı aramadan GENEL kişi tarifine

**Sorun:** İlk sürüm tarifte en çok çantaya yaslanıyordu. Oysa tanık genelde "uzun saçlı, etekli,
şapkalı bir kadın" der; çanta tarifin yalnızca bir parçası.

**Yapılanlar:**
1. **Yeni eğitim etiketleri** (`scripts/prepare_market_attributes.py`): Market-1501-Attribute'tan
   alt giyim tipi (pantolon/şort/etek), kol boyu, saç boyu ve şapka çıkarıldı. Probe artık 9 başlık eğitiyor.
2. **Ayrıştırıcı** yeni kelimeleri tanıyor: şortlu/etekli/elbiseli, kısa kollu/askılı, uzun saçlı/at
   kuyruklu, şapkalı/bereli, "şapkasız" (olumsuzluk), ayakkabı rengi, şapka rengi.
3. **Puanlama:** kıyafet tipi 0,9, cinsiyet 0,8, şapka 0,8, saç boyu 0,7, kol 0,6; çanta 1,0 → 0,8,
   çanta rengi 0,8 → 0,6. Ağırlık = özelliğin ölçülmüş güvenilirliği.
4. **Nadir sınıf dersi:** Şapka probe'u ilk denemede herkese "şapkasız" dedi: %97,7 doğru görünüyor
   ama işe yaramıyor (dengeli doğruluk %50). Model seçimini **dengeli doğrulukla** yapıp
   `class_weight="balanced"` ekleyince dengeli doğruluk %70'e çıktı.
5. **Çok dilli CLIP denendi** (XLM-RoBERTa metin kodlayıcı, Türkçe dahil 100 dil) ve **tam cümle
   eşleştirme** eklendi: Türkçe tarifin tamamı tek vektöre çevrilip izlerle karşılaştırılır,
   adaylar arasında z-skoru alınıp `sigmoid(1,5·z)` ile olasılığa çevrilir.

**Zengin tariflerle sonuç (750 sorgu, ör. "kısa kollu kırmızı üstlü, gri şortlu, kısa saçlı kişi"):**
(İlk beş satır bölgesel vektörden önceki sürüm; son satır güncel sistem.)

| Yöntem | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Yalnız tam cümle — İngilizce CLIP | 0.101 | %11.7 | %35.3 |
| Yalnız tam cümle — çok dilli CLIP | 0.253 | %33.3 | %65.7 |
| Öznitelik puanlaması — İngilizce CLIP (önceki sürüm) | 0.599 | **%76.9** | %91.3 |
| Öznitelik puanlaması — çok dilli CLIP | **0.607** | %73.9 | %92.7 |
| Öznitelik + tam cümle — çok dilli CLIP | 0.604 | %73.9 | %93.3 |
| **Öznitelik — İngilizce CLIP, bölgesel vektör (son sistem)** | **0.651** | **%78.3** | **%96.4** |

| Yeni öznitelik (dengeli doğruluk, test) | Çoğunluk tabanı | CLIP probe |
|---|---|---|
| Alt giyim tipi | %33.3 | **%87.6** |
| Kol boyu | %50 | **%83.9** |
| Saç boyu | %50 | **%85.4** |
| Şapka | %50 | **%86.5** |

**Ne öğrendik:**
- Çok dilli model Türkçeyi 2,5 kat daha iyi anlıyor, ama cümlenin tamamını tek vektöre sıkıştırmak
  "hangi renk hangi giysiye ait" bilgisini kaybettiriyor. Yapılandırılmış öznitelik puanlaması çok daha güçlü.
- İki model öznitelikte başabaş; ham Re-ID'de İngilizce CLIP belirgin üstün (Rank-1 %19.4 vs %13.0).
  Bu yüzden **İngilizce CLIP varsayılan** kaldı ve bölgesel vektör + LDA onun üzerine kuruldu; çok dilli
  model `CLIP_MODEL=mclip` ile açılıyor (onun için bölgesel probe ve LDA eğitilmedi).
- Son sistemde tam cümle teriminin ağırlığı eğitim bölümünde **0** seçildi: katkı vermiyor.
- "Daha büyük / daha yeni model" otomatik olarak daha iyi değildir; karar **aynı protokolle ölçerek** verilir.

---

## 6. Jüri soruları ve cevapları

**S: Neden kendi modelinizi sıfırdan eğitmediniz?**
C: İlk denememizde etiketleri kendi HSV kuralımız ürettiği için model kuralı taklit etti
(dairesel). Gerçek etiketli büyük veri olmadan sıfırdan eğitim güvenilir değil. Önceden eğitilmiş
CLIP'i dondurup gerçek etiketlerle linear probe eğittik ve bunu ölçtük.

**S: Klasik görüntü işlemenin katkısı ne?**
C: MOG2 kareleri eler (hız), Gray World/CLAHE renk düzeltir, Laplacian en net kareyi seçer,
HSV renk analizi CLIP ile füzyona girer, ROI-zoom çanta tespitini güçlendirir. Füzyon ağırlığı
ölçümle seçildi (Bölüm 5).

**S: Test verisine aşırı uyum (overfitting) yaptınız mı?**
C: Hayır. α ve C eğitim bölümünde, kimlik bazlı ayrımla seçildi; test bölümüne sadece bir kez
raporlama için bakıldı.

**S: Çok dilli CLIP'i neden varsayılan yapmadınız?**
C: İkisini aynı protokolle ölçtük. Öznitelik aramasında başabaşlar (mAP 0.599 / 0.607), ama
görüntüden kimlik ayırt etmede (ham Re-ID) İngilizce CLIP %19.4, çok dilli %13.0 Rank-1 aldı.
Tam cümle terimi de kayda değer kazanç getirmedi. Bölgesel vektör ve LDA İngilizce model üzerine kuruldu
(son sistem mAP 0.651, Re-ID Rank-1 %71.1). Çok dilli model seçenek olarak duruyor.

**S: Re-ID için neden derin bir ağ eğitmediniz?**
C: Disk ve donanım kısıtı vardı; önce ucuz ve açıklanabilir yolu ölçtük. Dondurulmuş CLIP vektörleri
üzerine LDA ile tek doğrusal izdüşüm, Rank-1'i %19.4'ten %71.1'e çıkardı. OSNet gibi derin ağlar %90+ alır;
bu, gelecek çalışma olarak duruyor.

**S: Klasik ön işleme (MOG2, Gray World + CLAHE) gerçekten işe yarıyor mu?**
C: Bilinen doğru cevaplı demoda ölçülebilir katkıları çıkmadı: kişiler sürekli yürüdüğünden MOG2'nin atacağı
boş kare azdı (%2.2), renk sabitliği de hedefin sırasını değiştirmedi. Önceki "%29.8 kare elendi" sonucu yapay
videolarda ve ısınma etkisi ayrılmadan ölçülmüştü; geçersiz saydık. MOG2'nin yararı boş sahne oranına bağlı;
uzun, boş güvenlik kayıtlarında ölçmek gelecek çalışma.

**S: Market-1501 sabit kesitler; sistem videoda nasıl çalışıyor?**
C: Videoda YOLO+ByteTrack aynı tip kesitleri üretiyor; Market da gerçek kamera kesitlerinden
oluşur. Ayrıca `data/street_cameras` üzerinde uçtan uca çalıştırdık (Bölüm 5'teki örnek sorgular).

---

## 7. Sınırlılıklar (tezde mutlaka yaz)
- Çok uzak kameralarda (kişi < 80 px) YOLO çantayı zoom ile de kaçırabiliyor.
- Market-1501 etiket sözlüğünde olmayan renkler (örn. turuncu üst) için yalnızca sıfır-atış CLIP var.
- Kameralar arası Re-ID LDA ile Rank-1 %71.1; derin Re-ID ağlarının (%90+) gerisinde.
- Gece IR kamerasında hedef bulunsa da renk doğrulanamadığı için rotaya alınmayabilir (demoda kapsama 2/3).
- MOG2 ve renk sabitliğinin katkısı demoda ölçülemedi.
- Yaş etiketi Market'te çok dengesiz (%85 tek sınıf); yaş için probe eğitilmedi, sıfır-atış kullanılıyor.
- Gece IR görüntüde renk bilgisi yok; kıyafet tipi/saç/şapka/çanta/cinsiyet/Re-ID çalışır.
- Ayakkabı ve şapka rengi için eğitim etiketi yok; yalnızca sıfır-atış CLIP (düşük ağırlık).
- Alt giyim rengi hâlâ en zayıf öznitelik (%66.1).
- Değerlendirme Türkçe tarifleri otomatik ürettiğimiz şablonlarla yapıldı; serbest insan tarifleriyle
  kapsamlı bir kullanıcı çalışması yapılmadı.

---

## 8. Çalıştırma

```bash
# Testler (22 adet)
python3 -m unittest discover -s tests -v

# Linear probe eğitimi (~6 dk, çoğu CLIP kodlama; vektörler output/cache'e kaydedilir)
python3 src/train/train_clip_probe.py

# Market-1501 değerlendirmesi (~15 dk ilk sefer, sonra önbellekten ~5 dk)
python3 src/eval/market_benchmark.py

# Uçtan uca demo (bilinen doğru cevapla) ve ablasyon (~1-2 dk)
python3 src/eval/demo_check.py
python3 src/eval/ablation_benchmark.py

# Aynısı çok dilli CLIP ile (önce probe'ları o model için eğit)
CLIP_MODEL=mclip python3 src/train/train_clip_probe.py
CLIP_MODEL=mclip python3 src/eval/market_benchmark.py

# Web arayüzü
streamlit run app.py
```

---

## 9. Kendin dene (öğrenmeyi pekiştirmek için)
1. `PipelineConfig.color_fusion_alpha` değerini 0.0 ve 1.0 yapıp aynı sorguyu çalıştır; sıralama nasıl değişti?
2. `score_track` içinde geometrik ortalamayı aritmetik ortalamayla değiştir, `test_geometric_mean_rewards_full_match` neden kırılıyor?
3. `_UPPER_TEMPLATES` listesinden cümle sil/ekle, benchmark'ta sıfır-atış doğruluğu nasıl etkileniyor?
4. `letterbox_rgb` yerine düz `cv2.resize(crop, (224, 224))` kullan; alt renk doğruluğu ne oluyor? (İpucu: en-boy oranı bozulur.)
