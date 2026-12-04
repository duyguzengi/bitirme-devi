# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi

## Projenin Baştan Sona Teknik Anlatımı

Projenin amacı: birden fazla güvenlik kamerasının kaydında, **"uzun saçlı, kısa kollu beyaz tişörtlü, siyah etekli, sırt çantalı kadın"** gibi Türkçe bir tarife uyan kişiyi bulmak. Tarif kıyafet renklerini, alt giyim tipini (pantolon/şort/etek), kol boyunu, saç boyunu, şapkayı, ayakkabı rengini, cinsiyeti ve çantayı içerebilir; çanta tarifin yalnızca bir parçasıdır. Sistem kişinin **hangi kamerada, hangi saniyeler arasında** göründüğünü ve **kameralar arasında hangi sırayla dolaştığını** (rotasını) çıkarır.

Sistem iki ana evreden oluşur:

1. **İndeksleme (ağır iş, video başına bir kez yapılır):** Video okunur, kişiler bulunur ve takip edilir, her kişiden en iyi görüntüler ve özellik vektörleri saklanır.
2. **Arama (hafif iş, her sorguda yapılır):** Tarif çözümlenir, saklanan her kişi tarife göre puanlanır ve sıralanır.

Bu ayrımın nedeni: 10 dakikalık bir videoyu işlemek dakikalar sürer, ama işlendikten sonra her yeni tarif milisaniyeler içinde sonuç verir. Kodda bu ayrım `MultiCameraSearcher.index_video()` ve `search()` fonksiyonları olarak durur.

```
 Video ─► MOG2 hareket kapısı ─► Gray World + CLAHE ─► YOLO11 + ByteTrack ─► İzler (track)
          (boş kareyi atla)       (renk düzeltme)        (kişi + çanta, ID)       │
                                                                                 ▼
                                  ROI-zoom çanta tespiti (2. aşama, sadece çantasız izler)
                                                                                 │
                                                                                 ▼
                      Her iz için Top-5 en net kesit ─► CLIP ─► 512 boyutlu vektör
                                                                                 │
 "uzun saçlı, siyah etekli kadın" ─► Türkçe ayrıştırıcı ─► {renkler, alt tip, saç, ...}
                                                                                 │
                                                                                 ▼
        Her kısıt için olasılık (CLIP probe + HSV füzyonu) ─► Geometrik ortalama ─► Sıralama
                                                                                 │
                                               Kameralar arası Re-ID ─► Kronolojik rota
```

Aşağıda bir videonun sistemde izlediği yol adım adım anlatılmaktadır.

---

## AŞAMA 0 — Veri Kaynakları

| Kaynak | Ne işe yarıyor |
|---|---|
| `data/demo_cameras/` | Yapay demo videolar (`generate_demo_videos.py`). YOLO, Ultralytics'in örnek fotoğraflarındaki kişileri kırpar; kişilerin üst ve alt kısımları boyanır, isteğe bağlı kırmızı çanta yapıştırılır ve sahte bir sokak arka planında yürütülür. Üç kamera: gündüz, sarı ışık, gece IR. Kontrollü deney için; gerçekçi değil. |
| `data/street_cameras/` | 11 gerçek CCTV videosu (TownCentre, koridor, mağaza vb.). Uçtan uca demo için. |
| `data/market1501/` | 6 kameralı, 1.501 kimlikli gerçek kişi kesitleri ve her kimlik için insan eliyle verilmiş 27 öznitelik etiketi (Market-1501-Attribute). Ölçüm ve eğitim için. |

---

## AŞAMA 1 — Videoyu Okumak ve Kare Örneklemek

Dosya: `src/tracking/person_tracker.py` → `process_video()`

- Video `cv2.VideoCapture` ile açılır; FPS ve toplam kare sayısı okunur. FPS bilgisi yoksa 25 kabul edilir.
- **Her kare işlenmez.** `sample_fps = 8` ayarıyla saniyede 8 kare seçilir: `frame_step = round(video_fps / 8)`. 25 FPS'lik bir videoda bu, her 3. kare demektir.
- **Neden:** Bir insan 0,125 saniyede çok az yer değiştirir; her kareyi işlemek 3 kat daha yavaş olurdu ve yeni bilgi getirmezdi.
- **Neden daha seyrek değil:** 4 FPS denendi; hızlı yürüyen kişide iki örnek kare arasında kutu o kadar kayıyordu ki ByteTrack'in yeni izi onaylamak için istediği örtüşme (IoU ≥ 0,3) sağlanmadı ve **hiç iz oluşmadı**. Örnekleme hızı takipçinin varsayımlarıyla uyumlu olmalıdır.
- Her karenin zaman damgası `kare_no / fps` ile hesaplanır. Sonuçlardaki "12,4 sn – 18,0 sn" aralıkları buradan gelir.

---

## AŞAMA 2 — MOG2 Hareket Kapısı (Klasik Görüntü İşleme)

Dosya: `src/preprocessing/motion_gate.py`

**Sorun:** Güvenlik kameraları saatlerce boş sokak çeker. Bu karelerde YOLO'yu çalıştırmak zaman kaybıdır.

**Yöntem: arka plan çıkarımı (background subtraction).**

1. Hız için kare önce **320 piksel genişliğe küçültülür**. İnsan büyüklüğündeki lekeler bu çözünürlükte hâlâ görünür.
2. `cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=28, detectShadows=True)` uygulanır:
    - **MOG2 (Mixture of Gaussians)** her piksel için son 120 karedeki renk değerlerini birkaç **Gauss dağılımının karışımı** olarak modeller. Örneğin rüzgârda iki renk arasında gidip gelen bir yaprak pikseli için iki Gauss tutulur.
    - Yeni piksel bu dağılımların hiçbirine uymuyorsa (Mahalanobis uzaklığının karesi 28'den büyükse) **ön plan** sayılır.
    - Gölgeler ayrıca tespit edilir: gölge, aynı rengin daha karanlık hâlidir ve maskede **127**, gerçek ön plan **255** değerini alır. **Yalnızca 255 tutulur**; böylece hareket eden bir bulut gölgesi "insan" sanılmaz.
3. **Morfolojik temizlik:**
    - **Açma (opening) = erozyon + genişleme**, 3×3 elips çekirdekle: tek tük gürültü piksellerini siler. Erozyon küçük lekeleri yok eder, genişleme büyük lekeleri eski boyutuna döndürür.
    - **Genişleme (dilate)**, 5×5 çekirdekle: bir insanın parçalı lekelerini (kafa, gövde, bacak) birleştirir.
4. **Karar:** Ön plan piksel oranı **%0,25** veya daha fazlaysa karede hareket vardır ve kare YOLO'ya gider; değilse atlanır.
5. **Isınma:** İlk 8 kare her zaman geçer, çünkü model henüz arka planı öğrenmemiştir.

Eski ablasyon deneyinde (yapay demo videolarında) karelerin **%29,8'i elendi** ve işlem süresi **6,66 sn'den 3,95 sn'ye** indi.

---

## AŞAMA 3 — Kareyi Standartlaştırmak ve Gece IR Tespiti

- Kare **720 piksel genişliğe** küçültülür (`INTER_AREA`, küçültmede bozulmayı en aza indiren yöntem). Böylece farklı çözünürlükteki kameralar aynı ölçekte işlenir.
- **Gece IR tespiti** (`is_night_ir_frame`): Kare HSV uzayına çevrilir ve **doygunluk (S) kanalının 95. yüzdeliğine** bakılır. Bu değer 28'den küçükse görüntü siyah-beyazdır, yani gece kızılötesi kayıttır.
- **Neden ortalama değil de 95. yüzdelik:** Gri bir sahnede tek bir kırmızı çanta varsa ortalama doygunluk yine düşük çıkar ve sahne yanlışlıkla "gece" sayılır. 95. yüzdelik ise o küçük renkli bölgeyi yakalar.
- **Sonuç:** Gece IR'de renk kısıtları ("kırmızı", "siyah") puanlamaya **hiç katılmaz**, çünkü renk bilgisi fiziksel olarak yoktur.

---

## AŞAMA 4 — Renk Sabitliği: Gray World + CLAHE

Dosya: `src/preprocessing/color_constancy.py`

**Sorun:** Sarı sokak lambası altında beyaz bir tişört sarı görünür. Renkle arama yapan bir sistem için bu ölümcül bir hatadır.

### 4.1 Gray World Beyaz Dengesi

- **Varsayım:** Bir sahnenin ortalama rengi nötr gridir.
- R, G, B kanallarının ortalamaları hesaplanır. Sarı ışıkta R ve G ortalaması yüksek, B düşük çıkar.
- Her kanal `kazanç = gri_ortalama / kanal_ortalaması` ile çarpılır. Böylece B kanalı güçlenir, R ve G kanalları zayıflar.
- Kazanç **0,6 – 1,65** aralığında sınırlanır. Sınır olmasaydı yeşil bir çim sahnesi aşırı "düzeltilip" morarırdı.
- Gece IR'de bu adım kapatılır, çünkü düzeltilecek renk yoktur.

### 4.2 CLAHE (LAB Uzayında)

- Görüntü **CIELAB** uzayına çevrilir. Bu uzayda **L** parlaklık, **A** yeşil–kırmızı, **B** mavi–sarı eksenidir.
- **Yalnızca L kanalına** CLAHE uygulanır: **Contrast Limited Adaptive Histogram Equalization**.
    - Görüntü 8×8 karoya bölünür ve her karoda ayrı histogram eşitleme yapılır. Böylece gölgedeki kişi de aydınlıktaki kişi de netleşir.
    - **Contrast limited** (`clipLimit=2.0`): Histogramda bir değer çok sık görülüyorsa kırpılır, böylece gürültü aşırı büyütülmez.
- A ve B kanallarına dokunulmadığı için **renk tonu değişmez**, sadece kontrast artar. Aynı işlem RGB'de yapılsaydı renkler bozulurdu.

**Önemli ayrıntı:** Bu iyileştirilmiş kare **YOLO'ya ve HSV renk analizine** verilir. **CLIP'e ise ham kesit** verilir. Nedeni: CLIP probe'u ham Market-1501 görüntüleriyle eğitildi; ona eğitimdekinden farklı türde bir görüntü vermek hataya yol açar. Bu ilkeye **eğitim ve test dağılımının uyumu** denir.

---

## AŞAMA 5 — YOLO11 ile Nesne Tespiti

- Model: **YOLO11s**, COCO veri setinde (80 sınıf) önceden eğitilmiş.
- Sadece 4 sınıf istenir: **kişi (0), sırt çantası (24), el çantası (26), valiz (28)**.
- `imgsz=480`: Kare, ağa girmeden önce 480 piksele ölçeklenir; hız ile doğruluk arasında bir denge.
- Eşikler: kişi için güven en az **0,30**, çanta için en az **0,22**. Çantalar küçük olduğu için YOLO onlara daha düşük güven verir; eşik de bu yüzden daha düşük.
- **YOLO nasıl çalışır:** Tek bir ileri geçişte görüntüyü ızgaralara böler; her bölge için "burada nesne var mı, sınıfı ne, kutusu nerede" sorularını aynı anda tahmin eder (tek aşamalı dedektör). Ardından **NMS (Non-Maximum Suppression)**, aynı nesne için üretilmiş üst üste binen kutulardan en güvenlisini tutar.

---

## AŞAMA 6 — ByteTrack ile Takip (Kimlik Atama)

Çağrı: `model.track(..., tracker="bytetrack.yaml", persist=True)`

**Sorun:** YOLO her kareyi bağımsız işler; "1. karedeki kişi ile 2. karedeki kişi aynı mı?" sorusunu bilmez.

**ByteTrack'in adımları:**

1. **Kalman filtresi:** Her iz için konum ve hız tutulur ve bir sonraki karede kutunun nerede olacağı tahmin edilir (sabit hız modeli).
2. **İlk eşleştirme:** Yüksek güvenli tespitler, tahmin edilen kutularla **IoU (Intersection over Union: kesişim alanı / birleşim alanı)** üzerinden eşleştirilir. Optimal eşleştirme **Macar algoritması** ile bulunur (`lap` kütüphanesi).
3. **İkinci eşleştirme (ByteTrack'in yeniliği):** Düşük güvenli tespitler çöpe atılmaz; eşleşmemiş izlerle ikinci kez eşleştirilir. Kısmen bir direğin arkasında kalan ve YOLO'nun düşük güvenle bulduğu kişi böylece kaybolmaz.
4. Eşleşmeyen yeni tespitlere **yeni ID** verilir. Birkaç kare görünmeyen izler bir süre bekletilir, sonra silinir.

- `persist=True`: Takipçi durumu kareler arasında korunur.
- Her yeni videoda `model.predictor = None` ile takipçi sıfırlanır; Kamera 1'deki 5 numaralı kişi Kamera 2'ye taşınmaz.

**Düzeltilen hata:** ByteTrack bir karede ID veremezse (örneğin ilk karelerde) eski kod kişilere `10000, 10001...` gibi uydurma ID'ler veriyordu. Bu numaralar her karede aynı sırayla yeniden dağıtıldığı için **farklı kişiler aynı ize karışıyordu** (demo raporundaki "Track #10000"). Artık ID'siz tespitler o karede atlanıyor.

---

## AŞAMA 7 — Çantayı Sahibine Bağlamak

Fonksiyon: `associate_bags_to_persons()`

Yere bırakılmış bir valiz en yakın kişiye yanlışlıkla bağlanmamalıdır. Her çanta için her kişi kutusuna şu ölçüler hesaplanır:

- **Kesişim oranı** = (çanta ile kişi kutusunun ortak alanı) / çanta alanı. Sırt çantası kişi kutusunun içinde olduğu için bu oran yüksek çıkar.
- **Merkez içeride mi:** Çanta merkezi, yanlardan %15, üstten ve alttan %5 genişletilmiş kişi kutusunun içinde mi? El çantası kutunun biraz dışında sallanabildiği için genişletme yapılır.
- **Normalize merkez uzaklığı** = merkezler arası uzaklık / kişi genişliği.

Kabul koşulu: `kesişim ≥ 0,20` **veya** (`merkez içeride` **ve** `uzaklık ≤ 0,99`).

Kabul edilen adaylar şu skorla karşılaştırılır; en yüksek skoru alan kişi çantanın sahibidir:

```
skor = kesişim + max(0, 1 − 0,35 · uzaklık) + 0,1 · çanta_güveni
```

---

## AŞAMA 8 — Her Kişi İçin "Dosya" Tutmak (TrackedPerson)

Her ID için video boyunca şu bilgiler biriktirilir:

- **Başlangıç ve bitiş zamanı** → sonuçtaki zaman aralığı.
- **Gözlem sayısı** ve **gece IR'de geçen kare sayısı**. Karelerin yarısından fazlası IR ise iz "gece IR" sayılır.
- **Laplacian keskinliği:** Kişi kesiti gri tona çevrilir ve **Laplacian operatörü** (ikinci türev, kenar dedektörü) uygulanır. Sonucun **varyansı** keskinliği ölçer: keskin görüntüde kenarlar sert olduğu için varyans yüksek, bulanık görüntüde düşüktür.
    - **En net kare** saklanır (tam kare, işaretlenmiş kare, kesit). Arayüzde gösterilen görüntü budur.
    - **Top-K (K=5) en net kesit** saklanır; her biri için iyileştirilmiş kesit, maske ve ham kesit tutulur. Tek kareye güvenmek yerine birden fazla karenin ortalamasını almak, bir karedeki kötü pozun (arkası dönük, bulanık) etkisini azaltır.
- **Çanta gözlemleri:** Her karede bağlanan çantalar kaydedilir. `bag_ratio` = çanta görülen kare / toplam kare.

Video bitince çok kısa izler elenir: süresi 0,5 saniyenin altında olan **ve** yalnızca 1 kez görülen izler gürültü sayılır.

---

## AŞAMA 9 — İki Aşamalı (ROI-Zoom) Çanta Tespiti

Fonksiyon: `zoom_bag_detection()`

**Sorun:** Uzak CCTV'de kişi 60–120 piksel boyunda görünür. Çanta 10–20 piksele düşer ve tam karede YOLO onu kaçırır.

**Çözüm:**

1. Çantası bulunamamış her izin **en net karesinde** kişi kutusu yanlardan **%35** (el çantası yanda sallanır), üstten ve alttan **%8** genişletilerek kırpılır.
2. Bu küçük kesit YOLO'ya **320 pikselde** verilir. 100 piksellik bir kesit 320'ye büyütüldüğü için çanta yaklaşık 3 kat büyür.
3. Bulunan kutu, kırpma ofseti eklenerek **tam kare koordinatlarına geri çevrilir**.
4. Çanta merkezi kişi kutusunun (yanlardan %25 genişletilmiş) içinde değilse reddedilir; yandan geçen başka birinin çantası olabilir.
5. Bu iş için **ayrı bir YOLO örneği** kullanılır; aynı model kullanılsaydı takipçinin iç durumu bozulurdu.

Literatürdeki adı **ROI-based / cascade detection**: önce büyük nesneyi bul, sonra küçük nesneyi onun içinde ara.

**Dürüst sınır:** TownCentre gibi çok uzak kameralarda bu yöntem bile yetmedi ve hiç çanta bulunamadı. Bu durumda çanta bilgisi CLIP'ten gelir (Aşama 12).

---

## AŞAMA 10 — Türkçe Tarifi Çözümlemek

Dosya: `src/matching/query_parser.py`

Girdi örneği: *"kırmızı sırt çantalı, siyah ceketli ve mavi kot pantolonlu kadın"*

1. **Normalleştirme:** Türkçe karakterler sadeleştirilir (ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u), metin küçük harfe çevrilir ve noktalama silinir. Böylece "KIRMIZI", "kırmızı" ve "kirmizi" aynı şekilde yakalanır.
2. **Bütün cümle düzeyindeki özellikler:** eşanlamlı listelerinden aranır:
    - cinsiyet (kadın, bayan, erkek...), yaş (çocuk, genç, yaşlı...), saç rengi (sarışın, esmer...);
    - **alt giyim tipi:** şort/bermuda → `shorts`, etek/elbise → `skirt`, pantolon/kot/eşofman → `pants`;
    - **kol boyu:** kısa kollu/askılı → `short`, uzun kollu → `long`;
    - **saç boyu:** uzun saçlı/at kuyruğu → `long`, kısa saçlı/kel → `short`;
    - **şapka:** şapkalı/bereli/kasketli → var; "şapkasız" önce kontrol edilir → yok.
3. **Cümleyi parçalara bölmek:** Metin "ve", "ile", "and", virgül ve noktalı virgülden bölünür. Böylece "kırmızı" kelimesi virgülün öbür tarafındaki "ceket"e yanlışlıkla bağlanmaz.
4. **Her parçada kelimeleri sınıflandırmak:**
    - **Rol kelimeleri:** çanta türleri ("sırt çantası" gibi iki kelimelikler dahil), üst giyim (ceket, mont, tişört...), alt giyim (pantolon, etek, şort...), **şapka** ve **ayakkabı** (ayakkabı, bot, spor ayakkabı...).
    - **Renk kelimeleri:** kırmızı, bordo, lacivert...
    - **Önek eşleme:** "ceketli" kelimesi "ceket" ile başladığı için eşleşir. Türkçenin eklemeli yapısı (-li, -lı, -lu) için basit ama etkili bir kök bulma yöntemi.
5. **Rengi rolüne bağlamak:** Her renk, aynı parçadaki **en yakın rol kelimesine** bağlanır. Türkçede sıfat isimden önce geldiği için ("kırmızı çanta"), renkten **sonra gelen** isme küçük bir öncelik verilir (uzaklıktan 0,25 düşülür). Uzaklık 3,5'tan büyükse renk "genel renk" sayılır ("kırmızı giyimli" gibi).

Çıktı: `{bag_type: backpack, bag_color: red, upper: black, lower: blue, lower_type: pants, gender: female}`

İkinci örnek: *"kırmızı şapkalı, gri şortlu, beyaz ayakkabılı erkek"* → `{hat: True, hat_color: red, lower: gray, lower_type: shorts, shoe_color: white, gender: male}`

**Ölçüm:** Market değerlendirmesinde otomatik üretilen 750 zengin Türkçe tarifin **750'si de** doğru çözümlendi.

---

## AŞAMA 11 — Klasik Renk Analizi (HSV + CIELAB)

Dosya: `src/matching/color_analyzer.py`

### 11.1 Vücudu Bölgelere Ayırmak

Kişi kutusu oranlara göre bölünür:

- **Üst giyim:** yüksekliğin %14–48'i, genişliğin %16–84'ü (kafa ve kollar dışarıda kalır).
- **Alt giyim:** yüksekliğin %50–90'ı, genişliğin %20–80'i (ayakkabılar dışarıda kalır).
- **Gövde/çanta bölgesi:** yüksekliğin %20–62'si.

Kenarlardan pay bırakılmasının nedeni: kutunun kenarlarında **arka plan** pikselleri olur ve rengi kirletir.

### 11.2 Her Renk İçin Skor

Bölge önce merkezinin %72'sine kırpılır (yine arka planı azaltmak için), sonra hız için 48×48'e küçültülür. İki farklı ölçüm yapılır:

- **HSV aralık oranı (ağırlık %68):** HSV uzayında **H (ton)** rengin kendisi, **S (doygunluk)** canlılığı, **V (parlaklık)** aydınlığı verir. Her renk için H, S, V aralıkları tanımlıdır; örneğin kırmızının tonu 0–10 veya 168–179 aralığındadır. Kırmızının iki aralığı vardır çünkü ton bir çemberdir ve kırmızı 0 ile 180 noktasında birleşir. Siyah, beyaz ve gri ise tondan bağımsız olarak düşük doygunluk ve parlaklıkla tanımlanır. **Bu aralığa düşen piksellerin oranı** hesaplanır.
- **CIELAB yakınlığı (ağırlık %32):** Her renk için bir LAB "merkez noktası" vardır. Her pikselin bu merkeze ağırlıklı uzaklığı `d` hesaplanır ve `exp(−d/42)` ile benzerliğe çevrilir.
    - Renkli tonlarda A ve B kanalları (renk bilgisi) **1,35**, L kanalı (parlaklık) **0,45** ağırlık alır; çünkü gölgedeki kırmızı da kırmızıdır.
    - Siyah, beyaz ve grinin farkı ise parlaklıktır; orada L kanalı **1,2** ağırlık alır.
    - **LAB'ın önemi:** Algısal olarak düzgün bir uzaydır; iki renk arasındaki sayısal uzaklık, insan gözünün algıladığı farka yakındır. RGB'de bu doğru değildir.

```
skor = 0,68 · HSV_oranı + 0,32 · LAB_yakınlığı
```

Arama sırasında 11 rengin skorları, toplamları 1 olacak şekilde **normalize edilerek olasılığa** çevrilir.

---

## AŞAMA 12 — CLIP: Derin Öğrenmeyle Anlamsal Öznitelikler

Dosya: `src/matching/clip_attributes.py`

### 12.1 CLIP Nedir?

OpenAI'nin geliştirdiği bu model 400 milyon görüntü–metin çiftiyle eğitildi. Projede LAION'un açık sürümleri kullanılıyor ve **iki model** denendi:

| Model | Görüntü kodlayıcı | Metin kodlayıcı | Dil |
|---|---|---|---|
| CLIP ViT-B/32 (LAION-2B) — **varsayılan** | ViT-B/32 | CLIP metin Transformer'ı | İngilizce |
| Çok dilli CLIP (LAION-5B) | ViT-B/32 | **XLM-RoBERTa** (100 dil) | Türkçe dahil |

İkisi de 512 boyutlu vektör üretir. Hangisinin kullanılacağı `CLIP_MODEL=clip_en` / `CLIP_MODEL=mclip` ortam değişkeniyle seçilir. İkisinin ölçülmüş karşılaştırması Aşama 18'dedir.

- **Görüntü kodlayıcı:** Görüntüyü 32×32'lik yamalara böler; her yama bir "kelime" gibi **Transformer**'a girer. Çıktı 512 boyutlu bir vektördür.
- **Metin kodlayıcı:** Cümleyi de 512 boyutlu bir vektöre çevirir.
- Eğitimde **karşıtsal öğrenme (contrastive learning)** kullanılmıştır: eşleşen görüntü–metin vektörleri birbirine yaklaştırılmış, eşleşmeyenler uzaklaştırılmıştır.
- **Sonuç:** "kırmızı tişörtlü kişi" metninin vektörü ile kırmızı tişörtlü birinin fotoğrafının vektörü aynı uzayda **yakın** düşer.

### 12.2 Letterbox Ön İşleme

CLIP 224×224 kare görüntü bekler. Standart yöntem kısa kenarı 224'e ölçekleyip **ortadan kare kırpmaktır**. Kişi kesiti ise 2:1 oranında, yani uzun ve incedir; ortadan kare kırpılınca **baş ve bacaklar kesilir** ve alt giyim rengi kaybolur.

Çözüm: Kesit oranı bozulmadan küçültülür, kenarlar gri (124) ile doldurulup kare yapılır. Ardından CLIP'in kendi ortalama ve standart sapma değerleriyle normalize edilir. Bunu `test_letterbox_keeps_whole_person` testi doğrular.

### 12.3 Sıfır-Atış (Zero-Shot) Sınıflandırma

Örnek: üst giyim rengi.

1. 11 rengin her biri için birkaç cümle yazılır: *"a photo of a person wearing a red shirt"*, *"…red jacket"*, *"…red top"*, *"a surveillance photo of a pedestrian in a red upper garment"*.
2. **Prompt ensemble:** Her rengin cümle vektörlerinin **ortalaması** alınır ve tekrar normalize edilir. Tek bir cümlenin şanslı ya da şanssız ifadesine bağımlılık azalır.
3. Görüntü vektörü ile 11 renk vektörünün kosinüs benzerlikleri hesaplanır, CLIP'in öğrenilmiş sıcaklık katsayısıyla (yaklaşık 100) çarpılır ve **softmax** uygulanır:

```
P(renk_i) = exp(100 · cos_i) / Σ_j exp(100 · cos_j)
```

4. Sonuç "kırmızı mı?" sorusunun değil, **"11 rengin hangisi?"** sorusunun olasılık dağılımıdır. Eski kod tek bir pozitif cümleyle tek bir "alakasız kişi" cümlesini karşılaştırıyordu; o skor hep 0,5 civarında kalıyor ve hiçbir şeyi ayırt etmiyordu.

Aynı yöntem şu başlıklar için de uygulanır: alt giyim tipi (pantolon/şort/etek), kol boyu, saç boyu, şapka var/yok, çanta var/yok, sırt çantası, cinsiyet, yaş, saç rengi, çanta rengi, **ayakkabı rengi** ve **şapka rengi**. Öznitelik başlıklarının cümleleri her iki modelde de İngilizcedir: denemede çok dilli model bile tek tek özellikler için İngilizce cümlelerle daha isabetli sonuç verdi.

**Her iz için tek vektör:** Top-5 ham kesitin CLIP vektörlerinin **ortalaması** alınıp normalize edilir. Bu işlem indeksleme sırasında bir kez yapılır; arama sırasında yalnızca bir matris çarpımı kalır.

### 12.4 Sıfır-Atışın Zayıflığı

Ölçümde ortaya çıktı: CLIP tüm kişiye tek bir vektör verdiği için **alt giyim rengini üst giyim rengiyle karıştırıyor**. Alt renkte doğruluğu **%30**; her kişiye "siyah" demek bile %40 verir.

### 12.5 Tam Cümle Eşleştirme (Çok Dilli CLIP)

Ayrıştırıcı yalnızca tanıdığı kelimeleri yakalar. "Çizgili gömlek" ya da "takım elbise" gibi ifadeler sözlükte yoksa kaybolur. Çok dilli CLIP ile **Türkçe tarifin tamamı** tek bir metin vektörüne çevrilir ve her izin görüntü vektörüyle karşılaştırılır.

- Ham kosinüs benzerliği (0,1–0,3 arası) tek başına anlamsızdır. Önemli olan, bir izin cümleye **diğer adaylara göre** ne kadar daha yakın olduğudur.
- Bu yüzden adaylar arasında **z-skoru** alınır ve olasılığa çevrilir:

```
z = (benzerlik − ortalama) / standart_sapma        p_cümle = sigmoid(1,5 · z)
```

- Aday sayısı 8'den azsa dağılım güvenilmez olur. Bu durumda aynı izlerin rastgele başka tariflere ("beyaz tişörtlü, siyah etekli kadın" gibi) benzerlikleri karşılaştırma havuzuna eklenir.
- `p_cümle` geometrik ortalamaya **0,5 ağırlıkla** girer (Aşama 15). İngilizce CLIP Türkçe cümleyi iyi anlamadığından bu terim yalnızca çok dilli modelde açılır.

---

## AŞAMA 13 — Linear Probe: Gerçek Etiketle Model Eğitimi

Dosya: `src/train/train_clip_probe.py`

**Fikir:** CLIP'in yaklaşık 150 milyon parametresi **dondurulur** (hiç değişmez). Onun ürettiği 512 boyutlu vektörlerin üstüne her öznitelik için **tek katmanlı lojistik regresyon** eğitilir.

**Adımlar:**

1. Market-1501 eğitim bölümündeki **12.936 görüntü** (751 kimlik) CLIP'ten geçirilir ve vektörler önbelleğe yazılır (`output/cache/`).
2. Etiketler, Market-1501-Attribute'un **insan eliyle verilmiş** etiketleridir: 8 üst renk, 9 alt renk, **alt giyim tipi** (pantolon/şort/etek), **kol boyu**, **saç boyu**, **şapka**, çanta, sırt çantası, cinsiyet. Toplam 9 başlık (`scripts/prepare_market_attributes.py` ham etiketleri bu başlıklara çevirir).
3. **Lojistik regresyon:** Renkler ve alt giyim tipi için `P(sınıf) = softmax(W·x + b)` (çok sınıflı), şapka/çanta/cinsiyet için `P(var) = sigmoid(w·x + b)` (ikili). Model, 512 boyutlu uzayda örneğin "alt giyim rengi bilgisinin hangi yönde durduğunu" öğrenir.
4. **Kimlik bazlı doğrulama ayrımı:** Kimliklerin %20'si doğrulama için ayrılır.
    - **Neden görüntüler rastgele bölünmedi:** Aynı kişinin farklı kameralardan görüntüleri hem eğitime hem doğrulamaya düşerdi. Model kişiyi ezberleyip doğrulamada yüksek başarı gösterirdi. Buna **veri sızıntısı (data leakage)** denir.
5. **Düzenlileştirme (C) seçimi:** 0,3 ile 100 arasındaki değerler denenir. C büyüdükçe model veriye daha sıkı uyar, küçüldükçe ağırlıklar daha fazla sınırlanır (aşırı öğrenme frenlenir).
6. **Sınıf ağırlığı ve dengeli doğruluk:** Şapka gibi nadir özelliklerde (kişilerin yalnızca %3'ü şapkalı) "kimse şapkalı değil" diyen model **%97 doğru** görünür ama işe yaramaz. İlk denemede şapka probe'u tam olarak bunu yaptı. Çözüm:
    - Model seçimi düz doğrulukla değil, **dengeli doğrulukla** (her sınıfın isabet oranının ortalaması) yapılır.
    - `class_weight="balanced"` seçeneği de denenir: nadir sınıftaki hata, sınıfın seyrekliği oranında daha pahalı sayılır.
    - Bu değişiklikle şapkanın dengeli doğruluğu **0,50 → 0,70**, kol boyununki **0,57 → 0,71** oldu.
7. Seçilen ayarla tüm eğitim verisi üzerinde son model eğitilir ve `weights/clip_attr_probe_<model>.npz` dosyasına yazılır (her CLIP modeli için ayrı).

**Neden CLIP'in tamamı ince ayarlanmadı (fine-tune):** 13 bin görüntü, 150 milyon parametre için azdır ve aşırı öğrenme riski yüksektir; ayrıca GPU/Colab gerekirdi. Linear probe ise Mac'te saniyeler sürer. CLIP'i tanıtan orijinal makalede de (Radford ve ark., 2021) standart değerlendirme yöntemi budur.

**Sözlükte olmayan renkler:** Market'te "turuncu üst" gibi bir etiket yoktur. Böyle bir renk sorulursa `best_probs()` fonksiyonu o renk için sıfır-atış olasılığını kullanır.

| Öznitelik | Doğrulama dengeli doğruluğu (ayrılmış kimlikler, İngilizce CLIP) |
|---|---|
| Üst giyim rengi | %74,2 |
| Alt giyim rengi | %46,6 |
| Alt giyim tipi | %82,9 |
| Kol boyu | %70,7 |
| Saç boyu | %86,7 |
| Şapka | %69,9 |
| Çanta var mı | %74,5 |
| Sırt çantası | %79,6 |
| Cinsiyet | %91,4 |

---

## AŞAMA 14 — Füzyon: Klasik + Derin

Renk için iki bağımsız bilgi kaynağı vardır: HSV (piksel tabanlı) ve CLIP probe (anlam tabanlı). İkisi birleştirilir:

```
p_renk = α · p_CLIP + (1 − α) · p_HSV
```

- α değeri **eğitim bölümünün doğrulama kimliklerinde** taranır ve en iyisi seçilir: üst renk için **α = 0,8**, alt renk için **α = 0,4**.
- Test verisine bakılarak α seçilseydi sonuçlar olduğundan iyi görünürdü ("test setine kopya çekmek").
- **Neden işe yarıyor:** İki yöntem farklı hatalar yapar. HSV, alt bölgeyi geometrik olarak ayırdığı için üst rengi alta yansıtmaz; CLIP ise ışık ve doku değişimlerine dayanıklıdır. Füzyon her iki renkte de iki yöntemin tek başına verdiği sonuçtan daha iyidir.

---

## AŞAMA 15 — Puanlama: Ağırlıklı Geometrik Ortalama

Fonksiyon: `score_track()` — tarifteki her kısıt için bir olasılık hesaplanır:

| Kısıt | Nasıl hesaplanıyor | Ağırlık |
|---|---|---|
| Üst / alt renk | Füzyon (Aşama 14) | 1,0 |
| Alt giyim tipi (pantolon/şort/etek) | CLIP probe | 0,9 |
| Cinsiyet | CLIP probe | 0,8 |
| Şapka var/yok | CLIP probe ("kırmızı şapkalı" da şapka var demektir) | 0,8 |
| Çanta var mı | CLIP probe. YOLO çanta bulduysa CLIP ile YOLO kanıtının büyüğü. YOLO kanıtı = 0,6 + 0,4 · min(1, 2 · bag_ratio); zoom ile bulunduysa 0,7; tür yanlışsa 0,6 ile çarpılır | 0,8 |
| Genel renk ("kırmızı giyimli") | Üst ve alt renk olasılığından büyük olanı | 0,8 |
| Saç boyu | CLIP probe | 0,7 |
| Kol boyu | CLIP probe | 0,6 |
| Çanta rengi | CLIP sıfır-atış; çanta kesiti varsa CLIP ve HSV yarı yarıya | 0,6 |
| Ayakkabı / şapka rengi | CLIP sıfır-atış (küçük bölgeler, daha az güvenilir) | 0,5 |
| Yaş / saç rengi | CLIP sıfır-atış | 0,5 |
| Tam cümle (yalnız çok dilli CLIP) | z-skoru + sigmoid (Aşama 12.5) | 0,5 |
| Referans fotoğraf | CLIP kosinüs benzerliği; 0,85–0,96 aralığı 0–1'e taşınır | 1,5 |

**Ağırlıklar neye göre:** Bir özellik ne kadar güvenilir ölçülüyorsa (Aşama 18) ağırlığı o kadar yüksektir. Çanta artık kıyafet ve kişi özelliklerinden daha önemli değildir; YOLO'nun çanta kanıtı yalnızca çanta kısıtı varsa devreye girer.

**Toplam skor:**

```
skor = exp( Σ w_i · log(p_i) / Σ w_i )
```

**Neden geometrik ortalama:** Bu bir **yumuşak VE** gibi çalışır. Tarif "siyah ceket VE kırmızı çanta" diyorsa ve çanta olasılığı 0,02 ise:

- Aritmetik ortalama: (0,9 + 0,02) / 2 = **0,46**. Kişi yine üst sıralara çıkar; eski sistemin "herkes siyah ceket %88" sorunu buydu.
- Geometrik ortalama: √(0,9 × 0,02) = **0,13**. Kişi doğru biçimde elenir.

Gece IR izlerinde renk terimleri hiç eklenmez; ama kıyafet tipi, saç, şapka ve cinsiyet renk gerektirmediği için gece de çalışır. Ayrıca her sonuç için insan tarafından okunabilir bir **"Nedenler"** listesi üretilir: "Üst giyim siyah (%82)", "Alt giyim tipi: etek (%91)", "Saç boyu: uzun (%88)" gibi.

---

## AŞAMA 16 — Kameralar Arası Re-ID Yayılımı ve Rota

**Re-ID (yeniden tanıma):** Farklı kameralarda aynı kişiyi bulmak.

- **Referans fotoğraf verildiyse:** Fotoğrafın CLIP vektörü ile her izin vektörü arasındaki kosinüs benzerliği skora 1,5 ağırlıkla katılır.
- **Fotoğraf verilmediyse (yayılım):** En yüksek skorlu aday (skor en az 0,5) "çapa" seçilir. **Başka kameralardaki** izlerden çapaya benzerliği en az **0,94** olanların skoru yükseltilir:

```
yeni_skor = 0,5 · kendi_skoru + 0,5 · çapa_skoru · benzerlik
```

- Amaç: Kişi Kamera 2'de çantasını arkaya almış olsa bile görünüşü çapaya benzediği için yakalanır.
- **Eşiğin kalibrasyonu:** Market ölçümü, CLIP benzerliklerinin 0,90 civarında sıkıştığını gösterdi (doğru eşleşmelerin medyanı 0,905, yanlışların 0,904). İlk konan 0,80 eşiği neredeyse herkesi geçirirdi; bu yüzden eşik 0,94'e çekildi.

**Rota çıkarımı:**

1. Skoru en az 0,30 olan adaylar sıralanır.
2. Her kamerada skoru en az 0,45 olan **en iyi** aday seçilir.
3. Bu adaylar **mutlak saate** göre sıralanır: kameranın başlangıç saati + videodaki saniye.
4. Çıktı örneği: "14:05:12 Meydan → 14:16:40 Sokak → 14:31:02 İstasyon".

---

## AŞAMA 17 — Arayüz (Streamlit)

Dosya: `app.py`

- **Sol panel:** veri kaynağı (sokak kameraları, Charades, demo ya da yüklenen videolar), her kamera için başlangıç saati, Türkçe tarif, isteğe bağlı referans fotoğraf, ayarlar (örnekleme FPS, MOG2 açık/kapalı, renk düzeltme açık/kapalı, Re-ID yayılımı, minimum skor).
- **Model önbelleği:** YOLO ve CLIP `session_state` içinde tek kez yüklenir.
- **İndeks önbelleği:** Aynı videolar ve aynı ayarlarla ikinci aramada indeksleme tekrarlanmaz; sonuç anında gelir.
- **Üç sekme:**
    - **Eşleşmeler:** kesit, zaman aralığı, saat, nedenler, skor dökümü, işaretlenmiş kare, video oynatıcı, ham ile iyileştirilmiş karenin yan yana karşılaştırması.
    - **Rota:** kronolojik adımlar.
    - **İstatistikler:** hareket kapısının kaç kare elediği, iz sayısı, işlem süresi.

---

## AŞAMA 18 — Bilimsel Değerlendirme

Dosya: `src/eval/market_benchmark.py`

**Kullanılan metrikler:**

- **Doğruluk ve çoğunluk tabanı:** Her kişiye en sık görülen sınıfı söyleseydik alacağımız başarı. Bu tabanın altında kalan bir yöntem işe yaramıyor demektir.
- **mAP (mean Average Precision):** Sıralamadaki her doğru sonucun kaçıncı sırada olduğunu ödüllendirir. 1,0 değeri, bütün doğru sonuçların en üstte olduğu anlamına gelir.
- **Rank-1 / Rank-5:** İlk 1 / ilk 5 sonuçta en az bir doğru var mı?

**Dengeli doğruluk:** Sınıf başına isabet oranlarının ortalaması. Nadir sınıflarda (şapka %3, kısa kol %94) düz doğruluk yanıltıcı olduğu için ikisi birlikte verilir.

### A) Öznitelik Doğruluğu (3.368 test sorgu görüntüsü, İngilizce CLIP)

| Öznitelik | Çoğunluk tabanı | HSV | CLIP sıfır-atış | CLIP probe | Probe + HSV |
|---|---|---|---|---|---|
| Üst renk | %30,8 | %59,2 | %70,8 | %75,0 | **%76,9** |
| Alt renk | %39,9 | %49,2 | %30,2 | %59,3 | **%61,7** |
| Alt giyim tipi | %56,0 | – | %74,3 | **%85,3** (dengeli %87,6) | – |
| Kol boyu | %94,2 (dengeli %50) | – | %87,3 (dengeli %82,3) | %82,6 (dengeli **%83,9**) | – |
| Saç boyu | %63,5 | – | %74,6 | **%85,2** | – |
| Şapka | %96,9 (dengeli %50) | – | %84,9 (dengeli %76,4) | %88,3 (dengeli **%86,5**) | – |
| Cinsiyet | %55,4 | – | %87,5 | **%90,6** | – |
| Çanta var mı | %59,6 | – | %50,2 | **%76,4** | – |
| Sırt çantası | %74,9 | – | %80,0 | **%79,9** (dengeli %79,5) | – |

**Okuma örneği:** Kol boyunda çoğunluk tabanı %94 görünür, çünkü neredeyse herkes kısa kolludur; ama uzun kolluların hiçbirini bulamaz (dengeli %50). Probe'un düz doğruluğu daha düşük (%82,6) olsa da her iki sınıfı da tanır (dengeli %83,9). Arama için önemli olan budur: "uzun kollu" diye aranan kişi bulunabilmelidir.

### B) Zengin Türkçe Tarifle Kişi Arama (750 sorgu, 750 kimlik)

Her test kimliğinin **gerçek etiketlerinden** rastgele 2–4 özellik seçilip Türkçe tarif üretilir; isteğe bağlı olarak cinsiyet eklenir. Örnekler:

- *"kısa kollu kırmızı üstlü, gri şortlu, kısa saçlı kişi"*
- *"gri üstlü, uzun saçlı, sırt çantalı kadın"*
- *"mavi şortlu, kısa saçlı kişi"*

Tarifteki **bütün** özellikleri taşıyan kimlikler doğru sayılır. Türkçe ayrıştırıcı 750 tarifin 750'sini doğru çözümledi. Cümle ağırlığı eğitim bölümünde seçildi, test bölümünde raporlanır.

| Yöntem | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Rastgele sıralama | ~0,02 | – | – |
| Yalnız tam cümle, İngilizce CLIP | 0,101 | %11,7 | %35,3 |
| Yalnız tam cümle, **çok dilli CLIP** | 0,253 | %33,3 | %65,7 |
| Öznitelik puanlaması, İngilizce CLIP (**varsayılan sistem**) | 0,599 | **%76,9** | %91,3 |
| Öznitelik puanlaması, çok dilli CLIP | **0,607** | %73,9 | %92,7 |
| Öznitelik + tam cümle (0,5), çok dilli CLIP | 0,604 | %73,9 | **%93,3** |

**Yorum:**

- Çok dilli CLIP Türkçe cümleyi İngilizce CLIP'ten **2,5 kat** daha iyi anlıyor (0,10 → 0,25). Ama tam cümle tek başına, öznitelik tabanlı puanlamanın çok gerisinde kalıyor: bir cümlenin bütününü tek vektöre sıkıştırmak, "alt giyim *siyah*, üst giyim *beyaz*" gibi rol bilgisini kaybettiriyor.
- Öznitelik puanlamasına cümle terimini eklemek Market'te kayda değer kazanç getirmedi; eğitim bölümünde en iyi ağırlık 0 ile 0,5 başabaş çıktı. Bu yüzden terim, ayrıştırıcının yakalayamadığı ifadeler için küçük bir emniyet payı olarak (0,5) tutuldu.
- İki CLIP modeli öznitelik puanlamasında başabaş (mAP 0,599 / 0,607); farkı belirleyen Re-ID oldu (C).

### C) Kameralar Arası Re-ID (Market standart protokolü: 3.368 sorgu × 19.732 galeri)

Aynı kimliğin aynı kameradaki görüntüleri galeriden çıkarılır; yalnızca gerçekten farklı kameradan eşleşmeler sayılır.

| Yöntem | Rank-1 | Rank-5 | mAP |
|---|---|---|---|
| HSV şerit tanımlayıcı | %12,0 | %22,2 | 0,043 |
| Çok dilli CLIP görüntü vektörü | %13,0 | %26,3 | 0,038 |
| **İngilizce CLIP görüntü vektörü** | **%19,4** | **%33,6** | **0,058** |

**Yorum:** CLIP kimlik ayırt etmek için eğitilmediğinden Re-ID sınırlıdır (bu veride özel Re-ID modelleri %90'ın üzerine çıkar). Yine de referans fotoğrafla arama ve kameralar arası yayılım bu vektöre dayandığı için İngilizce CLIP **varsayılan model** seçildi. Çok dilli model `CLIP_MODEL=mclip` ile açılabilir.

### Yan Bulgular

- Eski CNN'in raporda %93 görünen doğruluğu gerçek etiketlerde %33–45'e düştü. Çünkü etiketleri sistemin kendi HSV kuralı üretmişti; model kuralı taklit etmeyi öğrenmişti. Bu, **dairesel eğitimin** somut kanıtıdır.
- Eski cinsiyet sezgisi ("renk doygunluğu yüksekse kadın") %55,3 aldı; her kişiye aynı cevabı vermek %55,4 alıyor. Yani hiçbir bilgi taşımıyor.
- "Daha büyük, çok dilli model" her şeyi iyileştirmedi: Türkçe anlamada belirgin üstün, görüntüden kimlik ayırt etmede belirgin zayıf. Model seçimi ölçümle yapılmalıdır.

---

## Sınırlılıklar

- Çok uzak kameralarda (kişi 80 pikselden küçük) YOLO çantayı zoom ile de kaçırabiliyor.
- Kameralar arası Re-ID zayıf (Rank-1 %19,4); CLIP kimlik ayırt etmek için eğitilmedi. Gelecek çalışma: OSNet gibi özel bir Re-ID modeli eklemek.
- Alt giyim rengi hâlâ en zayıf öznitelik (%61,7; dengeli %46). Market'te alt bölge küçük ve koyu renkler (siyah, lacivert, gri) birbirine çok yakın.
- Ayakkabı ve şapka rengi için eğitim etiketi yok; yalnızca sıfır-atış CLIP kullanılıyor ve bu yüzden düşük ağırlık alıyor.
- Market-1501 etiket sözlüğünde olmayan renkler (örneğin turuncu üst) için yalnızca sıfır-atış CLIP var.
- Yaş etiketi Market'te çok dengesiz (yaklaşık %85'i tek sınıf); yaş için probe eğitilmedi, sıfır-atış kullanılıyor.
- Gece IR görüntüde renk bilgisi yok; kıyafet tipi, saç, şapka, çanta, cinsiyet ve Re-ID çalışır.
- Değerlendirmedeki Türkçe tarifler şablonla otomatik üretildi; serbest insan tarifleriyle kapsamlı bir kullanıcı çalışması yapılmadı.

---

## Özet: Hangi Teknik Nerede Kullanılıyor

| Kategori | Teknikler |
|---|---|
| Klasik görüntü işleme | MOG2 arka plan çıkarımı, morfolojik açma ve genişleme, Gray World beyaz dengesi, LAB uzayında CLAHE, HSV doygunluk yüzdeliğiyle gece tespiti, Laplacian varyansıyla keskinlik, HSV renk aralıkları, CIELAB renk uzaklığı, bölgesel vücut ayrıştırma, letterbox ölçekleme |
| Derin öğrenme | YOLO11 nesne tespiti, ROI-zoom ile iki aşamalı tespit, CLIP ViT görüntü ve metin kodlayıcıları, çok dilli CLIP (XLM-RoBERTa metin kodlayıcı), sıfır-atış sınıflandırma, prompt ensemble, linear probe (lojistik regresyon, sınıf ağırlıklandırma) |
| Takip ve geometri | ByteTrack, Kalman filtresi, IoU, Macar algoritması, çanta–kişi kesişim ve uzaklık ilişkilendirmesi |
| Karar ve füzyon | Olasılık normalizasyonu, softmax ve sigmoid, ağırlıklı geometrik ortalama, HSV–CLIP füzyonu, kosinüs benzerliğiyle Re-ID, kronolojik rota |
| Doğal dil | Türkçe karakter normalleştirme, önek tabanlı kök eşleme, cümle bölme, en yakın rol bağlama, olumsuzluk ("şapkasız"), tam cümle gömme ve z-skoru kalibrasyonu |
| Değerlendirme | Kimlik bazlı veri ayrımı, eğitimde hiperparametre seçimi, çoğunluk tabanı, dengeli doğruluk, mAP, Rank-k, Market standart protokolü, iki modelin aynı protokolle karşılaştırılması |
