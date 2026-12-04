# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi

## Projenin Baştan Sona Teknik Anlatımı

Projenin amacı: birden fazla güvenlik kamerasının kaydında, **"kırmızı sırt çantalı, siyah ceketli kişi"** gibi Türkçe bir tarife uyan kişiyi bulmak. Sistem kişinin **hangi kamerada, hangi saniyeler arasında** göründüğünü ve **kameralar arasında hangi sırayla dolaştığını** (rotasını) çıkarır.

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
 "kırmızı sırt çantalı, siyah ceketli" ─► Türkçe ayrıştırıcı ─► {çanta, renkler, ...}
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
- **Her kare işlenmez.** `sample_fps = 4` ayarıyla saniyede 4 kare seçilir: `frame_step = round(video_fps / 4)`. 25 FPS'lik bir videoda bu, her 6. kare demektir.
- **Neden:** Bir insan 0,25 saniyede neredeyse yer değiştirmez. Her kareyi işlemek 6 kat daha yavaş olurdu ve yeni bilgi getirmezdi.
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
2. **Bütün cümle düzeyindeki özellikler:** cinsiyet (kadın, bayan, erkek...), yaş (çocuk, genç, yaşlı...), saç (sarışın, esmer...) eşanlamlı listelerinden aranır.
3. **Cümleyi parçalara bölmek:** Metin "ve", "ile", "and", virgül ve noktalı virgülden bölünür. Böylece "kırmızı" kelimesi virgülün öbür tarafındaki "ceket"e yanlışlıkla bağlanmaz.
4. **Her parçada kelimeleri sınıflandırmak:**
    - **Rol kelimeleri:** çanta türleri ("sırt çantası" gibi iki kelimelikler dahil), üst giyim (ceket, mont, tişört...), alt giyim (pantolon, etek, şort...).
    - **Renk kelimeleri:** kırmızı, bordo, lacivert...
    - **Önek eşleme:** "ceketli" kelimesi "ceket" ile başladığı için eşleşir. Türkçenin eklemeli yapısı (-li, -lı, -lu) için basit ama etkili bir kök bulma yöntemi.
5. **Rengi rolüne bağlamak:** Her renk, aynı parçadaki **en yakın rol kelimesine** bağlanır. Türkçede sıfat isimden önce geldiği için ("kırmızı çanta"), renkten **sonra gelen** isme küçük bir öncelik verilir (uzaklıktan 0,25 düşülür). Uzaklık 3,5'tan büyükse renk "genel renk" sayılır ("kırmızı giyimli" gibi).

Çıktı: `{bag_type: backpack, bag_color: red, upper: black, lower: blue, gender: female}`

**Ölçüm:** Market değerlendirmesinde otomatik üretilen 93 Türkçe sorgunun **93'ü de** doğru çözümlendi.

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

OpenAI'nin geliştirdiği bu model 400 milyon görüntü–metin çiftiyle eğitildi. Projede LAION'un açık sürümü kullanılıyor: **ViT-B/32**, LAION-2B veri setiyle eğitilmiş.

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

Aynı yöntem çanta var/yok, sırt çantası, cinsiyet, yaş (çocuk, genç, yetişkin, yaşlı), saç rengi ve çanta rengi için de uygulanır.

**Her iz için tek vektör:** Top-5 ham kesitin CLIP vektörlerinin **ortalaması** alınıp normalize edilir. Bu işlem indeksleme sırasında bir kez yapılır; arama sırasında yalnızca bir matris çarpımı kalır.

### 12.4 Sıfır-Atışın Zayıflığı

Ölçümde ortaya çıktı: CLIP tüm kişiye tek bir vektör verdiği için **alt giyim rengini üst giyim rengiyle karıştırıyor**. Alt renkte doğruluğu **%30**; her kişiye "siyah" demek bile %40 verir.

---

## AŞAMA 13 — Linear Probe: Gerçek Etiketle Model Eğitimi

Dosya: `src/train/train_clip_probe.py`

**Fikir:** CLIP'in yaklaşık 150 milyon parametresi **dondurulur** (hiç değişmez). Onun ürettiği 512 boyutlu vektörlerin üstüne her öznitelik için **tek katmanlı lojistik regresyon** eğitilir.

**Adımlar:**

1. Market-1501 eğitim bölümündeki **12.936 görüntü** (751 kimlik) CLIP'ten geçirilir ve vektörler önbelleğe yazılır (`output/cache/`).
2. Etiketler, Market-1501-Attribute'un **insan eliyle verilmiş** etiketleridir: 8 üst renk, 9 alt renk, çanta, sırt çantası, cinsiyet.
3. **Lojistik regresyon:** Renkler için `P(sınıf) = softmax(W·x + b)` (çok sınıflı), çanta için `P(var) = sigmoid(w·x + b)` (ikili). Model, 512 boyutlu uzayda örneğin "alt giyim rengi bilgisinin hangi yönde durduğunu" öğrenir.
4. **Kimlik bazlı doğrulama ayrımı:** Kimliklerin %20'si doğrulama için ayrılır.
    - **Neden görüntüler rastgele bölünmedi:** Aynı kişinin farklı kameralardan görüntüleri hem eğitime hem doğrulamaya düşerdi. Model kişiyi ezberleyip doğrulamada yüksek başarı gösterirdi. Buna **veri sızıntısı (data leakage)** denir.
5. **Düzenlileştirme (C) seçimi:** 0,3 ile 100 arasındaki değerler denenir. C büyüdükçe model veriye daha sıkı uyar, küçüldükçe ağırlıklar daha fazla sınırlanır (aşırı öğrenme frenlenir). Doğrulamada en iyi değer seçilir (çoğu grupta C=10).
6. Seçilen C ile tüm eğitim verisi üzerinde son model eğitilir ve `weights/clip_attr_probe.npz` dosyasına yazılır.

**Neden CLIP'in tamamı ince ayarlanmadı (fine-tune):** 13 bin görüntü, 150 milyon parametre için azdır ve aşırı öğrenme riski yüksektir; ayrıca GPU/Colab gerekirdi. Linear probe ise Mac'te saniyeler sürer. CLIP'i tanıtan orijinal makalede de (Radford ve ark., 2021) standart değerlendirme yöntemi budur.

**Sözlükte olmayan renkler:** Market'te "turuncu üst" gibi bir etiket yoktur. Böyle bir renk sorulursa `best_probs()` fonksiyonu o renk için sıfır-atış olasılığını kullanır.

| Öznitelik | Doğrulama doğruluğu (ayrılmış kimlikler) |
|---|---|
| Üst giyim rengi | %77,9 |
| Alt giyim rengi | %59,5 |
| Çanta var mı | %75,4 |
| Sırt çantası | %83,3 |
| Cinsiyet | %91,5 |

---

## AŞAMA 14 — Füzyon: Klasik + Derin

Renk için iki bağımsız bilgi kaynağı vardır: HSV (piksel tabanlı) ve CLIP probe (anlam tabanlı). İkisi birleştirilir:

```
p_renk = α · p_CLIP + (1 − α) · p_HSV
```

- α değeri **eğitim bölümünün doğrulama kimliklerinde** taranır ve en iyisi seçilir: üst renk için **α = 0,7**, alt renk için **α = 0,5**.
- Test verisine bakılarak α seçilseydi sonuçlar olduğundan iyi görünürdü ("test setine kopya çekmek").
- **Neden işe yarıyor:** İki yöntem farklı hatalar yapar. HSV, alt bölgeyi geometrik olarak ayırdığı için üst rengi alta yansıtmaz; CLIP ise ışık ve doku değişimlerine dayanıklıdır. Füzyon her iki renkte de iki yöntemin tek başına verdiği sonuçtan daha iyidir.

---

## AŞAMA 15 — Puanlama: Ağırlıklı Geometrik Ortalama

Fonksiyon: `score_track()` — tarifteki her kısıt için bir olasılık hesaplanır:

| Kısıt | Nasıl hesaplanıyor | Ağırlık |
|---|---|---|
| Üst / alt renk | Füzyon (Aşama 14) | 1,0 |
| Çanta var mı | CLIP probe. YOLO çanta bulduysa CLIP ile YOLO kanıtının büyüğü. YOLO kanıtı = 0,6 + 0,4 · min(1, 2 · bag_ratio); zoom ile bulunduysa 0,7; tür yanlışsa 0,6 ile çarpılır | 1,0 |
| Çanta rengi | CLIP sıfır-atış; çanta kesiti varsa CLIP ve HSV yarı yarıya | 0,8 |
| Genel renk ("kırmızı giyimli") | Üst ve alt renk olasılığından büyük olanı | 0,8 |
| Cinsiyet / yaş / saç | CLIP (cinsiyette probe) | 0,7 |
| Referans fotoğraf | CLIP kosinüs benzerliği; 0,85–0,96 aralığı 0–1'e taşınır | 1,5 |

**Toplam skor:**

```
skor = exp( Σ w_i · log(p_i) / Σ w_i )
```

**Neden geometrik ortalama:** Bu bir **yumuşak VE** gibi çalışır. Tarif "siyah ceket VE kırmızı çanta" diyorsa ve çanta olasılığı 0,02 ise:

- Aritmetik ortalama: (0,9 + 0,02) / 2 = **0,46**. Kişi yine üst sıralara çıkar; eski sistemin "herkes siyah ceket %88" sorunu buydu.
- Geometrik ortalama: √(0,9 × 0,02) = **0,13**. Kişi doğru biçimde elenir.

Gece IR izlerinde renk terimleri hiç eklenmez. Ayrıca her sonuç için insan tarafından okunabilir bir **"Nedenler"** listesi üretilir: "Üst giyim siyah (%82)", "YOLO çanta: backpack (yakınlaştırma)" gibi.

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

### A) Öznitelik Doğruluğu (3.368 test sorgu görüntüsü)

| Öznitelik | Çoğunluk tabanı | Eski HSV | Eski CNN | Eski sezgi | CLIP sıfır-atış | CLIP probe | Probe + HSV |
|---|---|---|---|---|---|---|---|
| Üst renk | %30,8 | %59,2 | %33,4 | – | %70,8 | %76,6 | **%78,3** |
| Alt renk | %39,9 | %49,2 | %45,2 | – | %30,2 | %64,5 | **%65,8** |
| Çanta var mı | %59,6 | – | %40,1 | – | %50,2 | **%76,0** | – |
| Sırt çantası | %74,9 | – | – | – | %80,0 | **%85,5** | – |
| Cinsiyet | %55,4 | – | – | %55,3 | %87,5 | **%91,1** | – |

### B) Türkçe Tarifle Kimlik Arama (93 sorgu, 750 kimlik)

Sorgu örneği: *"kırmızı üstlü, siyah pantolonlu, çantalı kişi"*. Türkçe ayrıştırıcı 93 sorgunun 93'ünü doğru çözümledi.

| Yöntem | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Rastgele sıralama | 0,015 | – | – |
| Eski HSV kuralı | 0,336 | %48,4 | %77,4 |
| CLIP sıfır-atış | 0,269 | %39,8 | %74,2 |
| HSV + CLIP sıfır-atış | 0,400 | %52,7 | %82,8 |
| CLIP probe | 0,506 | %62,4 | %86,0 |
| **Probe + HSV (son sistem)** | **0,544** | **%65,6** | **%89,2** |

Son sistem eski yönteme göre mAP'de **%62 daha iyi** (0,336 → 0,544). Doğru kişi 10 sorgunun yaklaşık 9'unda ilk 5 sonuç içinde.

### C) Kameralar Arası Re-ID (Market standart protokolü: 3.368 sorgu × 19.732 galeri)

Aynı kimliğin aynı kameradaki görüntüleri galeriden çıkarılır; yalnızca gerçekten farklı kameradan eşleşmeler sayılır.

| Yöntem | Rank-1 | Rank-5 | mAP |
|---|---|---|---|
| Eski HSV şerit tanımlayıcı | %12,0 | %22,2 | 0,043 |
| CLIP görüntü vektörü | %19,4 | %33,6 | 0,058 |

**Yorum:** CLIP kimlik ayırt etmek için eğitilmediğinden Re-ID sınırlıdır (bu veride özel Re-ID modelleri %90'ın üzerine çıkar). Bu projede Re-ID yardımcı sinyaldir; asıl arama öznitelik tabanlıdır.

### Yan Bulgular

- Eski CNN'in raporda %93 görünen doğruluğu gerçek etiketlerde %33–45'e düştü. Çünkü etiketleri sistemin kendi HSV kuralı üretmişti; model kuralı taklit etmeyi öğrenmişti. Bu, **dairesel eğitimin** somut kanıtıdır.
- Eski cinsiyet sezgisi ("renk doygunluğu yüksekse kadın") %55,3 aldı; her kişiye aynı cevabı vermek %55,4 alıyor. Yani hiçbir bilgi taşımıyor.
- Eski yöntemlerin kodu, karşılaştırma tabanı olarak bu ölçümlerde kullanılmak üzere tutuldu (`attr_classifier.py`, `demographic_analyzer.py`); arama sırasında kullanılmıyorlar.

---

## Sınırlılıklar

- Çok uzak kameralarda (kişi 80 pikselden küçük) YOLO çantayı zoom ile de kaçırabiliyor.
- Kameralar arası Re-ID zayıf (Rank-1 %19,4); CLIP kimlik ayırt etmek için eğitilmedi. Gelecek çalışma: OSNet gibi özel bir Re-ID modeli eklemek.
- Market-1501 etiket sözlüğünde olmayan renkler (örneğin turuncu üst) için yalnızca sıfır-atış CLIP var.
- Yaş etiketi Market'te çok dengesiz (yaklaşık %85'i tek sınıf); yaş için probe eğitilmedi, sıfır-atış kullanılıyor.
- Gece IR görüntüde renk bilgisi yok; sadece çanta, cinsiyet ve Re-ID çalışır.
- Değerlendirmedeki Türkçe tarifler şablonla otomatik üretildi; serbest insan tarifleriyle kapsamlı bir kullanıcı çalışması yapılmadı.

---

## Özet: Hangi Teknik Nerede Kullanılıyor

| Kategori | Teknikler |
|---|---|
| Klasik görüntü işleme | MOG2 arka plan çıkarımı, morfolojik açma ve genişleme, Gray World beyaz dengesi, LAB uzayında CLAHE, HSV doygunluk yüzdeliğiyle gece tespiti, Laplacian varyansıyla keskinlik, HSV renk aralıkları, CIELAB renk uzaklığı, bölgesel vücut ayrıştırma, letterbox ölçekleme |
| Derin öğrenme | YOLO11 nesne tespiti, ROI-zoom ile iki aşamalı tespit, CLIP ViT görüntü ve metin kodlayıcıları, sıfır-atış sınıflandırma, prompt ensemble, linear probe (lojistik regresyon) |
| Takip ve geometri | ByteTrack, Kalman filtresi, IoU, Macar algoritması, çanta–kişi kesişim ve uzaklık ilişkilendirmesi |
| Karar ve füzyon | Olasılık normalizasyonu, softmax ve sigmoid, ağırlıklı geometrik ortalama, HSV–CLIP füzyonu, kosinüs benzerliğiyle Re-ID, kronolojik rota |
| Doğal dil | Türkçe karakter normalleştirme, önek tabanlı kök eşleme, cümle bölme, en yakın rol bağlama |
| Değerlendirme | Kimlik bazlı veri ayrımı, eğitimde hiperparametre seçimi, çoğunluk tabanı, mAP, Rank-k, Market standart protokolü |
