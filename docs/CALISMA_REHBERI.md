# Çalışma Rehberi

## Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi — sunum ve jüri hazırlığı

Bu rehber, sunuma ve jüri sorularına hazırlanmak için yazıldı. Projenin **son hâlini** anlatır (Aralık 2026). Bütün sayılar `output/market_benchmark_clip_en.json`, `output/clip_probe_training_clip_en.json`, `output/demo_check.json` ve `output/ablation_report.json` dosyalarından alındı.

**Nasıl çalışmalı?** Dört oturum öner:

| Oturum | Bölümler | Hedef |
|---|---|---|
| 1 (45 dk) | 1, 2, 3 | Projeyi 30 saniyede ve 2 dakikada anlatabilmek |
| 2 (60 dk) | 4 | Her katmanı "ne, nasıl, neden" diye açıklayabilmek |
| 3 (45 dk) | 5, 6, 7, 8 | Sayıları, formülleri ve dürüst dersleri ezbere bilmek |
| 4 (45 dk) | 9, 10, 11 | Jüri sorularını sesli cevaplamak, kendini test etmek, demoyu prova etmek |

Her oturumun sonunda Bölüm 10'daki ilgili soruları kâğıda cevapla, sonra cevap anahtarına bak.

---

## 1. Proje 30 saniyede

> Bir tanık "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı bir kadın" dediğinde, sistemim birden fazla güvenlik kamerasının kaydında bu kişiyi bulur; hangi kamerada, hangi saatte göründüğünü ve kameralar arasındaki rotasını çıkarır. Klasik görüntü işlemeyle kareyi temizler, YOLO11 ve ByteTrack ile kişileri takip eder, CLIP ve gerçek etiketle eğitilmiş modellerle kıyafet özelliklerini olasılığa çevirir, kendi eğittiğim bir Re-ID izdüşümüyle aynı kişiyi kameralar arasında eşler. Market-1501'de Türkçe tarifle aramada doğru kişi %96,4 oranında ilk beşte.

## 2. Proje 2 dakikada (sunumun iskeleti)

1. **Problem:** Saatlerce kayıt, yorulan insan dikkati ve ışığın rengi değiştirmesi (gündüz, sarı lamba, gece kızılötesi).
2. **Girdi / çıktı:** Türkçe tarif + isteğe bağlı fotoğraf + kamera videoları → sıralı aday listesi (kamera, saniye aralığı, saat, nedenler) + kronolojik rota. Emin değilse boş rota.
3. **İki evre:** İndeksleme her video için bir kez (ağır); arama her tarif için milisaniyeler (hafif).
4. **Beş katman:** klasik görüntü işleme → tespit ve takip → Türkçe ayrıştırıcı → CLIP + bölgesel vektör + linear probe → geometrik ortalama ve Re-ID ile rota.
5. **Dönüm noktası:** İlk sürümün %93'ü dairesel eğitimdi; gerçek etiketlerde %33–45. O andan sonra her karar gerçek etiketli test setinde ölçüldü.
6. **Sonuçlar:** Re-ID Rank-1 %19,4 → %71,1; arama Rank-5 %96,4; demoda rotaya giren adımların 2/2'si doğru kişi.
7. **Dürüst ablasyon ve sınırlar:** MOG2 ve Gray World'ün katkısı bu demoda ölçülemedi; Re-ID derin ağların gerisinde; gece renk yok.

---

## 3. Sistem haritası

```
 İNDEKSLEME (video başına bir kez)
 Video ─► 8 fps örnekleme ─► MOG2 hareket kapısı ─► Gray World + CLAHE, gece IR tespiti
       ─► YOLO11s (kişi + çanta) ─► ByteTrack (kimlik) ─► çanta–sahip eşleme, ROI-zoom
       ─► en net 5 kesit (Laplacian, örtüşme filtresi) ─► CLIP: tüm + üst + alt = 1536 boyut

 ARAMA (her tarif için)
 Türkçe tarif ─► ayrıştırıcı ─► her kısıt için olasılık (probe + HSV füzyonu)
       ─► ağırlıklı geometrik ortalama ─► (referans foto / yayılım: LDA Re-ID) ─► rota
```

| Aşama | Teknik | Neden | Dosya |
|---|---|---|---|
| Kare örnekleme | Saniyede 8 kare | 4 fps'te hızlı yürüyen kişide kareler arası IoU 0,3'ün altına düşüp iz kopuyordu | `src/config.py` |
| Hareket kapısı | MOG2 arka plan çıkarımı | Boş kareyi YOLO'ya göndermemek | `src/preprocessing/motion_gate.py` |
| Renk düzeltme | Gray World + LAB CLAHE | Işık rengini nötrlemek, kontrastı artırmak | `src/preprocessing/color_constancy.py` |
| Gece tespiti | Doygunluğun 95. yüzdeliği < 28 | Kızılötesinde renk kararlarını askıya almak | aynı dosya |
| Tespit | YOLO11s (COCO) | Kişi ve çanta kutuları | `src/tracking/person_tracker.py` |
| Takip | ByteTrack | Kareler boyunca aynı kimlik | aynı dosya |
| Çanta | Kesişim + uzaklık, ROI-zoom | Çantayı doğru kişiye bağlamak, küçük çantayı yakalamak | aynı dosya |
| Kesit seçimi | Laplacian varyansı, örtüşme %15 | En net ve temiz 5 görüntü | aynı dosya |
| Dil | Kural tabanlı Türkçe ayrıştırıcı | Tarifi yapılandırılmış sorguya çevirmek | `src/matching/query_parser.py` |
| Öznitelik | Bölgesel CLIP + linear probe + HSV | Her kısıt için olasılık | `src/matching/clip_attributes.py`, `color_analyzer.py` |
| Karar | Ağırlıklı geometrik ortalama | Yumuşak "VE" | `src/search/video_searcher.py` |
| Re-ID | LDA izdüşümü + kalibrasyon | Kameralar arası aynı kişi | aynı dosya, `src/train/train_clip_probe.py` |
| Rota | `select_route()` | Doğrulanmış çapa, güvenli hata | `src/search/video_searcher.py` |
| Arayüz | Streamlit | Aday kartları, rota, istatistik | `app.py` |

---

## 4. Katman katman

Her katman için dört soru: **Ne yapıyor? Nasıl? Neden böyle? Jüri ne sorar?**

### 4.1 Kare örnekleme ve MOG2 hareket kapısı

- **Ne:** Videodan saniyede 8 kare alır; hareket olmayan kareleri atlar.
- **Nasıl:**
    - Kare 320 piksel genişliğe küçültülür (hız için).
    - `createBackgroundSubtractorMOG2(history=120, varThreshold=28, detectShadows=True)`: her piksel son 120 karedeki değerlerin **Gauss karışımı** ile modellenir. Yeni değer bu dağılımlara uymuyorsa (Mahalanobis uzaklığının karesi > 28) ön plandır.
    - Gölge maskede 127, gerçek ön plan 255 olur; **yalnız 255 tutulur**.
    - Morfoloji: 3×3 elips çekirdekle **açma** (erozyon + genişleme: gürültü silinir), 5×5 ile **genişleme** (kişinin parçalı lekeleri birleşir).
    - Ön plan oranı **%0,25** veya üstüyse kare işlenir. İlk 8 kare her zaman geçer (ısınma).
- **Neden:** Güvenlik kameraları saatlerce boş sahne çeker; YOLO'yu boşa çalıştırmamak.
- **Dürüst sonuç:** Kısa demo videolarında karelerin yalnız %2,2'si elendi, hız kazancı yok. Kapı uzun ve çoğu boş kayıtlar için; öyle bir kayıtla ölçülmedi.

### 4.2 Renk düzeltme ve gece tespiti

- **Gray World:** Varsayım: bir sahnenin ortalama rengi gridir. Her kanal (B, G, R), ortalaması genel ortalamaya eşit olacak biçimde ölçeklenir. Sarı ışıkta kırmızı tişört turuncuya kayıyorsa bu geri çeker.
- **CLAHE (LAB uzayında):** Görüntü LAB'a çevrilir, **yalnız L (parlaklık) kanalına** sınırlı kontrastlı uyarlamalı histogram eşitleme uygulanır. Renk kanalları (a, b) değişmediği için renk bozulmaz; karanlık bölgeler açılır.
- **Gece IR tespiti:** HSV doygunluğunun 95. yüzdeliği 28'in altındaysa kare kızılötesidir. Karelerin yarısından fazlası IR olan iz "gece IR" sayılır.
- **CLIP'e giden kesit:** Renk düzeltilmiş kesit (`clip_on_enhanced`). Referans fotoğrafa da aynı düzeltme uygulanır ki iki taraf aynı koşulda karşılaştırılsın.
- **Zayıf yan:** Tek renkli sahnelerde (çimenlik) Gray World varsayımı bozulur ve renkleri kaydırabilir. Ablasyonda sarı ışık kamerasında hedef iki durumda da 1. sıradaydı (marj 0,073 kapalı / 0,069 açık): bu demoda ölçülebilir katkı yok.

### 4.3 Tespit, takip ve çanta

- **YOLO11s:** COCO'da eğitilmiş tek aşamalı nesne dedektörü. Kişi (sınıf 0) ve çanta sınıfları (sırt çantası, el çantası, bavul). Kişi güveni 0,30, çanta 0,22.
- **ByteTrack:** İz takibi.
    - **Kalman filtresi** her izin bir sonraki konumunu tahmin eder.
    - Tahmin ile yeni kutu arasındaki örtüşme **IoU** (kesişim / birleşim) ile ölçülür.
    - Eşleştirme **Macar algoritmasıyla** yapılır (toplam maliyeti en küçük atama).
    - ByteTrack'in farkı: düşük güvenli kutuları da ikinci turda kullanır; kısa örtülmelerde iz kopmaz.
- **Çanta–sahip:** Çanta kutusu ile kişi kutusunun kesişimi ve merkez uzaklığından bir skor; en yüksek skorlu kişiye bağlanır.
- **ROI-zoom:** Çantası bulunamayan kişinin en net karesinde kutu yanlardan %35, alt-üstten %8 genişletilir, 320 pikselde YOLO'ya yeniden verilir. Küçük çanta yaklaşık 3 kat büyür. Ayrı bir YOLO örneği kullanılır (takipçinin durumu bozulmasın).
- **Kesit seçimi:** Laplacian (ikinci türev) uygulanır, sonucun **varyansı** keskinliktir. Her izin en net **5** kesiti saklanır. Kutusu başka bir kişiyle kendi alanının **%15'inden** fazla örtüşen kesitin keskinliği 0,01 ile çarpılır (iki kişinin kıyafeti karışmasın).
- **Kısa izler:** 0,5 saniyeden kısa ve tek gözlemli izler gürültü sayılıp atılır.

### 4.4 Türkçe ayrıştırıcı

- **Adımlar:**
    1. Normalleştirme: ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u; küçük harf; noktalama silinir.
    2. Cümle düzeyi özellikler: cinsiyet, yaş, saç rengi, alt giyim tipi (pantolon/şort/etek), kol boyu, saç boyu, şapka ("şapkasız" önce kontrol edilir).
    3. Cümleyi virgül, "ve", "ile" ve noktalı virgülden parçalara böl.
    4. Her parçada rol kelimeleri (çanta, üst giyim, alt giyim, şapka, ayakkabı) ve renk kelimeleri bulunur.
    5. Her renk, aynı parçadaki **en yakın** rol kelimesine bağlanır; sıfat isimden önce geldiği için sonraki kelimeye 0,25 öncelik. Uzaklık 3,5'tan büyükse "genel renk".
- **Ek-duyarlı kök eşleme:** "ceketli" = "ceket" + izinli ek "li". Eski önek eşleme "**bey**az"ı erkek, "etek**siz**"i etek okuyordu. Şimdi kökten sonraki parça izinli ek listesinde olmalı (ya da kök ≥ 5 harf ve kalan ≤ 4 harf); **-sız/-siz/-suz/-süz** eşleşmeyi reddeder.
- **Sonuç:** 750 test tarifinin 750'si doğru çözümlendi.
- **Örnek:** "uzun saçlı, beyaz tişörtlü, siyah etekli, sırt çantalı kadın" → saç: uzun, üst: beyaz, alt: siyah, alt tip: etek, çanta: sırt çantası, cinsiyet: kadın.

### 4.5 CLIP, bölgesel vektör ve linear probe

- **CLIP:** Görüntü ve metni aynı 512 boyutlu uzaya koyan model (ViT-B/32, LAION-2B). **Karşıtsal öğrenme:** eşleşen görüntü–metin çiftleri yaklaştırılır, eşleşmeyenler uzaklaştırılır.
- **Letterbox:** Kişi kesiti uzun ve incedir; ortadan kare kırpmak baş ve bacakları keser. Oran korunarak küçültülür, kenarlar gri (124) ile doldurulur.
- **Sıfır-atış:** Her sınıf için birkaç cümle ("a photo of a person wearing a red shirt" …), ortalamaları alınır (**prompt ensemble**). Görüntü vektörü ile kosinüs benzerlikleri × ~100 → **softmax**. Eğitim gerektirmez ama alt giyim renginde %30 (herkese "siyah" demek %40).
- **Bölgesel vektör:** Her kesit CLIP'e üç kez girer: tüm vücut, üst bölge (%0–55), alt bölge (%45–100). 3 × 512 = **1536 boyut**. Top-5 kesitin ortalaması alınır, her 512'lik blok ayrı normalize edilir.
- **Linear probe:**
    - CLIP **dondurulur**; üstüne her öznitelik için lojistik regresyon (renkler ve alt tip: softmax; şapka, çanta, cinsiyet: sigmoid).
    - Eğitim: Market-1501 eğitim bölümü, **12.936 görüntü, 751 kimlik**, insan etiketleri (Market-1501-Attribute).
    - **Kimlik bazlı doğrulama ayrımı:** kimliklerin %20'si doğrulamaya. Görüntüler rastgele bölünseydi aynı kişi iki tarafta da olurdu: **veri sızıntısı**.
    - Izgara: girdi (tüm vücut 512 / bölgesel 1536) × sınıf ağırlığı (yok / dengeli) × C (0,3; 1; 3; 10; 30). Seçim **dengeli doğrulukla**.
    - Bölgesel girdiyi seçenler: üst renk, alt renk, alt tip, cinsiyet, çanta, sırt çantası. Tüm vücutta kalanlar: kol boyu, saç, şapka.
- **HSV füzyonu:** `p = α · p_CLIP + (1 − α) · p_HSV`. α doğrulamada seçildi: üst renk **1,0** (HSV katkısı kalmadı), alt renk **0,6**.

### 4.6 Puanlama: ağırlıklı geometrik ortalama

- `skor = exp( Σ wᵢ · log pᵢ / Σ wᵢ )`
- **Ağırlıklar:** referans foto 1,5 · üst/alt renk 1,0 · alt tip 0,9 · cinsiyet, şapka, çanta, genel renk 0,8 · saç boyu 0,7 · kol boyu, çanta rengi 0,6 · ayakkabı/şapka rengi, yaş, saç rengi 0,5.
- **Neden geometrik:** "siyah ceket **ve** kırmızı çanta"; ceket 0,90, çanta 0,02 → aritmetik 0,46 (kişi üstte kalır), geometrik 0,13 (kişi elenir). Yumuşak bir mantıksal VE.
- **Gece IR:** Renk kısıtları **nötr 0,5** ile girer. Silinseydi kalan kolay kısıtlar skoru şişirirdi; ölçümde gece kamerasındaki yanlış kişi listenin başına çıkıyordu.
- **Nedenler:** Her sonuç için "Üst giyim kırmızı (%80)", "Alt giyim tipi: pantolon (%93)" gibi okunabilir açıklamalar üretilir.

### 4.7 Re-ID: LDA izdüşümü ve kalibrasyon

- **Sorun:** Ham CLIP ile Rank-1 %19,4. Doğru eşleşmelerin benzerlik medyanı 0,905, yanlışların 0,904. CLIP "ne" olduğunu biliyor, "kim" olduğunu değil.
- **LDA (Fisher Doğrusal Ayırtaç Analizi):** Her kimlik bir sınıf. **Sınıf içi saçılmayı küçülten, sınıflar arası saçılmayı büyüten** doğrusal izdüşüm. 1536 → **64 boyut**, büzülme (shrinkage) **0,3**. Boyut (64/128/192) ve büzülme (0,3/0,5/0,7) doğrulama kimliklerinde mAP ile seçildi (doğrulamada Rank-1 %84,4, mAP 0,695).
- **Kullanım:** `re-id vektörü = normalize((x − ortalama) · W)`; benzerlik = kosinüs.
- **Kalibrasyon** (doğrulama kimliklerinin farklı kamera çiftlerinden):
    - düşük = farklı kişi benzerliklerinin 90. yüzdeliği = **0,22**
    - yüksek = aynı kişi benzerliklerinin medyanı = **0,62**
    - kameralar arası eşik = farklı kişi benzerliklerinin 99,5. yüzdeliği = **0,55**
    - `p_aynı = kırp((benzerlik − 0,22) / (0,62 − 0,22), 0, 1)`
- **Referans fotoğraf:** Fotoğraf da aynı yoldan geçer; `p_aynı` skora 1,5 ağırlıkla girer. Gece IR izlerinde fotoğraf **gri tona** çevrilerek karşılaştırılır.
- **Yayılım (fotoğraf yoksa):** Çapalar = gece IR olmayan, skoru ≥ 0,5 ve ≥ en iyinin %80'i olan adaylar. Başka kameradaki iz çapaya 0,55'ten fazla benziyorsa: `yeni = max(kendi, 0,5 · kendi + 0,5 · çapa · p_aynı)`.

### 4.8 Rota: `select_route()`

1. En iyi aday alt sınırın (0,45) altındaysa rota **boş**.
2. **Doğrulanmış çapa:** gece IR olmayan, alt sınırı geçen en iyi aday.
3. Her kamerada bir aday; şu üçünden biri olmalı: çapanın kendisi, **ya da** skor ≥ 0,45 ve ≥ en iyinin %70'i, **ya da** çapayla aynı kişi (`p_aynı ≥ 0,5`) ve skor ≥ minimum skor. Aynı kişi olan tercih edilir.
4. Mutlak saate göre sırala (kameranın başlangıç saati + videodaki saniye).
- **İlke:** Yanlış adım eklemek, eksik adımdan daha zararlı.

---

## 5. Ezberlenecek sayılar

| Sayı | Anlamı |
|---|---|
| 12.936 / 751 | Market eğitim görüntüsü / kimliği |
| 3.368 / 19.732 / 750 | Test sorgu görüntüsü / galeri görüntüsü / test kimliği |
| %96,4 | Türkçe tarifle arama, Rank-5 (750 tariften 723'ü) |
| %78,3 / 0,651 | Aynı aramada Rank-1 / mAP |
| %11,7 / %33,3 | Tarifi tek vektör yapıp aramak: İngilizce / çok dilli CLIP, Rank-1 |
| %19,4 → %71,1 | Re-ID Rank-1: ham CLIP → bölgesel CLIP + LDA |
| 0,058 → 0,487 | Re-ID mAP |
| %86,9 / %91,5 | Re-ID Rank-5 / Rank-10 |
| %30 → %66,1 | Alt giyim rengi: sıfır-atış → probe + HSV |
| %78,0 / %91,6 / %86,1 | Üst renk / cinsiyet / alt giyim tipi (test) |
| %93 → %33–45 | Eski dairesel modelin raporu → gerçek etiketler |
| 750 / 750 | Doğru çözümlenen Türkçe tarif |
| 2/3 → 3/3 | Demo, kamerada 1. sıra: tarif → tarif + foto |
| 2/2 | Demo rotasındaki adımların doğru kişi oranı |
| %2,2 | Demoda MOG2'nin elediği kare |
| 1536 / 64 | Kişi vektörü boyutu / LDA boyutu |
| 0,22 / 0,62 / 0,55 | Re-ID kalibrasyonu: düşük / yüksek / kameralar arası |
| 0,45 / %70 | Rota alt sınırı / en iyiye göre oran |
| 8 fps / 5 kesit / %15 | Örnekleme / iz başına kesit / örtüşme sınırı |
| 22 | Birim test sayısı |

### Öznitelik tablosu (Market-1501 test, 3.368 görüntü)

| Öznitelik | En sık sınıf | CLIP sıfır-atış | Sistem |
|---|---|---|---|
| Üst giyim rengi | %30,8 | %70,8 | %78,0 |
| Alt giyim rengi | %39,9 | %30,2 | %66,1 |
| Alt giyim tipi | %56,0 | %74,3 | %86,1 (dengeli %88,6) |
| Saç boyu | %63,5 | %74,6 | %85,1 |
| Cinsiyet | %55,4 | %87,5 | %91,6 |
| Çanta var mı | %59,6 | %50,2 | %76,8 |
| Sırt çantası | %74,9 | %80,0 | %80,8 |
| Kol boyu (dengeli) | %50,0 | %82,3 | %83,9 |
| Şapka (dengeli) | %50,0 | %76,4 | %86,5 |

### Re-ID tablosu (Market standart protokolü)

| Yöntem | Rank-1 | Rank-5 | Rank-10 | mAP |
|---|---|---|---|---|
| HSV renk şeridi | %12,0 | %22,2 | %28,0 | 0,043 |
| Ham CLIP vektörü | %19,4 | %33,6 | %40,9 | 0,058 |
| Bölgesel CLIP + LDA | %71,1 | %86,9 | %91,5 | 0,487 |

### Demo tablosu (tarif: "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı kadın")

| Kamera | Yalnız tarif (hedef / en güçlü rakip) | Tarif + foto |
|---|---|---|
| 1 · gündüz dış alan | 1. sıra: 0,467 / 0,442 | 1. sıra: 0,457 / 0,413 |
| 2 · sarı ışıklı depo | 1. sıra: 0,582 / 0,513 | 1. sıra: 0,613 / 0,564 |
| 3 · gece kızılötesi | 2. sıra: 0,300 / 0,325 | 1. sıra: 0,370 / 0,364 |

Rota iki modda da: 14:00:03 Dış alan → 14:10:04 Depo. Gece adımı alt sınırın altında kaldığı için eklenmedi.

---

## 6. Formül kartı

```
MOG2 ön plan kararı      : (x − μ_k)² / σ_k² > 28  her Gauss bileşeni k için → ön plan
Gray World               : kanal_c ← kanal_c · (genel_ortalama / ortalama_c)
Laplacian keskinliği     : Var( ∇²I )
IoU                      : |A ∩ B| / |A ∪ B|
Sıfır-atış               : P(sınıf_i) = exp(100·cos_i) / Σ_j exp(100·cos_j)
Lojistik regresyon       : P(sınıf) = softmax(W·x + b)   ikili: sigmoid(w·x + b)
Füzyon                   : p = α · p_CLIP + (1 − α) · p_HSV
Geometrik ortalama       : skor = exp( Σ wᵢ · log pᵢ / Σ wᵢ )
LDA amacı                : max  |Wᵀ S_B W| / |Wᵀ S_W W|   (S_B: sınıflar arası, S_W: sınıf içi saçılma)
Re-ID vektörü            : normalize( (x − ortalama) · W )
Aynı kişi olasılığı      : p = kırp( (s − 0,22) / (0,62 − 0,22), 0, 1 )
Yayılım                  : yeni = max( kendi, 0,5·kendi + 0,5·çapa·p )
Tam cümle (çok dilli)    : p = sigmoid( 1,5 · (s − ortalama) / std )
Dengeli doğruluk         : (1/K) Σ_k  doğru_k / toplam_k
```

---

## 7. Kavram sözlüğü

| Kavram | Bir cümlede |
|---|---|
| Arka plan çıkarımı | Sabit sahneyi modelleyip ondan farklı pikselleri (hareketi) bulmak |
| Gauss karışım modeli | Bir pikselin değerlerini birkaç normal dağılımın toplamıyla açıklamak |
| Morfolojik açma | Erozyon sonra genişleme: küçük gürültü lekelerini silmek |
| Renk sabitliği | Işığın rengi değişse de nesnenin rengini aynı algılamak |
| CLAHE | Bölge bölge, aşırı büyümesi sınırlanmış histogram eşitleme |
| Laplacian | İkinci türev operatörü; kenarlarda büyük değer verir |
| Kalman filtresi | Gürültülü ölçümlerden konum ve hızı tahmin eden yinelemeli filtre |
| Macar algoritması | Toplam maliyeti en küçük olan bire bir atamayı bulmak |
| Karşıtsal öğrenme | Eşleşen çiftleri yaklaştırıp eşleşmeyenleri uzaklaştırarak temsil öğrenmek |
| Sıfır-atış | Hiç eğitim örneği görmeden, sınıfları metinle tarif ederek sınıflandırmak |
| Linear probe | Dondurulmuş bir modelin vektörleri üstüne tek doğrusal katman eğitmek |
| Veri sızıntısı | Test bilgisinin eğitime karışması; sonucu olduğundan iyi gösterir |
| Dairesel eğitim | Modeli, ölçtüğü kuralın kendi ürettiği etiketlerle eğitmek |
| Dengeli doğruluk | Her sınıfın isabet oranının ortalaması; nadir sınıfta dürüst ölçü |
| LDA | Sınıfları en iyi ayıran doğrusal yönleri bulan izdüşüm |
| Büzülme (shrinkage) | Az veride kovaryans tahminini birim matrise doğru çekip kararlı kılmak |
| Kalibrasyon | Ham skoru anlamlı bir olasılığa çevirmek |
| Rank-k | Doğru sonuç ilk k sonuç içinde mi? |
| mAP | Bütün doğru sonuçların sıralamadaki yerini ödüllendiren ortalama kesinlik |
| Ablasyon | Bir bileşeni kapatıp sonuca etkisini ölçmek |
| ROI tabanlı tespit | Önce büyük nesneyi bulup küçük nesneyi onun içinde aramak |
| Prompt ensemble | Aynı sınıf için birkaç cümlenin vektör ortalamasını kullanmak |

---

## 8. Dürüst dersler (jüri bunları sever)

1. **Dairesel eğitim.** İlk sinir ağı, sistemin kendi HSV kuralının ürettiği etiketlerle eğitildi; rapor %93 diyordu. İnsan etiketli Market-1501'de %33–45. Eski "doygunluk yüksekse kadın" sezgisi %55,3 aldı; herkese aynı cevap %55,4. → **Ders:** gerçek etiket, görülmemiş test seti, tek protokol.
2. **Nadir sınıf tuzağı.** "Kimse şapkalı değil" diyen probe %97 doğru göründü. → Dengeli doğruluk + sınıf ağırlığı; şapka dengeli 0,50 → 0,70 (doğrulama), testte %86,5.
3. **Gece skor şişmesi.** IR'de renk terimlerini silmek gece adaylarını öne çıkardı. → Nötr 0,5.
4. **"beyaz" = "bey".** Önek eşleme Türkçe eklerde yanıldı; değerlendirme sorgularını da etkiliyordu. → Ek-duyarlı eşleme, değerlendirme yeniden koşuldu.
5. **Isınma ölçüm hatası.** Eski ablasyon "%29,8 kare elendi, 6,66 → 3,95 sn" diyordu; ilk koşu modellerin yüklenme süresini de içeriyordu. Isınma ayrılınca kazanç kayboldu. → Hız ölçümünde ısınma turu ayrılmalı.
6. **Daha büyük model her şeyi iyileştirmez.** Çok dilli CLIP Türkçe cümleyi 2,5 kat iyi anladı ama Re-ID'de zayıftı (Rank-1 %13,0). Varsayılan İngilizce CLIP seçildi.

---

## 9. Jüri soruları ve kısa cevaplar

**Genel**

1. *Neden bu problem?* Kayıp kişi ihbarlarında çoğu zaman fotoğraf yok, sözlü tarif var; kayıtları elle taramak yavaş ve dikkat yorulur.
2. *Projede senin katkın ne, hazır modeller ne?* Hazır: YOLO11, ByteTrack, CLIP. Benim: boru hattının tasarımı, renk ve gece işleme, Türkçe ayrıştırıcı, bölgesel vektör, linear probe'ların eğitimi, LDA Re-ID ve kalibrasyonu, geometrik puanlama, rota mantığı, değerlendirme protokolü ve doğru cevabı bilinen demo.
3. *Neden iki evre?* Video bir kez işlenir; her yeni tarif yalnız matris çarpımlarıyla milisaniyelerde cevaplanır.

**Görüntü işleme**

4. *MOG2 neden gölgeyi atıyor?* Gölge aynı rengin koyu hâlidir; maskede 127 olur, yalnız 255 tutulur. Yoksa bulut gölgesi hareket sanılır.
5. *CLAHE'yi neden RGB'de değil LAB'da?* Yalnız L kanalına uygulanınca renk kanalları değişmez; RGB'de kanalları ayrı eşitlemek renkleri bozar.
6. *Gray World ne zaman başarısız?* Sahne tek bir renge baskınsa (çimenlik); ortalama gri değildir ve renkler kayar.
7. *Gece IR'yi nasıl anlıyorsun?* Kızılötesi görüntü neredeyse gri tonludur; doygunluğun 95. yüzdeliği 28'in altındaysa IR.
8. *Neden en net 5 kesit, tek kare değil?* Tek karedeki kötü poz veya bulanıklık sonucu bozmasın; ortalama daha kararlı.

**Derin öğrenme**

9. *Neden CLIP'i ince ayarlamadın?* 13 bin görüntü 150 milyon parametre için az, aşırı öğrenme riski yüksek, GPU gerekirdi. Linear probe Mac'te saniyeler sürer ve CLIP makalesinin standart değerlendirmesidir.
10. *Bölgesel vektör neden işe yarıyor?* Tüm vücut vektörü rengin yerini karıştırır; alt bölge vektörü yalnız bacakları görür.
11. *Veri sızıntısını nasıl önledin?* Doğrulama ayrımı kimlik bazında; aynı kişi hem eğitimde hem doğrulamada olamaz. Test kimlikleri hiç kullanılmadı.
12. *Hiperparametreleri nerede seçtin?* Eğitim bölümündeki ayrılmış doğrulama kimliklerinde; test yalnız raporlama için.
13. *Neden dengeli doğruluk?* Şapka %3, kısa kol %94; düz doğruluk "hep çoğunluk" diyen modeli ödüllendirir.

**Karar ve Re-ID**

14. *Neden geometrik ortalama?* Yumuşak VE: tek kısıtı tutmayan kişi elenir (0,90 ve 0,02 → 0,13).
15. *LDA nedir, neden derin Re-ID ağı değil?* Sınıf içi saçılmayı küçültüp sınıflar arasını büyüten doğrusal izdüşüm. Saniyeler süren tek adımla %19 → %71. Derin ağ (OSNet) gelecek çalışma.
16. *Kalibrasyon neden gerekli?* Ham kosinüs (0,4 gibi) yorumlanamaz; doğrulama çiftlerinden ölçülen eşiklerle "aynı kişi olasılığına" çevrilir.
17. *Gece kamerası neden rotada yok?* Renk doğrulanamıyor; hedef ile rakip arasındaki fark 0,370 / 0,364 kadar küçük ve alt sınırın altında. Yanlış adım eklemektense eksik bırakıyor.
18. *Neden IR aday çapa olamıyor?* Renk doğrulanmadığı için yanlış kişi kolay öne çıkar; ondan yayılım yapmak hatayı diğer kameralara taşır.

**Değerlendirme**

19. *Market-1501 neden?* 6 kamera, 1.501 kimlik, insan eliyle verilmiş öznitelik etiketleri ve standart Re-ID protokolü var.
20. *Türkçe tarifleri kim yazdı?* Test kimliklerinin gerçek etiketlerinden şablonla otomatik üretildi; serbest insan tarifleriyle kullanıcı çalışması yapılmadı (sınırlılık).
21. *mAP ile Rank-1 farkı?* Rank-1 yalnız ilk sonuca bakar; mAP bütün doğru sonuçların sırasını ödüllendirir.
22. *Demo neden gerçek video değil?* Gerçek videoda kimin nerede olduğunu bilmiyoruz. Market kişilerini gerçek arka planlara yerleştirip yer gerçeğini kaydettim; sistem otomatik puanlanabiliyor.
23. *MOG2 işe yaramadıysa neden duruyor?* Kısa ve kalabalık demoda elenecek kare yok; uzun ve boş kayıtlar için tasarlandı. Ölçmediğim kazancı iddia etmiyorum.
24. *En büyük sınırlılık?* Re-ID derin ağların gerisinde ve gece–renkli arasında güvenilir değil.
25. *Gerçek hayatta nasıl kullanılır?* Operatöre ilk beş aday ve nedenleri gösterilir; son karar insanındır. Sistem arama süresini kısaltır, karar vermez.

---

## 10. Kendini test et

1. İndeksleme ve arama evrelerinin her birinde hangi işler yapılır?
2. MOG2'de bir piksel hangi koşulda ön plan sayılır? Gölge nasıl ayrılır?
3. Morfolojik açma hangi iki işlemden oluşur ve ne işe yarar?
4. Gray World'ün varsayımı nedir? Hangi sahnede bozulur?
5. CLAHE neden LAB uzayının yalnız L kanalına uygulanır?
6. Gece IR nasıl tespit edilir? Tespit edilince puanlama nasıl değişir?
7. ByteTrack'te Kalman filtresi, IoU ve Macar algoritmasının görevleri nedir?
8. ROI-zoom hangi problemi çözer? Kutu nasıl genişletilir?
9. Laplacian varyansı neyi ölçer? Örtüşme filtresi neden var?
10. Ayrıştırıcı "beyaz" kelimesini neden eskiden erkek sanıyordu, şimdi nasıl önleniyor?
11. Letterbox ön işleme neden gerekli?
12. Sıfır-atış CLIP'in alt giyim renginde zayıf olmasının nedeni nedir?
13. Bölgesel kişi vektörü kaç boyutludur ve nasıl oluşur?
14. Linear probe'da veri sızıntısı nasıl önlendi?
15. Dengeli doğruluk neden kullanıldı? Bir örnek ver.
16. Üst ve alt renk için füzyon α değerleri kaçtır, ne anlama gelir?
17. "0,90 ve 0,02" için aritmetik ve geometrik ortalama kaçtır?
18. Gece IR'de renk terimi neden silinmiyor da 0,5 giriyor?
19. LDA neyi optimize eder? Kaç boyuta inildi?
20. Re-ID kalibrasyonundaki üç eşik nasıl belirlendi?
21. Rotaya bir kamera adayı hangi üç yoldan girebilir?
22. Rota neden bazen boş döner?
23. Re-ID Rank-1 ve mAP önce/sonra kaçtır?
24. Türkçe tarifle aramada Rank-1, Rank-5 ve mAP kaçtır?
25. Demoda gece kamerası neden rotada yok?
26. Dairesel eğitim nedir? Projede nasıl ortaya çıktı?
27. Eski ablasyondaki MOG2 hız kazancı neden yanıltıcıydı?
28. Çok dilli CLIP neden varsayılan model seçilmedi?

### Cevap anahtarı

1. İndeksleme: örnekleme, MOG2, renk düzeltme ve IR tespiti, YOLO + ByteTrack, çanta eşleme ve ROI-zoom, en net 5 kesit, CLIP kişi vektörü. Arama: ayrıştırma, öznitelik olasılıkları, geometrik ortalama, Re-ID (foto/yayılım), rota.
2. Değer, pikselin Gauss bileşenlerinin hiçbirine uymuyorsa (Mahalanobis² > 28). Gölge maskede 127 olur; yalnız 255 tutulur.
3. Erozyon + genişleme; küçük gürültü lekelerini siler, büyük lekeleri korur.
4. Sahnenin ortalama rengi gridir. Tek renge baskın sahnelerde (çimenlik) bozulur.
5. L parlaklıktır; renk kanalları (a, b) değişmediği için renk bozulmaz.
6. Doygunluğun 95. yüzdeliği < 28. Renk kısıtları nötr 0,5 olur; referans foto gri tonla karşılaştırılır; IR aday çapa olamaz.
7. Kalman: sonraki konumu tahmin eder. IoU: tahmin ile tespitin örtüşmesini ölçer. Macar: en düşük maliyetli bire bir atamayı yapar.
8. Uzak kamerada küçük çantayı kaçırma. Yanlardan %35, alt-üstten %8 genişletilip 320 pikselde YOLO'ya yeniden verilir.
9. Keskinliği (kenar sertliği). İki kişinin üst üste olduğu karede kıyafetler karışmasın diye.
10. Önek eşleme "bey" kökünü "beyaz"ın başında buluyordu. Kökten sonraki parça izinli Türkçe ek olmalı; -sız/-siz eşleşmeyi reddeder.
11. Ortadan kare kırpma uzun kesitte baş ve bacakları keser; oran korunup gri dolgu yapılır.
12. Tek vektör rengin yerini (üst/alt) karıştırır; %30, çoğunluk tabanının (%40) altında.
13. 1536: tüm vücut, üst (%0–55) ve alt (%45–100) bölgelerin 512'lik CLIP vektörleri yan yana.
14. Doğrulama ayrımı kimlik bazında yapıldı; test kimlikleri eğitimde ve ayar seçiminde hiç kullanılmadı.
15. Nadir sınıflarda düz doğruluk yanıltır: şapkalılar %3 iken "kimse şapkalı değil" %97 doğru görünür.
16. Üst 1,0 (yalnız CLIP probe), alt 0,6 (probe ağırlıklı, HSV de katkı veriyor).
17. Aritmetik 0,46; geometrik 0,13.
18. Silinirse kalan kolay kısıtlar skoru şişirir ve gece adayları haksız öne geçer; 0,5 "bilinmiyor" demektir.
19. Sınıflar arası saçılma / sınıf içi saçılma oranını büyütür. 64 boyut (büzülme 0,3).
20. Doğrulama kimliklerinin farklı kamera çiftlerinden: farklı kişilerin 90. yüzdeliği (0,22), aynı kişilerin medyanı (0,62), farklı kişilerin 99,5. yüzdeliği (0,55).
21. Çapanın kendisi; skor ≥ 0,45 ve ≥ en iyinin %70'i; çapayla aynı kişi (p ≥ 0,5) ve skor ≥ minimum.
22. En iyi aday alt sınırın (0,45) altındaysa: emin olunmayan kişiyi göstermemek için.
23. Rank-1 %19,4 → %71,1; mAP 0,058 → 0,487.
24. Rank-1 %78,3; Rank-5 %96,4; mAP 0,651.
25. Renk doğrulanamıyor; fark çok küçük (0,370 / 0,364) ve skor alt sınırın altında; IR çapa da olamaz.
26. Modeli, kendi kuralımızın ürettiği etiketlerle eğitmek. Eski CNN %93 görünüyordu, gerçek etiketlerde %33–45.
27. İlk koşu model yükleme/ısınma süresini de içeriyordu; ısınma ayrılınca kazanç kayboldu.
28. Türkçe cümleyi daha iyi anlıyor ama Re-ID'de zayıf (Rank-1 %13,0); öznitelik puanlamasında da başabaş.

---

## 11. Demo provası

```bash
cd ~/Desktop/bitirmeödevi2
python3 -m unittest discover -s tests      # 22 test geçmeli
python3 src/eval/demo_check.py             # demo puanlaması (~1-2 dk)
streamlit run app.py
```

1. Veri kaynağı: **Demo Kameraları Kullan**.
2. Tarif: "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı kadın" → Ara. İlk arama indeksler (birkaç saniye), ikincisi önbellekten anında.
3. **Eşleşme Sonuçları:** kesit, zaman aralığı, saat, nedenler, skor dökümü.
4. **Olası Hareket Rotası:** 14:00:03 Dış alan → 14:10:04 Depo.
5. Referans fotoğrafı (`data/demo_cameras/target_reference.jpg`) ekle: gece kamerasında hedef 1. sıraya çıkar.
6. **Yedek:** Sunumdan önce ekran kaydı al; canlı demo çalışmazsa onu oynat.

**Demoda sorulabilecek:** "Başka bir tarif dener misin?" → "beyaz üstlü kişi" gibi kısa bir tarif dene; sistem cinsiyet kısıtı eklemez ("beyaz" artık "bey" sayılmıyor).

## 12. Kod haritası

| Dosya | İçinde ne var |
|---|---|
| `app.py` | Streamlit arayüzü, model ve indeks önbelleği, üç sekme |
| `src/config.py` | Bütün eşikler ve ayarlar (`PipelineConfig`) |
| `src/preprocessing/motion_gate.py` | `MotionGate`: MOG2 hareket kapısı |
| `src/preprocessing/color_constancy.py` | `gray_world_white_balance`, `apply_lab_clahe`, `is_night_ir_frame`, `compute_sharpness` |
| `src/tracking/person_tracker.py` | YOLO + ByteTrack, çanta eşleme, ROI-zoom, örtüşme filtresi, `TrackedPerson` |
| `src/matching/query_parser.py` | `parse_search_query`, ek-duyarlı `_alias_matches` |
| `src/matching/color_analyzer.py` | HSV/CIELAB renk skorları, vücut bölgeleri |
| `src/matching/clip_attributes.py` | CLIP, letterbox, sıfır-atış, probe'lar, `encode_person`, `reid_embed` |
| `src/search/video_searcher.py` | `score_track`, `MultiCameraSearcher`, yayılım, `select_route` |
| `src/train/train_clip_probe.py` | Probe eğitimi ve LDA Re-ID (`train_reid`) |
| `src/eval/market_benchmark.py` | Market-1501 değerlendirmesi (A, B, C) |
| `src/eval/demo_check.py` | Demo videolarında yer gerçeğiyle uçtan uca puanlama |
| `src/eval/ablation_benchmark.py` | MOG2 ve renk düzeltme ablasyonu |
| `scripts/generate_demo_videos.py` | Market kişileriyle demo videoları ve `ground_truth.json` |
| `tests/test_pipeline.py` | 22 birim testi |
