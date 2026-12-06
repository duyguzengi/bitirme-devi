# Çalışma Kâğıdı

## Sistemi adım adım öğren — tek bir kişiyi baştan sona takip ederek

**Bu kâğıt nasıl çalışır?** Bütün dersler aynı örneği takip eder: demo videolarındaki **hedef kişi**, yani *kırmızı tişörtlü, siyah pantolonlu, sırt çantalı kadın*. Her derste dört bölüm var:

- **Benzetme:** Konuyu günlük hayattan bir örnekle anla.
- **Sistemde ne oluyor:** Aynı şeyi teknik dille öğren.
- **Bizim örneğimizde:** Sistemin hedef kişi için gerçekten ürettiği sayılar.
- **Alıştırma:** Kalem ve hesap makinesiyle kendin çöz. Cevaplar en sonda; önce kendin dene.

Her ders 10–15 dakika. Bir oturumda 3–4 ders yeterli.

---

## Ders 0 — Büyük resim

**Benzetme.** Bir kütüphane düşün. Kitaplar geldiğinde kütüphaneci her birini bir kez okur ve bir katalog kartı doldurur: yazar, konu, raf. Biri "kırmızı kapaklı bir roman" istediğinde kütüphaneci kitapları yeniden okumaz, kartlara bakar.

**Sistemde ne oluyor.** Sistemimiz de iki evreden oluşur:

1. **İndeksleme (katalog kartı doldurmak):** Her video **bir kez** işlenir. Videodaki her kişi bulunur, takip edilir ve her kişi için bir "kart" tutulur: ne zaman göründü, en net 5 görüntüsü, görüntülerden çıkarılan sayısal bir parmak izi (vektör).
2. **Arama (kartlara bakmak):** Tarif geldiğinde videoya dönülmez. Tarif çözümlenir, her kişinin kartı tarife göre puanlanır, en uygunlar sıralanır ve kameralar arası rota çıkarılır.

İndeksleme ağırdır (video başına saniyeler–dakikalar), arama hafiftir (milisaniyeler).

**Bizim örneğimizde.** Üç kamera var:

![Kamera 1 · gündüz dış alan](calisma_gorselleri/kamera1_hedef.jpg) ![Kamera 2 · sarı ışıklı depo](calisma_gorselleri/kamera2_hedef.jpg) ![Kamera 3 · gece kızılötesi](calisma_gorselleri/kamera3_hedef.jpg)

Turuncu kutular hedef kişi. Her kamerada 1–2 başka kişi de yürüyor. Sistemin işi, tarifle hedefi bulmak ve rotasını çıkarmak.

**Alıştırma 0.1.** Aşağıdaki işleri "İ" (indeksleme) ya da "A" (arama) diye işaretle:

1. Videodan kare almak ____
2. "kırmızı tişörtlü" kelimelerini anlamak ____
3. Kişileri YOLO ile bulmak ____
4. Kişileri puanlayıp sıralamak ____
5. Her kişinin en net 5 görüntüsünü saklamak ____
6. Rotayı çıkarmak ____

**Alıştırma 0.2.** Aynı videolarda ikinci bir tarif arandığında hangi evre tekrar çalışır? Neden?

---

## Ders 1 — Video aslında bir kare yığınıdır

**Benzetme.** Bir video, hızla çevrilen bir fotoğraf destesidir. Saniyede 15 fotoğraf çevrilirse buna 15 fps (frame per second) denir.

**Sistemde ne oluyor.** Her kareyi işlemek gereksizdir: art arda iki kare neredeyse aynıdır. Sistem saniyede **8 kare** alır (örnekleme). Neden 4 değil? Saniyede 4 karede hızlı yürüyen bir kişinin kutusu iki kare arasında çok kayıyordu ve takipçi onu "yeni biri" sanıyordu. 8 karede kayma küçük kalıyor.

**Bizim örneğimizde.** Demo videoları 10 saniye ve 15 fps. Sistem her kamerada **75 kare** örnekledi.

**Alıştırma 1.1.** 10 saniyelik, 15 fps bir videoda toplam kaç kare vardır? 8 fps hedefle kaç karede bir kare alınır (en yakın tam sayıya yuvarla) ve toplam kaç kare işlenir?

**Alıştırma 1.2.** 1 saatlik, 25 fps bir güvenlik kaydında 8 fps örneklemeyle yaklaşık kaç kare işlenir? (Adım = 25 / 8 ≈ 3.)

---

## Ders 2 — Hareket kapısı (MOG2): boş kareyi atla

**Benzetme.** Bir bekçi, her gün aynı sokağa bakıyor ve sokağın "normal hâlini" ezberliyor: duvar gri, yol siyah, ağaç yeşil. Bir gün yolda biri yürüyünce bekçi hemen fark eder, çünkü o noktadaki renk ezberindekine uymaz. Rüzgârda sallanan ağacı da zamanla "normal" sayar.

**Sistemde ne oluyor.**

- MOG2 her piksel için son **120 karedeki** renkleri birkaç **Gauss (çan eğrisi) dağılımıyla** hatırlar. Sallanan ağaç pikseli için iki çan eğrisi olur: yaprak ve gökyüzü.
- Yeni renk bu eğrilerin hiçbirine uymuyorsa piksel **ön plan** (hareket) olur. Uymama ölçüsü: uzaklığın karesi / varyans > **28**.
- **Gölgeler** ayrıca işaretlenir: gölge, aynı rengin daha koyu hâlidir. Maskede gerçek hareket **255** (beyaz), gölge **127** (gri) olur; sistem yalnız 255'i tutar.
- **Morfoloji:** 3×3'lük **açma** (önce aşındır, sonra genişlet) tek tük gürültü noktalarını siler; 5×5'lik **genişletme** bir insanın parçalı lekelerini (baş, gövde, bacak) birleştirir.
- **Karar:** Hız için kare 320 piksel genişliğe küçültülür. Ön plan pikselleri karenin **%0,25'i** veya fazlasıysa kare YOLO'ya gider; değilse atlanır. İlk 8 kare her zaman geçer, çünkü bekçi henüz sokağı ezberlemedi.

**Bizim örneğimizde.**

![MOG2 ham maskesi: beyaz = hareket, gri = gölge](calisma_gorselleri/mog2_ham_maske.jpg) ![Temizlenmiş maske karenin üstünde (turuncu)](calisma_gorselleri/mog2_maske.jpg)

Kamera 1'de 75 kareden yalnız 1'i, üç kamerada toplam 225 kareden 5'i (%2,2) elendi. Neden bu kadar az? Demo videoları kısa ve neredeyse her karede yürüyen biri var. Kapının yararı, saatlerce boş sokak çeken gerçek kayıtlarda ortaya çıkar; bunu ölçmedik, o yüzden "hızlandırdı" demiyoruz.

**Alıştırma 2.1.** 960×540'lık kare 320 piksel genişliğe küçültülüyor (oran korunuyor). Küçük kare kaç piksel? Kareyi YOLO'ya göndermek için en az kaç ön plan pikseli gerekir?

**Alıştırma 2.2.** Maskede bir pikselin değeri 127. Bu piksel hareket sayılır mı? Neden?

**Alıştırma 2.3.** Açma işleminde sıra neden önce aşındırma, sonra genişletmedir? Tersi olsaydı ne olurdu?

---

## Ders 3 — Rengi düzelt: Gray World, CLAHE ve gece tespiti

**Benzetme.** Sarı bir lambanın altında beyaz bir kâğıt sarı görünür, ama beynin "bu kâğıt beyaz" der: ışığın rengini fark edip düzeltir. Bilgisayarın bunu kendiliğinden yapmasını istiyoruz.

**Sistemde ne oluyor.**

- **Gray World (gri dünya varsayımı):** Bir sahnedeki bütün renklerin ortalaması gri olmalıdır. Ortalama sarıya kaymışsa suçlu ışıktır. Her kanal (mavi, yeşil, kırmızı) şu katsayıyla çarpılır: `katsayı = genel ortalama / o kanalın ortalaması`.
- **CLAHE:** Karanlık bölgeleri açan, bölge bölge kontrast artırma. Görüntü **LAB** uzayına çevrilir ve yalnız **L (parlaklık)** kanalına uygulanır. Renk kanallarına (a, b) dokunulmadığı için renkler bozulmaz.
- **Gece kızılötesi (IR) tespiti:** IR kamera neredeyse siyah-beyazdır, yani renk doygunluğu çok düşüktür. Karedeki doygunluk değerlerinin **95. yüzdeliği 28'in altındaysa** kare IR sayılır. Bir kişinin karelerinin yarısından fazlası IR ise o kişi "gece IR" olarak işaretlenir ve renk kararları askıya alınır (Ders 8).
- **Sınır:** Sahne tek renge baskınsa (örneğin çimenlik), ortalama zaten yeşildir ve Gray World renkleri yanlış kaydırır.

**Bizim örneğimizde.**

![Kamera 2, ham: her şey sarıya kaymış](calisma_gorselleri/sari_isik_ham.jpg) ![Gray World + CLAHE sonrası](calisma_gorselleri/sari_isik_duzeltilmis.jpg)

Dürüst not: Bu demoda renk düzeltme açıkken de kapalıyken de hedef 1. sıradaydı (fark marjı 0,069 ile 0,073). Yani bu demoda ölçülebilir bir katkısı görülmedi.

**Alıştırma 3.1.** Bir karede kanal ortalamaları: mavi = 60, yeşil = 90, kırmızı = 150.

- a) Genel ortalama kaçtır?
- b) Her kanalın katsayısı kaçtır?
- c) Kırmızı tişörtten bir piksel (mavi 40, yeşil 70, kırmızı 200) düzeltmeden sonra ne olur? Hâlâ kırmızı mı?

**Alıştırma 3.2.** Bir karede doygunluğun 95. yüzdeliği 12, başka bir karede 85. Hangisi gece IR'dir?

**Alıştırma 3.3.** CLAHE'yi kırmızı, yeşil ve mavi kanallarına ayrı ayrı uygulasaydık ne olurdu?

---

## Ders 4 — Kişiyi bul ve takip et: YOLO11 + ByteTrack

**Benzetme.** Kalabalık bir salonda bir arkadaşını gözünle takip ediyorsun. Bir an başkası önünden geçse bile, arkadaşının nereye yürüdüğünü tahmin ettiğin için onu kaybetmezsin.

**Sistemde ne oluyor.**

- **YOLO11** her karede kişileri ve çantaları **kutu** olarak bulur (kişi için güven ≥ 0,30, çanta için ≥ 0,22). Ama YOLO kareler arasında bağlantı kurmaz: her kare onun için yeni bir fotoğraftır.
- **ByteTrack** bağlantıyı kurar:
    1. **Kalman filtresi** her kişinin hızına bakıp bir sonraki karede nerede olacağını **tahmin eder**.
    2. Tahmin edilen kutu ile yeni bulunan kutunun örtüşmesi **IoU** ile ölçülür: `IoU = kesişim alanı / birleşim alanı` (0 = hiç örtüşmüyor, 1 = tam aynı).
    3. Hangi tahminin hangi kutuya gideceğine **Macar algoritması** karar verir: toplam eşleşme en iyi olacak şekilde bire bir atama yapar.
    4. ByteTrack'in farkı: düşük güvenli kutuları da ikinci turda kullanır, böylece kısa süre örtülen kişi kaybolmaz.
- **Çanta–sahip:** Çanta kutusu, kesişim ve merkez uzaklığına göre en uygun kişiye bağlanır. Çanta bulunamayan kişinin kesiti büyütülüp YOLO'ya yeniden verilir (**ROI-zoom**): yanlardan %35, alt ve üstten %8 genişletilip 320 piksele büyütülür; küçük çanta yaklaşık 3 kat büyür.

**Bizim örneğimizde.**

![Kamera 2: YOLO'nun bulduğu kutu ve ByteTrack'in verdiği kimlik numarası](calisma_gorselleri/yolo_kutulari.jpg)

Hedef kişi Kamera 2'de **18 numaralı iz** oldu ve 4,67. saniyeden 8,00. saniyeye kadar görüldü. Arkasındaki sarı bluzlu kadın ayrı bir iz.

**Alıştırma 4.1.** Kutular (x1, y1, x2, y2) biçiminde: A = (100, 100, 200, 300), B = (120, 110, 220, 310). IoU kaçtır? Adım adım hesapla: kesişimin genişliği, yüksekliği, alanı; A'nın ve B'nin alanı; birleşim.

**Alıştırma 4.2.** İki iz (İ1, İ2) ve iki yeni kutu (K1, K2) var. IoU tablosu:

| | K1 | K2 |
|---|---|---|
| İ1 | 0,70 | 0,60 |
| İ2 | 0,65 | 0,05 |

- a) "Her seferinde en büyüğü seç" (açgözlü) yöntemiyle hangi eşleşmeler çıkar ve toplam kaç olur?
- b) Macar algoritması toplamı en büyük atamayı bulur. Hangi eşleşmeler ve toplam kaç?
- c) Hangisi daha doğru takip verir?

---

## Ders 5 — Her kişinin en iyi fotoğraflarını seç

**Benzetme.** Bir düğünde yüzlerce fotoğraf çekilir; albüme yalnız net ve kimsenin önüne geçmediği kareler konur.

**Sistemde ne oluyor.**

- **Keskinlik:** Kişi kesiti gri tona çevrilir ve **Laplacian** (ikinci türev, kenar bulucu) uygulanır. Sonucun **varyansı** keskinliktir: net görüntüde kenarlar sert, varyans yüksek; bulanık görüntüde düşük.
- Her iz için en net **5** kesit saklanır. Tek kareye güvenmek yerine 5 karenin ortalaması alınır; bir karedeki kötü poz sonucu bozmaz.
- **Örtüşme filtresi:** Kişinin kutusu başka bir kişinin kutusuyla, kendi alanının **%15'inden** fazla örtüşüyorsa o karenin keskinliği 0,01 ile çarpılır. Böylece iki kişinin üst üste olduğu kare seçilmez; yoksa kesitte iki kişinin kıyafeti karışır.
- 0,5 saniyeden kısa ve bir kez görülen izler gürültü sayılıp atılır.

**Alıştırma 5.1.** Bir kişinin kutusu 100 × 200 piksel. Başka bir kişiyle kesişimi 4.000 piksel. Bu kare "kirli" sayılır mı?

**Alıştırma 5.2.** Neden en net kareyi bulmak için ikinci türev (Laplacian) kullanıyoruz da parlaklık ortalamasını kullanmıyoruz?

---

## Ders 6 — Türkçe tarifi anlamak

**Benzetme.** Bir sekreter, telefondaki tarifi bir forma dolduruyor: üst giyim rengi ____, alt giyim rengi ____, cinsiyet ____ …

**Sistemde ne oluyor.**

1. **Sadeleştir:** ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u; hepsi küçük harf; noktalama silinir. "KIRMIZI", "kırmızı" ve "kirmizi" aynı olur.
2. **Cümlenin geneline bak:** cinsiyet (kadın, bayan, erkek…), saç boyu, kol boyu, alt giyim tipi (pantolon / şort / etek), şapka ("şapkasız" önce kontrol edilir).
3. **Parçalara böl:** virgül, "ve", "ile", noktalı virgül. Böylece bir parçadaki renk, öbür parçadaki giysiye yanlışlıkla bağlanmaz.
4. **Rengi giysiye bağla:** Her renk aynı parçadaki **en yakın** giysi kelimesine bağlanır. Türkçede sıfat isimden önce geldiği için ("kırmızı çanta") sonraki kelimeye küçük bir öncelik verilir.
5. **Ek-duyarlı kök bulma:** "ceketli" = "ceket" + "li". Kökten sonra gelen parça izinli bir Türkçe ek olmalıdır. Eskiden sadece "ile başlıyor mu?" diye bakılıyordu ve iki hata çıkıyordu: "**bey**az" kelimesi "bey" yani erkek, "etek**siz**" de etek sanılıyordu. Artık -sız / -siz / -suz / -süz eki eşleşmeyi iptal ediyor.

**Bizim örneğimizde.** "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı kadın" → üst giyim rengi: kırmızı · alt giyim rengi: siyah · alt giyim tipi: pantolon · çanta: sırt çantası · cinsiyet: kadın.

**Alıştırma 6.1.** Aşağıdaki tarifleri formu doldurur gibi çözümle:

- a) "kısa saçlı, mavi kot pantolonlu ve beyaz ayakkabılı erkek"
- b) "şapkasız, gri şortlu kadın"
- c) "beyaz üstlü kişi" (Dikkat: cinsiyet ne olur?)
- d) "kırmızı şapkalı, siyah etekli, sırt çantalı kadın" (Dikkat: "kırmızı" neye bağlanır?)

**Alıştırma 6.2.** "kırmızı, siyah ceketli" gibi bir parçada iki renk ve tek giysi var. Virgülle bölme bu durumda nasıl yardım eder?

---

## Ders 7 — CLIP: görüntüyü ve kelimeyi aynı dile çevirmek

**Benzetme.** Bir haritada her şehrin bir noktası var. CLIP, hem fotoğrafları hem cümleleri aynı haritaya nokta olarak koyar. "Kırmızı tişörtlü kişi" cümlesinin noktası, kırmızı tişörtlü birinin fotoğrafının noktasına yakın düşer. Yakınlığı **kosinüs benzerliğiyle** ölçeriz: iki ok aynı yönü gösteriyorsa 1, dik açıdaysa 0.

**Sistemde ne oluyor.**

- **CLIP** (ViT-B/32), 400 milyon resim–cümle çiftiyle eğitilmiş bir model. Her görüntüyü ve her cümleyi **512 sayılık** bir vektöre çevirir.
- **Sıfır-atış (zero-shot):** Hiç eğitim yapmadan, sınıfları cümlelerle tarif ederiz: "a photo of a person wearing a red shirt", "…a blue shirt"… Görüntü vektörü her cümleyle karşılaştırılır, benzerlikler büyütülüp **softmax** ile olasılığa çevrilir.
- **Sorun:** CLIP kişiye tek bir vektör verdiği için kırmızının üstte mi altta mı olduğunu karıştırır. Alt giyim renginde sıfır-atış doğruluğu %30 (herkese "siyah" demek bile %40).
- **Çözüm 1, bölgesel vektör:** Her kesit CLIP'e **3 kez** verilir: tüm vücut, üst bölge (%0–55), alt bölge (%45–100). Üç 512'lik vektör yan yana: **1536 sayı**.

![Tüm vücut](calisma_gorselleri/kesit_tum.jpg) ![Üst bölge %0–55](calisma_gorselleri/kesit_ust.jpg) ![Alt bölge %45–100](calisma_gorselleri/kesit_alt.jpg)

- **Çözüm 2, linear probe:** CLIP'i değiştirmeden (dondurarak) üstüne her özellik için küçük bir karar verici, yani **lojistik regresyon** eğittik. Eğitim verisi Market-1501: 751 kişinin 12.936 fotoğrafı ve insanların elle verdiği etiketler (üst renk, alt renk, cinsiyet…).
    - **Veri sızıntısına dikkat:** Doğrulama ayrımını **kişi bazında** yaptık. Fotoğrafları rastgele bölseydik aynı kişinin bir fotoğrafı eğitimde, diğeri doğrulamada olurdu; model kıyafeti değil kişiyi ezberler ve sonuç olduğundan iyi görünürdü.
    - **Dengeli doğruluk:** Nadir sınıflarda düz doğruluk yanıltır. Model seçimini her sınıfın isabet oranının ortalamasıyla yaptık.
- Sonuç: alt giyim rengi %30 → **%66,1**, cinsiyet **%91,6**.

**Bizim örneğimizde (Kamera 2).** Sistem hedef için: üst giyim kırmızı **%79,7**, alt giyim siyah **%37,6**, alt giyim tipi pantolon **%70,3**, kadın **%92,3**, çanta var **%34,4**.

**Alıştırma 7.1 (2 boyutlu oyuncak CLIP).** Görüntü vektörü g = (0,8; 0,6). Üç renk cümlesinin vektörleri: kırmızı = (1; 0), mavi = (0; 1), siyah = (0,6; −0,8). Hepsi birim uzunlukta.

- a) Görüntünün her renkle kosinüs benzerliğini hesapla (iki vektörün çarpımı: x1·x2 + y1·y2).
- b) Benzerlikleri 10 ile çarpıp softmax uygula: `P(i) = e^(10·cos_i) / Σ e^(10·cos_j)`. (İpucu: e^8 ≈ 2981, e^6 ≈ 403, e^0 = 1.)
- c) Gerçek CLIP 10 yerine yaklaşık 100 ile çarpar. Olasılıklar nasıl değişir?

**Alıştırma 7.2.** 100 kişiden 3'ü şapkalı. Bir model herkese "şapkasız" diyor. Düz doğruluğu ve dengeli doğruluğu kaçtır? Bu model arama için işe yarar mı?

**Alıştırma 7.3.** Bölgesel kişi vektörü neden 1536 boyutludur? Alt giyim rengini en iyi hangi parça taşır?

---

## Ders 8 — Puanlama: neden geometrik ortalama?

**Benzetme.** Bir iş ilanı "İngilizce bilen **ve** ehliyeti olan" kişi istiyor. İngilizcesi mükemmel ama ehliyeti olmayan biri ilk sıraya çıkmamalı. Notları toplayıp ortalamak bunu sağlamaz; çarpmak sağlar.

**Sistemde ne oluyor.** Tarifteki her koşul için bir olasılık p ve güvenilirliğine göre bir ağırlık w vardır:

| Koşul | Ağırlık w |
|---|---|
| Referans fotoğraf benzerliği | 1,5 |
| Üst / alt giyim rengi | 1,0 |
| Alt giyim tipi | 0,9 |
| Cinsiyet, şapka, çanta | 0,8 |
| Saç boyu | 0,7 |
| Kol boyu, çanta rengi | 0,6 |
| Ayakkabı ve şapka rengi, yaş, saç rengi | 0,5 |

`skor = exp( Σ w · ln p / Σ w )`

Bu, **ağırlıklı geometrik ortalamadır**. Tek bir koşul çok düşükse (örneğin 0,02), çarpım onu ezer: buna "yumuşak VE" diyoruz.

**Gece kuralı.** IR kamerada renk görülemez. Renk koşulunu silmek yerine **0,5** ("bilinmiyor") olarak koyarız. Neden? Silersek skor yalnız kolay koşullardan hesaplanır ve gece adayları haksız yere yükselebilir.

**Bizim örneğimizde (Kamera 2, yalnız tarif).**

| Koşul | w | Hedef (0075) | Rakip (sarı bluzlu, 0192) |
|---|---|---|---|
| Üst renk kırmızı | 1,0 | 0,797 | 0,807 |
| Alt renk siyah | 1,0 | 0,376 | 0,595 |
| Çanta var | 0,8 | 0,344 | 0,167 |
| Alt tip pantolon | 0,9 | 0,703 | 0,783 |
| Cinsiyet kadın | 0,8 | 0,923 | 0,461 |

Sistemin verdiği skor: hedef **0,582**, rakip **0,513**. Hedef kazandı.

**Alıştırma 8.1.** Tarif "siyah ceket ve kırmızı çanta". Bir kişide ceket olasılığı 0,90, çanta olasılığı 0,02 (ağırlıklar eşit). Aritmetik ve geometrik ortalamayı hesapla. Hangisi bu kişiyi doğru biçimde eler?

**Alıştırma 8.2.** Yukarıdaki tablodan **hedefin** skorunu hesap makinesiyle kendin bul. Adımlar: her satır için w · ln p; topla; ağırlıkların toplamına böl; e üzeri al. (İpucu: ln 0,797 ≈ −0,227.)

**Alıştırma 8.3.** Rakibin üst ve alt renk olasılıkları hedeften **yüksek**. Buna rağmen neden kaybetti? Hangi iki satır belirleyici?

**Alıştırma 8.4 (gece kuralı).** Gece kamerasında bir adayın renk dışı koşulları: alt tip 0,9 (w 0,9), cinsiyet 0,9 (w 0,8). İki renk koşulu (her biri w 1,0) görülemiyor.

- a) Renk koşulları silinirse skor kaç olur?
- b) Renk koşulları 0,5 ile girerse skor kaç olur?
- c) Gündüz kamerasında rengi doğrulanmış bir aday 0,60 aldıysa, (a) ve (b) durumlarında gece adayı onu geçer mi?

---

## Ders 9 — Kameralar arası aynı kişi (Re-ID)

**Benzetme.** İki farklı fotoğrafta aynı kişiyi tanımak için kıyafetin rengi yetmez; "beyaz tişört giyen" binlerce kişi var. Bir dedektif kişiye özgü ayrıntılara bakar. Ama hangi ayrıntıların ayırt edici olduğunu öğrenmesi gerekir.

**Sistemde ne oluyor.**

- Ham CLIP vektörleriyle doğru kişi yalnız **%19,4** oranında ilk sıradaydı. Aynı kişi çiftlerinin benzerliği 0,905, farklı kişilerinki 0,904: neredeyse aynı! CLIP "ne" olduğunu biliyor ("tişörtlü yaya"), "kim" olduğunu bilmiyor.
- **LDA (Fisher'ın Doğrusal Ayırtaç Analizi):** Bir el feneriyle duvara gölge düşürdüğünü düşün. Feneri doğru açıdan tutarsan farklı nesnelerin gölgeleri birbirinden ayrılır, aynı nesnenin gölgeleri üst üste düşer. LDA bu "doğru açıyı" bulur: **aynı kişinin görüntülerini birbirine yaklaştıran, farklı kişileri uzaklaştıran** bir izdüşüm. 751 kişiyle öğrendik; 1536 sayıyı **64 sayıya** indirir.
- Sonuç: doğru kişi ilk sırada **%19,4 → %71,1**.
- **Kalibrasyon:** Ham benzerlik (0,39 gibi) tek başına bir şey söylemez. Görülmemiş doğrulama kişilerinden üç eşik ölçtük:
    - düşük = **0,22** (farklı kişilerin %90'ı bunun altında)
    - yüksek = **0,62** (aynı kişi çiftlerinin ortancası)
    - kameralar arası eşik = **0,55** (farklı kişilerin %99,5'i bunun altında)
    - `aynı kişi olasılığı = (benzerlik − 0,22) / (0,62 − 0,22)`, 0 ile 1 arasına kırpılır.
- **Yayılım:** Bir kamerada tarife güçlü uyan (gece olmayan) kişi "çapa" olur. Başka kameradaki bir kişi çapaya 0,55'ten fazla benziyorsa skoru yükseltilir.

**Bizim örneğimizde.** Kamera 2'deki hedef ile Kamera 1'deki kişiler arasındaki Re-ID benzerlikleri:

| Kamera 1'deki kişi | Benzerlik |
|---|---|
| Hedef (0075) | 0,390 |
| Diğer kadın (0004) | 0,307 |

Doğru kişi daha benzer çıktı. Ama ikisi de 0,55 eşiğinin altında, yani yayılım devreye girmedi.

**Alıştırma 9.1.** İki satır için "aynı kişi olasılığını" hesapla. Hangisi 0,5'i geçer?

**Alıştırma 9.2.** Benzerlik 0,15 ve 0,80 olsaydı olasılıklar kaç olurdu?

**Alıştırma 9.3.** LDA'yı eğitirken hangi kişileri kullandık, hangilerini asla kullanmadık? Neden?

---

## Ders 10 — Rotayı çıkar

**Benzetme.** Bir polis, tanıkların ifadelerinden kişinin güzergâhını çiziyor ama yalnız güvendiği ifadeleri haritaya koyuyor. Emin olmadığı noktayı boş bırakmak, yanlış bir noktayı çizmekten iyidir.

**Sistemde ne oluyor (`select_route`).**

1. En iyi adayın skoru **0,45**'in altındaysa rota **boş** döner.
2. **Çapa:** gece IR olmayan ve 0,45'i geçen en iyi aday.
3. Her kamera için **en fazla bir** aday seçilir. Aday şu üç yoldan biriyle girer:
    - çapanın kendisi olmak, **ya da**
    - skor ≥ 0,45 **ve** skor ≥ en iyi skorun %70'i, **ya da**
    - çapayla aynı kişi olmak (aynı kişi olasılığı ≥ 0,5) ve minimum skoru (0,30) geçmek.
4. Seçilenler saate göre sıralanır: kameranın başlangıç saati + videodaki saniye. Kamera 1 saat 14:00'te, Kamera 2 14:10'da, Kamera 3 14:20'de başlıyor.

**Bizim örneğimizde (yalnız tarif, bütün adaylar).**

| Kamera | Kişi | Skor | Gece IR? | Başlangıç (sn) |
|---|---|---|---|---|
| 2 | 0075 (hedef) | 0,582 | hayır | 4,67 |
| 2 | 0192 | 0,513 | hayır | 0,40 |
| 1 | 0075 (hedef) | 0,467 | hayır | 3,73 |
| 1 | 0004 | 0,442 | hayır | 0,67 |
| 3 | 0004 | 0,325 | evet | 0,40 |
| 2 | 0366 | 0,302 | hayır | 8,13 |
| 3 | 0075 (hedef) | 0,300 | evet | 4,67 |
| 1 | 0001 | 0,062 | hayır | 6,13 |

Çapa ile Re-ID benzerlikleri: Kamera 1/0004 → 0,307; Kamera 3/0004 → 0,060; Kamera 3/0075 → 0,084.

**Alıştırma 10.1.** Kuralları uygula: çapa kim? %70 sınırı kaç? Her kamerada kim seçilir? Rota saatleriyle nasıl yazılır?

**Alıştırma 10.2.** Kamera 3'teki hedef neden rotada yok? Bu bir hata mı, bilinçli bir tercih mi?

**Alıştırma 10.3.** Kamera 1'deki 0004 (0,442) neden seçilmedi? Üç kuralı tek tek kontrol et.

---

## Ders 11 — Başarıyı ölçmek

**Benzetme.** Bir öğrencinin iyi olup olmadığını, kendi hazırladığı soruları çözmesine bakarak anlayamazsın. Hiç görmediği, cevabını senin bildiğin sorular sorman gerekir.

**Sistemde ne oluyor.**

- **Test seti:** Market-1501'in eğitimde **hiç görülmemiş** 750 kişisi.
- **Rank-1:** Doğru kişi ilk sırada mı? **Rank-5:** İlk 5'te mi?
- **AP (ortalama kesinlik):** Bir sorgu için, her doğru sonucun bulunduğu sıradaki "o ana kadarki doğru oranı" ortalaması. **mAP**, bütün sorguların AP ortalaması. Doğru sonuçların hepsi en üstteyse 1.
- **Çoğunluk tabanı:** Herkese en sık cevabı vermek. Bunun altında kalan yöntem bir şey öğrenmemiştir.
- **Dairesel eğitim tuzağı:** Projenin ilk sürümünde model, sistemin **kendi kuralının** ürettiği etiketlerle eğitilmişti ve %93 doğru görünüyordu. İnsan etiketleriyle ölçünce %33–45 çıktı. O günden sonra her karar insan etiketli test setinde ölçüldü.

**Sonuçlar.** 750 Türkçe tarifle arama: Rank-1 **%78,3**, Rank-5 **%96,4**, mAP **0,651**. Re-ID: Rank-1 **%71,1**, mAP **0,487**.

**Alıştırma 11.1.** Bir sorgu için sistemin sıralaması: [yanlış, doğru, yanlış, doğru, yanlış]. Toplam 2 doğru kişi var.

- a) Rank-1 başarılı mı? Rank-5?
- b) AP kaçtır?

**Alıştırma 11.2.** Rank-5 %96,4 ne demek? 750 tarifin kaçında doğru kişi ilk 5'tedir?

**Alıştırma 11.3.** Eski modelin %93'ü neden güvenilir değildi? Tek cümleyle açıkla.

---

## Büyük tekrar — boşlukları doldur

1. Video saniyede ____ kare örneklenir.
2. Hareket olmayan kareleri ____ adlı arka plan çıkarma yöntemi atar; gölge maskede ____, gerçek hareket ____ değerini alır.
3. Işığın rengini ____ yöntemi düzeltir; kontrastı ____ uzayının ____ kanalına uygulanan CLAHE artırır.
4. Doygunluğun 95. yüzdeliği ____'in altındaysa kare gece IR sayılır.
5. Kişileri ____ bulur, ____ kareler boyunca aynı kimlik numarasını verir. Eşleştirmede örtüşme ____ ile ölçülür, atamayı ____ algoritması yapar.
6. Her kişinin en net ____ kesiti, ____ varyansıyla seçilir; başka kişiyle %____'ten fazla örtüşen kesit seçilmez.
7. Türkçe ayrıştırıcı "beyaz" kelimesini artık "bey" sanmıyor, çünkü kökten sonraki parçanın ____ olması gerekiyor.
8. Kişi vektörü tüm vücut, ____ ve ____ bölgelerinden oluşur ve ____ boyutludur.
9. CLIP ____ tutulur, üstüne her özellik için ____ eğitilir; doğrulama ayrımı ____ bazında yapılır.
10. Koşullar ağırlıklı ____ ortalamayla birleştirilir; gece renk koşulu ____ olarak girer.
11. Re-ID için ____ izdüşümü 1536 boyutu ____ boyuta indirir; Rank-1 %____'ten %____'e çıktı.
12. En iyi aday ____'in altındaysa rota boş döner; gece IR aday ____ olamaz.

---

## Cevap anahtarı


**0.1** 1 İ · 2 A · 3 İ · 4 A · 5 İ · 6 A.

**0.2** Yalnız arama evresi. İndeks (kişi kartları) önbellekte durur; videoya dönmeye gerek yoktur.


**1.1** 10 × 15 = 150 kare. Adım = 15 / 8 ≈ 1,9 → 2; her 2 karede bir alınır → 75 kare işlenir.

**1.2** 1 saat = 3.600 sn × 25 = 90.000 kare; adım 3 → yaklaşık 30.000 kare.


**2.1** 960 / 320 = 3, yükseklik 540 / 3 = 180 → 320 × 180 = 57.600 piksel. %0,25'i = 57.600 × 0,0025 = **144 piksel**.

**2.2** Hayır. 127 gölge demektir; yalnız 255 hareket sayılır. Yoksa bir bulutun gölgesi "insan" sanılırdı.

**2.3** Önce aşındırma küçük gürültü noktalarını tamamen yok eder; sonra genişletme kalan büyük lekeleri eski boyutuna döndürür. Tersi (önce genişletme) gürültüyü büyütür ve kapanma olur: gürültü silinmez.


**3.1** a) (60 + 90 + 150) / 3 = **100**. b) mavi 100/60 ≈ **1,667**; yeşil 100/90 ≈ **1,111**; kırmızı 100/150 ≈ **0,667**. c) mavi 40 × 1,667 ≈ 67; yeşil 70 × 1,111 ≈ 78; kırmızı 200 × 0,667 ≈ 133 → (67, 78, 133). Kırmızı hâlâ en büyük kanal, piksel hâlâ kırmızı; ama sarı ışığın şişirdiği kırmızı-yeşil payı dengelendi.

**3.2** 12 olan kare gece IR'dir (12 < 28).

**3.3** Her kanal ayrı ayrı gerildiği için kanallar arasındaki oran bozulur ve renkler değişir (örneğin kırmızı tişört pembeleşebilir). LAB'da yalnız parlaklık değiştiği için renk korunur.


**4.1** Kesişim: x 120–200 → 80; y 110–300 → 190; alan 80 × 190 = 15.200. A = 100 × 200 = 20.000; B = 100 × 200 = 20.000. Birleşim = 20.000 + 20.000 − 15.200 = 24.800. IoU = 15.200 / 24.800 ≈ **0,61**.

**4.2** a) Açgözlü: en büyük 0,70 (İ1–K1), kalan İ2–K2 = 0,05 → toplam **0,75**. b) Macar: İ1–K2 (0,60) + İ2–K1 (0,65) = **1,25**. c) Macar: her iki iz de iyi örtüşen bir kutuya gidiyor; açgözlü yöntemde İ2 neredeyse hiç örtüşmeyen kutuya (0,05) bağlanıyor, yani kimlik karışıyor.


**5.1** Kutu alanı 20.000; 4.000 / 20.000 = %20 > %15 → evet, kirli; keskinliği 0,01 ile çarpılır.

**5.2** Netlik kenarların sertliğidir; ikinci türev kenarlarda büyük değer verir. Parlaklık ortalaması bulanık ve net görüntüde aynı olabilir.


**6.1** a) saç: kısa · alt renk: mavi · alt tip: pantolon · ayakkabı rengi: beyaz · cinsiyet: erkek. b) şapka: yok · alt renk: gri · alt tip: şort · cinsiyet: kadın. c) üst renk: beyaz · cinsiyet **belirtilmemiş** ("beyaz" artık "bey" sayılmıyor). d) şapka: var, şapka rengi: kırmızı · alt renk: siyah · alt tip: etek · çanta: sırt çantası · cinsiyet: kadın. "Kırmızı" aynı parçadaki en yakın giysiye, şapkaya bağlanır.

**6.2** Virgül "kırmızı"yı ayrı bir parçaya koyar; o parçada giysi kelimesi olmadığı için "kırmızı" ceketin rengi sanılmaz (genel renk olarak kalır), "siyah" ceketin rengi olur.


**7.1** a) kırmızı: 0,8 · 1 + 0,6 · 0 = **0,8**; mavi: 0 + 0,6 = **0,6**; siyah: 0,48 − 0,48 = **0**. b) e^8 ≈ 2981, e^6 ≈ 403, e^0 = 1; toplam ≈ 3385 → kırmızı ≈ **0,881**, mavi ≈ **0,119**, siyah ≈ **0,0003**. c) 100 ile çarpınca farklar çok büyür; kırmızının olasılığı neredeyse 1'e çıkar, dağılım çok sivrileşir.

**7.2** Düz doğruluk 97 / 100 = **%97**. Dengeli: şapkasızlarda %100, şapkalılarda %0 → (100 + 0) / 2 = **%50**. İşe yaramaz: "şapkalı" diye aranan kimse bulunamaz.

**7.3** 3 bölge × 512 = 1536. Alt giyim rengini en iyi **alt bölge** vektörü taşır; yalnız bacakları görür.


**8.1** Aritmetik: (0,90 + 0,02) / 2 = **0,46**. Geometrik: √(0,90 × 0,02) = √0,018 ≈ **0,13**. Geometrik ortalama eler.

**8.2** w · ln p: 1,0 × (−0,227) = −0,227; 1,0 × ln 0,376 = −0,978; 0,8 × ln 0,344 = −0,854; 0,9 × ln 0,703 = −0,317; 0,8 × ln 0,923 = −0,064. Toplam ≈ −2,440. Ağırlık toplamı 4,5. −2,440 / 4,5 ≈ −0,542. e^(−0,542) ≈ **0,582**. Sistemin sonucuyla aynı.

**8.3** Cinsiyet (hedef 0,923, rakip 0,461) ve çanta (0,344 / 0,167). Geometrik ortalamada düşük bir değer çok cezalandırılır; rakibin bu iki düşük değeri renk üstünlüğünü sildi. (Rakip için hesap: 0,513.)

**8.4** a) Silinirse: yalnız 0,9 ve 0,9 kalır → skor **0,90**. b) 0,5 ile: Σ w ln p = 2 × 1,0 × ln 0,5 + 0,9 × ln 0,9 + 0,8 × ln 0,9 = −1,386 − 0,179 = −1,565; ağırlık toplamı 3,7; −1,565 / 3,7 ≈ −0,423 → **0,655**. c) (a)'da 0,90 > 0,60: rengi hiç doğrulanmamış gece adayı öne geçer, haksızlık. (b)'de 0,655 hâlâ yüksek ama "bilinmiyor" cezası aldı; renk doğrulanamadığı için rota kuralı (Ders 10) gece adayını çapa da yapmaz.


**9.1** Hedef: (0,390 − 0,22) / 0,40 ≈ **0,43**. 0004: (0,307 − 0,22) / 0,40 ≈ **0,22**. (Yuvarlanmamış eşiklerle 0,42 ve 0,21 çıkar; fark önemsiz.) İkisi de 0,5'in altında. Doğru kişinin olasılığı daha yüksek ama sistem "aynı kişi" demek için yeterince emin değil.

**9.2** 0,15 → negatif çıkar, 0'a kırpılır → **0**. 0,80 → (0,80 − 0,22) / 0,40 = 1,45 → 1'e kırpılır → **1**.

**9.3** Yalnız eğitim bölümündeki 751 kişiyi kullandık; ayarları (boyut, büzülme) ayrılmış doğrulama kişilerinde seçtik. Test kişilerini asla kullanmadık; yoksa sonuç olduğundan iyi görünürdü (veri sızıntısı).


**10.1** En iyi skor 0,582 ≥ 0,45, rota boş değil. Çapa: Kamera 2 / 0075 (gece değil, 0,582). %70 sınırı = 0,7 × 0,582 ≈ 0,407. Kamera 1: 0075 (0,467 ≥ 0,45 ve ≥ 0,407) seçilir. Kamera 2: çapa. Kamera 3: kimse. Rota: **14:00:03 Kamera 1 (dış alan) → 14:10:04 Kamera 2 (depo)**. (14:00 + 3,73 sn; 14:10 + 4,67 sn.)

**10.2** Kamera 3'te en iyi skor 0,325 < 0,45; çapaya benzerlik 0,084 → aynı kişi olasılığı 0. Hiçbir kural sağlanmıyor. Bilinçli tercih: gece renk görülemediği için güvenilir kanıt yok; yanlış kişiyi rotaya koymaktansa boş bırakılır.

**10.3** Çapa değil. 0,442 < 0,45 olduğu için ikinci kural sağlanmıyor. Çapaya benzerlik 0,307 → olasılık ≈ 0,22 < 0,5, üçüncü kural da sağlanmıyor.


**11.1** a) Rank-1: hayır (ilk sonuç yanlış). Rank-5: evet (ilk 5'te doğru var). b) Doğrular 2. ve 4. sırada: 2. sırada kesinlik 1/2 = 0,5; 4. sırada 2/4 = 0,5. AP = (0,5 + 0,5) / 2 = **0,5**.

**11.2** 750 tarifin %96,4'ünde, yani yaklaşık **723**'ünde doğru kişi ilk 5'te.

**11.3** Model, ölçüldüğü kuralın kendi ürettiği etiketlerle eğitilmişti; kendini kendisiyle karşılaştırıyordu (dairesel eğitim).


**Büyük tekrar.** 1) 8 · 2) MOG2; 127; 255 · 3) Gray World; LAB; L (parlaklık) · 4) 28 · 5) YOLO11; ByteTrack; IoU; Macar · 6) 5; Laplacian; 15 · 7) izinli bir Türkçe ek · 8) üst; alt; 1536 · 9) dondurulmuş; lojistik regresyon (linear probe); kişi (kimlik) · 10) geometrik; 0,5 · 11) LDA; 64; 19,4; 71,1 · 12) 0,45; çapa.
