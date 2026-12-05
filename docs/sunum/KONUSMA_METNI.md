# Sunum Konuşma Metni

> Slaytlar: https://claude.ai/artifact/M5jaKQRGVeqASoYHcujNNG (indirilebilir: PowerPoint / PDF).
> Bu metin slaytların konuşmacı notlarıyla aynıdır. Köşeli parantezli yerleri ([Ad Soyad] gibi) kendi bilgilerinle doldur.

Toplam ≈ 2301 kelime → normal konuşma hızında (dakikada ~130 kelime) yaklaşık **18 dakika**; canlı demo ve sorular hariç.

## 1. Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi
*≈ 45 sn*

Merhaba hocam, merhaba arkadaşlar. Ben [adım]. Bitirme projemde şu soruyu çözdüm: bir tanık "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı bir kadın gördüm" dediğinde, onlarca güvenlik kamerasının kaydında bu kişiyi otomatik olarak bulabilir miyiz? Ve bulduysak kişinin kameralar arasında hangi sırayla dolaştığını, yani rotasını çıkarabilir miyiz?

Alttaki üç görüntü, sistemimin kendi demo videolarında bulduğu gerçek sonuçlar: aynı kadın gündüz bir dış alanda, sarı ışıklı bir depoda ve gece kızılötesi bir koridorda. Turuncu kutuları sistem çizdi.

Sunum yaklaşık on beş dakika sürecek: önce problemi, sonra yöntemi katman katman, sonra ölçtüğüm sonuçları ve sınırlılıkları anlatacağım; en sonda canlı demo yapacağım.

## 2. Bir tanık tarifi, onlarca kamera, saatlerce kayıt
*≈ 48 sn*

Problem şu: Bir kayıp ya da aranan kişi ihbarında elimizde genellikle fotoğraf yoktur, sadece bir tanığın sözlü tarifi vardır. Örneğin "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı bir kadın".

Bu tarifi elle aramak üç nedenle zor. Birincisi hacim: her kamera saatlerce kayıt üretir ve onlarca kamera vardır. İkincisi insan dikkati: uzun süre ekran izleyen biri, kalabalıkta hedefi kolayca kaçırır. Üçüncüsü ve görüntü işleme açısından en ilginci: ışık. Aynı kırmızı tişört gündüz kırmızı, sarı sodyum lambası altında turuncu, gece kızılötesi kamerada ise gri görünür. Yani "kırmızı" kelimesi her kamerada farklı piksel değerlerine karşılık geliyor.

Projemin amacı bu üç sorunu birlikte çözen bir arama sistemi kurmak.

## 3. Sistem ne alır, ne verir?
*≈ 49 sn*

Sistemin sözleşmesi bu slaytta. Girdi olarak üç şey alıyor: Türkçe serbest bir tarif, varsa kişinin bir referans fotoğrafı ve kamera videoları ile her kameranın başlangıç saati.

Çıktı olarak iki şey veriyor. Birincisi sıralı aday listesi: her aday için hangi kamerada, videonun kaçıncı saniyeleri arasında, gerçek saatle ne zaman göründüğü, en net görüntüsü ve en önemlisi neden seçildiği. Sistem "üst giyim kırmızı, yüzde 80" gibi gerekçeler yazıyor; yani kara kutu değil, açıklanabilir.

İkincisi kronolojik rota: kişinin kameralar arasındaki sırası. Burada bilinçli bir tasarım kararı aldım: sistem kimseden emin değilse boş rota döndürüyor. Arama-kurtarma bağlamında yanlış kişiyi göstermek ekibi yanlış yöne gönderir; bu, hiç sonuç vermemekten daha kötüdür.

## 4. İki evre: ağır indeksleme bir kez, hafif arama her sorguda
*≈ 64 sn*

Mimari iki evreden oluşuyor ve bu ayrım performans için kritik.

Birinci evre indeksleme: her video yalnızca bir kez işlenir. Kareler saniyede 8 kare örneklenir; MOG2 hareket kapısı boş kareleri atar; Gray World ve CLAHE ile renkler düzeltilir ve gece kızılötesi kareler tespit edilir; YOLO11 kişileri ve çantaları bulur, ByteTrack her kişiye kareler boyunca sabit bir kimlik numarası verir; her kişinin en net beş görüntüsü Laplacian ile seçilir ve CLIP ile bir vektöre çevrilir.

İkinci evre arama: tarif geldiğinde videoya hiç dönülmez. Tarif ayrıştırılır, saklanan her kişi için öznitelik olasılıkları hesaplanır, geometrik ortalamayla tek bir skora indirilir, kameralar arası Re-ID ile güçlendirilir ve rota çıkarılır. Bu yüzden on dakikalık video dakikalar içinde işlense de her yeni tarif milisaniyeler içinde cevap verir.

Turuncu çerçeveli üç kutu, benim Market-1501 veri setiyle eğittiğim bileşenler; diğerleri klasik görüntü işleme ya da hazır modeller.

## 5. Önce kareyi temizle ve rengi düzelt
*≈ 64 sn*

İlk katman klasik görüntü işleme; derin öğrenmeden önce kareyi hazırlıyoruz.

Soldaki görüntü MOG2 hareket kapısı. MOG2 her pikselin son 120 karedeki rengini birkaç Gauss dağılımının karışımı olarak modelliyor; bu dağılımlara uymayan pikseller ön plan oluyor. Gölgeler ayrı etiketlendiği için atılıyor, morfolojik açma ile gürültü temizleniyor. Karede yeterli hareket yoksa o kare YOLO'ya hiç gönderilmiyor.

Ortadaki ve sağdaki görüntüler aynı kare: solda sarı sodyum ışığı altında ham hali, sağda Gray World ve CLAHE sonrası. Gray World, sahnenin ortalama renginin gri olması gerektiği varsayımıyla her kanalı ölçekliyor; CLAHE ise LAB uzayının yalnız parlaklık kanalında yerel kontrastı artırıyor, böylece renkler bozulmuyor.

Ayrıca iki küçük ama önemli adım var: doygunluk çok düşükse kareyi gece kızılötesi sayıyorum, çünkü orada renk bilgisi yok. Ve Laplacian varyansıyla her kişinin en net beş görüntüsünü saklıyorum; başka biriyle üst üste binen kareleri seçmiyorum ki iki kişinin kıyafeti karışmasın.

## 6. Kişiyi bul, kimlik ver, çantasını sahibine bağla
*≈ 59 sn*

İkinci katman tespit ve takip.

YOLO11 her karede kişileri ve çantaları kutu olarak buluyor. Ama tek tek karelerdeki kutular yetmez; "bu kutu ile bir sonraki karedeki kutu aynı kişi mi?" sorusunu ByteTrack cevaplıyor. ByteTrack, Kalman filtresiyle her kişinin bir sonraki konumunu tahmin ediyor, tahmin ile yeni tespit arasındaki örtüşmeyi IoU ile ölçüyor ve eşleştirmeyi Macar algoritmasıyla yapıyor. Böylece her kişi video boyunca tek bir kimlik numarası taşıyor.

Görüntüde bunun neden önemli olduğu görülüyor: hedef kişinin hemen arkasında başka bir kadın yürüyor. Takip doğru çalışmasa ikisinin görüntüleri karışırdı.

Çanta için iki adım var: çanta kutusunu, kesişim ve merkez uzaklığına bakarak doğru kişiye bağlıyorum. Uzak kameralarda çanta 10-20 piksele düştüğünde YOLO kaçırabiliyor; bu durumda kişinin kesitini büyütüp YOLO'ya ikinci kez veriyorum. Literatürde buna ROI tabanlı, iki aşamalı tespit deniyor.

## 7. Türkçe tarifi yapılandırılmış sorguya çevirmek
*≈ 59 sn*

Üçüncü katman dil tarafı. Görüntü tarafı olasılık üretiyor ama önce tarifin ne istediğini anlamamız gerekiyor.

Ayrıştırıcı önce Türkçe karakterleri sadeleştiriyor, böylece "KIRMIZI", "kırmızı" ve "kirmizi" aynı oluyor. Sonra cümleyi virgül ve "ve" bağlacından parçalara bölüyor; bu sayede bir parçadaki renk, virgülün öbür tarafındaki giysiye yanlışlıkla bağlanmıyor. Her renk aynı parçadaki en yakın giysi kelimesine bağlanıyor; Türkçede sıfat isimden önce geldiği için sonraki kelimeye küçük bir öncelik veriliyor.

Türkçe eklemeli bir dil olduğu için kök bulma önemli. İlk sürümde basit önek eşleme kullanıyordum ve bir hata buldum: "beyaz" kelimesi "bey" ile başladığı için kişiyi erkek sanıyordu; "eteksiz" kelimesini de etek diye okuyordu. Şimdi kökten sonra gelen parçanın gerçekten bir Türkçe ek olması gerekiyor, "-sız, -siz" olumsuzluk eki de eşleşmeyi iptal ediyor.

Değerlendirmede kullandığım 750 tarifin 750'si doğru çözümlendi.

## 8. CLIP + bölgesel vektör: rengin nerede olduğunu bilmek
*≈ 71 sn*

Dördüncü katman derin öğrenme ve projenin kalbi: CLIP.

CLIP, OpenAI'nin 400 milyon görüntü-metin çiftiyle karşıtsal öğrenmeyle eğittiği bir model; görüntüyü ve metni aynı 512 boyutlu uzaya koyuyor. Yani "kırmızı tişörtlü kişi" cümlesinin vektörü, kırmızı tişörtlü birinin fotoğrafının vektörüne yakın düşüyor.

Ama ölçünce bir sorun buldum: CLIP tüm kişiye tek bir vektör verdiği için kırmızının üstte mi altta mı olduğunu karıştırıyor. Alt giyim renginde sıfır-atış doğruluğu yüzde 30'du; herkese "siyah" demek bile yüzde 40 veriyor.

İki çözüm uyguladım. Birincisi bölgesel vektör: her kişi görüntüsünü CLIP'e üç kez veriyorum, tüm vücut, üst bölge ve alt bölge; üçü yan yana 1536 boyutlu bir kişi vektörü oluyor. İkincisi linear probe: CLIP'in parametrelerini hiç değiştirmeden üstüne her öznitelik için bir lojistik regresyon eğittim. Eğitim verisi Market-1501'in insan eliyle etiketlenmiş görüntüleri. Doğrulama ayrımını görüntü bazında değil kimlik bazında yaptım; yoksa aynı kişi hem eğitimde hem testte olur ve model ezberlerdi.

Sonuç: alt giyim rengi yüzde 30'dan yüzde 66'ya çıktı.

## 9. İlk sürüm %93 doğru görünüyordu. Gerçek etiketlerde %33–45’e düştü.
*≈ 57 sn*

Bu slayt projemin dönüm noktası ve en çok şey öğrendiğim an.

Projenin ilk sürümünde kendi küçük sinir ağımı eğitmiştim ve raporda yüzde 93 doğruluk görünüyordu. Ama etiketleri nereden aldığıma baktığımda bir sorun vardı: etiketleri, sistemin kendi HSV renk kuralı üretmişti. Yani model gerçek kıyafet rengini değil, benim kuralımı taklit etmeyi öğrenmişti; kuralla kendini karşılaştırınca da elbette yüksek çıkıyordu. Buna dairesel eğitim deniyor.

Aynı modeli insan eliyle etiketlenmiş Market-1501 verisinde ölçtüğümde doğruluk yüzde 33 ile 45 arasına düştü. Hatta cinsiyet için kullandığım "renk doygunluğu yüksekse kadın" sezgisi, herkese aynı cevabı vermekle aynı başarıyı aldı; yani hiçbir bilgi taşımıyordu.

Buradan çıkardığım ilke şu: her kararı, gerçek etiketli ve sistemin hiç görmediği bir test setinde, aynı protokolle ölçmek. Bundan sonra göstereceğim bütün sayılar bu protokolden geliyor.

## 10. Ağırlıklı geometrik ortalama: yumuşak bir “VE”
*≈ 68 sn*

Beşinci katman karar: tarifteki her kısıt için bir olasılığım var, bunları tek bir skora nasıl indireceğim?

Ağırlıklı geometrik ortalama kullanıyorum. Ağırlıklar, Market'te ölçtüğüm güvenilirliğe göre: referans fotoğraf en yüksek, 1,5; renk 1; daha az güvenilir ölçülenler daha düşük.

Neden aritmetik değil de geometrik? Örnek: tarif "siyah ceket ve kırmızı çanta" diyor. Bir kişide ceket tutuyor, olasılık 0,90; ama çantası yok, 0,02. Aritmetik ortalama 0,46 verir ve bu kişi hâlâ üst sıralarda kalır; eski sistemimin "herkes siyah ceket" sorunu tam buydu. Geometrik ortalama 0,13 verir: tek bir kısıtı tutmayan kişi elenir. Yani tarifin içindeki "ve" bağlacını yumuşak bir mantıksal VE gibi uyguluyor.

Üçüncü kart önemli bir düzeltme: gece kızılötesi kamerada renk görülemiyor. İlk denemede renk terimlerini siliyordum; ama o zaman skor yalnız kolay kısıtlardan hesaplanıyor ve gece adayları yapay olarak yükseliyordu. Ölçünce gece kamerasındaki yanlış kişinin listenin başına çıktığını gördüm. Şimdi renk "bilinmiyor" anlamında nötr 0,5 olarak giriyor.

## 11. CLIP “ne” olduğunu biliyordu; ona “kim” olduğunu öğrettik
*≈ 64 sn*

Sonuçlara geçiyorum. İlki kameralar arası yeniden tanıma, yani Re-ID: Kamera 1'de gördüğüm kişiyi Kamera 2'de bulmak.

Ham CLIP vektörleriyle Market-1501'de Rank-1 yalnızca yüzde 19,4'tü. Nedenini ölçünce gördüm: doğru eşleşmelerin benzerlik medyanı 0,905, yanlış eşleşmelerinki 0,904. CLIP iki farklı insanı da "tişörtlü bir yaya" diye aynı yere koyuyor; ne olduğunu biliyor ama kim olduğunu bilmiyor.

Çözüm olarak Fisher'ın doğrusal ayırtaç analizini, LDA'yı kullandım. LDA, sınıf içi saçılmayı küçültüp sınıflar arası saçılmayı büyüten bir izdüşüm buluyor; burada her kimlik bir sınıf. 751 eğitim kimliğiyle 1536 boyuttan 64 boyuta indim. Boyut ve düzenlileştirme ayarlarını test verisine hiç bakmadan, ayrılmış doğrulama kimliklerinde seçtim.

Sonuç: Rank-1 yüzde 19,4'ten yüzde 71,1'e, mAP 0,058'den 0,487'ye çıktı. Derin bir Re-ID ağı eğitmeden, saniyeler süren tek bir doğrusal adımla. Son olarak benzerliği olasılığa çevirmek için doğrulama çiftlerinden eşikler ölçtüm; böylece "0,4 benzerlik" yerine "aynı kişi olma olasılığı" konuşabiliyorum.

## 12. Dokuz özniteliğin hepsinde CLIP’in ham hâlinden iyi
*≈ 60 sn*

İkinci sonuç öznitelik doğruluğu. Market-1501'in test bölümündeki 3.368 görüntüde, eğitimde hiç görülmemiş kimliklerle ölçtüm.

Her satırda üç sayı var. Birincisi "en sık sınıf" tabanı: herkese en yaygın cevabı verseydik alacağımız başarı; bunun altında kalan bir yöntem hiçbir şey öğrenmemiş demektir. İkincisi CLIP'in hiç eğitilmeden, sadece cümlelerle sınıflandırma yaptığı sıfır-atış sonucu. Üçüncüsü bizim sistemimiz.

Dikkat çekmek istediğim iki satır var. Alt giyim renginde sıfır-atış CLIP yüzde 30'la tabanın bile altında kalıyordu; sistemimiz yüzde 66'ya çıkarıyor. Çanta var mı sorusunda da sıfır-atış yüzde 50, yani yazı tura; sistemimiz yüzde 77.

Yıldızlı satırlar dengeli doğruluk. Şapkalı kişiler verinin sadece yüzde 3'ü; "kimse şapkalı değil" diyen bir model yüzde 97 doğru görünür ama arama için tamamen işe yaramaz. O yüzden nadir sınıflarda her sınıfın isabetinin ortalamasını raporluyorum ve model seçimini de buna göre yaptım.

## 13. 750 Türkçe tarif, 750 kimlik: doğru kişi neredeyse hep ilk beşte
*≈ 66 sn*

Üçüncü sonuç, sistemin asıl işi: Türkçe tarifle kişi aramak.

Market'in test kimliklerinin her biri için, gerçek insan etiketlerinden rastgele iki ila dört özellik seçip otomatik Türkçe tarif ürettim; toplam 750 tarif, 750 kimlik arasında aranıyor. Tarifteki bütün özellikleri taşıyan herkes doğru cevap sayılıyor.

Sonuç: doğru kişi yüzde 78 oranında ilk sırada, yüzde 96 oranında ilk beşte; 750 tariften 723'ünde. Pratikte bu şu demek: operatöre beş aday gösterdiğimizde aradığı kişi neredeyse her zaman içinde.

Sağ alttaki karşılaştırma önemli bir tasarım kararını açıklıyor. Bir alternatif, tarifin tamamını CLIP ile tek bir vektöre çevirip görüntülerle karşılaştırmaktı. Onu da ölçtüm: Rank-1 yüzde 11,7'de kaldı; Türkçeyi daha iyi anlayan çok dilli CLIP ile bile yüzde 33,3. Çünkü cümle tek vektöre sıkışınca "üstü beyaz, altı siyah" ile "üstü siyah, altı beyaz" neredeyse aynı vektör oluyor; rol bilgisi kayboluyor. Tarifi ayrıştırıp her özelliği ayrı puanlamak, yüzde 78 ile açık ara önde.

## 14. Doğru cevabı bilinen üç kamerada tam sistem
*≈ 70 sn*

Market-1501 tek tek kişi fotoğraflarından oluşuyor; tam sistemi, yani video, takip ve rotayı da test etmem gerekiyordu. Bunun için doğru cevabı bilinen bir demo kurdum: Market-1501'deki gerçek kişileri GrabCut ile arka plandan ayırıp gerçek güvenlik kamerası videolarının arka planı üzerinde yürüttüm. Üç kamera var: gündüz dış alan, sarı ışıklı depo ve gece kızılötesi koridor. Kimin hangi saniyelerde göründüğü bir dosyada kayıtlı ve bir betik sistemin cevabını otomatik puanlıyor.

Sonuçlar: Gündüz ve sarı ışık kameralarında hedef her iki modda da birinci sırada. Gece kamerasında yalnız tarifle dikkat dağıtıcı kişi hedefin hemen önündeydi, çünkü renk görülemiyor ve iki kişi tarifin geri kalanında birbirine çok benziyor. Referans fotoğrafı ekleyince hedef birinci sıraya çıkıyor; ama fark 0,37'ye 0,36, çok küçük.

Bu yüzden sistem gece adımını rotaya eklemiyor ve rota "14:00:03 Dış alan, 14:10:04 Depo" olarak çıkıyor. Rotadaki iki adımın ikisi de doğru kişi. Eksik bir adım, yanlış bir adımdan daha az zararlı; bu bilinçli bir tercih.

## 15. Her bileşeni tek tek açıp kapatarak ölçtük
*≈ 67 sn*

Ablasyon, sistemdeki bir parçayı kapatıp sonuca etkisini ölçmek demek. Her bileşen için bunu yaptım ve sonuçları süslemeden yazdım.

Büyük kazançlar öğrenilen bileşenlerden geldi: gerçek etiketle eğitilen probe alt giyim rengini yüzde 30'dan 66'ya, LDA Re-ID'yi yüzde 19'dan 71'e çıkardı; bölgesel vektör arama başarısını artırdı. İki satır da gerçek hata düzeltmesi: gece kamerasındaki skor şişmesi ve "beyaz" kelimesini "bey" okuyan ayrıştırıcı.

Son iki satır dürüstlük gerektiriyor. MOG2 hareket kapısı bu demoda karelerin sadece yüzde 2,2'sini eledi ve hız kazandırmadı; çünkü demo videoları on saniyelik ve her karede yürüyen biri var. Kapı, saatlerce boş sokak çeken gerçek kayıtlar için tasarlandı ama ben öyle bir kayıtla ölçmedim. Eski raporda karelerin yüzde 30'unun elendiği ve sürenin neredeyse yarıya indiği yazıyordu; yeniden ölçünce bunun büyük olasılıkla modellerin ilk yüklenme süresinden kaynaklanan bir ölçüm hatası olduğunu gördüm. Gray World da bu demoda hedefin sırasını değiştirmedi. Bunları gizlemek yerine raporda açıkça yazdım.

## 16. Nerede zayıfız, sırada ne var?
*≈ 58 sn*

Sistemin sınırlarını da açıkça söylemek istiyorum.

Birincisi Re-ID: yüzde 71 iyi bir sıçrama ama bu veri setinde uçtan uca eğitilmiş derin Re-ID ağları yüzde 90'ın üzerine çıkıyor. Benimki dondurulmuş CLIP'in üstünde tek bir doğrusal katman. İkincisi gece: kızılötesinde renk bilgisi yok ve gece görüntüsüyle renkli görüntü arasında kimlik eşleştirme güvenilir değil; bu yüzden sistem gece adımlarını rotaya temkinli ekliyor. Üçüncüsü alt giyim rengi hâlâ en zayıf öznitelik. Dördüncüsü demo küçük ve değerlendirme tarifleri gerçek tanıklardan değil, etiketlerden şablonla üretildi.

Gelecek çalışma olarak dört adım öneriyorum: OSNet gibi gerçek bir Re-ID ağını Market'te ince ayarlamak; MARS gibi kimlik etiketli bir video verisiyle tüm sistemi ölçmek; kameraların haritasını kullanıp iki kamera arasındaki yürüme süresini rota için kısıt yapmak; ve gerçek insanların yazdığı tariflerle bir kullanıcı çalışması yapmak.

## 17. Şimdi sistemi birlikte çalıştıralım
*≈ 51 sn*

Şimdi sistemi canlı göstermek istiyorum. [Burada arayüze geçin.]

Arayüzü "streamlit run app.py" ile açıyorum. Veri kaynağı olarak "Demo Kameraları Kullan" seçeneğini seçiyorum. Tarif kutusuna "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı kadın" yazıp aramayı başlatıyorum. İlk aramada videolar indeksleniyor, bu birkaç saniye sürüyor; ikinci aramada indeks önbellekte olduğu için sonuç anında geliyor.

"Eşleşme Sonuçları" sekmesinde her adayın kesitini, zaman aralığını, saatini ve "üst giyim kırmızı yüzde 80" gibi nedenlerini gösteriyorum. "Olası Hareket Rotası" sekmesinde kronolojik adımları gösteriyorum. Sonra referans fotoğrafı ekleyip gece kamerasında hedefin birinci sıraya çıktığını gösteriyorum.

Sağdaki üç kesit, sistemin üç kamerada bulduğu hedef: gündüz, sarı ışık ve gece. Canlı demo herhangi bir nedenle çalışmazsa önceden aldığım ekran kaydını oynatacağım.

## 18. Teşekkürler. Sorularınız?
*≈ 44 sn*

Özetle: Türkçe bir tarif ve isteğe bağlı bir fotoğrafla, birden fazla kamerada kişiyi bulan ve rotasını çıkaran bir sistem kurdum. Klasik görüntü işlemeyi, derin öğrenmeyi ve kendi eğittiğim Re-ID izdüşümünü birleştirdim.

Üç sayı akılda kalsın: Türkçe tarifle aramada doğru kişi yüzde 96 oranında ilk beşte; kameralar arası Re-ID yüzde 19'dan yüzde 71'e çıktı; demo rotasındaki her adım doğru kişi.

Ama benim için projenin en değerli kısmı, her kararı gerçek etiketli bir test setinde ölçmeyi öğrenmek oldu: yüzde 93'lük sahte bir sonuçtan, ölçülmüş ve sınırları bilinen bir sisteme geçtim.

Dinlediğiniz için teşekkür ederim; sorularınızı almak isterim.
