# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi — Teknik Rapor

## 1. Çözülen Problem
Kayıp kişi vakalarında farklı güvenlik kameralarından gelen saatlerce süren kayıtların insan gözüyle tek tek izlenmesi büyük zaman kaybına ve dikkat yorgunluğuna yol açmaktadır. Bu proje, ham video arşivlerini otomatik indeksleyerek kullanıcının girdiği **doğal dil tarifine** (ör. *"kırmızı sırt çantalı, siyah ceketli kişi"*) veya **referans fotoğrafa** uyan kişilerin hangi kamerada, hangi zaman aralığında (`başlangıç_sn – bitiş_sn`) görüldüğünü güven skoruna göre sıralayan bir **Çoklu Kamera Video Arama ve Rota Analizi** sistemi sunar.

---

## 2. Sistem Mimarisi ve Görüntü İşleme Yöntemleri

### A. Klasik Görüntü İşleme Ön Katmanı (`src/preprocessing/`)
1. **MOG2 Hareket Kapısı (`motion_gate.py`):** `cv2.createBackgroundSubtractorMOG2` ve morfolojik açma/genişletme (`Opening`, `Dilate`) ile sahnede hareket olmayan boş kareleri tespit aşamasına sokmadan atlar.
2. **Renk Sabitliği ve Aydınlatma Düzeltme (`color_constancy.py`):** Sarı sokak lambası ve gölge kaynaklı renk sapmalarını azaltmak için **Gray World White Balance** ve parlaklık kontrastı için **CIELAB CLAHE** uygular.
3. **Gece IR Modu Algılama (`is_night_ir_frame`):** HSV doygunluk kanalının 95. yüzdeliğine bakarak siyah-beyaz gece görüşü kayıtlarını otomatik algılar ve renk eşleştirme ağırlığını esnetir.
4. **Net Kare Seçimi (`compute_sharpness`):** Her takip kimliği (`Track ID`) için Laplacian varyansı en yüksek olan en net kareyi seçer.

### B. Tespit, İlişkilendirme ve Takip (`src/tracking/person_tracker.py`)
* **YOLOv11s + ByteTrack:** `person` ve taşınan çanta sınıflarını (`backpack`, `handbag`, `suitcase`) tespit edip her kişiye video boyunca tekil bir `Track ID` atar.
* **Mekânsal Sahiplik İlişkilendirmesi (`associate_bags_to_persons`):** Çanta kutusunun kişi kutusuyla kesişim oranı ve normalize merkez mesafesini kullanarak sahipsiz çantaların yanlış kişiye bağlanmasını engeller.

### C. Çoklu Öznitelik, Re-ID ve Arama (`src/matching/`, `src/search/`)
* **Türkçe/İngilizce Doğal Dil Ayrıştırıcı (`query_parser.py`):** Serbest metin tariflerini (`bag_type`, `bag_color`, `upper_color`, `lower_color`) yapısal hedeflere dönüştürür.
* **HSV + CIELAB Bölge Renk Analizi (`color_analyzer.py`):** Kişi kesitini üst giyim, alt giyim ve sırt/omuz çanta bölgesine ayırır; 3×3 ızgara tabanlı bölgesel renk tespiti (`score_localized_patch_color`) ile kısmi/küçük çantaları da yakalar.
* **Eğitilmiş Öznitelik Ağı (`attr_classifier.py`):** Çok başlıklı `PedestrianAttributeCNN` modeli üst renk, alt renk, çanta varlığı ve çanta rengi tahminlerini üretir.
* **Kameralar Arası Re-ID (`reid_embedder.py`, `video_searcher.py`):** Çoklu şerit HSV/gradyan + CNN öznitelik vektörleriyle referans fotoğraf veya en güçlü eşleşme üzerinden diğer kameralarda çantasız geçişleri de yakalar.

---

## 3. Deneysel Sonuçlar ve Eğitim Metrikleri

> **GÜNCELLEME:** Aşağıdaki (A) tablosundaki doğruluklar, etiketleri sistemin kendi HSV kuralından
> üretilmiş (dairesel) bir değerlendirmeye aittir ve gerçek başarımı yansıtmaz. Gerçek etiketli
> Market-1501 değerlendirmesinde bu model üst renkte %33.4, çanta varlığında %40.1 doğruluk
> almıştır. Sistem artık CLIP + gerçek etiketle eğitilmiş linear probe + HSV füzyonu kullanır.
> Güncel ve geçerli sonuçlar: `docs/OGRENME_REHBERI.md` Bölüm 5 ve `output/market_benchmark.json`.

### A. Eğitim Performansı (`PedestrianAttributeCNN`)
| Ortam / Veri Seti | Donanım | Örnek Sayısı (Eğitim / Doğrulama) | Epoch | En İyi Ort. Doğrulama Başarımı |
| :--- | :---: | :---: | :---: | :---: |
| **11 Sokak & Kalabalık Videosu** (`data/street_cameras/`) | Apple MPS | 879 (`704 / 175`) | 25 | **%93.71** |
| **Mall Crowd Dataset (AVM, 2.000 kare)** (Google Colab) | Tesla T4 GPU | 240 (`192 / 48`) | 30 | **%92.19** |
| **Birleşik Multi-Domain (`PA-100K` + `Mall AVM`, 6 Başlık)** | Tesla T4 GPU | 6.210 (`4.968 / 1.242`) | 20 | **%95.83 yaş / %70.67 cinsiyet / %86.96 üst / %84.46 alt / %100 çanta rengi** |

### B. Ablasyon Deneyleri (`src/eval/ablation_benchmark.py`)
* **MOG2 Hareket Kapısı Etkisi:** `114` örneklenen karenin `34` tanesi (`%29.82`) boş kare olarak elenmiş; toplam işleme süresi `6.663 sn` → `3.945 sn` seviyesine inmiştir.
* **Sarı Işık Altında Renk Sabitliği (`Camera_02`):** Ön işleme kapalıyken `0.420` olan en yüksek eşleşme skoru, Gray World + CLAHE açıldığında `0.443` değerine yükselmiştir.

### C. Gerçek Veri Setleri Üzerindeki Arama Çıktıları
* **11 Sokak Kamerası (`"çanta, siyah ceket"`):** `64` aday eşleşme ([street_11_search_report.json](file:///Users/pc/Desktop/bitirmeödevi2/output/street_11_search_report.json)).
* **Mall AVM Koridorları (`"kırmızı çantalı, siyah ceketli kişi"`):** `34` aday eşleşme (en yüksek skor: `Mall_AVM_Koridor_01 Track #5137`, `%52.7`).
* **AllenAI Charades (`6` video, `"çanta, siyah ceket"`):** `7` aday eşleşme ([charades_search_report.json](file:///Users/pc/Desktop/bitirmeödevi2/output/charades_search_report.json)).
