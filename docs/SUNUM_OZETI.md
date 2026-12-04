# Sunum Taslağı — Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi

## Slayt 1: Başlık ve Ekip
* **Proje Adı:** Çoklu Kamera Kayıtlarında Öznitelik ve Re-ID Tabanlı Kayıp Kişi Arama Sistemi
* **Alan:** Görüntü İşleme, Bilgisayarlı Görü, Çoklu Nesne Takibi (MOT)

## Slayt 2: Problem Tanımı
* Kayıp kişi vakalarında onlarca kameradan gelen saatlerce video kaydının insan gözüyle izlenmesi **zaman kaybına** ve **dikkat yorgunluğuna** yol açar.
* Ham güvenlik kamerası kayıtları metin veya görünüm tarifiyle aranamaz.
* **Hedef:** *"Kırmızı sırt çantalı, siyah ceketli kadın"* gibi bir tarif veya fotoğrafla tüm kameraları tarayıp **kamera adı, saniye aralığı ve hareket rotasını** saniyeler içinde sunmak.

## Slayt 3: Sistem Mimarisi (4 Katmanlı Boru Hattı)
1. **Klasik Görüntü İşleme Ön Katmanı:** `MOG2` Hareket Kapısı + `Gray World White Balance` + `CIELAB CLAHE` + Gece IR Tespiti + Laplacian Netlik Seçimi.
2. **Tespit ve Takip:** `YOLOv11s` + `ByteTrack` ile tekil `Track ID` takibi + kişi-çanta mekânsal sahiplik eşleştirmesi.
3. **Çoklu Öznitelik & Re-ID:** `HSV/CIELAB` bölge analizi + `MergedAttributeCNN` (6 başlık) + `OpenCLIP (ViT-B-32)` + `Top-5` kare birleştirme + kameralar arası Re-ID.
4. **Operatör Arayüzü:** Streamlit üzerinde skor sıralamalı aday kartları, video zaman atlama ve kronolojik rota çizelgesi.

## Slayt 4: Klasik Görüntü İşleme Katkımız & Ablasyon Deneyleri
* **MOG2 Hareket Kapısı:** Örneklenen karelerin `%29.82`'sini boş kare olarak eledi; tarama süresini `6.663 sn` → `3.945 sn` seviyesine indirdi.
* **Renk Sabitliği (`Gray World + CLAHE`):** Sarı sokak lambası altında bozulan renkleri düzelterek eşleşme skorunu `0.420` → `0.443` değerine yükseltti.

## Slayt 5: Veri Setleri ve Model Eğitimi
* **11 Gerçek Sokak/Kalabalık Videosu (`MPS`):** `804` örnek, `25` epoch → Üst `%92.55`, Alt `%96.89`, Çanta `%98.76`.
* **Birleşik Multi-Domain (`PA-100K` + `Mall AVM` 2.000 Kare, `Tesla T4 GPU`):** `6.210` örnek (`4.968` train / `1.242` val), `20` epoch → Yaş **`%95.83`**, Cinsiyet **`%70.67`**, Üst **`%86.96`**, Alt **`%84.46`**, Çanta Rengi **`%100.0`**.
* **AllenAI Charades (`6` video):** `7` eşleşme ile kapalı mekân doğrulaması.

## Slayt 6: Canlı Demo & Sonuç
* Streamlit arayüzünde (`streamlit run app.py`) canlı sorgu, ham vs. iyileştirilmiş kare karşılaştırması ve çoklu kamera hareket rotası gösterimi.
