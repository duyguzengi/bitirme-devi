# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi

Çoklu güvenlik kamerası kayıtlarında kayıp kişileri **doğal dil tarifi** (*"kırmızı sırt çantalı, siyah ceketli kişi"*) ve/veya **referans fotoğraf** üzerinden arayan, zaman aralıklarını (`başlangıç_sn – bitiş_sn`) ve kameralar arası olası rotayı çıkaran görüntü işleme projesi.

## Sonuçlar (Market-1501, gerçek etiketler — ayrıntı: `docs/OGRENME_REHBERI.md`)
| | Eski sistem | Son sistem |
|---|---|---|
| Türkçe tarifle arama mAP | 0.336 | **0.544** |
| Üst / alt renk doğruluğu | %59.2 / %49.2 | **%78.3 / %65.8** |
| Çanta var mı / cinsiyet | %40.1 / %55.3 | **%76.0 / %91.1** |

## Mimari Katmanlar
1. **Klasik Görüntü İşleme Ön Katmanı (`src/preprocessing/`)**
   - `MotionGate`: MOG2 arka plan çıkarımı + morfolojik filtreleme ile boş kareleri atlar.
   - `ColorConstancy`: Gray World White Balance + CIELAB CLAHE ile sarı sokak lambası ve gölge etkisini azaltır.
   - `NightIRDetector`: HSV doygunluk yüzdeliği ile gece IR (siyah-beyaz) kayıtları otomatik algılar.
   - `SharpnessScorer`: Laplacian varyansı ile her takip kimliği (Track ID) için en net kareyi seçer.
2. **Tespit, İlişkilendirme ve Takip (`src/tracking/`)**
   - YOLOv11n + ByteTrack ile kişilere tekil `Track ID` atar; çanta/sırt çantası/valiz kutularını mekânsal yakınlık ve kesişimle sahibine bağlar.
3. **Çoklu Öznitelik ve Re-ID Eşleştirme (`src/matching/`)**
   - Türkçe/İngilizce doğal dil sorgu ayrıştırıcısı (`query_parser.py`).
   - HSV + CIELAB bölge renk analizi (`color_analyzer.py`).
   - Çoklu şerit HSV/gradyan + CNN destekli görsel Re-ID (`reid_embedder.py`).
4. **Çoklu Kamera Arama ve Ablasyon (`src/search/`, `src/eval/`)**
   - Kameralar arası Re-ID yayılımı, kronolojik hareket rotası ve ablasyon deneyleri.

## Kurulum ve Çalıştırma
```bash
# 1. Demo kamera videolarını üret
python3 scripts/generate_demo_videos.py

# 2. Birim testlerini çalıştır
python3 -m unittest discover -s tests -v

# 3. CLIP linear probe eğitimi + Market-1501 değerlendirmesi
python3 src/train/train_clip_probe.py
python3 src/eval/market_benchmark.py

# 4. Web arayüzünü başlat
streamlit run app.py
```
