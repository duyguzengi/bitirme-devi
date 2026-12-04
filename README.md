# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi

Çoklu güvenlik kamerası kayıtlarında kayıp kişileri **doğal dil tarifi** (*"uzun saçlı, kısa kollu beyaz tişörtlü, siyah etekli kadın"*) ve/veya **referans fotoğraf** üzerinden arayan, zaman aralıklarını (`başlangıç_sn – bitiş_sn`) ve kameralar arası olası rotayı çıkaran görüntü işleme projesi.

## Sonuçlar (Market-1501, gerçek etiketler — ayrıntı: `docs/OGRENME_REHBERI.md`)
| Ölçüm | Sonuç |
|---|---|
| Zengin Türkçe tarifle arama (750 sorgu: renk + alt giyim tipi + kol + saç + şapka + çanta + cinsiyet) | mAP **0.599**, Rank-1 **%76.9**, Rank-5 **%91.3** |
| Üst / alt renk doğruluğu (probe + HSV) | %76.9 / %61.7 |
| Alt giyim tipi / saç boyu / cinsiyet | %85.3 / %85.2 / %90.6 |
| Şapka / kol boyu (dengeli doğruluk) | %86.5 / %83.9 |
| Kameralar arası Re-ID Rank-1 (CLIP) | %19.4 |

Varsayılan model İngilizce CLIP ViT-B/32. Çok dilli CLIP (Türkçe tam cümle eşleştirme) `CLIP_MODEL=mclip` ile açılır; karşılaştırma `docs/PROJE_ANLATIMI.md` Aşama 18'de.

## Mimari Katmanlar
1. **Klasik Görüntü İşleme Ön Katmanı (`src/preprocessing/`)**
   - `MotionGate`: MOG2 arka plan çıkarımı + morfolojik filtreleme ile boş kareleri atlar.
   - `ColorConstancy`: Gray World White Balance + CIELAB CLAHE ile sarı sokak lambası ve gölge etkisini azaltır.
   - `NightIRDetector`: HSV doygunluk yüzdeliği ile gece IR (siyah-beyaz) kayıtları otomatik algılar.
   - `SharpnessScorer`: Laplacian varyansı ile her takip kimliği (Track ID) için en net kareyi seçer.
2. **Tespit, İlişkilendirme ve Takip (`src/tracking/`)**
   - YOLO11s + ByteTrack ile kişilere tekil `Track ID` atar; çanta/sırt çantası/valiz kutularını mekânsal yakınlık ve kesişimle sahibine bağlar.
3. **Çoklu Öznitelik ve Re-ID Eşleştirme (`src/matching/`)**
   - Türkçe/İngilizce doğal dil sorgu ayrıştırıcısı (`query_parser.py`): renkler, alt giyim tipi, kol boyu, saç, şapka, ayakkabı, çanta, cinsiyet.
   - CLIP öznitelik başlıkları + Market-1501 ile eğitilmiş linear probe'lar (`clip_attributes.py`).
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
