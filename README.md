# Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi

Çoklu güvenlik kamerası kayıtlarında kayıp kişileri **doğal dil tarifi** (*"uzun saçlı, kısa kollu beyaz tişörtlü, siyah etekli kadın"*) ve/veya **referans fotoğraf** üzerinden arayan, zaman aralıklarını (`başlangıç_sn – bitiş_sn`) ve kameralar arası olası rotayı çıkaran görüntü işleme projesi.

## Sonuçlar (Market-1501, gerçek etiketler — ayrıntı: `docs/PROJE_RAPORU.md`)
| Ölçüm | Sonuç |
|---|---|
| Zengin Türkçe tarifle arama (750 sorgu: renk + alt giyim tipi + kol + saç + şapka + çanta + cinsiyet) | mAP **0.651**, Rank-1 **%78.3**, Rank-5 **%96.4** |
| Kameralar arası Re-ID (bölgesel CLIP + LDA izdüşümü) | Rank-1 **%71.1**, Rank-5 %86.9, mAP 0.487 (ham CLIP: %19.4 / 0.058) |
| Üst / alt renk doğruluğu | %78.0 / %66.1 |
| Alt giyim tipi / saç boyu / cinsiyet (dengeli doğruluk) | %88.6 / %85.4 / %91.5 |
| Şapka / kol boyu (dengeli doğruluk) | %86.5 / %83.9 |
| Uçtan uca demo (3 kamera, bilinen doğru cevap) | kamerada ilk sıra 2/3 (tarif), 3/3 (tarif + foto); rotadaki adımların 2/2'si doğru |

Varsayılan model İngilizce CLIP ViT-B/32. Çok dilli CLIP `CLIP_MODEL=mclip` ile açılır (bölgesel vektör ve LDA bu model için eğitilmedi).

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
4. **Çoklu Kamera Arama ve Değerlendirme (`src/search/`, `src/eval/`)**
   - Öğrenilmiş Re-ID (LDA izdüşümü, kalibre benzerlik), kameralar arası yayılım, kronolojik rota.
   - Market-1501 değerlendirmesi, bilinen doğru cevaplı demo kontrolü ve ablasyon.

## Kurulum ve Çalıştırma
```bash
# 1. Demo kamera videolarını üret (Market-1501 kişilerinden, ground_truth.json ile)
python3 scripts/generate_demo_videos.py

# 2. Birim testlerini çalıştır
python3 -m unittest discover -s tests -v

# 3. CLIP linear probe eğitimi + Market-1501 değerlendirmesi
python3 src/train/train_clip_probe.py
python3 src/eval/market_benchmark.py
python3 src/eval/demo_check.py        # uçtan uca demo, bilinen doğru cevapla

# 4. Web arayüzünü başlat
streamlit run app.py
```
