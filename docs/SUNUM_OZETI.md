# Sunum Taslağı — Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi Sistemi

> Sayıların kaynağı: `docs/PROJE_RAPORU.md` (→ `output/market_benchmark_clip_en.json`, `output/demo_check.json`,
> `output/ablation_report.json`). Ayrıntılı slayt dosyası (A4) bu taslaktan üretilecek.

## Slayt 1: Başlık
* **Kayıp Kişi Çoklu Kamera Video Arama ve Rota Analizi** — Türkçe tarif ve/veya fotoğrafla
* Alan: Görüntü işleme, bilgisayarlı görü, çoklu nesne takibi, kişi yeniden tanıma (Re-ID)

## Slayt 2: Problem
* Onlarca kameradan saatlerce kaydı insan gözüyle izlemek yavaş ve dikkat yorgunluğu nedeniyle hataya açık.
* Tanık kişiyi sözle tarif eder: *"kırmızı tişörtlü, siyah pantolonlu, sırt çantalı kadın"*.
* **Hedef:** Tüm kameraları tarayıp kişinin **hangi kamerada, hangi saatte** görüldüğünü ve **rotasını** sunmak.

## Slayt 3: Mimari
1. **Klasik ön işleme:** MOG2 hareket kapısı, Gray World + CLAHE, gece IR tespiti, Laplacian netlik seçimi
2. **Tespit ve takip:** YOLO11s + ByteTrack, kişi–çanta sahiplik eşleştirmesi
3. **Öznitelik:** Türkçe ayrıştırıcı → bölgesel CLIP (tüm vücut + üst + alt, 1536 boyut) → gerçek etiketle eğitilmiş 9 linear probe + HSV füzyonu → ağırlıklı geometrik ortalama
4. **Re-ID ve rota:** LDA izdüşümüyle öğrenilmiş Re-ID, kalibre benzerlik, doğrulanmış çapadan kronolojik rota
5. **Arayüz:** Streamlit — aday kartları, video atlama, rota çizelgesi

## Slayt 4: Dürüst değerlendirme — ilk sürümde ne yanlıştı?
* İlk öznitelik ağı kendi HSV kuralımızın ürettiği etiketlerle eğitildi → raporlanan %93 **dairesel**.
* Gerçek etiketlerde (Market-1501): üst renk %33, çanta %40 — "hep çanta yok" demekten (%60) bile kötü.
* Çözüm: CLIP'i dondurup **gerçek etiketlerle** linear probe; her kararı aynı protokolle ölçmek.

## Slayt 5: Sonuç — Türkçe tarifle arama (Market-1501, 750 sorgu × 750 kimlik)
* **mAP 0.651 · Rank-1 %78.3 · Rank-5 %96.4** — ayrıştırıcı 750/750 doğru
* Öznitelikler: üst renk %78.0, alt renk %66.1, cinsiyet %91.6, alt giyim tipi %88.6 (dengeli)
* Yalnız tam cümle eşleştirme Rank-1 %11.7 → yapılandırılmış öznitelik puanlaması belirgin üstün

## Slayt 6: Sonuç — Kameralar arası Re-ID
* Ham CLIP: Rank-1 %19.4 (doğru ve yanlış eşleşme benzerlikleri neredeyse aynı: 0.905 / 0.904)
* Bölgesel CLIP + **LDA izdüşümü**: **Rank-1 %71.1, Rank-5 %86.9, mAP 0.487** (3.7 kat Rank-1)
* Derin Re-ID ağları %90+ → gelecek çalışma

## Slayt 7: Uçtan uca demo (doğru cevabı bilinen 3 kamera)
* Gündüz dış alan · sarı ışıklı depo · gece IR koridor
* Kamerada ilk sıra: tarifle 2/3, tarif + fotoğrafla **3/3**; rotadaki adımların **2/2'si doğru kişi**
* IR'de renk doğrulanamadığı için hedef rotaya eklenmiyor → bilinçli **güvenli hata**

## Slayt 8: Ablasyon — ne işe yaradı, ne yaramadı
* MOG2: demoda kişiler sürekli yürüdüğü için yalnız %2.2 kare elendi, hız kazancı ölçülemedi
  (yararı boş sahne oranına bağlı; uzun, boş kayıtta ölçülmedi)
* Gray World + CLAHE: demoda hedefin sırası değişmedi; ölçülebilir katkı yok
* Asıl kazanç öğrenilmiş bileşenlerden: probe (alt renk %30 → %66), LDA (Re-ID %19 → %71)

## Slayt 9: Sınırlılıklar ve gelecek çalışma
* Re-ID derin ağların gerisinde; alt renk en zayıf öznitelik; demo küçük (3 kamera, 8 iz)
* Şablonla üretilmiş tarifler — gerçek tanık tarifleriyle kullanıcı çalışması yapılmadı
* Gelecek: OSNet ince ayarı, kimlik etiketli video veri seti (MARS), IR için rota kuralı, kamera haritasıyla rota kısıtı

## Slayt 10: Canlı demo
* `streamlit run app.py` → Demo kameraları → tarif + (isteğe bağlı) fotoğraf → aday kartları ve rota
