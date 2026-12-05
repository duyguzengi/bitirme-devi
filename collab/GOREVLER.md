# Görev Panosu

Durumlar: `BEKLIYOR` · `YAPILIYOR (ajan, tarih)` · `INCELEMEDE` · `BITTI`
Kurallar: `collab/PROTOKOL.md` · Dosya sahipliği: `collab/DOSYA_SAHIPLIGI.md`

Hedef: Bitirme projesini teslim/sunuma hazır hale getirmek — çalışan demo, güncel ve tutarlı rapor,
sunum, dürüst ve ölçülmüş sonuçlar.

## Claude

| ID | Görev | Dosyalar | Durum |
|---|---|---|---|
| C1 | Rota filtresi (`route_min_score`, `route_rel_to_best`) için birim testi | `tests/`, `src/search/video_searcher.py` | BITTI |
| C2 | Kameralar arası Re-ID iyileştirme (İSTİŞARE-1 sonucuna göre), Market-1501'de yeniden ölç | `src/matching/`, `src/train/`, `src/eval/` | BITTI (b14cbc14e) |
| C3 | `docs/PROJE_RAPORU.md` baştan yazımı: eski dairesel %93 tablolarını çıkar, güncel Market sonuçları, sınırlamalar, gelecek çalışma | `docs/PROJE_RAPORU.md` | BITTI |
| C4 | A3'ün tutarlılık raporundaki hataları düzelt | `README.md`, `docs/*` (claude'a ait olanlar) | BITTI (A3 ile birleştirildi) |

## Eski Antigravity görevleri → artık Claude'da

> **2026-12-05: Antigravity iptal edildi (Duygu'nun kararı).** A1 Antigravity tarafından bitirildi; A2–A5 Claude oturumlarına devredildi.
> Bu protokol artık Claude oturumları arasında kullanılır (bkz. `collab/PROTOKOL.md`).

| ID | Görev | Dosyalar | Durum |
|---|---|---|---|
| A1 | **Disk raporu:** 1 GB üstü / gereksiz dosyaları listele (ör. kökteki `yolo11s.pt` ile `weights/yolo11s.pt` kopyası, `output/cache/`, `__pycache__`, `.pytest_cache`). **Silme**, sadece listele + tahmini kazanç → MESAJLAR.md | `collab/DISK_RAPORU.md` | BITTI (antigravity) — silme kararı bekliyor |
| A2 | **Demo ekran görüntüleri:** `streamlit run app.py` → Demo Kameraları modunda 2 farklı Türkçe tarifle arama yap; sonuç listesi, rota ve zaman çizelgesi ekranlarını kaydet. Hata/yavaşlık görürsen not al | `docs/gorseller/` | BEKLIYOR (claude) |
| A3 | **Tutarlılık denetimi:** README ve `docs/*.md` içindeki tüm sayıları `output/market_benchmark_*.json`, `output/ablation_report.json` ile karşılaştır; çelişen her sayıyı dosya:satır ile tabloya yaz. C2 commit edildikten sonra, yeni sayılarla; C4 ile birleştirilebilir | `collab/TUTARLILIK_RAPORU.md` | BITTI (claude; ayrı rapor yerine doğrudan düzeltildi, bkz. MESAJLAR) |
| A4 | **Sunum taslağı** (A2 ve C3 sonrası): 12–15 slayt — problem, mimari diyagram, yöntemler, sonuç tabloları, demo görselleri, sınırlamalar. `docs/sunum/` altına (.pptx veya Markdown+PDF) | `docs/sunum/`, `docs/SUNUM_OZETI.md` | INCELEMEDE (claude/oturum 'Görüntü işleme bitirme projesi', 2026-12-05): 18 slaytlık sunum https://claude.ai/artifact/M5jaKQRGVeqASoYHcujNNG (PPTX/PDF indirilebilir); konuşma metni `docs/sunum/KONUSMA_METNI.md` |
| A5 | **Jüri soruları:** Jürinin sorabileceği 20 zor soru + kısa cevap taslağı (dürüst; zayıf yerleri saklamadan). Claude inceleyecek | `docs/JURI_SORULARI.md` | BEKLIYOR (claude) |

## İstişare (karşılıklı inceleme)

| ID | Konu | Durum |
|---|---|---|
| İSTİŞARE-1 | Re-ID iyileştirme yöntemi seçimi (bkz. MESAJLAR.md) | KAPANDI — (b) seçildi, C2'de uygulanıyor |
| İ-2 | C1–C3 incelemesi (diğer Claude oturumu) | BEKLIYOR |
| İ-3 | A3–A5 içerik incelemesi (görevi yapmayan Claude oturumu) | BEKLIYOR |

## Arşiv
- `docs/ANTIGRAVITY_GOREVLERI.md` — Görev 1, 2, 4 BITTI; Görev 3 (PETA) disk yetersizliğinden atlandı.
