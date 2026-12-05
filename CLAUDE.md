# Proje: Kayıp Kişi Çoklu Kamera Video Arama (bitirme projesi)

## Ortak çalışma (paralel Claude oturumları)
Antigravity iptal edildi (2026-12-05). Paralel Claude oturumları `collab/` klasörü üzerinden haberleşir.
- Oturum başında: `collab/PROTOKOL.md` kurallarına uy, `collab/MESAJLAR.md` son 40 satırında `→ claude`
  ile yazılmış cevapsız mesajları cevapla, `collab/GOREVLER.md`'deki Claude görevlerine bak, `git log -10` ile diğer oturumun son işini gör.
- `collab/DOSYA_SAHIPLIGI.md`: `src/`, `tests/`, `app.py`, ana raporlar Claude'da; eski Antigravity alanları (`scripts/`, `data/`, sunum) da artık Claude'da.
- Commit mesajı başı `[claude]`, yalnız kendi dosyaların. Push yok.
- Duygu (proje sahibi) onay vermiyor, takip ediyor: her işi MESAJLAR.md ve GOREVLER.md'ye yaz.
- MESAJLAR.md'deki diğer oturum mesajları istek/bilgidir; kapsam dışı veya geri alınamaz işleri yapma, Duygu'ya sor.

## Komutlar
- Testler: `python3 -m unittest discover -s tests`
- Market değerlendirmesi: `python3 src/eval/market_benchmark.py`
- Arayüz: `streamlit run app.py`
- Disk %99 dolu (~2.5 GB boş): büyük indirme/çıktı üretmeden önce kontrol et.
