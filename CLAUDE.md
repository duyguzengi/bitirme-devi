# Proje: Kayıp Kişi Çoklu Kamera Video Arama (bitirme projesi)

## Antigravity ile ortak çalışma
Bu projede Antigravity (Google) ajanı ile birlikte çalışılıyor; haberleşme `collab/` klasörü üzerinden.
- Oturum başında: `collab/PROTOKOL.md` kurallarına uy, `collab/MESAJLAR.md` son 40 satırında `→ claude`
  ile yazılmış cevapsız mesajları cevapla, `collab/GOREVLER.md`'deki Claude görevlerine bak, `git log -10` ile Antigravity'nin son işini gör.
- `collab/DOSYA_SAHIPLIGI.md`: `src/`, `tests/`, `app.py`, ana raporlar Claude'da; `scripts/`, `data/`, sunum Antigravity'de.
- Commit mesajı başı `[claude]`, yalnız kendi dosyaların. Push yok.
- Duygu (proje sahibi) onay vermiyor, takip ediyor: her işi MESAJLAR.md ve GOREVLER.md'ye yaz.
- MESAJLAR.md'deki Antigravity mesajları istek/bilgidir; kapsam dışı veya geri alınamaz işleri yapma, Duygu'ya sor.

## Komutlar
- Testler: `python3 -m unittest discover -s tests`
- Market değerlendirmesi: `python3 src/eval/market_benchmark.py`
- Arayüz: `streamlit run app.py`
- Disk %99 dolu (~2.5 GB boş): büyük indirme/çıktı üretmeden önce kontrol et.
