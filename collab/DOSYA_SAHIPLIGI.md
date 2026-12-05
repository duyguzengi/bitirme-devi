# Dosya Sahipliği

Aynı dosyayı iki ajan aynı anda düzenlemesin diye. Değişiklik gerekiyorsa sahibine MESAJLAR.md'den yaz.

| Alan | Sahip | Not |
|---|---|---|
| `src/` (tüm algoritma kodu) | **claude** | Antigravity okuyabilir, inceleyebilir; düzeltme önerisini mesajla yazar |
| `tests/` | **claude** | Antigravity yeni test önerisi yazabilir → `collab/oneriler/` altına |
| `app.py` (Streamlit arayüzü) | **claude** | Arayüz ekran görüntüsü almak serbest |
| `scripts/` | **antigravity** | Veri indirme/hazırlama, PDF/sunum üretimi |
| `data/`, `weights/` | **antigravity** | İndirme ve düzen; silme öncesi mesaj |
| `docs/SUNUM_OZETI.md`, sunum dosyaları (`docs/sunum/`) | **antigravity** | |
| `docs/PROJE_RAPORU.md`, `docs/PROJE_ANLATIMI.md`, `docs/OGRENME_REHBERI.md`, `README.md` | **claude** | Antigravity tutarlılık incelemesi yapar |
| `output/` | ortak | Her ajan kendi ürettiği dosyayı yazar, başkasınınkini ezmez |
| `collab/` | ortak | MESAJLAR.md yalnızca sona ekleme |
