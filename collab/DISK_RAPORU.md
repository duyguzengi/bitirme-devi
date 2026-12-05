# Disk Kullanım Raporu (A1)

Tarih: 2026-12-05
Disk durumu: `/dev/disk3s5` — Toplam `228 GiB`, Kullanılan `205 GiB` (%99), **Boş `2.3 GiB`**
Proje toplam boyutu: **~2.5 GB** (`weights/` + `data/` + `output/` + kök dosyalar)

> **Not:** Bu rapor yalnızca listeleme ve öneri amaçlıdır; hiçbir dosya silinmemiştir (`collab/PROTOKOL.md` gereği).

## 1. Büyük ve Dikkat Çeken Dosyalar

| Dosya / Klasör | Boyut | Açıklama | Durum / Öneri |
|---|---|---|---|
| `weights/mclip_xlmr_b32_laion5b.bin` | **1.4 GB** | Multilingual CLIP (XLM-R B/32) ağırlığı | Aktif olarak yalnızca `mclip` benchmark/deneyinde kullanılıyorsa değerlendirilmeli; varsayılan sistem `clip_en` (`ViT-B/32`) ise arşivlenebilir / kaldırılabilir |
| `weights/clip_vit_b32_laion2b.safetensors` | **577 MB** | OpenCLIP ViT-B/32 LAION-2B ağırlığı | **Tutulmalı** (ana arama ve demo hattı buna dayanıyor) |
| `data/market1501/` | **266 MB** | Market-1501 test/eğitim görüntüleri ve öznitelik etiketleri | **Tutulmalı** (benchmark ve İSTİŞARE-1 yeniden ölçümü için gerekli) |
| `data/street_cameras/` | **107 MB** | 11 gerçek sokak/kalabalık CCTV videosu | **Tutulmalı** (uçtan uca demo ve rapor için) |
| `output/cache/` | **~102 MB** | Market-1501 CLIP/mCLIP önbellek `.npy` vektörleri (`mclip_*`: ~35 MB, `clip_en_*`: ~67 MB) | İSTİŞARE-1 (b) seçeneği uygulanacaksa `clip_en_*` tutulmalı; `mclip_*` (~35 MB) istenirse silinebilir |
| `yolo11s.pt` (kök) vs `weights/yolo11s.pt` | **18 MB** × 2 | İki dosyanın SHA-256 özeti birebir aynı (`85a76fe8...2d5`) | Kök dizindeki `yolo11s.pt` **tam kopya** — silinebilir (**18 MB kazanç**) |
| `data/charades_meta/` | **13 MB** | Charades meta verileri (`data/charades_v1_480/` 12 KB) | Küçük, zararsız |
| `weights/yolo11n.pt` | **5.4 MB** | Yedek hafif YOLO ağırlığı | `src/config.py` fallback zincirinde duruyor, küçük |
| `weights/merged_attr_model.pt` + `pedestrian_attr_model.pt` | **3.5 MB** | Eski CNN öznitelik modelleri | Ablasyon/karşılaştırma için referans; küçük |
| `__pycache__/` + `.pytest_cache/` | **~284 KB** | Python/pytest önbellekleri | Önemsiz boyut; temizlenebilir |

## 2. Tahmini Kazanç Özeti

| Senaryo | Silinebilecekler | Tahmini Kazanç |
|---|---|---|
| **Güvenli / sıfır risk temizlik** | Kök `yolo11s.pt` (18 MB) + `output/cache/mclip_*.npy` (~35 MB) + `__pycache__`/`.pytest_cache` (~0.3 MB) | **~53 MB** |
| **Agresif temizlik (yalnız `clip_en` kullanılacaksa)** | Yukarıdakilere ek `weights/mclip_xlmr_b32_laion5b.bin` (1.4 GB) | **~1.45 GB** |

> **Öneri:** `mclip_xlmr_b32_laion5b.bin` (1.4 GB) kaldırılmadan önce son benchmark kararının (`clip_en` mi `mclip` mi varsayılan kalacak) netleştirilmesi önerilir. Proje dışındaki sistem boşluğunu artırmak için kullanıcı isterse kendi `~/.cache/huggingface` veya `~/.cache/pip` dizinlerini ayrıca kontrol edebilir.
