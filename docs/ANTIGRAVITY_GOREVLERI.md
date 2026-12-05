> **ARŞİV:** Bu dosyadaki görevler bitti. Yeni görevler ve haberleşme: `collab/GOREVLER.md`, `collab/MESAJLAR.md`.

# Antigravity Görevleri (yan işler)

> Bu dosyayı Antigravity'ye ver: "docs/ANTIGRAVITY_GOREVLERI.md dosyasındaki görevleri sırayla yap,
> her görevin sonunda 'Bitti kontrolü'nü çalıştır ve sonucu bu dosyanın en altına yaz."
> Proje kökü: `/Users/pc/Desktop/bitirmeödevi2`. `src/` altındaki arama/skorlama koduna DOKUNMA
> (o kısım Claude'da). Sadece veri, script ve kurulum işleri.

## Görev 1 — Market-1501 + Market-1501-Attribute indir
Neden: 6 kameralı, kimlik (ID) etiketli Re-ID veri seti + her kimlik için öznitelik etiketleri
(üst giyim rengi 8 sınıf, alt giyim rengi 9 sınıf, sırt çantası, çanta, el çantası, cinsiyet, yaş).
Projenin "tarifle ara + kameralar arası aynı kişiyi bul" işini gerçek doğru cevapla ölçmemizi sağlar.

1. Market-1501-v15.09.15 arşivini indir (resmi sayfa kapalıysa Kaggle aynası: "market1501").
   Hedef: `data/market1501/` → içinde `bounding_box_train/`, `bounding_box_test/`, `query/` olmalı.
2. Öznitelik etiketleri: GitHub `vana77/Market-1501_Attribute` reposundaki `market_attribute.mat`
   dosyasını `data/market1501/market_attribute.mat` olarak kaydet.
3. Zip dosyalarını açtıktan sonra sil (yer kazanmak için).

Bitti kontrolü:
```bash
ls data/market1501/query | wc -l              # ~3368
ls data/market1501/bounding_box_test | wc -l  # ~19732
ls -la data/market1501/market_attribute.mat
```

## Görev 2 — Etiket yükleyici script
`scripts/prepare_market_attributes.py` yaz:
- `scipy.io.loadmat` ile `market_attribute.mat` oku (yapı: `market_attribute.test` / `.train`,
  alanlar: `age, backpack, bag, handbag, downblack, downblue, ..., upblack, upwhite, ..., gender, image_index`).
- Değerler 1/2 kodlu (1=hayır, 2=evet; gender: 1=erkek, 2=kadın). Bunları 0/1'e çevir.
- Renk sütunlarından tek bir `upper_color` ve `lower_color` (projenin renk adlarıyla:
  black, white, red, purple, yellow, gray, blue, green, brown, pink) üret; "multicolor" ise boş bırak.
- Çıktı: `data/market1501/attributes_test.csv` → sütunlar:
  `person_id, upper_color, lower_color, backpack, bag, handbag, gender, age`.
- Her görüntü dosya adının ilk 4 hanesi person_id, `c3` kısmı kamera numarasıdır (örn. `0002_c3s1_000076_00.jpg`).

Bitti kontrolü:
```bash
python3 scripts/prepare_market_attributes.py
head -5 data/market1501/attributes_test.csv
wc -l data/market1501/attributes_test.csv     # ~751 kimlik + başlık
```

## Görev 3 — (İsteğe bağlı) PETA veri seti
Renk sınıflandırıcıyı GERÇEK etiketle eğitmek istersek: PETA (19.000 görüntü, üst/alt giyim 11 renk).
`data/peta/` altına indir, klasör yapısını bu dosyanın altına not et. Kodlama yapma.

## Görev 4 — requirements.txt düzeltmesi
`requirements.txt` içine `open-clip-torch>=2.24.0` zaten var; ayrıca `pandas>=2.0` ekle.
`pip install -r requirements.txt` çalıştır, hata varsa aşağıya yaz.

---
## Antigravity sonuç notları

### Görev 1 — Market-1501 + Market-1501-Attribute
- `Market-1501-v15.09.15.zip` indirildi, `data/market1501/` içine açıldı ve zip dosyası silindi.
- `market_attribute.mat` (`vana77/Market-1501_Attribute`) `data/market1501/market_attribute.mat` olarak kaydedildi.
- Bitti kontrolü çıktıları:
  - `ls data/market1501/query | wc -l` → `3369`
  - `ls data/market1501/bounding_box_test | wc -l` → `19733`
  - `ls -la data/market1501/market_attribute.mat` → `10220` bayt (`data/market1501/market_attribute.mat`)

### Görev 2 — Etiket yükleyici script
- `scripts/prepare_market_attributes.py` oluşturuldu.
- 1/2 kodlu ikili alanlar (`backpack`, `bag`, `handbag`, `gender`) 0/1'e çevrildi; `age` (1–4) korundu; `up*` ve `down*` sütunlarından tekil renk eşleşenler `upper_color` / `lower_color` olarak yazıldı, çok renkli/etiketsiz olanlar boş bırakıldı.
- Bitti kontrolü çıktıları:
  - `python3 scripts/prepare_market_attributes.py` → `Wrote 750 rows to data/market1501/attributes_test.csv`
  - `head -5 data/market1501/attributes_test.csv`:
    ```csv
    person_id,upper_color,lower_color,backpack,bag,handbag,gender,age
    0001,white,white,0,0,0,1,2
    0003,black,brown,0,1,0,1,2
    0004,red,black,1,0,0,0,2
    0005,black,blue,1,0,0,0,2
    ```
  - `wc -l data/market1501/attributes_test.csv` → `751` (başlık + 750 kimlik)

### Görev 3 — (İsteğe bağlı) PETA veri seti
- Atlandı: Diskte yalnızca ~558 MiB boş alan kaldığı için büyük boyutlu PETA veri seti indirilmedi.

### Görev 4 — requirements.txt düzeltmesi
- `requirements.txt` dosyasına `pandas>=2.0` eklendi.
- `pip3 install -r requirements.txt` hatasız tamamlandı (`Command exited with code 0`, tüm bağımlılıklar mevcut: `pandas==3.1.0`, `open-clip-torch==4.2.2`, vb.).
