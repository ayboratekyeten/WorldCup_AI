# 🏆 WorldCup_AI: Quantitative Football Prediction Engine

WorldCup_AI, uluslararası futbol maçlarının sonuçlarını (1X2) makine öğrenmesi ve kantitatif analiz yöntemleriyle simüle eden, veri sızıntısından (data leakage) tamamen arındırılmış kurşun geçirmez bir tahmin motorudur.

Bu proje, basit bir istatistik modelinden ziyade; finansal piyasalardaki risk analiz sistemleri örnek alınarak "Zaman Serisi Çapraz Doğrulaması" (Rolling CV) ve "Gelişmiş Form İmputasyonu" ile donatılmış profesyonel bir Karar Destek Sistemidir (DSS).

## 🚀 Öne Çıkan Özellikler

* **Sızıntısız (Leakage-Free) Vektörel Mimari:** Takımların form durumları hesaplanırken Pandas `rolling(closed='left')` fonksiyonu kullanılarak zaman yolculuğu engellenmiş, modelin sadece o maç gününe kadar olan veriyi görmesi sağlanmıştır.
* **Kantitatif Özellik Mühendisliği (Feature Engineering):** Takımların sadece gol atma/yeme ortalamaları değil; **İç Saha/Deplasman Avantajı (Home/Away Advantage)**, **Gol Farkı (GD)** ve **Kısa Dönem Momentum (Son 3 Maç Formu)** dinamikleri matematiksel olarak modele entegre edilmiştir.
* **Gelişmiş Turnuva Ağırlıklandırması:** Hazırlık maçları (0.5) ile Dünya Kupası Finalleri (3.0) arasındaki stres ve motivasyon farkı algoritmik olarak ayrıştırılmıştır.
* **Otonom Hata Toleransı (Fail-Safe):** Veri setinde hiç bulunmayan bir takım sorgulandığında sistem çökmez; ligin/turnuvanın "Global Ortalamalarını" çekerek tahmini güvenli bir şekilde tamamlar.
* **Zaman Serisi Validasyonu (TimeSeriesSplit):** Modelin başarısı tek bir rastgele test setiyle değil, zamanın akışına uygun 5 farklı `Fold` üzerinden Macro F1 ve Log Loss metrikleriyle kanıtlanmıştır.

## 📂 Proje Mimarisi

```text
WorldCup_AI/
│
├── data/                  # Ham ve işlenmiş veri dosyaları (Otomatik oluşturulur)
│   ├── raw.csv            # Ham maç verisi (Kullanıcı tarafından sağlanmalıdır)
│   ├── clean.csv          # Temizlenmiş ve impute edilmiş veri
│   └── features.csv       # Gelişmiş özelliklerin eklendiği nihai veri
│
├── models/                # Eğitilmiş makine öğrenmesi modelleri
│   └── match_result.pkl   # RandomForest Classifier modeli
│
├── src/                   # Çekirdek Kaynak Kod (Core Engine)
│   ├── __init__.py        # Paket tanımlayıcı
│   ├── config.py          # Merkezi dizin ve hiperparametre yönetimi
│   ├── data_loader.py     # Veri temizleme ve güvenli tip dönüşümleri
│   ├── features.py        # Özellik mühendisliği ve form hesaplamaları
│   ├── train.py           # Model eğitimi, TimeSeriesSplit ve metrik raporlama
│   └── predictor.py       # Akıllı "Fallback" destekli tahmin motoru
│
├── tests/                 # Kalite Kontrol (QA)
│   └── test_pipeline.py   # Pytest tabanlı otomatik testler
│
├── main.py                # Pipeline orkestra şefi
├── requirements.txt       # Kütüphane bağımlılıkları
└── README.md              # Proje dokümantasyonu