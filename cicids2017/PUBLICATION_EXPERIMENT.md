# Yayın için kontrollü karşılaştırma — 28 Eylül 2026

## Önceden belirlenmiş soru

Yeniden örnekleme kullanmadan sınıf ağırlığı aramak ne kazandırıyor? Aynı arama
uzayı ve deneme bütçesi altında çok amaçlı NSGA-II, tek amaçlı TPE ve rastgele
aramaya göre hangi accuracy / macro-F1 / azınlık recall dengesini sağlıyor?

Bu aşama yöntem katkısını sınar. Literatürde en iyi olma iddiasını veya yayımlanmış
makalelerin birebir yeniden üretimini tek başına sağlamaz.

## Dondurulan düzen

- Var olan 70/15/15 bölünmesi: 1.539.302 eğitim, 329.851 validation, 329.851 test.
- Temizlenmiş 2.199.004 satır, 76 özellik, 15 sınıf. Veri/satır sırası ve bölünme
  SHA256 ile eski holdout protokolüne karşı doğrulanır. Yeni bölünme üretilmez.
- Her yöntem için 200 deneme, 42 / 137 / 2026 tohumları: toplam 3.600 deneme.
- Aynı bölünmede üç tohum arama/eğitim değişkenliğini ölçer; bağımsız üç veri
  bölünmesi veya genelleme güven aralığı değildir.
- 8 işlemci iş parçacığı, modeller sırayla; GPU kullanılmaz.
- Deneme sayısı eşitliği hesaplama süresi eşitliği değildir. Süreler ayrıca saklanır.
- LightGBM erken durdurması yalnızca validation macro-F1, patience=50.
- SMOTE veya başka yeniden örnekleme yok; tüm sınıflar eğitimde korunur.
- Arama uzayları, sürümler ve kaynak dosya özetleri `protocol.json` içinde sabitlenir.

| Kol | Model / arama | Sınıf ağırlığı | Seçim |
|---|---|---|---|
| mo_nsga2 | LightGBM, NSGA-II | alpha 0–1 araması | Validation Pareto ideal nokta uzaklığı |
| so_tpe | LightGBM, tek amaçlı TPE | alpha 0–1 araması | En yüksek validation macro-F1 |
| so_random | LightGBM, rastgele arama | alpha 0–1 araması | En yüksek validation macro-F1 |
| so_alpha0 | LightGBM, tek amaçlı TPE | alpha=0 | En yüksek validation macro-F1 |
| so_alpha1 | LightGBM, tek amaçlı TPE | alpha=1 | En yüksek validation macro-F1 |
| rf_cost_tpe | Random Forest, tek amaçlı TPE | balanced | En yüksek validation macro-F1 |

RF kolu Pawlicki vd. çalışmasındaki maliyet duyarlı yaklaşım ailesinden bir kontrol
modelidir. O makalenin verisi, sınıfları ve tüm ayarları yeniden üretilmediğinden
sonucu “Pawlicki makalesini geçtik” şeklinde yorumlamak yasaktır.

NSGA-II popülasyonu 50; TPE ilk 50 denemede rastgele başlatılır. Her deneme için
sampler tohumu `run_seed + trial_number`; kesilip devam eden koşuda aynı ilk
rastgele dizi tekrar oynatılmaz. Bu uygulama ayrıntısı makalede belirtilmelidir.
Aramalar her tohumda yöntemler arasında sırayla ilerler.

## Teste erişim ve kayıtlar

Arama sırasında test tahmini yapılmaz. Bütün 18 arama tamamlanınca tüm seçimler
hash'lerle dondurulur; ancak bundan sonra seçilen modeller testte değerlendirilir.
Eğitim+validation yeniden eğitimi yoktur. Tahminler ve sınıf bazlı hata matrisleri
kaydedilir. Tamamlanmış test kayıtları yeniden kullanılır. Eksik/başarısız denemeler
varken son değerlendirme engellenir; bütçe sessizce artırılmaz.

Bu veri geçmişte incelendiğinden test, araştırma tarihçesinde hiç görülmemiş yeni
bir test değildir. Mevcut 2018 sonuçları da geliştirme sırasında incelenmiştir.
Bağlantı/gün bazlı ayrım için ham kimlik/zaman verilerinin ayrıca bulunması gerekir.
Bu koşu o eksikliği giderdiğini iddia etmez.

Çok amaçlı kol Pareto dengesiyle, diğerleri macro-F1 ile seçiliyor; dolayısıyla
sonuçlar seçim politikasını da içerir. Accuracy ve azınlık recall ile birlikte
okunmalı, macro-F1 tek başına optimizasyon algoritmasının nedensel üstünlüğü diye
sunulmamalıdır. Saklanan Pareto modelleri ve tüm deneme metrikleri incelemeye açıktır.

## Çalıştırma

Proje kökünde mevcut bağımlılıklarla:

```bash
python -m src.hpo.publication --out outputs/publication_comparison_v1
```

Bu makinede Python `/home/kolaa/Desktop/ML_Assignment/.venv/bin/python`,
ek mevcut-proje bağımlılıkları `/tmp/cicids-benchmark-deps` üzerinden yüklenir.
Sistem Python ortamı değiştirilmedi. Geçici bağımlılık dizini silinirse sürümleri
`protocol.json` ve `runtime_freeze.txt` kayıtlarından yeniden kurmak gerekir.

Aynı komut kaldığı yerden devam eder. Eşzamanlı iki süreç dosya kilidiyle engellenir.
Kesinti anındaki RUNNING deneme başarısız sayılır ve toplam bütçeden düşülür;
böyle bir koşu otomatik olarak eksiksiz sonuç ilan edilmez.

Çıktılar `outputs/publication_comparison_v1/` altındadır:

- `progress.md`: tamamlanan aramaların validation özeti.
- `status.json`, `run.log`, `launcher.json`: durum ve süreç kayıtları.
- `studies.db`: bütün denemeler ve süreler.
- `protocol.json`, `source_snapshot/`, `runtime_freeze.txt`: tekrar üretim kayıtları.
- Her kol altında `selection.json`, seçilen/Pareto modeller ve en sonda test kayıtları.
- `test_summary.md`: bütün koşu bittikten sonra test karşılaştırması.

Arama sonucu kötü geldiği için protokol değiştirilmez veya daha iyi görünen tohum
seçilmez. Değişiklik gerekirse ayrı sürüm ve açık gerekçe kullanılır.

## Sonraki araştırma aşamaları

1. Yayımlanmış yöntemlerin açık kodları ve veri hazırlıkları doğrulanarak ayrı
   yeniden üretim deneyleri hazırlanacak. Bu kontrol koşusu o işin yerine geçmez.
2. Ham bağlantı/zaman metadatası bulunup grup tabanlı değerlendirme yapılacak.
3. Dış veri karşılaştırmasında aynı özellik anlamları ve aynı test satırları
   doğrulanacak; mümkünse yeni bir son değerlendirme kaynağı ayrılacak.
4. Makale iddiası tüm olumlu ve olumsuz sonuçlar birlikte görüldükten sonra daraltılacak.

## Doğrulama

Yeni deney modülü dahil 28 test geçti. Kontroller: veri/split değişikliklerinin
reddi, çoğunluk dışı recall, altı kolun eğitimi/model kaydı, Pareto seçimi,
eksik aramada test kilidi, uçtan uca çalışma ve tekrarsız devam etme. Değişen
üç Python dosyasında Ruff kontrolü geçti. LightGBM'in `eval_set` için ileriye
dönük kullanım uyarısı vardır; bu sürümde testler ve eğitim çalışmaktadır.
