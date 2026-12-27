# Birden fazla modelle doğrulama karşılaştırması

Bu araç mevcut eski %80/%20 doğrulama bölünmesi üzerinde, SMOTE kullanmadan altı aday ayarı dener. Veri ve bölünme `src/data/dataset.py` kaynağından alınır. Yeni 70/15/15 test deneyinin yerine geçmez.

```bash
python -m src.models.benchmark --stop-on-win
```

`--stop-on-win`, ilk kez kayıtlı HPO macro-F1 değerini aşan adayda durur. Bu seçenek verilmezse altı adayın tamamı çalışır. Varsayılan çıktı `outputs/model_benchmark` dizinidir; `--out` ile başka dizin seçilebilir. CPU iş parçacığı sayısı `--jobs` ile ayarlanır (varsayılan 4).

Adaylar: entropy Decision Tree (ağırlıklı/ağırlıksız), 200 ağaçlı Extra Trees (balanced/gini veya ağırlıksız entropy), 200 ağaçlı Random Forest (ağırlıksız entropy veya balanced_subsample entropy). Bütün ayarlar koşu başlamadan manifest.json içine yazılır. Ağaçların standart bootstrap örneklemesi sınıf dengeleme amacıyla SMOTE/undersampling kullanılması anlamına gelmez.

Tamamlanan sonuçlar JSON ve tahminler NPZ biçiminde kaydedilir; comparison.md her adaydan sonra yenilenir. Aynı komutla yeniden başlatılınca tamamlanmış adaylar yüklenir. Veri dosyası, bölünme, sürümler, adaylar veya referans değişirse farklı çıktı dizini gerekir. Kesilen aday baştan eğitilir.

Gerekli paketler projenin requirements.txt dosyasında zaten vardır: numpy, pandas, joblib, scikit-learn. Bu bilgisayardaki proje sanal ortamında scikit-learn bulunmadığından, yürütülen deneyde ML_Assignment sanal ortamındaki mevcut paketler kullanıldı; ilk ağaç grubunda paket kurulmadı. Paket sürümleri manifest içinde kayıtlıdır.

## Yorumlama

Geçme ölçütü yalnızca doğrulama macro-F1 değeridir. Accuracy, macro recall ve eğitim kümesindeki çoğunluk sınıfını dışlayan minority recall ayrıca raporlanır. Bir rakibin bu ölçütü geçmesi, HPO modelinin her alanda başarısız olduğu anlamına gelmez. HPO referansı 200 denemeden seçilmiştir; bu adaylara eşit HPO bütçesi verilmemiştir. Aynı doğrulama kümesinde kazanan aramak model seçimidir; bağımsız test kanıtı değildir. Test kümesi bu aramada kullanılmaz. Çok nadir sınıflarda birkaç örnek sıralamayı etkileyebilir.

## Boosting adayları

```bash
python -m src.models.benchmark --suite boosting --stop-on-win --out outputs/boosting_benchmark
```

Bu grup XGBoost (derinlik 6/8, alpha=0.65 ve derinlik 6 alpha=0), ayrıca LightGBM multiclassova (alpha=0.65) içerir. XGBoost 250 boosting turu, learning_rate=0.08, hist yöntemi kullanır. LightGBM 250 tur üst sınırı, 63 yaprak, learning_rate=0.03 ve validation macro-F1 üzerinde 40 tur sabırlı erken durdurma kullanır. Ağırlıklar yalnızca eğitim sınıf sayılarından hesaplanır.

Bu makinede XGBoost 3.4.1 ve LightGBM 4.7.0 geçici `/tmp/cicids-benchmark-deps` klasörüne kuruldu; mevcut sanal ortam değiştirilmedi. Geçici klasör silinirse projenin requirements.txt bağımlılıklarını kendi ortamına kurmak gerekir. Her grubun ayrı manifest ve çıktı dizini vardır.

## Genişletilmiş XGBoost araması

```bash
python -m src.models.benchmark --suite xgb_extended --stop-on-win --out outputs/xgb_extended_benchmark
```

İlk 10 adayın sonucundan sonra seçilen bu grup derinlik 10/12 ve alpha=0.65, derinlik 8 ve alpha=1, derinlik 10 ve alpha=0.35 ayarlarını içerir. Bu seçim validation sonuçlarına dayandığından adaptif model aramasıdır; bağımsız doğrulama iddiası kurulmaz.

`--models xgb_depth10_alpha065` gibi bir seçenekle yalnızca belirtilen adaylar çalıştırılabilir. Farklı aday kümesi için yeni `--out` dizini kullanılmalıdır.
