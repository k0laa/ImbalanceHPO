# CICIDS2017

Dengesiz veri kümelerinde sınıf dağılımını yeniden örnekleme yapmadan, çok amaçlı hiperparametre optimizasyonunun arama uzayına dahil eden bitirme projesi.

Bu klasör CICIDS2017 ağ saldırısı sınıflandırma deneylerini içerir. Sınıf dengesizliği, SMOTE gibi yeniden örnekleme yerine sınıf ağırlığı üssü `alpha` değerinin hiperparametre aramasına alınmasıyla ele alınır.

## Teknik akış

`src/data/clean_cicids.py` veri temizleme ve cache üretimini, `src/data/dataset.py` sabit seed ile fold düzenini, `src/models/baseline.py` baseline'ı yürütür. `src/hpo/run.py` Optuna NSGA-II aramasını; `pareto.py`, `analyze.py` ve `ablation.py` Pareto/knee ve ablasyon analizlerini yürütür.

Optimizasyon hedefleri accuracy, macro-F1 ve macro-recall'dır. Sonuçlar Pareto cephesinden knee point ile seçilir. `SEED=42` ve `N_FOLDS=5` tekrar üretilebilirliğin temelidir.

## Metrikler ve mevcut sonuçlar

- Baseline: accuracy `0.9957`, macro-F1 `0.6665`.
- HPO knee point: accuracy `0.9989`, macro-F1 `0.9026`.
- Düşük frekanslı sınıfları görünür kılmak için macro-F1 ve macro-recall, accuracy ile birlikte raporlanır.

Veri, cache, SQLite study dosyaları ve üretilmiş grafik/raporlar sürümlenmez. Çalıştırma komutları için [../KULLANIM.md](../KULLANIM.md) dosyasına bakın.
