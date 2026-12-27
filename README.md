# HPO deneyleri

Bu depo, sınıf dengesizliği için çok amaçlı hiperparametre optimizasyonunu iki veri kümesinde inceler.

- [CICIDS2017](cicids2017/README.md): ağ saldırısı sınıflandırması; LightGBM ve Optuna NSGA-II.
- [Severstal](severstal/README.md) çelik yüzey kusurlarını tek ve kademeli U-Net ile bölütler.

## Mevcut istatistikler

- CICIDS2017 baseline: accuracy `0.9957`, macro-F1 `0.6665`.
- CICIDS2017 HPO knee point: accuracy `0.9989`, macro-F1 `0.9026`.
- Severstal’da 11.311 görüntüyle yapılan üç katlı çapraz doğrulamada genel Dice tek U-Net için `0.57635`, kademeli U-Net için `0.61637` oldu. Kademeli modelin [yerel Kaggle tipi puanı](severstal/kaggle/final_submission/tez_icin_sonuc.md) `0.92317`. Resmî yarışma puanı henüz kaydedilmedi.

Kurulum ve komutlar için [KULLANIM.md](KULLANIM.md) dosyasına bakın.
