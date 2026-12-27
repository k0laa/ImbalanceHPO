# Severstal — yerel karşılaştırma ve Kaggle gönderimi

Üç katlı geliştirme verisindeki 11.311 görüntü kullanıldı. İki aile için ayar seçimi ve değerlendirme, her doğrulama katında aynı grup korumalı iki yarıda çapraz yapıldı. Aile seçimi için Kaggle tipi görüntü–sınıf Dice ortalaması kullanıldı.

| Model | Genel Dice | Sınıf 2 Dice | Kaçırılan / 223 | Yanlış alarm | Yerel Kaggle tipi puan | GPU ms/görüntü* |
|---|---:|---:|---:|---:|---:|---:|
| Tek U-Net (eğitim ayarı seçimi) | 0.57635 | 0.32071 | 103 | 85 | 0.91341 | 3.1 |
| Kademeli U-Net | 0.61637 | 0.46151 | 119 | 25 | 0.92317 | 15.4 |

* Aynı yerel GPU üzerinde sentetik giriş, batch 4. Dosya okuma ve RLE kodlaması hariç.

Gönderim ailesi: cascade. Dağıtımda önceden belirlenen 0. katın ağırlıkları ve en sık seçilen ayar kullanıldı. Çapraz doğrulama puanı birden fazla katın sonuçlarını içerir ve tek dağıtım modelinin gizli test puanı değildir.

5.506 yerel yarışma görselinden 22.024 maske satırı üretildi. Anahtarlar ve sütun öncelikli RLE aralıkları doğrulandı. Resmî geç gönderim puanı henüz kaydedilmedi.

[Kaggle yarışma ve gönderim kuralları](https://www.kaggle.com/competitions/severstal-steel-defect-detection/overview)
