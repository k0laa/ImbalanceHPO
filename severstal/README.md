# Severstal

Severstal Steel Defect Detection veri setinde, yeniden örnekleme yapmadan
dengesizliğe dayanıklı görüntü segmentasyonu ve çok amaçlı hiperparametre
optimizasyonu projesi.

## Deney sonuçları

11.311 geliştirme görüntüsünde üç katlı çapraz doğrulama yapıldı.

| Model | Genel Dice | Sınıf 2 Dice | Yerel Kaggle tipi puan |
|---|---:|---:|---:|
| Tek U-Net | 0.57635 | 0.32071 | 0.91341 |
| Kademeli U-Net | 0.61637 | 0.46151 | 0.92317 |

Kademeli model Sınıf 2 için yanlış alarmları 85’ten 25’e düşürdü, ancak
223 örnekte kaçırılan kusur sayısı 103’ten 119’a çıktı. Yerel Kaggle tipi
puana göre gönderim için kademeli model seçildi. 5.506 görüntü için 22.024
maske satırı doğrulandı. Resmî Kaggle puanı henüz kaydedilmedi.
[Karşılaştırma ve gönderim ayrıntıları](kaggle/final_submission/tez_icin_sonuc.md)

## Deney protokolü

1. Veriyi denetle ve sabit train/validation/local-test protokolünü oluştur.
2. U-Net + ResNet34 ile tekrarlanabilir bir baseline kur.
3. Dice, sınıf-bazlı Dice ve nadir kusur recall metriklerini raporla.
4. Optuna NSGA-II ile bağlantılı model/eğitim/loss hiperparametrelerini ara.
5. Pareto front ve knee point ile nihai sistemi seç.

Etiketli görüntüler %80 train, %10 validation ve %10 yerel test olarak ayrılır.
Yerel test kümesine yalnızca model ve HPO kararları tamamlandıktan sonra bakılır.
Kaggle'ın etiketsiz test görüntüleri ise yalnızca nihai yarışma tahmini içindir.

İlk kontrollü deney ailesinde giriş boyutu 256x512, model U-Net + ResNet34 ve
veri protokolü sabittir. İlk HPO turu aynı sistemi koruyup yalnızca eğitim/loss
hiperparametrelerini değiştirir. Alternatif mimariler daha sonraki ayrı bir
geliştirme aşamasında karşılaştırılır; baseline HPO kazanımıyla karıştırılmaz.

## Veri

Varsayılan veri yolu projenin kendi veri klasörüdür:

`data/severstal`

Başka bir konum için:

```bash
export SEVERSTAL_DATA_DIR=/verinin/tam/yolu
```

## Kurulum ve ilk kontrol

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data.severstal --write-split
python -m src.data.inspect_sample
python -m src.training.train_baseline --smoke-test
# GPU ortamında:
python -m src.training.train_baseline --epochs 20 --patience 5 --batch-size 2
# Kaggle teknik pilotu (yerel test kullanılmaz):
python -m src.training.train_baseline --epochs 2 --patience 2 --batch-size 2 \
  --max-train-samples 1024 --max-validation-samples 256 \
  --output-dir outputs/kaggle_pilot
pytest -q
ruff check .
```

Üretilen sabit bölme `outputs/severstal_split.csv`, veri özeti ise
`outputs/severstal_summary.json` dosyasına yazılır.
## Baseline diagnostigi

Kilitli yerel teste dokunmadan en iyi checkpoint'i validation split'inde ayrintili
metrikler ve esik taramasi ile degerlendir:

```bash
python -m src.training.evaluate_baseline \
  --checkpoint outputs/full_baseline/baseline_best.pth \
  --config outputs/full_baseline/baseline_config.json \
  --output outputs/full_baseline/baseline_diagnostics.json
```

## B1 weighted baseline

B0 iki nadir sinifi tamamen kacirdigi icin HPO'dan once ayni sistemde yalnizca
train piksellerinden hesaplanan karekok yumusatmali pozitif BCE agirliklari denenir:

```bash
python -m src.training.train_baseline \
  --epochs 20 --patience 5 --batch-size 8 \
  --class-weight-mode sqrt_neg_pos \
  --output-dir outputs/b1_weighted_baseline
```

Class 1 ve Class 2 Dice sifirdan cikmadan ilk HPO baslatilmaz.

## Ilk cok amacli HPO

Ilk arama mimariyi, split'i, seed'i ve 256x512 goruntu temsilini sabit tutar. Macro
Dice ve Class 2 recall maksimize edilirken sure minimize edilir:

```bash
python -m src.hpo.run --study severstal_stage1_mo --trials 12 --epochs 4
```
