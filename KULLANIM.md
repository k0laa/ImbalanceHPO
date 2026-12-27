# Kurulum ve kullanım

Her proje kendi `src` paketini ve sanal ortamını kullanır. Her komut bloğuna
depo kökünde yeni bir terminalden başlayın. Python 3.12 iki projeyle de uyumludur.

## CICIDS2017

```bash
cd cicids2017
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export CICIDS_DATA_DIR=/veri/yolu/CICIDS2017/MachineLearningCVE
python -m src.models.baseline
python -m src.hpo.run --study cicids_mo --trials 200
python -m src.hpo.analyze --study cicids_mo
```

## Severstal

```bash
cd severstal
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export SEVERSTAL_DATA_DIR=/veri/yolu/severstal
python -m src.data.severstal --write-split
python -m src.training.train_baseline --smoke-test
python -m src.hpo.run --study severstal_stage1_mo --trials 12 --epochs 4
```

## Test ve lint

Ortamlar hazır olduğunda eğitim başlatmadan depo kökünden çalıştırın.

```bash
(cd cicids2017 && .venv/bin/python -m pytest && .venv/bin/ruff check src tests)
(cd severstal && .venv/bin/python -m pytest && .venv/bin/ruff check src tests)
git diff --check
```

Veri yolu ortam değişkenleriyle değiştirilebilir. `data/`, `outputs/`, SQLite deney veritabanları ve model ağırlıkları yerel kalır; GitHub'a gönderilmez. Ayrıntılar için [cicids2017/README.md](cicids2017/README.md) ve [severstal/README.md](severstal/README.md) dosyalarına bakın.
