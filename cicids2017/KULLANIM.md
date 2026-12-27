# Kurulum ve kullanım

## Ortamı hazırlama

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 veya üzeri önerilir.

## CICIDS2017 verisi ve çalıştırma

Veri kümesini yerel olarak indirin ve klasör yolunu ayarlayın:

```bash
export CICIDS_DATA_DIR=/veri/yolu/CICIDS2017
python -m src.models.baseline
python -m src.hpo.run --study cicids_mo --trials 200
python -m src.hpo.analyze --study cicids_mo
python -m src.hpo.ablation --study cicids_mo
```

Ara çıktılar `outputs/` altında, Optuna veritabanı proje kökünde oluşur; ikisi de `.gitignore` ile korunur.

## Test ve kalite kontrolleri

```bash
pytest -q
ruff check .
```

Sabit seed ve veri yolları `src/config.py` içindedir. HPO çalışması kesilirse aynı study adıyla yeniden başlatılabilir. Teknik ayrıntılar için [CICIDS2017](cicids2017/README.md) ve [Severstal](severstal/README.md) README'lerine bakın.
