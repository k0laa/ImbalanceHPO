"""Proje geneli sabitler ve yollar — tek doğruluk kaynağı.

Buradaki değerler Faz 1 ve Faz 2 sonuçlarının tekrar üretilebilirliğini
tanımlar; SEED / N_FOLDS değişirse tüm raporlar geçersiz olur.
"""
from __future__ import annotations

import os
from pathlib import Path

# Proje kökü: src/config.py -> src -> kök
ROOT = Path(__file__).resolve().parents[1]

SEED = 42
N_FOLDS = 5  # StratifiedKFold; ilk fold train/val olarak kullanılır

# CICIDS2017 MachineLearningCVE klasörü. Başka makinede (ör. Kaggle)
# CICIDS_DATA_DIR ortam değişkeniyle ezilir.
DEFAULT_DATA_DIR = os.environ.get(
    "CICIDS_DATA_DIR",
    r"C:\Users\bugra\OneDrive\Masaüstü\Buğra\Dersler\üniversite\bitirme"
    r"\Veri Setleri\Siber Güvenlik Veri Setleri\CICIDS2017"
    r"\MachineLearningCSV\MachineLearningCVE",
)

CACHE_PATH = ROOT / "data" / "cicids_clean.joblib"
OUTPUTS_DIR = ROOT / "outputs"


def storage_url(study_name: str) -> str:
    """Optuna sqlite URL'si, çalışma dizininden bağımsız (proje köküne çıpalı)."""
    return f"sqlite:///{(ROOT / f'{study_name}.db').as_posix()}"


def utf8_console() -> None:
    """Windows'un cp125x konsolunda Türkçe/UTF-8 çıktının bozulmasını önle."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
