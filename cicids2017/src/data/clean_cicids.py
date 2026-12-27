"""CICIDS2017 (MachineLearningCVE) yükleme + temizleme.

Kritik: kimlik/sızıntı kolonlarını (IP, timestamp, Flow ID, Port) DÜŞÜR.
Bunlar kalırsa model sahte yüksek accuracy verir.

MachineLearningCVE sürümü 8 CSV'den oluşur (gün başına bir dosya),
79 kolon: 78 özellik + Label. Kolon adları başında boşluk vardır,
'Fwd Header Length' kolonu iki kez geçer. Web Attack label'larında veri
setinin kendisinden gelen bozuk karakter (U+FFFD) vardır; '-' yapılır.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATA_DIR  # noqa: F401  (geri uyumlu re-export)

# Sızıntı yaratan / kimlik kolonları (veri sürümüne göre isimler değişebilir).
# MachineLearningCVE'de bunlardan sadece 'Destination Port' bulunur;
# TrafficLabelling sürümü için diğerleri de listede.
LEAKAGE_COLS = [
    "Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
    "Timestamp", "Source Port", "Src Port", "Destination Port", "Dst Port",
]

LABEL_COL = "Label"


def _read_one(csv_path: str) -> pd.DataFrame:
    # dosyalar utf-8; olası bozuk baytlar U+FFFD'ye çevrilsin (patlamasın)
    df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
    df.columns = df.columns.str.strip()

    # ' Fwd Header Length' başlıkta iki kez geçer; pandas ikincisini '.1' yapar
    df = df.drop(columns=[c for c in df.columns if c.endswith(".1")], errors="ignore")

    drop = [c for c in LEAKAGE_COLS if c in df.columns]
    df = df.drop(columns=drop, errors="ignore")

    # inf/NaN temizliği (Flow Bytes/s, Flow Packets/s'de div-by-zero kalıntıları)
    feat_cols = [c for c in df.columns if c != LABEL_COL]
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # bellek: 2.8M satırda float64 -> float32 yarı yarıya kazandırır
    df[feat_cols] = df[feat_cols].astype(np.float32)

    # Label normalize: boşluk kırp, U+FFFD / en-dash -> ASCII tire
    df[LABEL_COL] = (
        df[LABEL_COL].str.strip()
        .str.replace("�", "-", regex=False)
        .str.replace("–", "-", regex=False)
    )
    return df


def load_and_clean(path: str, label_col: str = LABEL_COL) -> tuple[pd.DataFrame, pd.Series]:
    """Tek CSV veya CSV klasörü alır; temiz (X, y) döner."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
        if not files:
            raise FileNotFoundError(f"{path} altında CSV yok")
        df = pd.concat([_read_one(f) for f in files], ignore_index=True)
    else:
        df = _read_one(path)

    df = df.drop_duplicates()

    y = df[label_col]
    X = df.drop(columns=[label_col])
    return X, y


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/cicids2017"
    X, y = load_and_clean(path)
    print(X.shape)
    print(y.value_counts())
