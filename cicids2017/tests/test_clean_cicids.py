"""load_and_clean'in MachineLearningCVE tuhaflıklarını doğru işlediğinin testi:
başta boşluklu kolon adları, duplike 'Fwd Header Length', sızıntı kolonu,
inf/NaN satırları, duplicate satırlar, etiketteki U+FFFD karakteri.
"""
import numpy as np
import pytest

from src.data.clean_cicids import load_and_clean

HEADER = (" Destination Port, Flow Duration, Fwd Header Length,"
          " Fwd Header Length, Label")
ROWS = [
    "80,1.5,5,5,BENIGN",
    "80,1.5,5,5,BENIGN",                          # duplicate -> düşer
    "22,inf,7,7,BENIGN",                          # inf -> düşer
    "21,,9,9,BENIGN",                             # NaN -> düşer
    "80,2.5,6,6,Web Attack � Brute Force",   # mojibake etiket
]


@pytest.fixture
def csv_dir(tmp_path):
    p = tmp_path / "mini.csv"
    p.write_text(HEADER + "\n" + "\n".join(ROWS) + "\n", encoding="utf-8")
    return tmp_path


def test_temizlik(csv_dir):
    X, y = load_and_clean(str(csv_dir))

    # sızıntı (Destination Port) ve duplike (.1) kolonlar yok, adlar kırpılmış
    assert list(X.columns) == ["Flow Duration", "Fwd Header Length"]

    # inf, NaN ve duplicate satırlar düşmüş: 5 -> 2
    assert len(X) == len(y) == 2

    # bellek: özellikler float32
    assert all(dt == np.float32 for dt in X.dtypes)

    # etiketler kırpılmış ve U+FFFD -> '-'
    assert set(y) == {"BENIGN", "Web Attack - Brute Force"}


def test_tek_dosya_da_calisir(csv_dir):
    X, y = load_and_clean(str(csv_dir / "mini.csv"))
    assert len(X) == 2


def test_bos_klasor_hata_verir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_and_clean(str(tmp_path))
