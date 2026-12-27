"""Fold tanımının determinizmi — Faz 1 / Faz 2 karşılaştırılabilirliğinin temeli."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from src.data.dataset import N_SPLITS, SEED, first_fold_indices


def _synthetic():
    rng = np.random.default_rng(1)
    n = 1000
    X = pd.DataFrame(rng.random((n, 4)), columns=list("abcd"))
    y = pd.Series(rng.choice(["BENIGN", "Bot", "DDoS"], size=n, p=[0.85, 0.05, 0.10]))
    return X, y


def test_ayni_cagrida_ayni_fold():
    X, y = _synthetic()
    tr1, va1 = first_fold_indices(X, y)
    tr2, va2 = first_fold_indices(X, y)
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(va1, va2)


def test_fold_dogrudan_skf_ile_ayni():
    """Refactor, orijinal StratifiedKFold(5, shuffle, 42) ilk fold'unu korumalı."""
    X, y = _synthetic()
    tr, va = first_fold_indices(X, y)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    tr_ref, va_ref = next(skf.split(X, y))
    np.testing.assert_array_equal(tr, tr_ref)
    np.testing.assert_array_equal(va, va_ref)


def test_string_ve_kodlanmis_etiket_ayni_fold():
    """Docstring'deki iddia: stratify string'le de int'le de aynı fold'u verir."""
    X, y = _synthetic()
    tr_s, va_s = first_fold_indices(X, y)
    y_enc = LabelEncoder().fit_transform(y)
    tr_e, va_e = first_fold_indices(X, y_enc)
    np.testing.assert_array_equal(tr_s, tr_e)
    np.testing.assert_array_equal(va_s, va_e)


def test_fold_bolme_ozellikleri():
    X, y = _synthetic()
    tr, va = first_fold_indices(X, y)
    assert len(set(tr) & set(va)) == 0            # kesişim yok
    assert len(tr) + len(va) == len(y)            # tam kapsama
    assert 0.19 < len(va) / len(y) < 0.21         # ~%20 validation
    # stratifikasyon: sınıf oranları korunur
    for c in y.unique():
        full = (y == c).mean()
        val = (y.iloc[va] == c).mean()
        assert abs(full - val) < 0.02
