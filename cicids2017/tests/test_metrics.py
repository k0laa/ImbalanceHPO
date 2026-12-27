"""src.metrics'in sklearn ile birebir uyumunun doğrulanması.

Hızlı metrikler LightGBM feval'inde her iterasyonda çağrılır; sklearn'den
sapma erken durdurmayı sessizce bozar — bu yüzden burada sıkı test edilir.
"""
import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight

from src.hpo.metrics import (
    alpha_class_weights,
    confusion,
    make_macro_f1_feval,
    metrics_from_cm,
)

K = 6
RNG = np.random.default_rng(0)


@pytest.fixture
def y_and_pred():
    # dengesiz sentetik: sınıf 5 hiç yok (absent-class kenar durumu)
    y = RNG.choice(5, size=2000, p=[0.7, 0.15, 0.1, 0.04, 0.01])
    pred = RNG.choice(K, size=2000, p=[0.6, 0.15, 0.1, 0.05, 0.05, 0.05])
    return y.astype(np.int64), pred.astype(np.int64)


def test_confusion_sklearn_ile_ayni(y_and_pred):
    y, pred = y_and_pred
    ours = confusion(y, pred, K)
    theirs = confusion_matrix(y, pred, labels=list(range(K)))
    np.testing.assert_array_equal(ours, theirs)


def test_metrics_sklearn_ile_ayni(y_and_pred):
    y, pred = y_and_pred
    acc, mf1, mrec, recall, f1 = metrics_from_cm(confusion(y, pred, K))
    labels = list(range(K))
    assert acc == pytest.approx(accuracy_score(y, pred))
    assert mf1 == pytest.approx(
        f1_score(y, pred, labels=labels, average="macro", zero_division=0))
    assert mrec == pytest.approx(
        recall_score(y, pred, labels=labels, average="macro", zero_division=0))
    np.testing.assert_allclose(
        recall, recall_score(y, pred, labels=labels, average=None, zero_division=0))
    np.testing.assert_allclose(
        f1, f1_score(y, pred, labels=labels, average=None, zero_division=0))


def test_feval_macro_f1(y_and_pred):
    y, _ = y_and_pred
    proba = RNG.random((len(y), K))
    name, value, higher_better = make_macro_f1_feval(K)(y.astype(float), proba)
    expected = f1_score(y, proba.argmax(axis=1), labels=list(range(K)),
                        average="macro", zero_division=0)
    assert name == "macro_f1"
    assert higher_better is True
    assert value == pytest.approx(expected)


def test_class_weight_alpha0_hepsi_bir():
    counts = np.array([700, 200, 90, 10])
    np.testing.assert_allclose(alpha_class_weights(counts, 0.0), np.ones(4))


def test_class_weight_alpha1_sklearn_balanced():
    y = np.repeat([0, 1, 2, 3], [700, 200, 90, 10])
    counts = np.bincount(y, minlength=4)
    ours = alpha_class_weights(counts, 1.0)
    theirs = compute_class_weight("balanced", classes=np.arange(4), y=y)
    np.testing.assert_allclose(ours, theirs)


def test_class_weight_ara_alpha_monoton():
    counts = np.array([1000, 10])
    w_half = alpha_class_weights(counts, 0.5)
    w_full = alpha_class_weights(counts, 1.0)
    # azınlık ağırlığı alpha ile artmalı, çoğunluğunki azalmalı
    assert 1.0 < w_half[1] < w_full[1]
    assert w_full[0] < w_half[0] < 1.0
    np.testing.assert_allclose(w_half, w_full**0.5)
