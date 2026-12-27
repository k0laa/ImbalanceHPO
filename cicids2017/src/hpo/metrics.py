"""Hızlı çok-sınıflı metrikler + LightGBM custom eval + alpha ağırlıkları.

sklearn.metrics yerine bincount tabanlı confusion matrix kullanılır çünkü
erken durdurma değerlendirmesi HER boosting iterasyonunda ~440k satırlık
validation üzerinde koşar; sklearn çağrısı orada darboğaz olur.

Doğruluk garantisi: tests/test_metrics.py bu fonksiyonları sklearn
karşılıklarıyla birebir karşılaştırır.
"""
from __future__ import annotations

import numpy as np


def confusion(y_true: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """k x k confusion matrix (satır = gerçek, sütun = tahmin)."""
    return np.bincount(y_true * k + pred, minlength=k * k).reshape(k, k)


def metrics_from_cm(cm: np.ndarray):
    """(accuracy, macro_f1, macro_recall, per_class_recall, per_class_f1).

    Sıfır destekli/tahminli sınıflar sklearn'ün zero_division=0
    davranışıyla uyumlu şekilde 0 sayılır.
    """
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(support + predicted, 1)
    acc = tp.sum() / cm.sum()
    return acc, float(f1.mean()), float(recall.mean()), recall, f1


def make_macro_f1_feval(k: int):
    """LightGBM sklearn API için custom eval: val macro-F1.

    Erken durdurma bu metriğe bağlanır; multi_logloss bu projede
    kullanılmaz (aşırı dengesizlikte birkaç iterasyonda ıraksıyor,
    bkz. outputs/faz1_baseline.md).
    """

    def macro_f1_eval(y_true, proba):
        pred = proba.argmax(axis=1)
        cm = confusion(y_true.astype(np.int64), pred, k)
        _, mf1, _, _, _ = metrics_from_cm(cm)
        return "macro_f1", mf1, True

    return macro_f1_eval


def alpha_class_weights(counts: np.ndarray, alpha: float) -> np.ndarray:
    """Sınıf başına ağırlık: w_c = (N / (K * n_c)) ** alpha.

    alpha=0 -> tüm ağırlıklar 1 (müdahale yok),
    alpha=1 -> sklearn'ün 'balanced' ağırlıkları.
    Projenin dengesizlik kolu budur; resampling YOKTUR.
    """
    n = counts.sum()
    k = len(counts)
    return (n / (k * np.maximum(counts, 1))) ** alpha
