"""Pareto front yardımcıları: knee seçimi ve trial biçimleme.

analyze.py (rapor/görsel) ve ablation.py (adil kıyas) ortak kullanır;
matplotlib/plotly bağımlılığı yoktur.
"""
from __future__ import annotations

import numpy as np

OBJ_NAMES = ["Accuracy", "macro-F1", "macro-Recall"]


def pick_knee(pareto) -> tuple[int, np.ndarray]:
    """Front'u [0,1]'e ölçekleyip ideal noktaya (1,1,1) en yakın çözümün
    indeksini ve tüm uzaklıkları döner."""
    v = np.array([t.values for t in pareto])
    lo, hi = v.min(axis=0), v.max(axis=0)
    z = (v - lo) / np.maximum(hi - lo, 1e-12)
    dist = np.linalg.norm(1.0 - z, axis=1)
    return int(dist.argmin()), dist


def fmt_params(t) -> str:
    """Bir trial'ın hiperparametrelerini tek satır, okunur biçimde döner."""
    p = t.params
    return (
        f"alpha={p['alpha']:.3f}, lr={p['learning_rate']:.4f}, "
        f"n_est={p['n_estimators']} (durduğu: {t.user_attrs['best_iteration']}), "
        f"leaves={p['num_leaves']}, min_child={p['min_child_samples']}, "
        f"ff={p['feature_fraction']:.2f}, "
        f"l1={p['lambda_l1']:.2g}, l2={p['lambda_l2']:.2g}"
    )
