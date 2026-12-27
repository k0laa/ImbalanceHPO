"""Knee point seçiminin doğruluğu."""
from types import SimpleNamespace

import numpy as np

from src.hpo.pareto import pick_knee


def _t(*values):
    return SimpleNamespace(values=list(values))


def test_knee_dengeli_noktayi_secer():
    # iki uç + bir dengeli çözüm: knee dengeli olan olmalı
    front = [_t(1.0, 0.5, 0.5), _t(0.5, 1.0, 1.0), _t(0.9, 0.9, 0.9)]
    idx, dist = pick_knee(front)
    assert idx == 2
    assert len(dist) == 3
    assert dist[2] == min(dist)


def test_tek_noktali_front():
    idx, dist = pick_knee([_t(0.9, 0.8, 0.7)])
    assert idx == 0
    assert np.isfinite(dist).all()


def test_ideal_noktadaki_cozum_kazanir():
    front = [_t(1.0, 1.0, 1.0), _t(0.9, 0.99, 0.99), _t(0.99, 0.9, 0.99)]
    idx, _ = pick_knee(front)
    assert idx == 0
