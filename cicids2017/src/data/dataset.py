"""Veri yükleme + train/val fold: baseline ve HPO'nun ORTAK tek kaynağı.

Faz 1 (baseline) ile Faz 2 (HPO) sonuçlarının karşılaştırılabilirliği,
ikisinin de birebir aynı fold'u kullanmasına dayanır. Fold tanımı yalnızca
burada yaşar: StratifiedKFold(5, shuffle, seed=42) ilk split. Stratify
STRING etiketlerle yapılır; np.unique sırası LabelEncoder sırasıyla aynı
olduğu için kodlanmış etiketlerle de aynı fold çıkar.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from src.config import CACHE_PATH, DEFAULT_DATA_DIR, N_FOLDS, SEED
from src.data.clean_cicids import load_and_clean

# cwd'den bağımsız (proje köküne çıpalı) cache yolu — src.config'te tanımlı
CACHE = CACHE_PATH
N_SPLITS = N_FOLDS


def load_clean_cached(
    data_dir: str = DEFAULT_DATA_DIR, cache: Path = CACHE, verbose: bool = True
) -> tuple[pd.DataFrame, pd.Series]:
    """Temiz (X, y) döner; ilk çağrıda data/ altına cache'ler (~25s -> ~2s)."""
    t0 = time.perf_counter()
    X = y = None
    if cache.exists():
        payload = joblib.load(cache)
        if isinstance(payload, dict):
            if payload.get("data_dir") == str(data_dir):
                X, y = payload["X"], payload["y"]
            # farklı kaynaktan kurulmuş cache: yeniden üret
        else:
            # eski (X, y) tuple formatı — kaynak bilgisi yok, kabul et
            X, y = payload
    if X is None:
        X, y = load_and_clean(data_dir)
        cache.parent.mkdir(exist_ok=True)
        joblib.dump({"data_dir": str(data_dir), "X": X, "y": y}, cache)
    if verbose:
        print(f"Veri: {X.shape[0]:,} x {X.shape[1]} ({time.perf_counter() - t0:.0f}s)")
    return X, y


def first_fold_indices(X, y) -> tuple[np.ndarray, np.ndarray]:
    """Projenin standart train/val ayrımı (bkz. modül docstring'i)."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return next(skf.split(X, y))


def train_val_fold(data_dir: str = DEFAULT_DATA_DIR, verbose: bool = True):
    """String etiketli fold: (X_tr, X_val, y_tr, y_val). Baseline bunu kullanır."""
    X, y = load_clean_cached(data_dir, verbose=verbose)
    tr_idx, val_idx = first_fold_indices(X, y)
    return X.iloc[tr_idx], X.iloc[val_idx], y.iloc[tr_idx], y.iloc[val_idx]


def train_val_fold_encoded(data_dir: str = DEFAULT_DATA_DIR, verbose: bool = True):
    """Int etiketli fold + sınıf adları: HPO tarafı bunu kullanır.

    Dönen: (X_tr, X_val, y_tr_enc, y_val_enc, classes)
    """
    X, y = load_clean_cached(data_dir, verbose=verbose)
    tr_idx, val_idx = first_fold_indices(X, y)
    le = LabelEncoder().fit(y)
    y_enc = le.transform(y)
    return (
        X.iloc[tr_idx],
        X.iloc[val_idx],
        y_enc[tr_idx],
        y_enc[val_idx],
        list(le.classes_),
    )


def load_registered_holdout(cache: Path, recovery: Path):
    """Verify and reuse existing holdout; it remains a historically inspected dataset."""
    import hashlib
    import json

    protocol = json.loads((recovery / "protocol.json").read_text())
    with (recovery / "split_indices.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != protocol["split_sha256"]:
            raise ValueError("Registered split hash mismatch")
    payload = joblib.load(cache)
    X, y = (payload["X"], payload["y"]) if isinstance(payload, dict) else payload
    h = hashlib.sha256(json.dumps(list(X.columns)).encode())
    h.update(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    h.update(pd.util.hash_pandas_object(y, index=False).to_numpy().tobytes())
    if h.hexdigest() != protocol["dataset_sha256"]:
        raise ValueError("Dataset content/order mismatch")
    le = LabelEncoder().fit(y)
    if list(le.classes_) != protocol["classes"]:
        raise ValueError("Class schema mismatch")
    with np.load(recovery / "split_indices.npz", allow_pickle=False) as archive:
        splits = {name: archive[name].copy() for name in ("train", "validation", "test")}
    merged = np.concatenate(list(splits.values()))
    if not np.array_equal(np.sort(merged), np.arange(len(y))):
        raise ValueError("Partitions overlap or do not cover the dataset")
    return X, le.transform(y), list(le.classes_), splits, protocol


def published_treeids_indices(y):
    """Author demo's outer 80/20 seed=0; inner validation never sees outer test."""
    from sklearn.model_selection import train_test_split

    outer, test = train_test_split(
        np.arange(len(y)), train_size=0.8, test_size=0.2, random_state=0, stratify=y
    )
    train, validation = train_test_split(outer, test_size=0.2, random_state=13, stratify=y[outer])
    return outer, test, train, validation


def published_lccde_indices(y):
    """Author non-stratified outer split; independent inner leader/HPO subsets."""
    from sklearn.model_selection import train_test_split

    outer, test = train_test_split(np.arange(len(y)), train_size=0.8, test_size=0.2, random_state=0)
    train, reserved = train_test_split(outer, test_size=0.2, stratify=y[outer], random_state=13)
    calibration, validation = train_test_split(
        reserved, test_size=0.5, stratify=y[reserved], random_state=17
    )
    return outer, test, train, calibration, validation
