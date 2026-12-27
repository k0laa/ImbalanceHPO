"""Yalniz train split'inden dengesizlik agirliklari hesapla."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DEFAULT_DATA_DIR, SPLIT_PATH
from src.data.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, N_CLASSES


def rle_area(encoded: object) -> int:
    """RLE dizisini maske olusturmadan pozitif piksel sayisina cevir."""
    if pd.isna(encoded) or not str(encoded).strip():
        return 0
    values = [int(value) for value in str(encoded).split()]
    return sum(values[1::2])


def sqrt_negative_positive_weights(
    data_dir: Path = DEFAULT_DATA_DIR,
    manifest_path: Path = SPLIT_PATH,
) -> tuple[list[float], list[int]]:
    """Train piksel oraninin karekokunu kullanarak yumusatilmis BCE agirligi uret."""
    manifest = pd.read_csv(manifest_path)
    train_ids = set(manifest.loc[manifest["split"].eq("train"), "image_id"])
    annotations = pd.read_csv(data_dir / "train.csv")
    annotations = annotations.loc[annotations["ImageId"].isin(train_ids)].copy()
    annotations["positive_pixels"] = annotations["EncodedPixels"].map(rle_area)
    total_pixels = len(train_ids) * IMAGE_HEIGHT * IMAGE_WIDTH
    positive_counts = []
    weights = []
    for class_id in range(1, N_CLASSES + 1):
        positive = int(
            annotations.loc[
                annotations["ClassId"].eq(class_id), "positive_pixels"
            ].sum()
        )
        if positive == 0:
            raise ValueError(f"Train split'inde Class {class_id} pozitif piksel yok")
        negative = total_pixels - positive
        positive_counts.append(positive)
        weights.append((negative / positive) ** 0.5)
    return weights, positive_counts
