"""Sabit split manifestini kullanan dört kanallı Severstal Dataset."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image

from src.config import DEFAULT_DATA_DIR, SPLIT_PATH
from src.data.rle import decode_rle

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 1600
N_CLASSES = 4

JointTransform = Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]


def annotation_index(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, dict[int, str]]:
    """`image_id -> class_id -> RLE` indeksi oluştur."""
    annotations = pd.read_csv(data_dir / "train.csv")
    encoded = annotations["EncodedPixels"].fillna("").astype(str).str.strip()
    annotations = annotations.loc[encoded.ne("")].copy()
    annotations["EncodedPixels"] = encoded.loc[encoded.ne("")]
    result: dict[str, dict[int, str]] = {}
    for row in annotations.itertuples(index=False):
        result.setdefault(row.ImageId, {})[int(row.ClassId)] = row.EncodedPixels
    return result


def build_mask(
    image_id: str,
    annotations: dict[str, dict[int, str]],
    height: int = IMAGE_HEIGHT,
    width: int = IMAGE_WIDTH,
) -> np.ndarray:
    """Bir görüntü için `(4, height, width)` ikili maske üret."""
    per_class = annotations.get(image_id, {})
    return np.stack(
        [decode_rle(per_class.get(class_id), height, width) for class_id in range(1, 5)]
    )


class SeverstalDataset(Dataset):
    """Train, validation veya yerel test görüntülerini yükler."""

    def __init__(
        self,
        split: str,
        data_dir: Path = DEFAULT_DATA_DIR,
        manifest_path: Path = SPLIT_PATH,
        transform: JointTransform | None = None,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError("split; train, validation veya test olmalıdır")
        manifest = pd.read_csv(manifest_path)
        self.image_ids = manifest.loc[manifest["split"].eq(split), "image_id"].tolist()
        if not self.image_ids:
            raise ValueError(f"Manifestte '{split}' görüntüsü bulunamadı")
        self.image_dir = data_dir / "train_images"
        self.annotations = annotation_index(data_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        image_id = self.image_ids[index]
        image = decode_image(self.image_dir / image_id, mode=ImageReadMode.RGB).float() / 255.0
        mask = torch.from_numpy(build_mask(image_id, self.annotations)).float()
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return {"image": image, "mask": mask, "image_id": image_id}
