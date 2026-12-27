"""Kaggle Severstal biçimi için RLE maske dönüştürücüleri."""

from __future__ import annotations

import numpy as np


def decode_rle(rle: str | float | None, height: int = 256, width: int = 1600) -> np.ndarray:
    """Sütun öncelikli Kaggle RLE metnini `(height, width)` maskeye çevir."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if rle is None or (isinstance(rle, float) and np.isnan(rle)):
        return mask.reshape((height, width), order="F")

    text = str(rle).strip()
    if not text:
        return mask.reshape((height, width), order="F")

    values = np.fromstring(text, sep=" ", dtype=np.int64)
    if len(values) % 2:
        raise ValueError("RLE başlangıç/uzunluk çiftlerinden oluşmalıdır")

    starts = values[0::2] - 1  # Kaggle 1-indeksli, NumPy 0-indeksli
    lengths = values[1::2]
    ends = starts + lengths
    if (starts < 0).any() or (lengths < 0).any() or (ends > mask.size).any():
        raise ValueError("RLE görüntü sınırlarının dışında piksel içeriyor")
    for start, end in zip(starts, ends, strict=True):
        mask[start:end] = 1
    return mask.reshape((height, width), order="F")


def encode_rle(mask: np.ndarray) -> str:
    """İkili `(height, width)` maskeyi Kaggle RLE metnine çevir."""
    if mask.ndim != 2:
        raise ValueError("RLE encode için iki boyutlu maske gerekir")
    pixels = (mask > 0).astype(np.uint8).reshape(-1, order="F")
    padded = np.pad(pixels, (1, 1))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[0::2] + 1
    lengths = changes[1::2] - changes[0::2]
    return " ".join(str(value) for pair in zip(starts, lengths, strict=True) for value in pair)
