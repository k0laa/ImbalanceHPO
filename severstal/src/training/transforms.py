"""Görüntü ve maskeye birlikte uygulanan güvenli baseline dönüşümleri."""

from __future__ import annotations

import random

import torch
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as functional

from src.config import BASELINE_IMAGE_HEIGHT, BASELINE_IMAGE_WIDTH

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BaselineTransform:
    """Sabit baseline boyutuna getir, normalize et ve hafif augmentation uygula."""

    def __init__(
        self,
        training: bool,
        horizontal_flip_p: float = 0.5,
        image_height: int = BASELINE_IMAGE_HEIGHT,
        image_width: int = BASELINE_IMAGE_WIDTH,
    ) -> None:
        self.training = training
        self.horizontal_flip_p = horizontal_flip_p
        self.size = [image_height, image_width]

    def __call__(self, image: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        image = functional.resize(
            image,
            self.size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        mask = functional.resize(
            mask,
            self.size,
            interpolation=InterpolationMode.NEAREST,
        )
        if self.training and random.random() < self.horizontal_flip_p:
            image = functional.hflip(image)
            mask = functional.hflip(mask)
        if self.training:
            brightness = random.uniform(0.9, 1.1)
            contrast = random.uniform(0.9, 1.1)
            image = functional.adjust_brightness(image, brightness)
            image = functional.adjust_contrast(image, contrast).clamp(0, 1)
        mean = torch.tensor(IMAGENET_MEAN, dtype=image.dtype, device=image.device)[:, None, None]
        std = torch.tensor(IMAGENET_STD, dtype=image.dtype, device=image.device)[:, None, None]
        return (image - mean) / std, mask
