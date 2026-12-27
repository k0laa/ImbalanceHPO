"""Dengesiz segmentasyon için baseline loss fonksiyonları."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def soft_dice_loss(logits: Tensor, targets: Tensor, smooth: float = 1.0) -> Tensor:
    """Her sınıfı eşit ağırlıklandıran differentiable macro Dice loss."""
    probabilities = torch.sigmoid(logits)
    dimensions = (0, 2, 3)
    intersection = (probabilities * targets).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
    dice = (2 * intersection + smooth) / (denominator + smooth)
    return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    """BCE'nin piksel öğrenmesini Dice'ın bölge duyarlılığıyla birleştir."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        positive_weights: list[float] | Tensor | None = None,
    ) -> None:
        super().__init__()
        if bce_weight < 0 or dice_weight < 0 or bce_weight + dice_weight == 0:
            raise ValueError("Loss ağırlıkları negatif olamaz ve toplamları sıfır olamaz")
        total = bce_weight + dice_weight
        self.bce_weight = bce_weight / total
        self.dice_weight = dice_weight / total
        pos_weight = None
        if positive_weights is not None:
            pos_weight = torch.as_tensor(positive_weights, dtype=torch.float32).reshape(-1, 1, 1)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * soft_dice_loss(
            logits, targets
        )
