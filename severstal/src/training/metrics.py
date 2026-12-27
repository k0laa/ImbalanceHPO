"""Validation boyunca toplanan sınıf-bazlı segmentasyon metrikleri."""

from __future__ import annotations

import torch
from torch import Tensor


class SegmentationMetrics:
    """Negatif görüntülerin skoru şişirmediği global sınıf metrikleri."""

    def __init__(self, n_classes: int = 4, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.intersection = torch.zeros(n_classes, dtype=torch.float64)
        self.predicted = torch.zeros(n_classes, dtype=torch.float64)
        self.target = torch.zeros(n_classes, dtype=torch.float64)
        self.total = torch.zeros(n_classes, dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits: Tensor, targets: Tensor) -> None:
        predictions = torch.sigmoid(logits).ge(self.threshold)
        truth = targets.ge(0.5)
        dimensions = (0, 2, 3)
        self.intersection += (predictions & truth).sum(dim=dimensions).double().cpu()
        self.predicted += predictions.sum(dim=dimensions).double().cpu()
        self.target += truth.sum(dim=dimensions).double().cpu()
        pixels_per_class = truth.shape[0] * truth.shape[2] * truth.shape[3]
        self.total += pixels_per_class

    def compute(self) -> dict[str, float | list[float]]:
        dice = (2 * self.intersection) / (self.predicted + self.target).clamp_min(1)
        recall = self.intersection / self.target.clamp_min(1)
        false_positive = self.predicted - self.intersection
        false_negative = self.target - self.intersection
        true_negative = self.total - self.intersection - false_positive - false_negative
        precision = self.intersection / self.predicted.clamp_min(1)
        iou = self.intersection / (
            self.predicted + self.target - self.intersection
        ).clamp_min(1)
        accuracy = (self.intersection + true_negative) / self.total.clamp_min(1)
        specificity = true_negative / (true_negative + false_positive).clamp_min(1)
        return {
            "macro_dice": float(dice.mean()),
            "class_dice": [float(value) for value in dice],
            "macro_precision": float(precision.mean()),
            "class_precision": [float(value) for value in precision],
            "macro_recall": float(recall.mean()),
            "class_recall": [float(value) for value in recall],
            "macro_iou": float(iou.mean()),
            "class_iou": [float(value) for value in iou],
            "macro_pixel_accuracy": float(accuracy.mean()),
            "class_pixel_accuracy": [float(value) for value in accuracy],
            "macro_specificity": float(specificity.mean()),
            "class_specificity": [float(value) for value in specificity],
            "true_positive": [int(value) for value in self.intersection],
            "false_positive": [int(value) for value in false_positive],
            "false_negative": [int(value) for value in false_negative],
            "true_negative": [int(value) for value in true_negative],
            "minority_recall": float(recall[1]),
        }
