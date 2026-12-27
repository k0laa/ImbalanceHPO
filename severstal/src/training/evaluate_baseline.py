"""Kilitli teste dokunmadan baseline checkpoint'ini validation üzerinde değerlendir."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SeverstalDataset
from src.models.baseline import build_unet_resnet34
from src.training.metrics import SegmentationMetrics
from src.training.transforms import BaselineTransform


class ThresholdSweep:
    """Aynı validation geçişinde bütün eşikler için sınıf bazlı sayımları biriktir."""

    def __init__(self, thresholds: list[float], n_classes: int = 4) -> None:
        self.thresholds = torch.tensor(thresholds, dtype=torch.float64)
        shape = (len(thresholds), n_classes)
        self.intersection = torch.zeros(shape, dtype=torch.float64)
        self.predicted = torch.zeros(shape, dtype=torch.float64)
        self.target = torch.zeros(n_classes, dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        probabilities = torch.sigmoid(logits).detach().cpu()
        truth = targets.detach().cpu().ge(0.5)
        dimensions = (0, 2, 3)
        self.target += truth.sum(dim=dimensions).double()
        for index, threshold in enumerate(self.thresholds):
            prediction = probabilities.ge(float(threshold))
            self.intersection[index] += (prediction & truth).sum(dim=dimensions).double()
            self.predicted[index] += prediction.sum(dim=dimensions).double()

    def compute(self) -> dict:
        target = self.target.unsqueeze(0)
        dice = 2 * self.intersection / (self.predicted + target).clamp_min(1)
        recall = self.intersection / target.clamp_min(1)
        precision = self.intersection / self.predicted.clamp_min(1)
        iou = self.intersection / (self.predicted + target - self.intersection).clamp_min(1)
        best_indices = dice.argmax(dim=0)
        classes = []
        for class_index, threshold_index in enumerate(best_indices.tolist()):
            classes.append(
                {
                    "class_id": class_index + 1,
                    "threshold": float(self.thresholds[threshold_index]),
                    "dice": float(dice[threshold_index, class_index]),
                    "precision": float(precision[threshold_index, class_index]),
                    "recall": float(recall[threshold_index, class_index]),
                    "iou": float(iou[threshold_index, class_index]),
                }
            )
        return {
            "best_per_class": classes,
            "macro_dice_at_class_specific_thresholds": float(
                torch.tensor([item["dice"] for item in classes]).mean()
            ),
            "curves": [
                {
                    "threshold": float(threshold),
                    "macro_dice": float(dice[index].mean()),
                    "class_dice": [float(value) for value in dice[index]],
                    "class_precision": [float(value) for value in precision[index]],
                    "class_recall": [float(value) for value in recall[index]],
                    "class_iou": [float(value) for value in iou[index]],
                }
                for index, threshold in enumerate(self.thresholds)
            ],
        }


def evaluate(args: argparse.Namespace) -> dict:
    config = json.loads(args.config.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = BaselineTransform(
        False,
        image_height=int(config["image_height"]),
        image_width=int(config["image_width"]),
    )
    dataset = SeverstalDataset("validation", transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = build_unet_resnet34(pretrained=False).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    fixed = SegmentationMetrics(threshold=0.5)
    thresholds = np.round(
        np.arange(
            args.threshold_min,
            args.threshold_max + args.threshold_step / 2,
            args.threshold_step,
        ),
        6,
    ).tolist()
    sweep = ThresholdSweep(thresholds)
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
            fixed.update(logits, masks)
            sweep.update(logits, masks)

    result = {
        "split": "validation",
        "checkpoint": str(args.checkpoint),
        "samples": len(dataset),
        "device": str(device),
        "fixed_threshold_0_5": fixed.compute(),
        "threshold_sweep": sweep.compute(),
        "notes": {
            "pixel_accuracy": (
                "Yardimci metriktir; arka plan baskinligi nedeniyle model seciminde "
                "kullanilmaz."
            ),
            "local_test_used": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/baseline_diagnostics.json")
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps(evaluate(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
