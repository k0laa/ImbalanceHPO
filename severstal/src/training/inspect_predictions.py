"""B1'in validation üzerindeki Class 2 hatalarını görselleştir."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SeverstalDataset
from src.models.baseline import build_unet_resnet34
from src.training.transforms import IMAGENET_MEAN, IMAGENET_STD, BaselineTransform


def inspect(checkpoint: Path, output_dir: Path, batch_size: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SeverstalDataset("validation", transform=BaselineTransform(False))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    model = build_unet_resnet34(pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    cases = {"best": None, "miss": None, "false_alarm": None}
    records = []
    positive_cases = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                probabilities = torch.sigmoid(model(images))[:, 1].float().cpu()
            truth = batch["mask"][:, 1].bool()
            predicted = probabilities >= 0.5
            for index, image_id in enumerate(batch["image_id"]):
                gt = truth[index]
                pred = predicted[index]
                tp = int((gt & pred).sum())
                fp = int((~gt & pred).sum())
                fn = int((gt & ~pred).sum())
                dice = 2 * tp / max(2 * tp + fp + fn, 1)
                positions = gt.nonzero()
                box = None
                if len(positions):
                    box = [int(positions[:, 1].min()), int(positions[:, 0].min()),
                           int(positions[:, 1].max()), int(positions[:, 0].max())]
                record = {"image_id": image_id, "gt_pixels": int(gt.sum()),
                          "pred_pixels": int(pred.sum()), "tp": tp, "fp": fp,
                          "fn": fn, "dice": dice, "gt_box_xyxy": box,
                          "max_probability": float(probabilities[index].max()),
                          "mean_probability_on_gt": (
                              float(probabilities[index][gt].mean()) if gt.any() else None
                          )}
                records.append(record)
                candidate = (record, batch["image"][index].clone(),
                             gt.clone(), pred.clone(), probabilities[index].clone())
                if record["gt_pixels"] > 0:
                    positive_cases.append(candidate)
                if record["gt_pixels"] > 0 and (
                    cases["best"] is None or dice > cases["best"][0]["dice"]
                ):
                    cases["best"] = candidate
                if record["gt_pixels"] > 0 and (
                    cases["miss"] is None or fn > cases["miss"][0]["fn"]
                ):
                    cases["miss"] = candidate
                if record["gt_pixels"] == 0 and (
                    cases["false_alarm"] is None or fp > cases["false_alarm"][0]["fp"]
                ):
                    cases["false_alarm"] = candidate

    output_dir.mkdir(parents=True, exist_ok=True)
    mean = np.array(IMAGENET_MEAN)[:, None, None]
    std = np.array(IMAGENET_STD)[:, None, None]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
    selected = {}
    for row, (label, candidate) in enumerate(cases.items()):
        assert candidate is not None
        record, image, gt, pred, probability = candidate
        selected[label] = record
        rgb = np.clip((image.numpy() * std + mean).transpose(1, 2, 0), 0, 1)
        views = [rgb, gt.numpy(), pred.numpy(), probability.numpy()]
        titles = ["Görüntü", "Gerçek Class 2", "Tahmin Class 2", "Olasılık"]
        for col, (view, title) in enumerate(zip(views, titles, strict=True)):
            axes[row, col].imshow(view, cmap=None if col == 0 else "magma",
                                  vmin=None if col == 0 else 0,
                                  vmax=None if col == 0 else 1, aspect="auto")
            axes[row, col].set_title(f"{label}: {title}")
            axes[row, col].axis("off")
        axes[row, 0].set_xlabel(f"{record['image_id']}  Dice={record['dice']:.3f}")
    fig.savefig(output_dir / "class2_cases.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(5, 5, figsize=(20, 13), constrained_layout=True)
    for axis, candidate in zip(axes.flat, positive_cases, strict=True):
        record, image, gt, pred, _ = candidate
        rgb = np.clip((image.numpy() * std + mean).transpose(1, 2, 0), 0, 1)
        axis.imshow(rgb, aspect="auto")
        overlay = np.zeros((*gt.shape, 4), dtype=np.float32)
        overlay[gt.numpy()] = (0, 1, 0, 0.45)
        overlay[pred.numpy()] = (1, 0, 0, 0.35)
        overlay[(gt & pred).numpy()] = (1, 1, 0, 0.55)
        axis.imshow(overlay, aspect="auto")
        axis.set_title(f"{record['image_id']}  Dice={record['dice']:.2f}")
        axis.axis("off")
    fig.savefig(output_dir / "class2_all_25.png", dpi=150)
    plt.close(fig)
    (output_dir / "class2_cases.json").write_text(
        json.dumps({"split": "validation", "selected": selected,
                    "positive_records": [case[0] for case in positive_cases],
                    "positive_images": sum(r["gt_pixels"] > 0 for r in records),
                    "false_alarm_negative_images": sum(
                        r["gt_pixels"] == 0 and r["pred_pixels"] > 0 for r in records
                    )}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    inspect(args.checkpoint, args.output_dir, args.batch_size)
