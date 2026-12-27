"""Aynı validation görüntülerinde iki segmentasyon checkpoint'ini karşılaştır."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SeverstalDataset
from src.models.baseline import build_model
from src.training.transforms import BaselineTransform


def model_from_checkpoint(
    path: Path, device: torch.device, architecture: str
) -> torch.nn.Module:
    model = build_model(architecture, pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def aggregate_dice(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=0)
    tp, fp, fn = totals.T
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def compare(
    first: Path, second: Path, output: Path, batch_size: int,
    first_architecture: str = "unet_resnet34",
    second_architecture: str = "unet_resnet34",
    *, split: str = "validation",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if split not in {"validation", "test"} or (split == "test" and output.exists()):
        raise ValueError("Invalid split or test result already exists")
    dataset = SeverstalDataset(split, transform=BaselineTransform(False))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    models = [
        model_from_checkpoint(first, device, first_architecture),
        model_from_checkpoint(second, device, second_architecture),
    ]
    records = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            truth = batch["mask"].bool()
            predictions = []
            for model in models:
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    predictions.append(torch.sigmoid(model(images)).cpu() >= 0.5)
            for index, image_id in enumerate(batch["image_id"]):
                target = truth[index]
                model_counts = []
                model_dice = []
                for prediction in predictions:
                    pred = prediction[index]
                    dims = (1, 2)
                    tp = (pred & target).sum(dim=dims).numpy()
                    fp = (pred & ~target).sum(dim=dims).numpy()
                    fn = (~pred & target).sum(dim=dims).numpy()
                    counts = np.stack([tp, fp, fn], axis=1).astype(np.int64)
                    model_counts.append(counts.tolist())
                    model_dice.append(
                        (2 * tp / np.maximum(2 * tp + fp + fn, 1)).tolist()
                    )
                records.append({"image_id": image_id, "counts": model_counts,
                                "dice": model_dice,
                                "class2_present": bool(target[1].any())})

    counts = np.asarray([record["counts"] for record in records], dtype=np.int64)
    dice = np.asarray([record["dice"] for record in records])
    global_dice = [aggregate_dice(counts[:, model]) for model in range(2)]
    class2_indices = np.asarray([record["class2_present"] for record in records])
    rng = np.random.default_rng(42)
    bootstrap_macro = []
    bootstrap_class2 = []
    for _ in range(2000):
        sample = rng.integers(0, len(records), len(records))
        differences = [aggregate_dice(counts[sample, model]) for model in range(2)]
        delta = differences[1] - differences[0]
        bootstrap_macro.append(float(delta.mean()))
        bootstrap_class2.append(float(delta[1]))
    positive_deltas = dice[class2_indices, 1, 1] - dice[class2_indices, 0, 1]
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "split": split, "samples": len(records),
        "checkpoints": [str(first), str(second)],
        "architectures": [first_architecture, second_architecture],
        "global_class_dice": [values.tolist() for values in global_dice],
        "global_macro_dice": [float(values.mean()) for values in global_dice],
        "delta_macro_dice": float((global_dice[1] - global_dice[0]).mean()),
        "delta_class2_dice": float(global_dice[1][1] - global_dice[0][1]),
        "bootstrap_95pct_delta_macro": np.quantile(bootstrap_macro, [0.025, 0.975]).tolist(),
        "bootstrap_95pct_delta_class2": np.quantile(bootstrap_class2, [0.025, 0.975]).tolist(),
        "class2_positive_images": int(class2_indices.sum()),
        "class2_image_wins": int((positive_deltas > 0).sum()),
        "class2_image_losses": int((positive_deltas < 0).sum()),
        "class2_image_ties": int((positive_deltas == 0).sum()),
        "class2_complete_misses": [
            int(((counts[class2_indices, model, 1, 0] == 0)).sum())
            for model in range(2)
        ],
        "class2_false_alarm_negative_images": [
            int((counts[~class2_indices, model, 1, 1] > 0).sum())
            for model in range(2)
        ],
        "records": records,
        "local_test_used": split == "test",
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--first-architecture", default="unet_resnet34")
    parser.add_argument("--second-architecture", default="unet_resnet34")
    args = parser.parse_args()
    summary = compare(
        args.first, args.second, args.output, args.batch_size,
        args.first_architecture, args.second_architecture,
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "records"},
                     indent=2))
