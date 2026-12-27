"""U-Net + ResNet34 baseline eğitim komutu."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.config import (
    BASELINE_IMAGE_HEIGHT,
    BASELINE_IMAGE_WIDTH,
    OUTPUTS_DIR,
    SEED,
)
from src.data.dataset import SeverstalDataset
from src.models.baseline import build_model, build_unet_resnet34
from src.training.losses import BCEDiceLoss
from src.training.metrics import SegmentationMetrics
from src.training.transforms import BaselineTransform
from src.training.weights import sqrt_negative_positive_weights


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deterministic_subset(dataset: Dataset, maximum: int | None, seed: int) -> Dataset:
    """Pilot bütçesi için aynı seed ile tekrar üretilebilir alt küme seç."""
    if maximum is None or maximum >= len(dataset):
        return dataset
    if maximum < 1:
        raise ValueError("Alt küme boyutu pozitif olmalıdır")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:maximum].tolist()
    return Subset(dataset, indices)


def make_loaders(
    batch_size: int,
    workers: int,
    image_height: int = BASELINE_IMAGE_HEIGHT,
    image_width: int = BASELINE_IMAGE_WIDTH,
    max_train_samples: int | None = None,
    max_validation_samples: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    common = {"batch_size": batch_size, "num_workers": workers, "pin_memory": True}
    train = SeverstalDataset(
        "train",
        transform=BaselineTransform(True, image_height=image_height, image_width=image_width),
    )
    validation = SeverstalDataset(
        "validation",
        transform=BaselineTransform(False, image_height=image_height, image_width=image_width),
    )
    train = deterministic_subset(train, max_train_samples, SEED)
    validation = deterministic_subset(validation, max_validation_samples, SEED + 1)
    return (
        DataLoader(train, shuffle=True, drop_last=True, **common),
        DataLoader(validation, shuffle=False, drop_last=False, **common),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    threshold: float = 0.5,
) -> dict[str, float | list[float]]:
    training = optimizer is not None
    model.train(training)
    metrics = SegmentationMetrics(threshold=threshold)
    loss_total = 0.0
    sample_count = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type, enabled=device.type == "cuda"
        ):
            logits = model(images)
            loss = criterion(logits, masks)
        if training:
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        metrics.update(logits.detach(), masks)
        loss_total += float(loss.detach()) * len(images)
        sample_count += len(images)
    result = metrics.compute()
    result["loss"] = loss_total / sample_count
    return result


def smoke_test() -> None:
    """Küçük tensörde model, loss ve backward zincirini CPU'da doğrula."""
    model = build_unet_resnet34(pretrained=False)
    images = torch.rand(1, 3, 64, 128)
    masks = torch.zeros(1, 4, 64, 128)
    masks[:, 1, 10:20, 30:50] = 1
    logits = model(images)
    loss = BCEDiceLoss()(logits, masks)
    loss.backward()
    print(f"smoke_ok shape={tuple(logits.shape)} loss={float(loss.detach()):.6f}")


def train(args: argparse.Namespace) -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Tam baseline eğitimi GPU gerektirir; yerelde --smoke-test kullanın")
    train_loader, validation_loader = make_loaders(
        args.batch_size,
        args.workers,
        args.image_height,
        args.image_width,
        args.max_train_samples,
        args.max_validation_samples,
    )
    model = build_model(args.architecture, pretrained=True).to(device)
    positive_weights = None
    positive_pixel_counts = None
    if args.class_weight_mode == "sqrt_neg_pos":
        positive_weights, positive_pixel_counts = sqrt_negative_positive_weights()
        positive_weights[1] *= args.class2_weight_scale
    elif args.class2_weight_scale != 1.0:
        raise ValueError("Class 2 weight scale requires sqrt_neg_pos mode")
    criterion = BCEDiceLoss(
        args.bce_weight,
        1 - args.bce_weight,
        positive_weights=positive_weights,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_balanced_dice = -1.0
    best_macro_dice = -1.0
    best_minority_dice = -1.0
    best_balanced_epoch = None
    best_macro_epoch = None
    best_minority_epoch = None
    epochs_without_improvement = 0
    started_at = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "seed": SEED,
        "model": args.architecture,
        "pretrained_encoder": True,
        "image_height": args.image_height,
        "image_width": args.image_width,
        "epochs_max": args.epochs,
        "early_stopping_patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "bce_weight": args.bce_weight,
        "dice_weight": 1 - args.bce_weight,
        "class_weight_mode": args.class_weight_mode,
        "class2_weight_scale": args.class2_weight_scale,
        "positive_weights": positive_weights,
        "train_positive_pixel_counts": positive_pixel_counts,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "checkpoint_selection": (
            "maximum validation macro Dice subject to Class 2 Dice > 0"
        ),
        "train_samples": len(train_loader.dataset),
        "validation_samples": len(validation_loader.dataset),
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
    }
    (args.output_dir / "baseline_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n"
    )
    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        validation_result = run_epoch(model, validation_loader, criterion, device)
        scheduler.step()
        record = {"epoch": epoch, "train": train_result, "validation": validation_result}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))
        macro_dice = float(validation_result["macro_dice"])
        minority_dice = float(validation_result["class_dice"][1])
        if macro_dice > best_macro_dice:
            best_macro_dice = macro_dice
            best_macro_epoch = epoch
            torch.save(model.state_dict(), args.output_dir / "baseline_best_macro.pth")
        if minority_dice > best_minority_dice:
            best_minority_dice = minority_dice
            best_minority_epoch = epoch
            torch.save(model.state_dict(), args.output_dir / "baseline_best_minority.pth")
        if minority_dice > 0 and macro_dice > best_balanced_dice:
            best_balanced_dice = macro_dice
            best_balanced_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), args.output_dir / "baseline_best.pth")
        else:
            epochs_without_improvement += 1
        (args.output_dir / "baseline_history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2) + "\n"
        )
        if epochs_without_improvement >= args.patience:
            print(
                "early_stopping "
                f"epoch={epoch} best_balanced_validation_macro_dice={best_balanced_dice:.6f}"
            )
            break
    run_summary = {
        "epochs_completed": len(history),
        "best_validation_macro_dice": best_balanced_dice,
        "best_balanced_epoch": best_balanced_epoch,
        "best_unrestricted_macro_dice": best_macro_dice,
        "best_unrestricted_macro_epoch": best_macro_epoch,
        "best_minority_dice": best_minority_dice,
        "best_minority_epoch": best_minority_epoch,
        "elapsed_seconds": time.perf_counter() - started_at,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / (1024**2),
        "best_checkpoint": str(args.output_dir / "baseline_best.pth"),
    }
    (args.output_dir / "baseline_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps({"summary": run_summary}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--architecture",
        choices=["unet_resnet34", "unetplusplus_resnet34", "fpn_resnet34",
                 "deeplabv3plus_resnet34", "linknet_resnet34"],
        default="unet_resnet34",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--class2-weight-scale", type=float, default=1.0)
    parser.add_argument(
        "--class-weight-mode",
        choices=["none", "sqrt_neg_pos"],
        default="none",
    )
    parser.add_argument("--image-height", type=int, default=BASELINE_IMAGE_HEIGHT)
    parser.add_argument("--image-width", type=int, default=BASELINE_IMAGE_WIDTH)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "baseline")
    args = parser.parse_args()
    smoke_test() if args.smoke_test else train(args)


if __name__ == "__main__":
    main()
