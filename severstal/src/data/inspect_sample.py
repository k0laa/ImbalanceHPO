"""Gerçek görüntü ve RLE maskelerini tek PNG üzerinde görsel olarak doğrula."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from src.config import OUTPUTS_DIR
from src.data.dataset import SeverstalDataset

COLORS = torch.tensor(
    [
        [1.0, 0.1, 0.1],
        [0.1, 1.0, 0.1],
        [0.1, 0.4, 1.0],
        [1.0, 0.8, 0.1],
    ]
)


def overlay(image: torch.Tensor, mask: torch.Tensor, class_index: int) -> torch.Tensor:
    """Tek sınıf maskesini renkli ve yarı saydam biçimde görüntü üzerine bindir."""
    alpha = 0.55 * mask[class_index].unsqueeze(0)
    color = COLORS[class_index].view(3, 1, 1)
    return image * (1 - alpha) + color * alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "mask_inspection.png")
    args = parser.parse_args()

    dataset = SeverstalDataset(args.split)
    sample = dataset[args.index]
    image = sample["image"]
    mask = sample["mask"]
    panels = [image] + [overlay(image, mask, class_index) for class_index in range(4)]
    grid = make_grid(panels, nrow=1, padding=4, pad_value=1.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, args.output)
    pixels = [int(mask[index].sum()) for index in range(4)]
    print(f"image_id={sample['image_id']} mask_pixels={pixels} output={args.output}")


if __name__ == "__main__":
    main()
