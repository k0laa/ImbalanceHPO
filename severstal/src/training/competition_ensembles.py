"""Validation-only comparison inspired by Kaggle Severstal write-up 114254."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import OUTPUTS_DIR
from src.data.dataset import SeverstalDataset, build_mask
from src.training.compare_models import aggregate_dice, model_from_checkpoint
from src.training.transforms import BaselineTransform


def filtered(prob):
    masks = (prob >= 0.55).cpu().numpy().astype("uint8")
    for image in masks:
        for mask, original_min in zip(image, (600, 600, 900, 2000), strict=True):
            if mask.sum() < original_min * 512 / 1600:
                mask.fill(0)
            elif mask.any():
                _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                keep = stats[:, cv2.CC_STAT_AREA] >= 48
                keep[0] = False
                mask[:] = keep[labels]
    return torch.from_numpy(masks).to(prob.device).bool()


def main():
    refs = [
        json.loads(p.read_text())
        for p in (
            OUTPUTS_DIR / "hpo/stage3_anchored/paired_b1_trial12.json",
            OUTPUTS_DIR / "architecture/fpn_resnet34_b1_settings/paired_vs_b1.json",
            OUTPUTS_DIR / "architecture/deeplabv3plus_resnet34_b1_settings/paired_vs_b1.json",
        )
    ]
    models = [
        model_from_checkpoint(
            Path(r["checkpoints"][1]), torch.device("cuda"), r["architectures"][1]
        )
        for r in refs
    ]
    data = SeverstalDataset("validation", transform=BaselineTransform(False))
    rows = {}
    with torch.inference_mode():
        for batch in DataLoader(data, batch_size=8, num_workers=2):
            x = batch["image"].cuda()
            orig = (
                torch.from_numpy(
                    np.stack([build_mask(i, data.annotations) for i in batch["image_id"]])
                )
                .cuda()
                .bool()
            )
            truth = batch["mask"].cuda().bool()
            with torch.autocast("cuda"):
                raw = [m(x).sigmoid().float() for m in models]
                votes = [p.clone() for p in raw[:2]]
                for axis in (2, 3):
                    for k in range(2):
                        votes[k] += models[k](x.flip([axis])).sigmoid().float().flip([axis])
            tta = (votes[0] + votes[1]) / 6
            masks = dict(
                unet=raw[0] >= 0.5,
                equal_previous=(raw[0] + raw[2]) >= 1,
                unet_fpn=(raw[0] + raw[1]) >= 1,
                majority_three=sum((p >= 0.5).int() for p in raw) >= 2,
                unet_fpn_tta=tta >= 0.5,
                winner_filters=filtered(tta),
            )
            for name, m in masks.items():
                native = F.interpolate(m.float(), size=(256, 1600), mode="nearest").bool()
                tp = (native & orig).sum((2, 3))
                den = native.sum((2, 3)) + orig.sum((2, 3))
                dice = torch.where(den > 0, 2 * tp / den.clamp_min(1), 1.0)
                counts = torch.stack(
                    [v.sum((2, 3)) for v in (m & truth, m & ~truth, ~m & truth)], -1
                )
                entry = rows.setdefault(name, [[], []])
                entry[0].append(counts.cpu().numpy())
                entry[1].append(dice.cpu().numpy())
    out = {}
    for name, (counts, dice) in rows.items():
        c = np.concatenate(counts)
        pos = c[:, 1, 0] + c[:, 1, 2] > 0
        ds = aggregate_dice(c)
        out[name] = dict(
            global_macro=float(ds.mean()),
            class2=float(ds[1]),
            missed=int((pos & (c[:, 1, 0] == 0)).sum()),
            false_alarms=int((~pos & (c[:, 1, 1] > 0)).sum()),
            native_pair_dice=float(np.concatenate(dice).mean(dtype=np.float64)),
        )
    assert abs(out["equal_previous"]["global_macro"] - 0.6223760664) < 1e-7
    path = OUTPUTS_DIR / "ensemble/competition_ensembles_validation.json"
    path.write_text(json.dumps(dict(split="validation", samples=len(data), models=out), indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
