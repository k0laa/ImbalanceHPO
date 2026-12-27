"""Evaluate a frozen equal-probability ensemble on the Severstal validation split."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import OUTPUTS_DIR
from src.data.dataset import SeverstalDataset
from src.training.compare_models import aggregate_dice, model_from_checkpoint
from src.training.transforms import BaselineTransform


def main():
    inputs = [
        OUTPUTS_DIR / "hpo/stage3_anchored/paired_b1_trial12.json",
        OUTPUTS_DIR / "architecture/deeplabv3plus_resnet34_b1_settings/paired_vs_b1.json",
    ]
    references = [json.loads(path.read_text()) for path in inputs]
    device = torch.device("cuda")
    paths = [Path(r["checkpoints"][1]).resolve() for r in references]
    models = [
        model_from_checkpoint(path, device, r["architectures"][1])
        for path, r in zip(paths, references, strict=True)
    ]
    data = SeverstalDataset("validation", transform=BaselineTransform(False))
    loader = DataLoader(data, batch_size=8, shuffle=False, num_workers=2)
    counts, ids = [], []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            truth = batch["mask"].to(device).bool()
            with torch.autocast("cuda"):
                probs = [m(images).sigmoid().float() for m in models]
            rows = []
            for prob in [*probs, (probs[0] + probs[1]) / 2]:
                pred = prob >= 0.5
                rows.append(
                    torch.stack(
                        [mask.sum((2, 3)) for mask in (pred & truth, pred & ~truth, ~pred & truth)],
                        -1,
                    )
                )
            counts.append(torch.stack(rows, 1).cpu().numpy())
            ids.extend(batch["image_id"])
    counts = np.concatenate(counts)
    for j, ref in enumerate(references):
        assert ids == [r["image_id"] for r in ref["records"]]
        np.testing.assert_array_equal(counts[:, j], [r["counts"][1] for r in ref["records"]])
    result = dict(
        split="validation",
        samples=len(ids),
        threshold=0.5,
        weights=[0.5, 0.5],
        checkpoints=[str(p) for p in paths],
        models={},
    )
    pos = counts[:, 0, 1, [0, 2]].sum(axis=1) > 0
    result["class2_positive"] = int(pos.sum())
    for j, name in enumerate(["unet", "deeplab", "ensemble"]):
        dice = aggregate_dice(counts[:, j])
        result["models"][name] = dict(
            macro=float(dice.mean()),
            dice=dice.tolist(),
            misses=[ids[i] for i in np.flatnonzero(pos & (counts[:, j, 1, 0] == 0))],
            false_alarms=[ids[i] for i in np.flatnonzero(~pos & (counts[:, j, 1, 1] > 0))],
        )
    delta = []
    rng = np.random.default_rng(42)
    for _ in range(2000):
        ix = rng.integers(len(ids), size=len(ids))
        diff = aggregate_dice(counts[ix, 2]) - aggregate_dice(counts[ix, 0])
        delta.append([diff.mean(), diff[1]])
    result["paired_95pct_vs_unet_macro_and_class2"] = np.quantile(
        delta, [0.025, 0.975], axis=0
    ).tolist()
    target = OUTPUTS_DIR / "ensemble/validation_equal_weights.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
