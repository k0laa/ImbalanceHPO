"""Evaluate a coarse-to-fine cascade on saved grouped out-of-fold predictions."""

import json
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from src.config import OUTPUTS_DIR
from src.data.dataset import SeverstalDataset
from src.models.baseline import build_unet_resnet34
from src.training.groupcv_tiles import OUT as CV
from src.training.groupcv_tiles import STARTS, save
from src.training.transforms import BaselineTransform

OUT = OUTPUTS_DIR / "cascade_cv_v1"
# Disjoint cores cut halfway through the overlap of the four native windows.
EDGES = [0, *[(a + 512 + b) // 2 for a, b in zip(STARTS[:-1], STARTS[1:], strict=True)], 1600]
GATES = list(product((0.25, 0.50), (0, 64)))
BLENDS = list(product((0.4, 0.7), (0.45, 0.55)))
REVIEWS = [None, *product((0.75, 0.9), (64, 256), (0.2, 0.5))]


def infer_counts(mask, truth):
    return torch.stack([mask.sum((-2, -1)), (mask & truth).sum((-2, -1))], dim=-1)


@torch.inference_mode()
def collect(k):
    dest = OUT / f"fold{k}.npz"
    if dest.exists():
        return
    models = []
    for arm in ("b1", "tile_resnet34"):
        model = build_unet_resnet34(False).cuda().eval()
        model.load_state_dict(
            torch.load(CV / f"fold{k}_{arm}" / "epoch20.pth", map_location="cpu", weights_only=True)
        )
        models.append(model)
    data = SeverstalDataset("validation", manifest_path=CV / f"fold_{k}.csv")
    buf = {key: [] for key in ["truth", "base", "gate", "blend", "review", "iou"]}
    ids = []
    resize, native = BaselineTransform(False), BaselineTransform(False, image_width=1600)
    for batch in DataLoader(data, batch_size=4, num_workers=2):
        x, y = batch["image"].cuda(), batch["mask"].cuda()
        truth = y.bool()
        with torch.autocast("cuda"):
            b = F.interpolate(
                models[0](resize(x, y)[0]).float().sigmoid(), size=(256, 1600), mode="nearest"
            )
            full = native(x, y)[0]
            fine = torch.cat(
                [
                    models[1](full[..., s : s + 512]).float().sigmoid()[..., left - s : r - s]
                    for s, left, r in zip(STARTS, EDGES[:-1], EDGES[1:], strict=True)
                ],
                dim=-1,
            )
        bm = b >= 0.5
        base = infer_counts(bm, truth)
        gates = []
        blends = []
        for left, r in zip(EDGES[:-1], EDGES[1:], strict=True):
            gates.append(
                torch.stack(
                    [
                        b[..., max(0, left - margin) : min(1600, r + margin)].amax((-2, -1)) >= t
                        for t, margin in GATES
                    ],
                    dim=1,
                )
            )
            blends.append(
                torch.stack(
                    [
                        infer_counts(
                            (1 - w) * b[..., left:r] + w * fine[..., left:r] >= t,
                            truth[..., left:r],
                        )
                        for w, t in BLENDS
                    ],
                    dim=1,
                )
            )
        a = bm[:, 1]
        f = fine[:, 1] >= 0.5
        iou = (a & f).sum((1, 2)) / (a | f).sum((1, 2)).clamp_min(1)
        review = torch.stack(
            [infer_counts((fine[:, 1] >= t) & ~a, truth[:, 1]) for t in (0.75, 0.9)], dim=1
        )
        for key, value in zip(
            buf,
            [truth.sum((-2, -1)), base, torch.stack(gates, 1), torch.stack(blends, 1), review, iou],
            strict=True,
        ):
            buf[key].append(value.cpu().numpy())
        ids.extend(batch["image_id"])
    arrays = {key: np.concatenate(v) for key, v in buf.items()}
    pred, hit = arrays["base"].sum(0).T
    np.testing.assert_array_equal(
        np.stack([hit, pred - hit, arrays["truth"].sum(0) - hit], 1),
        json.loads((CV / f"fold{k}_b1/validation.json").read_text())["counts"],
    )
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids, **arrays)
    tmp.replace(dest)
    print("Cached fold", k, flush=True)


def stats(pred, truth, extra, extra_hit):
    pixels, hit = pred.sum(0).T
    totals = truth.sum(0)
    pos = truth[:, 1] > 0
    base_hit = pred[:, 1, 1] > 0
    marked = pred[:, 1, 0] > 0
    return dict(
        images=len(pos),
        positive=int(pos.sum()),
        truth=totals.tolist(),
        pixels=pixels.tolist(),
        hit=hit.tolist(),
        alerts=int(extra.sum()),
        rescued=int((~base_hit & extra_hit).sum()),
        misses=int((pos & ~(base_hit | extra_hit)).sum()),
        false_alarms=int((~pos & (marked | extra)).sum()),
    )


def metrics(s):
    dice = 2 * np.array(s["hit"]) / np.maximum(1, np.array(s["pixels"]) + s["truth"])
    return dict(macro=float(dice.mean()), class2=float(dice[1]), **s)


def summarize():
    rows = {n: [] for n in ["B1", "two_stage", "joint_without_review", "joint_with_review"]}
    choices = []
    for k in range(3):
        z = np.load(OUT / f"fold{k}.npz")
        truth = z["truth"]
        base = z["base"]
        frame = pd.read_csv(CV / f"fold_{k}.csv").set_index("image_id").loc[z["ids"]]
        assert (frame.split == "validation").all()
        allpred = {"B1": base}
        gate, blend = z["gate"], z["blend"]
        for g in range(len(GATES)):
            for w in range(len(BLENDS)):
                allpred[(g, w)] = (gate[:, :, g, :, None] * blend[:, :, w]).sum(1)
        zero = np.zeros(len(base), bool)
        flags = {None: (zero, zero)}
        review = z["review"]
        iou = z["iou"]
        for t, ar, j in REVIEWS[1:]:
            n, h = review[:, int(t == 0.9)].T
            alert = ((base[:, 1, 0] == 0) | (iou < j)) & (n >= ar)
            flags[t, ar, j] = (alert, alert & (h > 0))
        for half, (cal, ev) in enumerate(
            StratifiedGroupKFold(2, shuffle=True, random_state=314).split(
                frame, frame.class_2, frame.group
            )
        ):

            def measure(m, r, ix, flags=flags, allpred=allpred, truth=truth):
                a, h = flags[r]
                return metrics(stats(allpred[m][ix], truth[ix], a[ix], h[ix]))

            ref = measure("B1", None, cal)

            def choose(reviews, allpred=allpred, cal=cal, ref=ref):
                best = None
                for m in allpred:
                    for r in reviews:
                        v = measure(m, r, cal)
                        if v["false_alarms"] - ref["false_alarms"] > 0.01 * (
                            v["images"] - v["positive"]
                        ):
                            continue
                        if v["macro"] + 1e-12 < ref["macro"]:
                            continue
                        key = (
                            -v["misses"],
                            v["macro"],
                            v["class2"],
                            -v["false_alarms"],
                            -v["alerts"],
                        )
                        if best is None or key > best[0]:
                            best = (key, m, r)
                return best[1:]

            two, _ = choose([None])
            joint, rule = choose(REVIEWS)

            def explain(m):
                if m == "B1":
                    return "B1"
                return dict(
                    zip(
                        ("coarse_threshold", "margin", "fine_weight", "mask_threshold"),
                        GATES[m[0]] + BLENDS[m[1]],
                        strict=True,
                    )
                )

            choices.append(
                dict(fold=k, half=half, two=explain(two), joint=explain(joint), review=rule)
            )
            for name, m, r in [
                ("B1", "B1", None),
                ("two_stage", two, None),
                ("joint_without_review", joint, None),
                ("joint_with_review", joint, rule),
            ]:
                rows[name].append(measure(m, r, ev))
    pooled = {}
    for name, parts in rows.items():
        pooled[name] = metrics(
            {
                k: np.sum([p[k] for p in parts], axis=0).tolist()
                for k in parts[0]
                if k not in ("macro", "class2")
            }
        )
    save(OUT / "results.json", dict(pooled=pooled, choices=choices, held_out_halves=rows))
    print(json.dumps(pooled), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    save(
        OUT / "protocol.json",
        dict(
            gates=GATES,
            blends=BLENDS,
            reviews=REVIEWS,
            seed=314,
            selection=(
                "Calibration macro >= B1; additional negative-image alarms <=1 per 100; "
                "minimize misses, then maximize mask macro and class-2 Dice."
            ),
            review=(
                "Class 2: coarse empty or coarse/fine IoU below cutoff; confidence and "
                "minimum size applied to fine evidence outside coarse mask. Alert does "
                "not edit the segmentation."
            ),
            checkpoint="Grouped CV recipe 0, epoch 20, B1 and tiled ResNet34.",
        ),
    )
    for fold in range(3):
        collect(fold)
    summarize()
