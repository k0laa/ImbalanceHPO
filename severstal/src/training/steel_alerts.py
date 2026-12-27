"""Grouped cross-fitted class-2 error analysis and calibrated secondary review alerts."""

import argparse
import json
from itertools import product

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from src.config import OUTPUTS_DIR, SEED
from src.data.dataset import SeverstalDataset
from src.models.baseline import build_unet_resnet34
from src.training.groupcv_tiles import OUT as CV
from src.training.groupcv_tiles import STARTS, Views, save
from src.training.losses import BCEDiceLoss
from src.training.train_baseline import run_epoch, set_seed
from src.training.transforms import BaselineTransform
from src.training.weights import sqrt_negative_positive_weights

OUT = OUTPUTS_DIR / "class2_alerts_v1"
# Frozen before looking at results: training recipes (lr, BCE share, C2 weight multiplier).
RECIPES = [(3e-4, 0.5, 1.0), (1.5e-4, 0.6, 0.75), (2.2e-4, 0.7, 1.25)]
THRESH = (0.5, 0.6, 0.7, 0.8, 0.9)
AREAS = (16, 64, 256, 1024)
ARMS = ("b1", "tile_resnet34")


def features(mask):
    if not mask.any():
        return 0, 0.0
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    component = (lab == 1 + np.argmax(stats[1:, 4])).astype("uint8")
    points = cv2.findNonZero(component)
    return int(mask.sum()), float(min(cv2.minAreaRect(points)[1]) + 1)


def train_new(manifest, tiled, path, recipe):
    set_seed(SEED)
    data = Views(manifest, tiled)
    loader = DataLoader(
        data,
        batch_size=8,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    model = build_unet_resnet34().cuda()
    weights, _ = sqrt_negative_positive_weights(manifest_path=manifest)
    lr, bce, scale = RECIPES[recipe]
    weights[1] *= scale
    loss = BCEDiceLoss(bce, 1 - bce, positive_weights=weights).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
    scaler = torch.amp.GradScaler("cuda")
    def log_first_step(optimizer, args, kwargs):
        nonlocal first_step
        if first_step:
            print(f"First optimizer step completed: {path.stem}", flush=True)
            first_step = False

    first_step = True
    hook = opt.register_step_post_hook(log_first_step)
    for e in range(20):
        data.epoch = e
        stats = run_epoch(model, loader, loss, torch.device("cuda"), opt, scaler)
        if e == 0:
            hook.remove()
        sched.step()
        save(path.with_suffix(".json"), dict(epoch=e + 1, loss=stats["loss"]))
    temp = path.with_suffix(".part")
    torch.save(model.state_dict(), temp)
    temp.replace(path)


def collect(k, arm, recipe):
    dest = OUT / f"fold{k}_{arm}_r{recipe}"
    target = dest.with_suffix(".csv")
    if target.exists():
        return pd.read_csv(target)
    tiled = arm == ARMS[1]
    manifest = CV / f"fold_{k}.csv"
    path = dest.with_suffix(".pth") if recipe else CV / f"fold{k}_{arm}" / "epoch20.pth"
    if recipe and not path.exists():
        train_new(manifest, tiled, path, recipe)
    return predict(manifest, tiled, path, target, recipe)


@torch.inference_mode()
def predict(manifest, tiled, path, target, recipe):
    model = build_unet_resnet34(False).cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    trans = BaselineTransform(False, image_width=1600 if tiled else 512)
    rows = []
    for batch in DataLoader(
        SeverstalDataset("validation", manifest_path=manifest), batch_size=4, num_workers=2
    ):
        x, y = batch["image"].cuda(), batch["mask"].cuda()
        x = trans(x, y)[0]
        truth = y[:, 1].bool()
        with torch.autocast("cuda"):
            if tiled:
                prob = torch.zeros_like(y[:, 1])
                n = torch.zeros(1600, device="cuda")
                for s in STARTS:
                    prob[..., s : s + 512] += model(x[..., s : s + 512])[:, 1].float().sigmoid()
                    n[s : s + 512] += 1
                prob /= n
            else:
                prob = F.interpolate(
                    model(x)[:, 1:2].float().sigmoid(), size=(256, 1600), mode="nearest"
                )[:, 0]
        nums = []
        for t in THRESH:
            m = prob >= t
            nums.extend([m.sum((1, 2)), (m & truth).sum((1, 2))])
        nums = torch.stack(nums, 1).cpu().numpy()
        for name, mask, val in zip(batch["image_id"], truth.cpu().numpy(), nums, strict=True):
            area, width = features(mask.astype("uint8"))
            row = dict(image_id=name, area=area, width=width)
            for i in range(len(THRESH)):
                row[f"n{i}"], row[f"h{i}"] = map(int, val[2 * i : 2 * i + 2])
            rows.append(row)
    df = pd.DataFrame(rows)
    if not recipe:
        old = json.loads((path.parent / "validation.json").read_text())["counts"][1]
        tp = int(df.h0.sum())
        assert old == [tp, int(df.n0.sum()) - tp, int(df.area.sum()) - tp]
    tmp = target.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(target)
    return df


def metrics(frame):
    pos = frame.area > 0
    tp = int(frame.hit.sum())
    n = int(frame.pixels.sum())
    a = int(frame.area.sum())
    return dict(
        images=len(frame),
        positive=int(pos.sum()),
        dice=2 * tp / max(n + a, 1),
        precision=tp / max(n, 1),
        recall=tp / max(a, 1),
        misses=int((pos & (frame.hit == 0)).sum()),
    )


def analyze(tag, R):
    alerts = []
    thresholds = []
    errors = []
    choices = []
    for k in range(3):
        manifest = (
            pd.read_csv(CV / f"fold_{k}.csv").query("split=='validation'").set_index("image_id")
        )
        tables = [
            [collect(k, arm, r).set_index("image_id").loc[manifest.index] for r in R]
            for arm in ARMS
        ]
        b, t = tables[0][0], tables[1][0]
        for i in range(len(THRESH)):
            thresholds.append(
                pd.DataFrame(dict(area=t.area, hit=t[f"h{i}"], pixels=t[f"n{i}"], t=i))
            )
        positive = b.area > 0
        errors.append(
            pd.DataFrame(dict(fold=k, area=b.area, width=b.width, b_hit=b.h0 > 0, t_hit=t.h0 > 0))[
                positive
            ]
        )
        split = StratifiedGroupKFold(2, shuffle=True, random_state=314)
        for half, (cal, ev) in enumerate(split.split(manifest, manifest.class_2, manifest.group)):
            best = None
            # Joint finite grid HPO for both training recipes, supplemental score and area.
            for rb, rt, i, area in product(R, R, range(len(THRESH)), AREAS):
                base = tables[0][rb].iloc[cal]
                tile = tables[1][rt].iloc[cal]
                pos = base.area.to_numpy() > 0
                occupied = base.n0.to_numpy() > 0
                alert = (~occupied) & (tile[f"n{i}"].to_numpy() >= area)
                extra = int((alert & ~pos).sum())
                neg = int((~pos).sum())
                if extra > neg * 0.01:
                    continue
                correct = (base.h0.to_numpy() > 0) | (alert & (tile[f"h{i}"].to_numpy() > 0))
                dice = 2 * base.h0.sum() / max(base.n0.sum() + base.area.sum(), 1)
                key = (int(correct.sum()), float(dice), -int(((occupied | alert) & ~pos).sum()))
                if best is None or key > best[0]:
                    best = (key, rb, rt, i, area)
            # No-alert fallback competes on identical terms.
            for rb in R:
                base = tables[0][rb].iloc[cal]
                neg = base.area == 0
                key = (
                    int((base.h0 > 0).sum()),
                    float(2 * base.h0.sum() / max(base.n0.sum() + base.area.sum(), 1)),
                    -int(((base.n0 > 0) & neg).sum()),
                )
                if best is None or key >= best[0]:
                    best = (key, rb, 0, 0, 10**9)
            _, rb, rt, i, ar = best
            base = tables[0][rb].iloc[ev]
            tile = tables[1][rt].iloc[ev]
            alert = (base.n0 == 0) & (tile[f"n{i}"] >= ar)
            # Independent mask-only threshold selection, on the calibration half.
            best_i = max(
                range(len(THRESH)),
                key=lambda j: (
                    2
                    * t.iloc[cal][f"h{j}"].sum()
                    / max(t.iloc[cal][f"n{j}"].sum() + t.iloc[cal].area.sum(), 1)
                ),
            )
            choices.append(
                dict(
                    fold=k,
                    half=half,
                    base_recipe=rb,
                    tile_recipe=rt,
                    threshold=THRESH[i],
                    min_pixels=ar,
                    mask_threshold=THRESH[best_i],
                )
            )
            alerts.append(
                pd.DataFrame(
                    dict(
                        fold=k,
                        half=half,
                        area=base.area,
                        base_hit=base.h0 > 0,
                        base_pixels=base.n0,
                        base_tp=base.h0,
                        ref_hit=b.loc[base.index].h0 > 0,
                        ref_pixels=b.loc[base.index].n0,
                        alert=alert,
                        rescued=alert & (tile[f"h{i}"] > 0),
                        pixels=t.loc[base.index][f"n{best_i}"],
                        hit=t.loc[base.index][f"h{best_i}"],
                    )
                )
            )
    a = pd.concat(alerts)
    assert a.index.is_unique and len(a) == 11311
    e = pd.concat(errors)
    th = pd.concat(thresholds)
    positive = a.area > 0
    negative = ~positive
    a.to_csv(OUT / f"{tag}_image_results.csv")
    e.to_csv(OUT / "positive_size.csv")

    def size(frame):
        return (
            dict(
                n=len(frame),
                median_pixels=float(frame.area.median()),
                median_width=float(frame.width.median()),
            )
            if len(frame)
            else dict(n=0)
        )

    result = dict(
        recipes=RECIPES[: len(R)],
        choices=choices,
        threshold_sweep={str(THRESH[i]): metrics(g) for i, g in th.groupby("t")},
        crossfit_tile=metrics(a),
        sizes={
            f"base_{u}_tile_{v}": size(e[(e.b_hit == u) & (e.t_hit == v)])
            for u, v in product((False, True), repeat=2)
        },
        images=len(a),
        positives=int(positive.sum()),
        baseline_original_misses=int((positive & ~a.ref_hit).sum()),
        selected_base_misses=int((positive & ~a.base_hit).sum()),
        rescued=int(a.rescued.sum()),
        combined_misses=int((positive & ~(a.base_hit | a.rescued)).sum()),
        extra_alerts=int(a.alert.sum()),
        extra_false_alarms=int((negative & a.alert).sum()),
        false_per_100_neg=100 * (negative & a.alert).sum() / negative.sum(),
        combined_false_alarms=int((negative & ((a.base_pixels > 0) | a.alert)).sum()),
        original_false_alarms=int((negative & (a.ref_pixels > 0)).sum()),
    )
    save(OUT / f"{tag}.json", result)
    print(tag, result["rescued"], result["extra_false_alarms"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hpo", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    analyze("model_hpo" if args.hpo else "existing_models", range(3 if args.hpo else 1))
