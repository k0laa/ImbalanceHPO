"""Three matched folds on the original development images; score epoch 20 at native resolution."""

import argparse
import hashlib
import json
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from src.config import DEFAULT_DATA_DIR, OUTPUTS_DIR, SEED, SPLIT_PATH
from src.data.dataset import SeverstalDataset
from src.models.baseline import build_unet_resnet34
from src.training.losses import BCEDiceLoss
from src.training.train_baseline import run_epoch, set_seed
from src.training.transforms import BaselineTransform
from src.training.weights import sqrt_negative_positive_weights

OUT = OUTPUTS_DIR / "groupcv_tiles_v1"
STARTS = (0, 368, 736, 1088)
ARMS = ("b1", "tile_resnet34", "tile_efficientnet_b3")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def groups(ids):
    # Five blocks guarantee candidate retrieval for <=4 differing hash bits.
    parent = list(range(len(ids)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets, hashes, vectors = defaultdict(list), [], []
    for i, name in enumerate(ids):
        im = cv2.imread(str(DEFAULT_DATA_DIR / "train_images" / name), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(name)
        thumb = cv2.resize(im, (64, 16), interpolation=cv2.INTER_AREA).astype("float32").ravel()
        centered = thumb - thumb.mean()
        vec = centered / max(np.linalg.norm(centered), 1e-8)
        t = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA)
        h = int.from_bytes(np.packbits(t[:, 1:] > t[:, :-1]).tobytes(), "big")
        keys = [(k, (h >> (13 * k)) & 8191) for k in range(5)]
        for j in {j for key in keys for j in buckets[key]}:
            if (h ^ hashes[j]).bit_count() <= 4 and vec @ vectors[j] >= 0.98:
                parent[root(i)] = root(j)
        for key in keys:
            buckets[key].append(i)
        hashes.append(h)
        vectors.append(vec)
    return [root(i) for i in range(len(ids))]


def prepare():
    OUT.mkdir(exist_ok=True)
    path = OUT / "folds.csv"
    if not path.exists():
        frame = pd.read_csv(SPLIT_PATH)
        frame = frame.loc[frame.split.isin(["train", "validation"])].copy().reset_index(drop=True)
        assert frame.image_id.is_unique and len(frame) == 11311
        frame["group"] = groups(frame.image_id)
        y = np.select([frame[f"class_{i}"].eq(1) for i in (2, 1, 4, 3)], [2, 1, 4, 3], default=0)
        for k, (_, idx) in enumerate(
            StratifiedGroupKFold(3, shuffle=True, random_state=42).split(frame, y, frame.group)
        ):
            frame.loc[idx, "fold"] = k
        assert frame.groupby("group").fold.nunique().max() == 1
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
    frame = pd.read_csv(path)
    for k in range(3):
        manifest = frame.assign(split=np.where(frame.fold.eq(k), "validation", "train"))
        manifest.to_csv(OUT / f"fold_{k}.csv", index=False)
    save(
        OUT / "protocol.json",
        dict(
            seed=SEED,
            epochs=20,
            threshold=0.5,
            arms=ARMS,
            split_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            tile_starts=STARTS,
            grouped_images=int(frame.group.duplicated(keep=False).sum()),
            rule="Pooled OOF macro Dice higher, class2 Dice >= B1, complete misses <= B1",
            selection="Epoch 20, native masks, one view per training image per epoch.",
            folds=[
                dict(images=len(g), class2=int(g.class_2.sum())) for _, g in frame.groupby("fold")
            ],
        ),
    )


class Views(SeverstalDataset):
    def __init__(self, manifest, tiled):
        super().__init__("train", manifest_path=manifest)
        self.tiled, self.epoch = tiled, 0
        self.augment = BaselineTransform(True)
        self.offset = np.random.default_rng(SEED).integers(0, 4, len(self))

    def __getitem__(self, i):
        b = super().__getitem__(i)
        x, y = b["image"], b["mask"]
        if self.tiled:
            start = STARTS[(self.offset[i] + self.epoch) % 4]
            x, y = x[..., start : start + 512], y[..., start : start + 512]
        b["image"], b["mask"] = self.augment(x, y)
        return b


@torch.inference_mode()
def evaluate(model, manifest, tiled):
    model.eval()
    data = SeverstalDataset("validation", manifest_path=manifest)
    transform = BaselineTransform(False, image_width=1600 if tiled else 512)
    counts = np.zeros((4, 3), dtype=np.int64)
    misses = pos = 0
    for batch in DataLoader(data, batch_size=4, num_workers=2):
        x, y = batch["image"].cuda(), batch["mask"].cuda().bool()
        x = transform(x, y.float())[0]
        with torch.autocast("cuda"):
            if tiled:
                prob = torch.zeros_like(y, dtype=torch.float32)
                n = torch.zeros(1600, device="cuda")
                for s in STARTS:
                    prob[..., s : s + 512] += model(x[..., s : s + 512]).float().sigmoid()
                    n[s : s + 512] += 1
                pred = prob / n >= 0.5
            else:
                pred = F.interpolate(
                    (model(x).float().sigmoid() >= 0.5).float(), size=(256, 1600), mode="nearest"
                ).bool()
        hit = pred & y
        counts += (
            torch.stack([v.sum((0, 2, 3)) for v in (hit, pred & ~y, ~pred & y)], -1).cpu().numpy()
        )
        positive = y[:, 1].flatten(1).any(1)
        pos += int(positive.sum())
        misses += int((positive & ~hit[:, 1].flatten(1).any(1)).sum())
    return dict(counts=counts.tolist(), class2_positive=pos, misses=misses, images=len(data))


def fit(k, arm):
    dest = OUT / f"fold{k}_{arm}"
    dest.mkdir(exist_ok=True)
    if (dest / "validation.json").exists():
        return
    tiled = arm != "b1"
    manifest = OUT / f"fold_{k}.csv"
    set_seed(SEED)
    data = Views(manifest, tiled)
    loader = DataLoader(
        data,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    model = (
        smp.Unet(encoder_name="efficientnet-b3", encoder_weights="imagenet", classes=4)
        if arm == ARMS[-1]
        else build_unet_resnet34()
    ).cuda()
    weights, _ = sqrt_negative_positive_weights(manifest_path=manifest)
    loss = BCEDiceLoss(0.5, 0.5, positive_weights=weights).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 20)
    scaler = torch.amp.GradScaler("cuda")
    save(dest / "progress.json", dict(epoch=0, status="training", arm=arm, fold=k))
    for e in range(20):
        data.epoch = e
        metrics = run_epoch(model, loader, loss, torch.device("cuda"), optim, scaler)
        sched.step()
        save(dest / "progress.json", dict(epoch=e + 1, loss=metrics["loss"]))
    torch.save(model.state_dict(), dest / "epoch20.pth")
    save(dest / "validation.json", evaluate(model, manifest, tiled))


def scores(records):
    tp, fp, fn = np.sum([r["counts"] for r in records], axis=0).T
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return dict(
        macro=float(dice.mean()),
        class2=float(dice[1]),
        class_dice=dice.tolist(),
        misses=sum(r["misses"] for r in records),
        positive=sum(r["class2_positive"] for r in records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    prepare()
    if not args.prepare:
        for k in range(3):
            for arm in ARMS:
                fit(k, arm)
        summary = {}
        for arm in ARMS:
            records = [
                json.loads((OUT / f"fold{k}_{arm}" / "validation.json").read_text())
                for k in range(3)
            ]
            summary[arm] = dict(pooled=scores(records), folds=[scores([r]) for r in records])
        ref = summary["b1"]["pooled"]
        for arm in ARMS[1:]:
            v = summary[arm]["pooled"]
            summary[arm]["passes"] = (
                v["macro"] > ref["macro"]
                and v["class2"] >= ref["class2"]
                and v["misses"] <= ref["misses"]
            )
        save(OUT / "summary.json", summary)
