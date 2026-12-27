"""Grouped crop classifier/segmenter search. Run as python -m src.training.gated_crops."""

import fcntl
import json

import numpy as np
import optuna
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.config import OUTPUTS_DIR, SEED, SPLIT_PATH
from src.data.dataset import SeverstalDataset
from src.models.baseline import build_model
from src.training.groupcv_tiles import STARTS, Views, save
from src.training.losses import BCEDiceLoss
from src.training.steel_alerts import RECIPES
from src.training.train_baseline import set_seed
from src.training.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.training.weights import sqrt_negative_positive_weights

OUT = OUTPUTS_DIR / "classifier_crop_hpo_v1"
CV = OUTPUTS_DIR / "groupcv_tiles_v1"
MANIFEST = CV / "fold_0.csv"
CLASSIFIERS = ("resnet34", "efficientnet-b3")
SEGMENTERS = ("unet", "fpn")
# (learning rate, positive-weight exponent). Balanced partial factorial for costly full fits.
CLS_RECIPES = [(3e-4, 0.5), (1.5e-4, 0.5), (3e-4, 0.75)]
PIXEL = [0.35, 0.50, 0.65, 0.80, 0.90]
GATE = [0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.90, 0.97]
EPOCHS = 20


class Presence(nn.Module):
    def __init__(self, name, pretrained):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(name, weights="imagenet" if pretrained else None)
        self.head = nn.Linear(self.encoder.out_channels[-1], 4)

    def forward(self, image):
        return self.head(self.encoder(image)[-1].mean(dim=(-2, -1)))


def model_for(name, pretrained):
    if name in CLASSIFIERS:
        return Presence(name, pretrained)
    return build_model(name + "_resnet34", pretrained)


def checkpoint(name, recipe):
    if name != "unet":
        return OUT / f"{name}_{recipe}" / "epoch20.pth"
    if recipe == 0:
        return CV / "fold0_tile_resnet34/epoch20.pth"
    return OUTPUTS_DIR / f"class2_alerts_v1/fold0_tile_resnet34_r{recipe}.pth"


def atomic_torch(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def partitions():
    frame = pd.read_csv(MANIFEST)
    initial = pd.read_csv(SPLIT_PATH)
    assert frame.image_id.is_unique and set(frame.image_id) == set(
        initial.loc[initial.split != "test", "image_id"]
    )
    train = frame[frame.split == "train"]
    valid = frame[frame.split == "validation"].reset_index(drop=True)
    assert set(train.group).isdisjoint(valid.group)
    splits = {}
    for name, (_, idx) in zip(
        ("search", "calibrate", "evaluate"),
        StratifiedGroupKFold(3, shuffle=True, random_state=59).split(
            valid, valid.class_2, valid.group
        ),
        strict=True,
    ):
        splits[name] = idx
        assert valid.iloc[idx].class_2.sum() > 0
    return train, valid, splits


def train_model(name, recipe, weights, prevalence):
    target = checkpoint(name, recipe)
    if target.exists():
        return
    if name == "unet":
        raise FileNotFoundError(target)
    folder = target.parent
    folder.mkdir(exist_ok=True)
    set_seed(SEED)
    model = model_for(name, True).cuda()
    if name in CLASSIFIERS:
        lr, exponent = CLS_RECIPES[recipe]
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                ((1 - prevalence) / prevalence) ** exponent, dtype=torch.float32, device="cuda"
            )
        )
    else:
        lr, bce, scale = RECIPES[recipe]
        positive = weights.copy()
        positive[1] *= scale
        criterion = BCEDiceLoss(bce, 1 - bce, positive).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    data = Views(MANIFEST, True)
    statefile = folder / "resume.pth"
    first = 0
    if statefile.exists():
        state = torch.load(statefile, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        first = state["epoch"]
        del state
    print("Training", name, recipe, "from epoch", first, flush=True)
    for epoch in range(first, EPOCHS):
        set_seed(SEED + epoch)
        data.epoch = epoch
        loader = DataLoader(
            data,
            batch_size=8,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            generator=torch.Generator().manual_seed(SEED + epoch),
        )
        model.train()
        loss_sum = 0.0
        for batch in loader:
            x = batch["image"].cuda(non_blocking=True)
            y = batch["mask"]
            if name in CLASSIFIERS:
                y = y.amax(dim=(-2, -1))
            y = y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach().item() * len(x)
        sched.step()
        atomic_torch(
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch + 1,
            ),
            statefile,
        )
        save(folder / "progress.json", dict(epoch=epoch + 1, loss=loss_sum / len(data)))
        print(name, recipe, epoch + 1, round(loss_sum / len(data), 5), flush=True)
    atomic_torch(model.state_dict(), target)
    statefile.unlink()


def loaded(name, recipe):
    m = model_for(name, False)
    m.load_state_dict(torch.load(checkpoint(name, recipe), map_location="cpu", weights_only=True))
    return m.cuda().eval()


@torch.inference_mode()
def predictions(names, recipes, idx):
    models = [loaded(n, r) for n, r in zip(names, recipes, strict=True)]
    ds = Subset(SeverstalDataset("validation", manifest_path=MANIFEST), idx)
    loader = DataLoader(ds, batch_size=4, num_workers=2)
    mean = torch.tensor(IMAGENET_MEAN, device="cuda")[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device="cuda")[None, :, None, None]
    for batch in loader:
        x = (batch["image"].cuda() - mean) / std
        y = batch["mask"].cuda().bool()
        outputs = []
        for name, m in zip(names, models, strict=True):
            tiles = []
            for start in STARTS:
                with torch.autocast("cuda"):
                    tiles.append(m(x[..., start : start + 512]).float().sigmoid())
            if name in CLASSIFIERS:
                outputs.append(torch.stack(tiles).amax(0))
            else:
                p = torch.zeros_like(y, dtype=torch.float32)
                n = torch.zeros(1600, device="cuda")
                for start, tile in zip(STARTS, tiles, strict=True):
                    p[..., start : start + 512] += tile
                    n[start : start + 512] += 1
                outputs.append(p / n)
        yield outputs, y


def mask_counts(p, y, t):
    m = p >= t
    return torch.stack([m.sum((-2, -1)), (m & y).sum((-2, -1))], dim=-1).cpu().numpy()


def trial_scores(name, recipe, idx):
    dest = OUT / f"{name}_{recipe}_search.json"
    if dest.exists():
        return json.loads(dest.read_text())
    targets = []
    outputs = []
    for (p,), y in predictions([name], [recipe], idx):
        if name in CLASSIFIERS:
            targets.extend(y.amax((-2, -1)).cpu().numpy())
            outputs.extend(p.cpu().numpy())
        else:
            targets.extend(y.sum((-2, -1)).cpu().numpy())
            outputs.extend(mask_counts(p, y, 0.5))
    if name in CLASSIFIERS:
        values = average_precision_score(targets, outputs, average=None)
    else:
        area, hit = np.sum(outputs, axis=0).T
        values = 2 * hit / (area + np.sum(targets, axis=0)).clip(1)
    scores = [float(values.mean()), float(values[1])]
    save(dest, scores)
    return scores


def tune(name, idx, weights, prevalence):
    def objective(trial):
        recipe = trial.suggest_categorical("recipe", [0, 1, 2])
        train_model(name, recipe, weights, prevalence)
        return trial_scores(name, recipe, idx)

    study = optuna.create_study(
        directions=["maximize", "maximize"],
        sampler=optuna.samplers.GridSampler({"recipe": [0, 1, 2]}, seed=SEED),
    )
    study.optimize(objective, n_trials=3)
    front = study.best_trials
    # Equal-weight average of macro and minority AP (classifier) or Dice (segmenter).
    best = max(front, key=lambda t: (sum(t.values), t.values[0], -t.params["recipe"]))
    return dict(
        recipe=best.params["recipe"], pareto=[t.params["recipe"] for t in front], scores=best.values
    )


def features(idx, chosen):
    gates = []
    segments = []
    truth = []
    names = CLASSIFIERS + SEGMENTERS
    for ps, y in predictions(names, [chosen[n]["recipe"] for n in names], idx):
        a, b, u, v = ps
        one = torch.ones_like(a)
        gates.extend(torch.stack([one, a, b, (a + b) / 2], 1).cpu().numpy())
        segments.extend(
            np.stack(
                [np.stack([mask_counts(p, y, t) for t in PIXEL], 1) for p in [u, v, (u + v) / 2]], 1
            )
        )
        truth.extend(y.sum((-2, -1)).cpu().numpy())
    return np.asarray(gates), np.asarray(segments), np.asarray(truth)


def metric(data, c, gate, seg, g, p):
    scores, counts, truth = data
    area, hit = counts[:, seg, p, c, :].T * (scores[:, gate, c] >= GATE[g])
    true = truth[:, c]
    return dict(
        dice=float(2 * hit.sum() / max(1, (area + true).sum())),
        misses=int(((true > 0) & (hit == 0)).sum()),
        alarms=int(((true == 0) & (area > 0)).sum()),
        pairs=float(
            np.divide(2 * hit, area + true, out=np.ones(len(true)), where=(area + true) > 0).mean()
        ),
    )


def select_and_evaluate(cal, ev):
    def measure(data, rules):
        rows = [metric(data, c, *r) for c, r in enumerate(rules)]
        return dict(
            macro=float(np.mean([r["dice"] for r in rows])),
            pair_dice=float(np.mean([r["pairs"] for r in rows])),
            classes=rows,
        )

    results = {}
    for budget in (25, 50):
        allowed = int((cal[2][:, 1] == 0).sum() * budget // 11088)
        models = []
        for gate in range(4):
            for seg in range(3):
                rules = []
                for c in range(4):
                    options = []
                    for g in range(1, len(GATE)) if gate else [0]:
                        for p in range(len(PIXEL)):
                            r = (gate, seg, g, p)
                            m = metric(cal, c, *r)
                            key = (
                                (m["dice"], -m["alarms"])
                                if c != 1
                                else (
                                    -max(0, m["alarms"] - allowed),
                                    -m["misses"],
                                    m["dice"],
                                    -m["alarms"],
                                )
                            )
                            options.append((key, r))
                    rules.append(max(options, key=lambda x: x[0])[1])
                perf = measure(cal, rules)
                c2 = perf["classes"][1]
                models.append(
                    (
                        (-max(0, c2["alarms"] - allowed), -c2["misses"], perf["macro"], c2["dice"]),
                        rules,
                        perf,
                    )
                )
        winner = max(models, key=lambda row: row[0])
        results[budget] = dict(
            calibration_cap=allowed,
            rules=winner[1],
            calibration=winner[2],
            evaluation=measure(ev, winner[1]),
            evaluation_cap=int((ev[2][:, 1] == 0).sum() * budget // 11088),
            alternatives=[
                dict(
                    gate=r[0][0],
                    segmenter=r[0][1],
                    rules=r,
                    calibration=m,
                    evaluation=measure(ev, r),
                )
                for _, r, m in models
            ],
        )
    return results


def run():
    train, valid, parts = partitions()
    weights, _ = sqrt_negative_positive_weights(manifest_path=MANIFEST)
    prevalence = train[[f"class_{c}" for c in range(1, 5)]].mean().to_numpy()
    save(
        OUT / "protocol.json",
        dict(
            epochs=EPOCHS,
            train=len(train),
            parts={
                k: dict(n=len(v), class2=int(valid.class_2.iloc[v].sum())) for k, v in parts.items()
            },
            classifier_recipes=CLS_RECIPES,
            segmenter_recipes=RECIPES,
            pixel_thresholds=PIXEL,
            gate_thresholds=GATE,
            gate_order=["off", *CLASSIFIERS, "equal_ensemble"],
            segmenter_order=[*SEGMENTERS, "equal_ensemble"],
            rule_fields=[
                "gate_index",
                "seg_index",
                "gate_threshold_index",
                "pixel_threshold_index",
            ],
            fold=0,
        ),
    )
    chosen = {}
    for name in CLASSIFIERS + SEGMENTERS:
        chosen[name] = tune(name, parts["search"], weights, prevalence)
        save(OUT / "chosen.json", chosen)
    cal = features(parts["calibrate"], chosen)
    ev = features(parts["evaluate"], chosen)
    save(OUT / "results.json", select_and_evaluate(cal, ev))


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
