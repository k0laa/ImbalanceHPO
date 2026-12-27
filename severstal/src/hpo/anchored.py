"""B1 referanslı, iki Dice hedefli, tam bütçeli Severstal araması."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import shutil
from pathlib import Path

import optuna
import torch
from optuna.distributions import FloatDistribution
from optuna.trial import TrialState, create_trial

from src.config import OUTPUTS_DIR, SEED, SPLIT_PATH
from src.models.baseline import build_unet_resnet34
from src.training.losses import BCEDiceLoss
from src.training.train_baseline import make_loaders, run_epoch, set_seed
from src.training.weights import sqrt_negative_positive_weights

B1 = OUTPUTS_DIR / "b1_weighted_baseline_local_guarded"
ARCHIVE = OUTPUTS_DIR / "hpo/stage2_full20/summary.json"
RUN = OUTPUTS_DIR / "hpo/stage3_anchored"
STUDY = "severstal_anchored_full20_v1"
BUDGET = 8
EPOCHS = 20
RESERVE = 500 * 1024**2
SPACE = {
    "learning_rate": FloatDistribution(1.5e-4, 4e-4, log=True),
    "bce_weight": FloatDistribution(0.4, 0.7, step=0.1),
    "class2_weight_scale": FloatDistribution(0.75, 1.5, step=0.25),
}
B1_PARAMS = {"learning_rate": 3e-4, "bce_weight": 0.5, "class2_weight_scale": 1.0}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def score(values, anchor):
    diffs = [v - a for v, a in zip(values, anchor, strict=True)]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError(f"Invalid validation Dice: {values}")
    return min(diffs), sum(diffs)


def load_sources():
    config = read(B1 / "baseline_config.json")
    expected = dict(
        model="unet_resnet34",
        pretrained_encoder=True,
        seed=SEED,
        batch_size=8,
        image_height=256,
        image_width=512,
        epochs_max=20,
        weight_decay=1e-4,
        class_weight_mode="sqrt_neg_pos",
        optimizer="AdamW",
        scheduler="CosineAnnealingLR",
        train_samples=10054,
        validation_samples=1257,
        learning_rate=3e-4,
        bce_weight=0.5,
    )
    if (
        any(config[k] != v for k, v in expected.items())
        or config.get("class2_weight_scale", 1) != 1
    ):
        raise ValueError("B1 config does not match the study protocol")
    history = read(B1 / "baseline_history.json")
    summary = read(B1 / "baseline_summary.json")
    if [r["epoch"] for r in history] != list(range(1, 21)) or summary["epochs_completed"] != 20:
        raise ValueError("B1 history incomplete")
    pairs = [(r["validation"]["macro_dice"], r["validation"]["class_dice"][1]) for r in history]
    epoch = summary["best_balanced_epoch"]
    anchor = pairs[epoch - 1]
    if max(range(EPOCHS), key=lambda i: score(pairs[i], anchor)) != epoch - 1:
        raise ValueError("B1 checkpoint incompatible with the new epoch rule")
    if not (B1 / "baseline_best.pth").is_file():
        raise FileNotFoundError(B1 / "baseline_best.pth")
    archive = read(ARCHIVE)
    if archive["study_name"] != "severstal_stage2_full20" or archive["local_test_used"]:
        raise ValueError("Unexpected historical study")
    prior = {}
    for t in archive["trials"]:
        if t["state"] == "COMPLETE":
            attrs = t["user_attrs"]
            pairs = [
                (attrs[f"epoch_{e}_macro_dice"], attrs[f"epoch_{e}_class2_dice"])
                for e in range(1, EPOCHS + 1)
            ]
            best = max(range(EPOCHS), key=lambda i: score(pairs[i], anchor))
            prior[t["number"]] = (t["params"], pairs[best], best + 1)
    if set(prior) != {0, 1, 2, 3, 4, 5, 7, 8}:
        raise ValueError("Unexpected historical trial IDs")
    return anchor, prior, config


def seed_study(study, prior):
    imported = {t.user_attrs.get("source_trial") for t in study.trials}
    for number, (params, values, epoch) in prior.items():
        if number != 0 and number not in imported:
            study.add_trial(
                create_trial(
                    params=params,
                    values=values,
                    distributions=SPACE,
                    user_attrs=dict(kind="historical", source_trial=number, selected_epoch=epoch),
                )
            )
    for trial in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)
    for kind, params in (("b1_control", B1_PARAMS), ("trial0_replay", prior[0][0])):
        if not any(
            t.user_attrs.get("kind") == kind
            and t.state in (TrialState.WAITING, TrialState.COMPLETE)
            for t in study.trials
        ):
            study.enqueue_trial(params, user_attrs={"kind": kind})


def suggest(trial):
    return {
        k: trial.suggest_float(k, d.low, d.high, step=d.step, log=d.log) for k, d in SPACE.items()
    }


def train(trial, anchor, base_weights, workers, checkpoint_size, checkpoint_dir,
          *, seed=SEED, log_dir=RUN):
    set_seed(seed)
    params = suggest(trial)
    kind = trial.user_attrs.get("kind", "adaptive")
    trial.set_user_attr("kind", kind)
    path = checkpoint_dir / f"trial_{trial.number}.pth"
    progress = {"seed": seed, "trial": trial.number, "kind": kind, "params": params, "epochs": []}
    log = log_dir / f"trial_{trial.number}.json"
    write(log, progress)
    print(f"Training trial {trial.number} ({kind}): {params}", flush=True)
    loaders = make_loaders(8, workers)
    device = torch.device("cuda")
    model = build_unet_resnet34(pretrained=True).to(device)
    weights = base_weights.copy()
    weights[1] *= params["class2_weight_scale"]
    mix = params["bce_weight"]
    loss = BCEDiceLoss(mix, 1 - mix, positive_weights=weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    best = None
    for epoch in range(1, EPOCHS + 1):
        training = run_epoch(model, loaders[0], loss, device, optimizer, scaler)
        val = run_epoch(model, loaders[1], loss, device)
        scheduler.step()
        values = (val["macro_dice"], val["class_dice"][1])
        key = score(values, anchor)
        if best is None or key > best:
            if shutil.disk_usage(checkpoint_dir).free < RESERVE + checkpoint_size:
                raise OSError("Insufficient disk for an atomic checkpoint and 500 MiB reserve")
            tmp = path.with_suffix(".pth.tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)
            best = key
            picked = values
            progress["selected_epoch"] = epoch
        progress["epochs"].append({"epoch": epoch, "train": training, "validation": val})
        write(log, progress)
        print(
            f"trial={trial.number} epoch={epoch}/20 macro={values[0]:.5f} class2={values[1]:.5f}",
            flush=True,
        )
    trial.set_user_attr("checkpoint", str(path))
    trial.set_user_attr("selected_epoch", progress["selected_epoch"])
    return picked


def export(study, anchor):
    rows = [
        dict(id="B1", values=anchor, kind="original_b1", checkpoint=str(B1 / "baseline_best.pth"))
    ]
    for t in study.get_trials(states=(TrialState.COMPLETE,)):
        rows.append(dict(id=t.number, values=t.values, params=t.params, **t.user_attrs))
    available = [r for r in rows if r.get("checkpoint") and Path(r["checkpoint"]).is_file()]
    front = [
        r
        for r in available
        if not any(
            all(x >= y for x, y in zip(s["values"], r["values"], strict=True))
            and any(x > y for x, y in zip(s["values"], r["values"], strict=True))
            for s in available
        )
    ]
    winners = [
        r
        for r in available
        if r["kind"] not in ("b1_control", "original_b1") and score(r["values"], anchor)[0] > 0
    ]
    choice = max(winners, key=lambda r: score(r["values"], anchor), default=rows[0])
    trained = sum(r["kind"] not in ("historical", "original_b1") for r in rows)
    write(
        RUN / "summary.json",
        {
            "study": STUDY,
            "anchor": anchor,
            "new_complete": trained,
            "budget": BUDGET,
            "split": "validation",
            "trials": rows,
            "deployable_pareto": [r["id"] for r in front],
            "provisional_validation_choice": choice["id"],
        },
    )
    return trained


def run(args):
    anchor, prior, config = load_sources()
    size = (B1 / "baseline_best.pth").stat().st_size + 1024**2
    if args.preflight:
        print(
            json.dumps(
                dict(
                    anchor=anchor,
                    history=len(prior),
                    replay=prior[0],
                    checkpoint_bytes=size,
                    budget=BUDGET,
                    cuda=torch.cuda.is_available(),
                )
            )
        )
        return
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required")
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = f"sqlite:///{RUN / 'study.db'}"
        kwargs = dict(study_name=STUDY, storage=db)
        try:
            previous = optuna.load_study(**kwargs)
            count = len(previous.trials)
        except KeyError:
            count = 0
        sampler = optuna.samplers.TPESampler(
            seed=SEED + count,
            multivariate=True,
            n_startup_trials=6,
        )
        study = optuna.create_study(
            **kwargs, directions=["maximize"] * 2, sampler=sampler, load_if_exists=True
        )
        fingerprint = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                SPLIT_PATH,
                ARCHIVE,
                B1 / "baseline_history.json",
                B1 / "baseline_config.json",
            )
        }
        if study.user_attrs.get("sources", fingerprint) != fingerprint:
            raise ValueError("Input files changed since study creation")
        study.set_user_attr("sources", fingerprint)
        seed_study(study, prior)
        remaining = BUDGET - export(study, anchor)
        if not remaining:
            return
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(args.checkpoint_dir).free < RESERVE + size * (remaining + 1):
            raise OSError("Insufficient disk for checkpoints, scratch and 500 MiB reserve")
        weights, counts = sqrt_negative_positive_weights()
        if weights != config["positive_weights"] or counts != config["train_positive_pixel_counts"]:
            raise ValueError("Training pixel counts or class weights disagree with B1")
        study.optimize(
            lambda t: train(t, anchor, weights, args.workers, size, args.checkpoint_dir),
            n_trials=remaining,
            gc_after_trial=True,
            callbacks=[lambda s, _: export(s, anchor)],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--preflight", action="store_true", help="Inspect sources without training")
    run(parser.parse_args())
