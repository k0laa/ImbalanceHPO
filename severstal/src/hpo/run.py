"""U-Net + ResNet34 ailesinde düşük bütçeli çok amaçlı Optuna araması."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import optuna
import torch

from src.config import OUTPUTS_DIR, SEED
from src.models.baseline import build_unet_resnet34
from src.training.losses import BCEDiceLoss
from src.training.train_baseline import make_loaders, run_epoch, set_seed
from src.training.weights import sqrt_negative_positive_weights


def objective_factory(args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Goruntu HPO calismasi CUDA GPU gerektirir")
    base_weights, _ = sqrt_negative_positive_weights()

    def objective(trial: optuna.Trial) -> tuple[float, ...]:
        started_at = time.perf_counter()
        set_seed(SEED if args.profile == "focused_full20" else SEED + trial.number)
        if args.profile == "focused_full20":
            learning_rate = trial.suggest_float("learning_rate", 1.5e-4, 4e-4, log=True)
            weight_decay = 1e-4
            bce_weight = trial.suggest_float("bce_weight", 0.4, 0.7, step=0.1)
            class2_scale = trial.suggest_float("class2_weight_scale", 0.75, 1.5, step=0.25)
        else:
            learning_rate = trial.suggest_float("learning_rate", 1e-4, 8e-4, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
            bce_weight = trial.suggest_float("bce_weight", 0.3, 0.7, step=0.1)
            class2_scale = trial.suggest_float("class2_weight_scale", 0.5, 1.5, step=0.25)
        batch_size = 8
        threshold = 0.5
        positive_weights = base_weights.copy()
        positive_weights[1] *= class2_scale

        train_loader, validation_loader = make_loaders(
            batch_size=batch_size,
            workers=args.workers,
            max_train_samples=args.max_train_samples,
            max_validation_samples=args.max_validation_samples,
        )
        model = build_unet_resnet34(pretrained=True).to(device)
        criterion = BCEDiceLoss(
            bce_weight, 1 - bce_weight, positive_weights=positive_weights
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
        scaler = torch.amp.GradScaler("cuda")
        best_macro_dice = 0.0
        best_minority_dice = 0.0
        best_metrics: dict | None = None
        final_metrics: dict | None = None

        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(
                model, train_loader, criterion, device, optimizer, scaler, threshold
            )
            validation_metrics = run_epoch(
                model, validation_loader, criterion, device, threshold=threshold
            )
            scheduler.step()
            macro_dice = float(validation_metrics["macro_dice"])
            minority_dice = float(validation_metrics["class_dice"][1])
            trial.set_user_attr(f"epoch_{epoch}_macro_dice", macro_dice)
            trial.set_user_attr(f"epoch_{epoch}_class2_dice", minority_dice)
            final_metrics = validation_metrics
            eligible = minority_dice > 0 or args.profile == "legacy"
            if eligible and (macro_dice, minority_dice) > (
                best_macro_dice, best_minority_dice
            ):
                best_macro_dice = macro_dice
                best_minority_dice = minority_dice
                best_metrics = {
                    "epoch": epoch,
                    "train": train_metrics,
                    "validation": validation_metrics,
                }
            if args.profile == "focused_full20" and minority_dice > 0:
                if best_metrics is not None and best_metrics["epoch"] == epoch:
                    checkpoint = args.output.parent / "checkpoints" / f"trial_{trial.number}.pth"
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), checkpoint)
                    trial.set_user_attr("checkpoint", str(checkpoint))

        elapsed = time.perf_counter() - started_at
        trial.set_user_attr("best_metrics", best_metrics)
        trial.set_user_attr("final_metrics", final_metrics)
        trial.set_user_attr("elapsed_seconds", elapsed)
        trial.set_user_attr("positive_weights", positive_weights)
        del model, optimizer, scaler, train_loader, validation_loader
        gc.collect()
        torch.cuda.empty_cache()
        assert final_metrics is not None
        if args.profile == "focused_full20":
            if best_metrics is None:
                return 0.0, 0.0
            chosen = best_metrics["validation"]
            return float(chosen["macro_dice"]), float(chosen["class_dice"][1])
        return float(final_metrics["macro_dice"]), float(final_metrics["class_dice"][1]), elapsed

    return objective


def export_study(study: optuna.Study, output: Path) -> None:
    trials = []
    for trial in study.trials:
        trials.append(
            {
                "number": trial.number,
                "state": trial.state.name,
                "values": trial.values,
                "params": trial.params,
                "user_attrs": trial.user_attrs,
            }
        )
    payload = {
        "study_name": study.study_name,
        "directions": [direction.name for direction in study.directions],
        "pareto_trial_numbers": [trial.number for trial in study.best_trials],
        "trials": trials,
        "protocol": {
            "split": "train/validation from outputs/severstal_split.csv",
            "image_size": [256, 512],
            "model": "U-Net + ResNet34",
            "batch_size": 8,
            "threshold": 0.5,
            "selection": "best validation macro Dice subject to Class 2 Dice > 0",
        },
        "local_test_used": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", default="severstal_stage1_mo")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--profile", choices=["legacy", "focused_full20"], default="legacy")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument(
        "--storage", default=f"sqlite:///{OUTPUTS_DIR / 'severstal_hpo.db'}"
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUTS_DIR / "severstal_hpo_summary.json"
    )
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1:
        parser.error("trials and epochs must be positive")
    if args.profile == "focused_full20" and (
        args.epochs != 20 or args.max_train_samples or args.max_validation_samples
    ):
        parser.error("focused_full20 requires 20 epochs and the full train/validation data")
    completed = 0
    if args.storage.startswith("sqlite:///"):
        db_path = Path(args.storage.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = optuna.load_study(study_name=args.study, storage=args.storage)
        completed = len(existing.trials)
    except (KeyError, ValueError):
        pass
    sampler = optuna.samplers.NSGAIISampler(seed=SEED + completed)
    study = optuna.create_study(
        study_name=args.study,
        storage=args.storage,
        directions=(
            ["maximize", "maximize"]
            if args.profile == "focused_full20"
            else ["maximize", "maximize", "minimize"]
        ),
        sampler=sampler,
        load_if_exists=True,
    )
    study.set_user_attr("epochs_per_trial", args.epochs)
    study.set_user_attr("max_train_samples", args.max_train_samples)
    study.set_user_attr("max_validation_samples", args.max_validation_samples)
    study.optimize(
        objective_factory(args),
        n_trials=args.trials,
        gc_after_trial=True,
        callbacks=[lambda current, trial: export_study(current, args.output)],
    )
    export_study(study, args.output)
    print(f"study={study.study_name} trials={len(study.trials)} pareto={len(study.best_trials)}")


if __name__ == "__main__":
    main()
