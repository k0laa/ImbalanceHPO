"""Run the frozen B1/trial-12 pair with a shared second training seed."""
import argparse
import shutil
from pathlib import Path

from optuna.trial import FixedTrial

from src.hpo import anchored
from src.training.compare_models import compare
from src.training.weights import sqrt_negative_positive_weights


def confirm(checkpoint_dir: Path):
    seed = 43
    out = anchored.RUN / "confirmation_seed43"
    out.mkdir(exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    source = anchored.read(anchored.RUN / "summary.json")
    candidate = next(r for r in source["trials"] if r["id"] == 12)
    size = (anchored.B1 / "baseline_best.pth").stat().st_size + 1024**2
    if shutil.disk_usage(checkpoint_dir).free < anchored.RESERVE + 3 * size:
        raise OSError("Insufficient checkpoint space")
    weights, _ = sqrt_negative_positive_weights()
    for number, params in ((7, anchored.B1_PARAMS), (12, candidate["params"])):
        path = checkpoint_dir / f"trial_{number}.pth"
        log = out / f"trial_{number}.json"
        if path.exists() and log.exists() and len(anchored.read(log)["epochs"]) == 20:
            continue
        trial = FixedTrial(params, number=number)
        trial.set_user_attr("kind", "confirmation_b1" if number == 7 else "confirmation_candidate")
        anchored.train(trial, source["anchor"], weights, 2, size, checkpoint_dir,
                       seed=seed, log_dir=out)
    compare(checkpoint_dir / "trial_7.pth", checkpoint_dir / "trial_12.pth",
            out / "paired_validation.json", 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    confirm(parser.parse_args().checkpoint_dir)
