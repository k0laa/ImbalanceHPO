"""Frozen equal-trial-budget ablations; search never evaluates test predictions.

RF is an adapted cost-sensitive control, not an exact published-method reproduction.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier

from src.config import CACHE_PATH, ROOT
from src.data.dataset import load_registered_holdout
from src.hpo.metrics import alpha_class_weights, confusion, make_macro_f1_feval, metrics_from_cm
from src.hpo.pareto import pick_knee

ARMS = ("mo_nsga2", "so_tpe", "so_random", "so_alpha0", "so_alpha1", "rf_cost_tpe")
SPACE = {
    "alpha": [0.0, 1.0], "n_estimators": [100, 3000],
    "learning_rate": [0.005, 0.3, "log"], "num_leaves": [31, 255],
    "min_child_samples": [10, 200, "log"], "feature_fraction": [0.5, 1.0],
    "lambda_l1": [1e-8, 10.0, "log"], "lambda_l2": [1e-8, 10.0, "log"],
}
RF_SPACE = {
    "n_estimators": [100, 400, 100], "max_depth": [None, 12, 20, 32],
    "min_samples_leaf": [1, 2, 4, 8], "max_features": ["sqrt", 0.5, 1.0],
    "criterion": ["gini", "entropy"], "class_weight": "balanced",
}


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_trial(study, arm):
    if arm == "mo_nsga2":
        front = sorted(study.best_trials, key=lambda trial: trial.number)
        return front[pick_knee(front)[0]]
    return study.best_trial


def scores(y, prediction, k, majority):
    cm = confusion(y, prediction, k)
    acc, f1, recall, per_recall, per_f1 = metrics_from_cm(cm)
    return {
        "accuracy": float(acc), "macro_f1": f1, "macro_recall": recall,
        "minority_recall": float(np.delete(per_recall, majority).mean()),
        "per_class_recall": per_recall.tolist(), "per_class_f1": per_f1.tolist(),
        "confusion": cm.tolist(),
    }


def make_model(trial, arm, seed, threads):
    if arm == "rf_cost_tpe":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 400, step=100),
            max_depth=trial.suggest_categorical("max_depth", [None, 12, 20, 32]),
            min_samples_leaf=trial.suggest_categorical("min_samples_leaf", [1, 2, 4, 8]),
            max_features=trial.suggest_categorical("max_features", ["sqrt", 0.5, 1.0]),
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
            class_weight="balanced", random_state=seed, n_jobs=threads,
        ), None
    alpha = (0.0 if arm == "so_alpha0" else 1.0 if arm == "so_alpha1"
             else trial.suggest_float("alpha", 0.0, 1.0))
    model = LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 3000),
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        num_leaves=trial.suggest_int("num_leaves", 31, 255),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
        lambda_l1=trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        lambda_l2=trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        random_state=seed, n_jobs=threads, verbosity=-1, metric="None",
        deterministic=True, force_col_wise=True,
    )
    return model, alpha


def objective(study, arm, seed, threads, folder, Xtr, Xval, ytr, yval, k):
    counts = np.bincount(ytr, minlength=k)

    def run(trial):
        started = time.perf_counter()
        model, alpha = make_model(trial, arm, seed, threads)
        if alpha is None:
            model.fit(Xtr, ytr)
        else:
            model.fit(
                Xtr, ytr, sample_weight=alpha_class_weights(counts, alpha)[ytr],
                eval_X=Xval, eval_y=yval, eval_metric=make_macro_f1_feval(k),
                callbacks=[early_stopping(50, verbose=False)],
            )
        fit_seconds = time.perf_counter() - started
        infer = time.perf_counter()
        pred = model.predict(Xval)
        prediction_seconds = time.perf_counter() - infer
        result = scores(yval, pred.astype(int), k, int(counts.argmax()))
        values = [result[key] for key in ("accuracy", "macro_f1", "minority_recall")]
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if arm == "mo_nsga2":
            retain = not any(
                np.all(np.asarray(t.values) >= values) and np.any(np.asarray(t.values) > values)
                for t in completed
            )
        else:
            retain = not completed or result["macro_f1"] > max(t.value for t in completed)
        if retain:
            model_path = folder / f"trial_{trial.number}.joblib"
            joblib.dump(model, model_path, compress=3)
            trial.set_user_attr("model", str(model_path))
            trial.set_user_attr("model_sha256", digest(model_path))
        trial.set_user_attr("validation", result)
        trial.set_user_attr("fit_seconds", fit_seconds)
        trial.set_user_attr("prediction_seconds", prediction_seconds)
        trial.set_user_attr("alpha", alpha)
        trial.set_user_attr("best_iteration", int(getattr(model, "best_iteration_", 0)))
        trial.set_user_attr("elapsed_seconds", time.perf_counter() - started)
        del model
        gc.collect()
        return tuple(values) if arm == "mo_nsga2" else result["macro_f1"]

    return run


def sampler(arm, seed, number):
    # Per-trial seeds prevent initial-stream replay on resumed processes.
    trial_seed = seed + number
    if arm == "mo_nsga2":
        return optuna.samplers.NSGAIISampler(population_size=50, seed=trial_seed)
    if arm == "so_random":
        return optuna.samplers.RandomSampler(seed=trial_seed)
    return optuna.samplers.TPESampler(seed=trial_seed, n_startup_trials=50)


def validate_completion(studies, budget):
    """Refuse final evaluation if any planned experiment is missing or failed."""
    for study in studies.values():
        trials = study.trials
        if len(trials) != budget or any(
            t.state != optuna.trial.TrialState.COMPLETE for t in trials
        ):
            raise ValueError(f"Final evaluation blocked: incomplete study {study.study_name}")


def save_progress(out, status):
    write_json(out / "status.json", status)
    rows = ["# Adil karşılaştırma — canlı durum", "",
            f"Durum: `{status['state']}`. Aşağıdaki skorlar validation sonucudur.",
            "Test sonucu veya yayın üstünlüğü değildir.", "",
            "| Deney | Tamamlanan | Seçilen macro-F1 | Arama süresi (s) |",
            "|---|---:|---:|---:|"]
    for name, result in status["results"].items():
        rows.append(f"| {name} | {result['complete']} | "
                    f"{result['validation']['macro_f1']:.6f} | "
                    f"{result['search_seconds']:.1f} |")
    temp = out / "progress.md.tmp"
    temp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    temp.replace(out / "progress.md")


def evaluate_final(args, studies):
    validate_completion(studies, args.trials)
    selections = {}
    for seed, arm in studies:
        name = f"{arm}_seed{seed}"
        selection_path = args.out / name / "selection.json"
        selected = json.loads(selection_path.read_text())
        if selected["protocol_sha256"] != digest(args.out / "protocol.json"):
            raise ValueError("Selection/protocol mismatch")
        if selected["model_sha256"] != digest(Path(selected["model"])):
            raise ValueError("Selected model changed")
        selections[name] = digest(selection_path)
    manifest_path = args.out / "final_selection_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != selections:
            raise ValueError("Selections changed after final evaluation started")
    else:
        write_json(manifest_path, selections)
    # All selections are frozen before making any test predictions.
    X, y, classes, splits, _ = load_registered_holdout(args.cache, args.recovery)
    Xtest, ytest = X.iloc[splits["test"]], y[splits["test"]]
    majority = int(np.bincount(y[splits["train"]]).argmax())
    del X, y, splits
    gc.collect()
    results = {}
    for seed, arm in studies:
        name = f"{arm}_seed{seed}"
        path = args.out / name / "test.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["selection_sha256"] != selections[name]:
                raise ValueError("Existing test result has a different selection")
        else:
            selected = json.loads((args.out / name / "selection.json").read_text())
            model = joblib.load(selected["model"])
            started = time.perf_counter()
            pred = model.predict(Xtest).astype(int)
            result = {**scores(ytest, pred, len(classes), majority),
                      "prediction_seconds": time.perf_counter() - started,
                      "selection_sha256": selections[name]}
            np.savez_compressed(args.out / name / "test_predictions.npz",
                                y_true=ytest, y_pred=pred)
            write_json(path, result)
            del model
            gc.collect()
        results[name] = result
    rows = ["# Sabit protokol — test karşılaştırması", "",
            "Üç tohum aynı veri bölünmesini kullanır; standart sapma yalnızca arama/eğitim",
            "değişkenliğidir, güven aralığı veya bağımsız veri genellemesi değildir.",
            "Veri geçmişte incelenmiştir; bu yeni ve dokunulmamış bir araştırma testi değildir.",
            "RF kolu yayımlanmış yöntemin birebir yeniden üretimi değildir.", "",
            "| Yöntem | Macro-F1 ortalama | Tohumlar arası std | MO ile eşli fark |",
            "|---|---:|---:|---:|"]
    reference = np.array([results[f"mo_nsga2_seed{s}"]["macro_f1"] for s in args.seeds])
    for arm in ARMS:
        values = np.array([results[f"{arm}_seed{s}"]["macro_f1"] for s in args.seeds])
        std = f"{values.std(ddof=1):.6f}" if len(values) > 1 else "N/A"
        rows.append(f"| {arm} | {values.mean():.6f} | {std} | "
                    f"{(values - reference).mean():+.6f} |")
    write_json(args.out / "test_results.json", results)
    (args.out / "test_summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def freeze_protocol(args, registered):
    sources = ["src/hpo/publication.py", "src/data/dataset.py",
               "src/hpo/metrics.py", "src/hpo/pareto.py"]
    return {
        "version": 1, "arms": list(ARMS), "trials_per_arm_seed": args.trials,
        "seeds": args.seeds, "threads": args.threads,
        "dataset_sha256": registered["dataset_sha256"],
        "split_sha256": registered["split_sha256"], "classes": registered["classes"],
        "lgbm_space": SPACE, "rf_space": RF_SPACE,
        "runtime": {"python": platform.python_version(), **{
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "lightgbm", "optuna", "joblib")
        }},
        "source_hashes": {name: digest(ROOT / name) for name in sources},
        "selection": "MO: validation Pareto normalized ideal distance; SO: max validation macro-F1",
        "stopping": "LGBM validation macro-F1 patience 50; RF full forest",
        "samplers": "NSGA-II pop=50; TPE startup=50; per-trial seed=run_seed+trial_number",
        "budget": "Fixed attempted trial count; interrupted trials consume budget and are reported",
        "resampling": False, "refit_train_validation": False,
        "final_test": "Only after all planned trials complete and every selection is frozen",
        "limitations": [
            "Historically inspected dataset/test, not a fresh research holdout",
            "Fixed flow-level split; seeds measure search/training variability, not new partitions",
            "Equal trial count does not imply equal compute; report elapsed times as well",
            "RF is an adapted cost-sensitive control, not an exact paper reproduction",
            "No group/time split claim; raw grouping metadata must be recovered separately",
        ],
    }


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        X, y, classes, splits, registered = load_registered_holdout(args.cache, args.recovery)
        protocol = freeze_protocol(args, registered)
        path = args.out / "protocol.json"
        if path.exists():
            if json.loads(path.read_text()) != protocol:
                raise ValueError("Frozen protocol differs: use a new output directory")
        else:
            write_json(path, protocol)
        print("Dataset and split verified; frozen protocol saved.", flush=True)
        if args.prepare_only:
            return
        Xtr, Xval = X.iloc[splits["train"]], X.iloc[splits["validation"]]
        ytr, yval = y[splits["train"]], y[splits["validation"]]
        del X, y, splits
        gc.collect()
        studies = {}
        for seed in args.seeds:
            for arm in ARMS:
                folder = args.out / f"{arm}_seed{seed}"
                folder.mkdir(exist_ok=True)
                study = optuna.create_study(
                    storage=f"sqlite:///{args.out / 'studies.db'}",
                    study_name=f"{arm}_seed{seed}", load_if_exists=True,
                    directions=["maximize"] * (3 if arm == "mo_nsga2" else 1),
                )
                for trial in study.trials:
                    if trial.state == optuna.trial.TrialState.RUNNING:
                        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
                studies[(seed, arm)] = study
        status = {"pid": os.getpid(), "state": "searching", "results": {}}
        for (_seed, arm), study in studies.items():
            completed = [t for t in study.trials
                         if t.state == optuna.trial.TrialState.COMPLETE]
            if completed:
                selected = select_trial(study, arm)
                status["results"][study.study_name] = {
                    "attempted": len(study.trials), "complete": len(completed),
                    "selected_trial": selected.number,
                    "validation": selected.user_attrs["validation"],
                    "search_seconds": sum(t.user_attrs.get("elapsed_seconds", 0)
                                          for t in study.trials),
                }
        save_progress(args.out, status)
        for seed in args.seeds:
            for _ in range(args.trials):
                for arm in ARMS:
                    study = studies[(seed, arm)]
                    if len(study.trials) >= args.trials:
                        continue
                    folder = args.out / f"{arm}_seed{seed}"
                    status["active"] = {"arm": arm, "seed": seed, "trial": len(study.trials)}
                    save_progress(args.out, status)
                    study.sampler = sampler(arm, seed, len(study.trials))
                    study.optimize(objective(
                        study, arm, seed, args.threads, folder,
                        Xtr, Xval, ytr, yval, len(classes),
                    ), n_trials=1)
                    selected = select_trial(study, arm)
                    keep = study.best_trials if arm == "mo_nsga2" else [selected]
                    keep_paths = {t.user_attrs.get("model") for t in keep}
                    for old in folder.glob("trial_*.joblib"):
                        if str(old) not in keep_paths:
                            old.unlink()
                    write_json(folder / "selection.json", {
                        "trial": selected.number, "params": selected.params,
                        **selected.user_attrs, "protocol_sha256": digest(path),
                    })
                    status["results"][study.study_name] = {
                        "attempted": len(study.trials),
                        "complete": sum(t.state == optuna.trial.TrialState.COMPLETE
                                        for t in study.trials),
                        "selected_trial": selected.number,
                        "validation": selected.user_attrs["validation"],
                        "search_seconds": sum(t.user_attrs.get("elapsed_seconds", 0)
                                              for t in study.trials),
                    }
                    save_progress(args.out, status)
        status["state"] = "all_selections_frozen_evaluating_test"
        status.pop("active", None)
        save_progress(args.out, status)
        evaluate_final(args, studies)
        status["state"] = "complete"
        save_progress(args.out, status)
        print("All searches and frozen final evaluations complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--recovery", type=Path, default=Path(
        "/home/kolaa/.cache/imbalancehpo-recovery/cicids2017_holdout_v1"))
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.trials < 1 or args.threads < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Positive budget/threads and unique seeds required")
    args.out = args.out.resolve()
    try:
        run(args)
    except BlockingIOError:
        raise SystemExit("Another experiment process holds the lock") from None
    except Exception as exc:
        write_json(args.out / "failure.json", {
            "error": str(exc), "type": type(exc).__name__, "time": time.time(),
        })
        status_path = args.out / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            status["state"] = "failed"
            status["error"] = str(exc)
            save_progress(args.out, status)
        raise


if __name__ == "__main__":
    main()
