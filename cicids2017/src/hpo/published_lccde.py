"""LCCDE author-demo pilot, with identical evaluation repairs in every arm."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from src.data.dataset import published_lccde_indices
from src.hpo.metrics import alpha_class_weights
from src.hpo.published_treeids import score, selected_trial, sha, write_json

ARMS = ("original", "single_objective", "multi_objective")
CLASSES = ["BENIGN", "label_1", "label_2", "label_3", "label_4", "label_5", "label_6"]
DEFAULTS = {
    "alpha": 0.0,
    "lg_trees": 100,
    "lg_lr": 0.1,
    "lg_leaves": 31,
    "lg_min_child": 20,
    "xg_trees": 100,
    "xg_lr": 0.3,
    "xg_depth": 6,
    "cb_iterations": 1000,
    "cb_depth": 6,
    "cb_lr": None,
    "cb_l2": 3,
}
SPACE = {
    "alpha": [0.0, 1.0],
    "lg_trees": [50, 100, 200],
    "lg_lr": [0.03, 0.2, "log"],
    "lg_leaves": [15, 31, 63],
    "lg_min_child": [10, 20, 50],
    "xg_trees": [50, 100, 200],
    "xg_lr": [0.03, 0.3, "log"],
    "xg_depth": [3, 6, 9],
    "cb_iterations": [100, 300, 1000],
    "cb_depth": [4, 6, 8],
    "cb_lr": [None, 0.03, 0.1],
    "cb_l2": [1, 3, 10],
}


def fuse(predictions, confidence, leaders):
    """Paper's three cases, stateless per sample; ties use LG/XGB/CB priority."""
    if predictions.shape != confidence.shape or predictions.shape[1] != 3:
        raise ValueError("Expected predictions and confidence shaped (rows, 3)")
    out = np.empty(len(predictions), dtype=np.int64)
    for i, (pred, conf) in enumerate(zip(predictions, confidence, strict=True)):
        unique, counts = np.unique(pred, return_counts=True)
        if len(unique) == 1:
            out[i] = pred[0]
        elif len(unique) == 2:
            majority = unique[counts.argmax()]
            out[i] = pred[leaders[majority]]
        else:
            eligible = np.flatnonzero(leaders[pred] == np.arange(3))
            if len(eligible) == 0:
                eligible = np.arange(3)
            winner = eligible[np.argmax(conf[eligible])]
            out[i] = pred[winner]
    return out


def base_predictions(models, X):
    preds = np.column_stack([np.asarray(model.predict(X)).reshape(-1) for model in models])
    confidence = np.column_stack([model.predict_proba(X).max(axis=1) for model in models])
    return preds.astype(int), confidence


def fit_lccde(X, y, calibration_X, calibration_y, params, threads):
    models = [
        LGBMClassifier(
            n_estimators=params["lg_trees"],
            learning_rate=params["lg_lr"],
            num_leaves=params["lg_leaves"],
            min_child_samples=params["lg_min_child"],
            random_state=0,
            n_jobs=threads,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        ),
        XGBClassifier(
            n_estimators=params["xg_trees"],
            learning_rate=params["xg_lr"],
            max_depth=params["xg_depth"],
            random_state=0,
            n_jobs=threads,
        ),
        CatBoostClassifier(
            iterations=params["cb_iterations"],
            depth=params["cb_depth"],
            learning_rate=params["cb_lr"],
            l2_leaf_reg=params["cb_l2"],
            boosting_type="Plain",
            random_seed=0,
            thread_count=threads,
            verbose=False,
            allow_writing_files=False,
        ),
    ]
    weights = alpha_class_weights(np.bincount(y, minlength=7), params["alpha"])[y]
    kwargs = {} if params["alpha"] == 0.0 else {"sample_weight": weights}
    for model in models:
        model.fit(X, y, **kwargs)
    predictions, _ = base_predictions(models, calibration_X)
    # Leaders are chosen on a separate calibration partition, never test labels.
    per_class = np.array(
        [
            f1_score(
                calibration_y, predictions[:, j], labels=np.arange(7), average=None, zero_division=0
            )
            for j in range(3)
        ]
    )
    leaders = per_class.argmax(axis=0)
    return models, leaders


def predict_lccde(bundle, X):
    models, leaders = bundle
    predictions, confidence = base_predictions(models, X)
    return fuse(predictions, confidence, leaders)


def suggest(trial):
    params = {}
    for name, choices in SPACE.items():
        if name == "alpha":
            params[name] = trial.suggest_float(name, 0.0, 1.0)
        elif name in ("lg_lr", "xg_lr"):
            params[name] = trial.suggest_float(name, choices[0], choices[1], log=True)
        else:
            params[name] = trial.suggest_categorical(name, choices)
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.trials < 10:
        parser.error("Pilot requires at least two NSGA-II generations (>=10 trials)")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "protocol.json").exists():
        raise SystemExit("Output already exists; do not overwrite a frozen experiment")
    csv = args.source / "data/CICIDS2017_sample_km.csv"
    frame = pd.read_csv(csv)
    X, y = frame.drop(columns="Label"), frame.Label.to_numpy(dtype=int)
    if not np.array_equal(np.unique(y), np.arange(7)) or not np.isfinite(X).all().all():
        raise ValueError("Unexpected labels or non-finite author dataset")
    outer, test, train, calibration, validation = published_lccde_indices(y)
    np.savez_compressed(
        args.out / "split.npz",
        outer_train=outer,
        test=test,
        train=train,
        calibration=calibration,
        validation=validation,
    )
    tr_X, tr_y = SMOTE(sampling_strategy={2: 1000, 4: 1000}, random_state=0).fit_resample(
        X.iloc[train], y[train]
    )
    cal_X, val_X = X.iloc[calibration], X.iloc[validation]
    protocol = {
        "publication": "LCCDE: A Decision-Based Ensemble Framework for Intrusion Detection",
        "doi": "10.1109/GLOBECOM48099.2022.10001280",
        "repository": "https://github.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning",
        "upstream_commit": "502ba86173a8aae5a9b2973fa4e0a42de69fa6ba",
        "data_sha256": sha(csv),
        "notebook_sha256": sha(args.source / "LCCDE_IDS_GlobeCom22.ipynb"),
        "runner_sha256": sha(__file__),
        "split_sha256": sha(args.out / "split.npz"),
        "support_source_hashes": {
            str(f): sha(f)
            for f in [
                Path(__file__).parents[1] / "data/dataset.py",
                Path(__file__).parent / "metrics.py",
                Path(__file__).parent / "pareto.py",
                Path(__file__).parent / "published_treeids.py",
            ]
        },
        "default_parameters": DEFAULTS,
        "search_space": SPACE,
        "trials_per_search": args.trials,
        "threads": args.threads,
        "samplers": "TPE startup=5, NSGA-II population=5; seed=42; defaults enqueued as trial 0",
        "classes": CLASSES,
        "rows": len(frame),
        "features": list(X.columns),
        "split_counts": {
            name: np.bincount(y[indices], minlength=7).tolist()
            for name, indices in [
                ("train", train),
                ("calibration", calibration),
                ("validation", validation),
                ("test", test),
            ]
        },
        "selection": "SO max macro-F1; MO normalized Pareto ideal-point distance",
        "final": "No refit; frozen fit-only models/calibration-only leaders evaluate test once",
        "runtime": {
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "scikit-learn",
                "lightgbm",
                "xgboost",
                "catboost",
                "optuna",
                "imbalanced-learn",
            ]
        },
        "deviations_and_limits": [
            "Author preprocessed 26800-row sample, not full paper numerical reproduction",
            "Original non-stratified 80/20 seed=0 outer split retained",
            "Added disjoint inner fit/calibration/search-validation subsets; all arms identical",
            "Removed test-label leakage in notebook leader selection; calibration used instead",
            "Fixed notebook chained inequality, cross-row lists and unassigned no-leader branch",
            "Paper-intended stateless fusion; equal-F1 leader ties use notebook LG/XGB/CB priority",
            "Modern versions, fixed random seeds and obsolete SMOTE n_jobs removed",
            "SMOTE targets 2 and 4 to 1000 kept identically in all arms",
            "Upstream preprocessing and duplicates preserved; no group-generalization claim",
            "Single split/seed, small rare-class support; no statistical superiority claim",
        ],
    }
    write_json(args.out / "protocol.json", protocol)
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    write_json(
        args.out / "data_audit.json",
        {
            "duplicate_rows": int(frame.duplicated().sum()),
            "test_rows": len(test),
            "test_rows_present_in_fit": int(np.isin(hashes[test], hashes[train]).sum()),
            "test_rows_present_in_outer_train": int(np.isin(hashes[test], hashes[outer]).sum()),
        },
    )
    records, selections = {}, {"original": DEFAULTS.copy()}
    started = time.perf_counter()
    original = fit_lccde(tr_X, tr_y, cal_X, y[calibration], DEFAULTS, args.threads)
    joblib.dump(original, args.out / "original_model.joblib", compress=3)
    records["original"] = {
        "validation": score(y[validation], predict_lccde(original, val_X), CLASSES),
        "seconds": time.perf_counter() - started,
    }
    write_json(args.out / "progress.json", records)
    del original
    for arm in ARMS[1:]:
        sampler = (
            optuna.samplers.TPESampler(seed=42, n_startup_trials=5)
            if arm == "single_objective"
            else optuna.samplers.NSGAIISampler(seed=42, population_size=5)
        )
        study = optuna.create_study(
            study_name=arm,
            storage=f"sqlite:///{args.out / 'studies.db'}",
            directions=["maximize"] * (1 if arm == "single_objective" else 3),
            sampler=sampler,
        )
        study.enqueue_trial(DEFAULTS)

        def objective(trial, arm=arm):
            started_trial = time.perf_counter()
            params = suggest(trial)
            model = fit_lccde(tr_X, tr_y, cal_X, y[calibration], params, args.threads)
            result = score(y[validation], predict_lccde(model, val_X), CLASSES)
            model_path = args.out / f"{arm}_trial_{trial.number}.joblib"
            joblib.dump(model, model_path, compress=3)
            trial.set_user_attr("model_path", str(model_path))
            trial.set_user_attr("validation", result)
            trial.set_user_attr("seconds", time.perf_counter() - started_trial)
            return (
                result["macro_f1"]
                if arm == "single_objective"
                else (result["accuracy"], result["macro_f1"], result["minority_recall"])
            )

        def progress(study, _trial, arm=arm):
            best = selected_trial(study, arm)
            records[arm] = {
                "completed": len(study.trials),
                "trial": best.number,
                "validation": best.user_attrs["validation"],
            }
            write_json(args.out / "progress.json", records)
            keep = study.best_trials if arm == "multi_objective" else [best]
            keep_paths = {t.user_attrs["model_path"] for t in keep}
            for path in args.out.glob(f"{arm}_trial_*.joblib"):
                if str(path) not in keep_paths:
                    path.unlink()

        study.optimize(objective, n_trials=args.trials, callbacks=[progress])
        best = selected_trial(study, arm)
        selections[arm] = best.params
        Path(best.user_attrs["model_path"]).rename(args.out / f"{arm}_model.joblib")
    write_json(args.out / "frozen_selections.json", selections)
    results = {}
    for arm in ARMS:
        model = joblib.load(args.out / f"{arm}_model.joblib")
        prediction = predict_lccde(model, X.iloc[test])
        result = score(y[test], prediction, CLASSES)
        result["leaders"] = model[1].tolist()
        results[arm] = result
        np.savez_compressed(args.out / f"{arm}_predictions.npz", y_true=y[test], y_pred=prediction)
        write_json(args.out / "test_results.json", results)
    rows = [
        "# LCCDE üzerine HPO — tamamlanan pilot",
        "",
        "Yazarların örnek verisi ve üçlü modeli; ortak kod ve değerlendirme düzeltmeleri var.",
        "Tam makale skorunun birebir yeniden üretimi değildir.",
        "",
        "| Sürüm | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) | Azınlık recall (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, r in results.items():
        rows.append(
            "| "
            + arm
            + " | "
            + " | ".join(
                f"{100 * r[k]:.3f}"
                for k in ["accuracy", "macro_f1", "weighted_f1", "minority_recall"]
            )
            + " |"
        )
    (args.out / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_json(args.out / "completion.json", {"state": "complete", "test_rows": len(test)})
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
