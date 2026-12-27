"""Protect partition integrity, metric semantics and model selection controls."""
import hashlib
import json
from types import SimpleNamespace

import joblib
import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.metrics import f1_score, recall_score

from src.data.dataset import load_registered_holdout
from src.hpo.publication import ARMS, objective, scores, select_trial


def registered_data(tmp_path):
    X = pd.DataFrame({"a": np.arange(30, dtype=float), "b": np.arange(30) % 4})
    y = pd.Series(["BENIGN", "Bot", "DDoS"] * 10)
    cache = tmp_path / "data.joblib"
    joblib.dump({"X": X, "y": y}, cache)
    np.savez(tmp_path / "split_indices.npz", train=np.arange(18),
             validation=np.arange(18, 24), test=np.arange(24, 30))
    h = hashlib.sha256(json.dumps(list(X.columns)).encode())
    h.update(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    h.update(pd.util.hash_pandas_object(y, index=False).to_numpy().tobytes())
    protocol = {"dataset_sha256": h.hexdigest(),
                "split_sha256": hashlib.sha256(
                    (tmp_path / "split_indices.npz").read_bytes()).hexdigest(),
                "classes": ["BENIGN", "Bot", "DDoS"]}
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    return cache, protocol


def test_registered_holdout_rejects_changed_data(tmp_path):
    cache, _ = registered_data(tmp_path)
    X, _, _, split, _ = load_registered_holdout(cache, tmp_path)
    assert len(split["train"]) == 18
    data = joblib.load(cache)
    data["X"].iloc[0, 0] = 999
    joblib.dump(data, cache)
    with pytest.raises(ValueError, match="Dataset"):
        load_registered_holdout(cache, tmp_path)


def test_registered_holdout_rejects_overlap_even_with_matching_hash(tmp_path):
    cache, protocol = registered_data(tmp_path)
    np.savez(tmp_path / "split_indices.npz", train=np.arange(18),
             validation=np.arange(17, 23), test=np.arange(24, 30))
    protocol["split_sha256"] = hashlib.sha256(
        (tmp_path / "split_indices.npz").read_bytes()).hexdigest()
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="Partitions"):
        load_registered_holdout(cache, tmp_path)


def test_metrics_exclude_training_majority_not_arbitrary_label_zero():
    y = np.array([0, 0, 1, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 2, 0])
    result = scores(y, pred, 3, majority=1)
    recalls = recall_score(y, pred, average=None, zero_division=0)
    assert result["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert result["minority_recall"] == pytest.approx(recalls[[0, 2]].mean())


def test_mo_selection_uses_validation_front():
    front = [SimpleNamespace(number=0, values=[0.99, 0.7, 0.7]),
             SimpleNamespace(number=1, values=[0.98, 0.85, 0.85]),
             SimpleNamespace(number=2, values=[0.95, 0.9, 0.9])]
    assert select_trial(SimpleNamespace(best_trials=front), "mo_nsga2").number == 1


@pytest.mark.parametrize("arm", ARMS)
def test_all_arms_fit_save_and_preserve_macro_objective(tmp_path, arm):
    rng = np.random.default_rng(8)
    X = pd.DataFrame(rng.normal(size=(150, 4)))
    y = np.arange(150) % 3
    study = optuna.create_study(directions=["maximize"] * (3 if arm == "mo_nsga2" else 1))
    params = {"alpha": 0.5, "n_estimators": 100, "learning_rate": 0.1,
              "num_leaves": 31, "min_child_samples": 10, "feature_fraction": 0.8,
              "lambda_l1": 0.01, "lambda_l2": 0.01}
    if arm == "rf_cost_tpe":
        params = {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 2,
                  "max_features": "sqrt", "criterion": "gini"}
    study.enqueue_trial(params)
    study.optimize(objective(study, arm, 42, 1, tmp_path,
                             X.iloc[:120], X.iloc[120:], y[:120], y[120:], 3), n_trials=1)
    trial = select_trial(study, arm)
    model = joblib.load(trial.user_attrs["model"])
    predicted = model.predict(X.iloc[120:])
    expected = f1_score(y[120:], predicted, average="macro", zero_division=0)
    assert trial.user_attrs["validation"]["macro_f1"] == pytest.approx(expected)
    assert (trial.values[1] if arm == "mo_nsga2" else trial.value) == pytest.approx(expected)
    if arm in ("so_alpha0", "so_alpha1"):
        assert trial.user_attrs["alpha"] == (0 if arm == "so_alpha0" else 1)
    if arm == "rf_cost_tpe":
        assert model.class_weight == "balanced"


def test_final_evaluation_refuses_incomplete_or_failed_trials():
    from src.hpo.publication import validate_completion

    study = optuna.create_study(direction="maximize")
    study.optimize(lambda _: 0.8, n_trials=1)
    with pytest.raises(ValueError, match="incomplete"):
        validate_completion({"a": study}, 2)
    validate_completion({"a": study}, 1)
    trial = study.ask()
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
    with pytest.raises(ValueError, match="incomplete"):
        validate_completion({"a": study}, 2)


def test_full_pipeline_freezes_selections_and_resumes_without_retesting(tmp_path):
    from src.hpo.publication import run

    cache, _ = registered_data(tmp_path)
    args = SimpleNamespace(out=tmp_path / "run", cache=cache, recovery=tmp_path,
                           trials=1, seeds=[42], threads=1, prepare_only=False)
    run(args)
    status = json.loads((args.out / "status.json").read_text())
    assert status["state"] == "complete"
    manifest = json.loads((args.out / "final_selection_manifest.json").read_text())
    assert len(manifest) == len(ARMS)
    test_file = args.out / "mo_nsga2_seed42" / "test.json"
    first_mtime = test_file.stat().st_mtime_ns
    results = json.loads((args.out / "test_results.json").read_text())
    assert len(results) == len(ARMS)
    run(args)
    assert test_file.stat().st_mtime_ns == first_mtime
    assert len(json.loads((args.out / "status.json").read_text())["results"]) == len(ARMS)
