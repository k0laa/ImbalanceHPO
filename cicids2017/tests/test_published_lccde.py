import itertools

import numpy as np
from sklearn.model_selection import train_test_split

from src.data.dataset import published_lccde_indices
from src.hpo.published_lccde import DEFAULTS, fit_lccde, fuse, predict_lccde


def test_split_preserves_original_outer_and_separates_leader_selection():
    y = np.arange(700) % 7
    outer, test, train, calibration, validation = published_lccde_indices(y)
    ref_outer, ref_test = train_test_split(
        np.arange(len(y)), train_size=0.8, test_size=0.2, random_state=0
    )
    np.testing.assert_array_equal(outer, ref_outer)
    np.testing.assert_array_equal(test, ref_test)
    all_indices = np.concatenate([train, calibration, validation, test])
    np.testing.assert_array_equal(np.sort(all_indices), np.arange(len(y)))


def reference(pred, conf, leaders):
    if pred[0] == pred[1] == pred[2]:
        return pred[0]
    if len(set(pred)) == 2:
        majority = max(set(pred), key=lambda x: list(pred).count(x))
        return pred[leaders[majority]]
    candidates = [j for j in range(3) if leaders[pred[j]] == j]
    candidates = candidates or [0, 1, 2]
    return pred[max(candidates, key=lambda j: conf[j])]


def test_all_voting_and_leader_cases_exhaustively_and_row_order_independent():
    pred = np.array(list(itertools.product(range(3), repeat=3)))
    rng = np.random.default_rng(5)
    confidence = rng.random(pred.shape)
    for leaders in itertools.product(range(3), repeat=3):
        leaders = np.array(leaders)
        actual = fuse(pred, confidence, leaders)
        expected = np.array(
            [reference(p, c, leaders) for p, c in zip(pred, confidence, strict=True)]
        )
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(fuse(pred[::-1], confidence[::-1], leaders), expected[::-1])


def test_two_equal_nonadjacent_predictions_are_not_all_different():
    actual = fuse(np.array([[0, 1, 0]]), np.array([[0.6, 0.9, 0.8]]), np.array([1, 0]))
    assert actual[0] == 1  # Majority class 0 delegates to its leader model 1.


def test_no_matching_leader_falls_back_to_highest_confidence():
    actual = fuse(np.array([[0, 1, 2]]), np.array([[0.6, 0.9, 0.8]]), np.array([1, 2, 0]))
    assert actual[0] == 1


def test_three_base_models_fit_and_predict_with_alpha():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(140, 5))
    y = np.arange(140) % 7
    params = {**DEFAULTS, "lg_trees": 3, "xg_trees": 3, "cb_iterations": 3, "alpha": 0.5}
    bundle = fit_lccde(X[:105], y[:105], X[105:126], y[105:126], params, threads=1)
    assert len(bundle[0]) == 3
    assert bundle[1].shape == (7,)
    assert predict_lccde(bundle, X[126:]).shape == (14,)
