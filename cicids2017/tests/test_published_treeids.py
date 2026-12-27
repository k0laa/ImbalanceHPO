import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.data.dataset import published_treeids_indices
from src.hpo.published_treeids import (
    DEFAULTS,
    fit_stack,
    normalize_train_only,
    predict_stack,
    score,
)


def test_outer_split_matches_author_and_inner_never_touches_test():
    y = np.arange(200) % 4
    outer, test, train, validation = published_treeids_indices(y)
    ref_outer, ref_test = train_test_split(np.arange(200), train_size=0.8, test_size=0.2,
                                         random_state=0, stratify=y)
    np.testing.assert_array_equal(outer, ref_outer)
    np.testing.assert_array_equal(test, ref_test)
    assert not set(train) & set(validation)
    assert not set(outer) & set(test)
    assert set(train) | set(validation) == set(outer)


def test_normalization_does_not_fit_on_evaluation_extremes():
    train = pd.DataFrame({'a': [1., 3.], 'constant': [0., 0.], 'inf': [2., np.inf]})
    val = pd.DataFrame({'a': [101.], 'constant': [0.], 'inf': [3.]})
    tr, (va,) = normalize_train_only(train, [val])
    np.testing.assert_allclose(tr[:, 0], [0., 1.])
    assert va[0, 0] == 50.
    assert np.isfinite(tr).all() and np.isfinite(va).all()


def test_macro_and_weighted_f1_are_distinct_and_correct():
    y = np.array([0, 0, 0, 0, 1, 1, 2])
    pred = np.array([0, 0, 0, 1, 0, 1, 0])
    r = score(y, pred, ['BENIGN', 'Bot', 'Infiltration'])
    assert r['macro_f1'] == pytest.approx(f1_score(y, pred, average='macro'))
    assert r['weighted_f1'] == pytest.approx(f1_score(y, pred, average='weighted'))
    assert r['false_positive_rate'] == 0.25


def test_unchanged_architecture_fits_with_and_without_alpha():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] > 0).astype(int)
    params = {**DEFAULTS, 'rf_trees': 3, 'et_trees': 3, 'meta_trees': 3, 'xgb_trees': 3}
    for alpha in [0., 0.5]:
        stack = fit_stack(X, y, {**params, 'alpha': alpha}, 2, threads=1)
        assert len(stack[0]) == 4
        assert predict_stack(stack, X).shape == y.shape


def test_default_configuration_is_in_both_search_spaces():
    from src.hpo.published_treeids import suggest

    params = suggest(optuna.trial.FixedTrial(DEFAULTS))
    assert params == DEFAULTS


def test_original_smote_targets_infiltration_only():
    from src.hpo.published_treeids import resample_original

    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 3))
    y = np.repeat([0, 1, 2], 10)
    resampled_X, resampled_y = resample_original(
        X, y, ['BENIGN', 'Bot', 'Infiltration'], seed=0
    )
    np.testing.assert_array_equal(np.bincount(resampled_y), [10, 10, 1500])
    np.testing.assert_array_equal(resampled_X[:len(X)], X)


def test_control_matches_literal_author_stack_on_synthetic_data():
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    rng = np.random.default_rng(19)
    X = rng.normal(size=(160, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    Xtrain, Xtest, ytrain = X[:120], X[120:], y[:120]
    bases = [DecisionTreeClassifier(random_state=0),
             ExtraTreesClassifier(random_state=0, n_jobs=1),
             RandomForestClassifier(random_state=0, n_jobs=1),
             XGBClassifier(n_estimators=10, n_jobs=1)]
    for base in bases:
        base.fit(Xtrain, ytrain)
    meta = XGBClassifier(n_jobs=1).fit(
        np.column_stack([base.predict(Xtrain) for base in bases]), ytrain
    )
    reference = meta.predict(np.column_stack([base.predict(Xtest) for base in bases]))
    integrated = fit_stack(Xtrain, ytrain, DEFAULTS, 2, threads=1)
    np.testing.assert_array_equal(predict_stack(integrated, Xtest), reference)
