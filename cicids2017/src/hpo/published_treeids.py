"""Pilot: add HPO to the authors' GLOBECOM19 notebook stacking architecture.

The public sampled data and DT/ET/RF/XGB -> XGB stack are retained. This is
NOT a numerical reproduction of the full paper: see protocol deviations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data.dataset import published_treeids_indices
from src.hpo.metrics import alpha_class_weights, confusion, metrics_from_cm
from src.hpo.pareto import pick_knee

ARMS = ('original', 'single_objective', 'multi_objective')
DEFAULTS = {
    'alpha': 0.0, 'tree_depth': None, 'min_leaf': 1, 'rf_trees': 100,
    'et_trees': 100, 'rf_features': 'sqrt', 'et_features': 'sqrt',
    'xgb_trees': 10, 'xgb_depth': 6, 'xgb_lr': 0.3,
    'meta_trees': 100, 'meta_depth': 6, 'meta_lr': 0.3,
}
SPACE = {
    'alpha': [0.0, 1.0], 'tree_depth': [None, 6, 12, 20], 'min_leaf': [1, 2, 4],
    'rf_trees': [50, 100, 200], 'et_trees': [50, 100, 200],
    'rf_features': ['sqrt', 0.5, 1.0], 'et_features': ['sqrt', 0.5, 1.0],
    'xgb_trees': [10, 30, 100], 'xgb_depth': [3, 6, 9],
    'xgb_lr': [0.03, 0.3, 'log'], 'meta_trees': [30, 100, 200],
    'meta_depth': [2, 3, 6], 'meta_lr': [0.03, 0.3, 'log'],
}


def write_json(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalize_train_only(train, others):
    """Author min-max/fill-zero rule, fit on training only; retain columns/order."""
    minimum, span = train.min(), train.max() - train.min()
    def transform(frame):
        with np.errstate(divide='ignore', invalid='ignore'):
            values = ((frame - minimum) / span).to_numpy(dtype=np.float64)
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return transform(train), [transform(frame) for frame in others]


def resample_original(X, y, classes, seed):
    from imblearn.over_sampling import SMOTE

    rare_id = classes.index('Infiltration')
    # The notebook uses class 4 -> 1500; use its semantic name defensively.
    counts = np.bincount(y, minlength=len(classes))
    if counts[rare_id] >= 1500:
        return X, y
    if counts[rare_id] <= 5:
        raise ValueError('Original SMOTE k=5 cannot run: too few Infiltration training rows')
    return SMOTE(sampling_strategy={rare_id: 1500}, random_state=seed).fit_resample(X, y)


def suggest(trial):
    params = {}
    for name, choices in SPACE.items():
        if name == 'alpha':
            params[name] = trial.suggest_float(name, 0.0, 1.0)
        elif name.endswith('_lr'):
            params[name] = trial.suggest_float(name, 0.03, 0.3, log=True)
        else:
            params[name] = trial.suggest_categorical(name, choices)
    return params


def fit_stack(X, y, params, k, threads=4):
    """Preserve notebook base order and in-sample meta-training semantics."""
    tree = {'max_depth': params['tree_depth'], 'min_samples_leaf': params['min_leaf'],
            'random_state': 0}
    xgb = {'n_jobs': threads, 'random_state': 0, 'verbosity': 0}
    models = [
        DecisionTreeClassifier(**tree),
        ExtraTreesClassifier(**tree, n_estimators=params['et_trees'],
                             max_features=params['et_features'], n_jobs=threads),
        RandomForestClassifier(**tree, n_estimators=params['rf_trees'],
                               max_features=params['rf_features'], n_jobs=threads),
        XGBClassifier(**xgb, n_estimators=params['xgb_trees'],
                      max_depth=params['xgb_depth'], learning_rate=params['xgb_lr']),
    ]
    weights = alpha_class_weights(np.bincount(y, minlength=k), params['alpha'])[y]
    # Passing no weight for alpha=0 preserves the original fit signature.
    kwargs = {} if params['alpha'] == 0.0 else {'sample_weight': weights}
    for model in models:
        model.fit(X, y, **kwargs)
    meta_X = np.column_stack([model.predict(X) for model in models])
    meta = XGBClassifier(**xgb, n_estimators=params['meta_trees'],
                         max_depth=params['meta_depth'], learning_rate=params['meta_lr'])
    meta.fit(meta_X, y, **kwargs)
    return models, meta


def predict_stack(stack, X):
    models, meta = stack
    return meta.predict(np.column_stack([model.predict(X) for model in models])).astype(int)


def score(y, pred, classes):
    cm = confusion(y, pred, len(classes))
    acc, mf1, mr, recall, f1 = metrics_from_cm(cm)
    benign = classes.index('BENIGN')
    attacks = np.arange(len(classes)) != benign
    return {
        'accuracy': float(acc), 'macro_f1': mf1, 'macro_recall': mr,
        'weighted_f1': float(np.average(f1, weights=cm.sum(axis=1))),
        'minority_recall': float(recall[attacks].mean()),
        'binary_attack_recall': float(cm[np.ix_(attacks, attacks)].sum()
                                     / cm[attacks].sum()),
        'false_positive_rate': float((cm[benign].sum() - cm[benign, benign])
                                     / cm[benign].sum()),
        'class_support': cm.sum(axis=1).tolist(), 'per_class_f1': f1.tolist(),
        'per_class_recall': recall.tolist(), 'confusion': cm.tolist(),
    }


def selected_trial(study, arm):
    if arm == 'single_objective':
        return study.best_trial
    front = sorted(study.best_trials, key=lambda t: t.number)
    return front[pick_knee(front)[0]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.trials < 10:
        parser.error('At least two NSGA-II populations are required (>=10 trials)')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'protocol.json').exists():
        raise SystemExit('Existing pilot outputs must not be overwritten; inspect them first')
    data_path = args.source / 'data/CICIDS2017_sample.csv'
    frame = pd.read_csv(data_path)
    X = frame.drop(columns='Label')
    encoder = LabelEncoder().fit(frame.Label)
    classes = list(encoder.classes_)
    y = encoder.transform(frame.Label)
    outer, test, train, validation = published_treeids_indices(y)
    np.savez_compressed(args.out / 'split.npz', outer_train=outer, test=test,
                        train=train, validation=validation)
    train_X, (val_X,) = normalize_train_only(X.iloc[train], [X.iloc[validation]])
    train_X, train_y = resample_original(train_X, y[train], classes, seed=0)
    protocol = {
        'publication': 'Tree-Based Intelligent Intrusion Detection System in Internet of Vehicles',
        'doi': '10.1109/GLOBECOM38437.2019.9013892',
        'repository': 'https://github.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning',
        'upstream_commit': '502ba86173a8aae5a9b2973fa4e0a42de69fa6ba',
        'data_sha256': sha(data_path),
        'notebook_sha256': sha(args.source / 'Tree-based_IDS_GlobeCom19.ipynb'),
        'runner_sha256': sha(__file__), 'split_sha256': sha(args.out / 'split.npz'),
        'support_source_hashes': {str(f): sha(f) for f in [
            Path(__file__).parents[1] / 'data/dataset.py',
            Path(__file__).parent / 'metrics.py', Path(__file__).parent / 'pareto.py']},
        'classes': classes, 'rows': len(frame), 'features': list(X.columns),
        'split': {'outer_train': len(outer), 'test': len(test),
                  'inner_train': len(train), 'validation': len(validation)},
        'original_defaults': DEFAULTS, 'search_space': SPACE,
        'trials_per_search': args.trials, 'threads': args.threads,
        'samplers': 'TPE startup=5, NSGA-II population=5, both seed=42',
        'first_trial': 'Both searches enqueue original defaults; consumes one budget slot',
        'selection': 'SO max macro-F1; MO validation Pareto normalized ideal distance',
        'final': 'Freeze all parameters then refit every arm on original 80% and evaluate 20% once',
        'runtime': {p: importlib.metadata.version(p)
                    for p in ['numpy', 'pandas', 'scikit-learn', 'xgboost',
                              'optuna', 'imbalanced-learn']},
        'data_audit': {'duplicates': int(frame.duplicated().sum()),
                       'missing': int(X.isna().sum().sum()),
                       'infinite': int(np.isinf(X.to_numpy()).sum())},
        'deviations_and_limits': [
            'Public 56661-row author demo, not full-data paper numerical reproduction',
            'Notebook 4-base full-feature branch retained; paper text instead selects 3 bases',
            'Notebook 80/20 split retained; paper reports 5-fold CV, not reproduced here',
            'Added inner stratified validation within original training partition',
            'Min-max fit on training only instead of entire dataset; same correction in all arms',
            'SMOTE random_state fixed to 0; removed obsolete n_jobs parameter',
            'Modern library defaults pinned; original historical versions unavailable',
            'In-sample stacking retained from notebook; not replaced by out-of-fold stacking',
            'Existing sampled imbalance and duplicate rows retained from author dataset',
            'Single-split exploratory pilot; rare class test support small; no significance claim',
        ],
    }
    write_json(args.out / 'protocol.json', protocol)
    records = {}
    selections = {'original': DEFAULTS.copy()}
    # Score only validation while selecting; no test predictions in this section.
    started = time.perf_counter()
    baseline = fit_stack(train_X, train_y, DEFAULTS, len(classes), args.threads)
    records['original'] = {
        'validation': score(y[validation], predict_stack(baseline, val_X), classes),
        'seconds': time.perf_counter() - started,
    }
    del baseline
    write_json(args.out / 'progress.json', records)
    for arm in ARMS[1:]:
        sampler = (optuna.samplers.TPESampler(seed=42, n_startup_trials=5)
                   if arm == 'single_objective'
                   else optuna.samplers.NSGAIISampler(seed=42, population_size=5))
        study = optuna.create_study(
            study_name=arm, storage=f"sqlite:///{args.out / 'studies.db'}",
            directions=['maximize'] * (1 if arm == 'single_objective' else 3), sampler=sampler)
        study.enqueue_trial(DEFAULTS)

        def objective(trial, arm=arm):
            started_trial = time.perf_counter()
            params = suggest(trial)
            model = fit_stack(train_X, train_y, params, len(classes), args.threads)
            result = score(y[validation], predict_stack(model, val_X), classes)
            trial.set_user_attr('validation', result)
            trial.set_user_attr('seconds', time.perf_counter() - started_trial)
            return (result['macro_f1'] if arm == 'single_objective' else
                    (result['accuracy'], result['macro_f1'], result['minority_recall']))

        def progress(study, _trial, arm=arm):
            best = selected_trial(study, arm)
            records[arm] = {'completed': len(study.trials), 'trial': best.number,
                            'validation': best.user_attrs['validation']}
            write_json(args.out / 'progress.json', records)

        study.optimize(objective, n_trials=args.trials, callbacks=[progress])
        selections[arm] = selected_trial(study, arm).params
    write_json(args.out / 'frozen_selections.json', selections)
    outer_X, (test_X,) = normalize_train_only(X.iloc[outer], [X.iloc[test]])
    outer_X, outer_y = resample_original(outer_X, y[outer], classes, seed=0)
    results = {}
    for arm in ARMS:
        started = time.perf_counter()
        model = fit_stack(outer_X, outer_y, selections[arm], len(classes), args.threads)
        pred = predict_stack(model, test_X)
        result = score(y[test], pred, classes)
        result['fit_predict_seconds'] = time.perf_counter() - started
        results[arm] = result
        np.savez_compressed(args.out / f'{arm}_predictions.npz', y_true=y[test], y_pred=pred)
        joblib.dump(model, args.out / f'{arm}_model.joblib', compress=3)
        write_json(args.out / 'test_results.json', results)
    rows = ['# Tree-Based IDS üzerine HPO — yazar kodunda pilot', '',
            'Yazarların örnek verisi ve stacking mimarisi kullanıldı. Tam makale sonucunun',
            'yeniden üretimi değildir; protokol farkları protocol.json içinde kayıtlıdır.', '',
            '| Sürüm | Accuracy | Macro-F1 | Weighted-F1 | Azınlık recall | FPR |',
            '|---|---:|---:|---:|---:|---:|']
    for arm, r in results.items():
        rows.append(f"| {arm} | {r['accuracy']:.6f} | {r['macro_f1']:.6f} | "
                    f"{r['weighted_f1']:.6f} | {r['minority_recall']:.6f} | "
                    f"{r['false_positive_rate']:.6f} |")
    rows += ['', 'Tek bölünme ve küçük nadir sınıf desteği nedeniyle istatistiksel üstünlük',
             'veya tüm veri/literatür üstünlüğü iddiası yapılamaz. SMOTE her kolda aynıdır.']
    (args.out / 'report.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    write_json(args.out / 'completion.json', {'state': 'complete', 'test_rows': len(test)})
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
