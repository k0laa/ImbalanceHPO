"""Faz 2: CICIDS2017 üzerinde çok amaçlı HPO (Accuracy + macro-F1 + macro-Recall).

Dengesizlik müdahalesi resampling ile DEĞİL, arama uzayındaki alpha ile:
    sample_weight(c) = (N / (K * n_c)) ** alpha
alpha=0 -> müdahale yok, alpha=1 -> sklearn 'balanced' ağırlıkları.

Erken durdurma val macro-F1 üzerinedir; multi_logloss bu veride birkaç
iterasyonda ıraksıyor (bkz. outputs/faz1_baseline.md, yakınsama notları).
Split, Faz 1 baseline ile AYNI fold'dur (src/data/dataset.py, tek kaynak).

Optuna NSGA-II sqlite'a yazar; kesilirse aynı komutla kaldığı yerden devam eder.

Çalıştır:
    python -m src.hpo.run --study cicids_mo --trials 200
Analiz + rapor:
    python -m src.hpo.analyze --study cicids_mo
"""
from __future__ import annotations

import argparse

import numpy as np
import optuna
from lightgbm import LGBMClassifier, early_stopping

from src.config import DEFAULT_DATA_DIR, SEED, storage_url, utf8_console
from src.data.dataset import train_val_fold_encoded
from src.hpo.metrics import (
    alpha_class_weights,
    confusion,
    make_macro_f1_feval,
    metrics_from_cm,
)


def make_objective(X_tr, X_val, y_tr, y_val, k: int):
    counts = np.bincount(y_tr, minlength=k)
    feval = make_macro_f1_feval(k)

    def objective(trial: optuna.Trial):
        # DENGESİZLİK KOLU: alpha=0 müdahalesiz, alpha=1 tam 'balanced'
        alpha = trial.suggest_float("alpha", 0.0, 1.0)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 3000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            "random_state": SEED,
            "n_jobs": -1,
            "verbose": -1,
            "force_col_wise": True,   # koşular arası determinizm
            "metric": "None",         # tek eval metriği macro-F1 olsun
        }
        sample_weight = alpha_class_weights(counts, alpha)[y_tr]

        model = LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            sample_weight=sample_weight,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric=feval,
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        pred = model.predict_proba(X_val).argmax(axis=1)
        acc, mf1, mrec, recall, f1 = metrics_from_cm(confusion(y_val, pred, k))

        # analiz aşaması yeniden eğitmeden per-class tablo kurabilsin
        trial.set_user_attr("best_iteration", int(model.best_iteration_))
        trial.set_user_attr("per_class_recall", recall.round(4).tolist())
        trial.set_user_attr("per_class_f1", f1.round(4).tolist())
        return acc, mf1, mrec

    return objective


def _keep_awake():
    """
    Windows'ta HPO koşarken sistemin boşta-uykuya geçmesini engelle.
    Modern Standby laptop'larda uzun koşular gece askıya alınıyor
    """
    import ctypes
    import sys

    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        )


def main():
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", default="cicids_mo")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()

    _keep_awake()

    X_tr, X_val, y_tr, y_val, classes = train_val_fold_encoded(args.data_dir)
    print(f"Train: {len(y_tr):,}  Val: {len(y_val):,}  Sınıf: {len(classes)}")

    study = optuna.create_study(
        directions=["maximize", "maximize", "maximize"],
        storage=storage_url(args.study),  # kesilirse devam eder
        study_name=args.study,
        load_if_exists=True,
    )
    # Sabit seed her süreç yeniden başlatıldığında aynı rastgele diziyi
    # baştan oynatıp önceki trial'ları kopyalıyor; seed'i mevcut trial
    # sayısından türet (deterministik ama tekrarsız).
    study.sampler = optuna.samplers.NSGAIISampler(
        population_size=50, seed=SEED + len(study.trials)
    )
    study.set_user_attr("classes", classes)
    study.set_user_attr("objectives", ["accuracy", "macro_f1", "macro_recall"])

    study.optimize(
        make_objective(X_tr, X_val, y_tr, y_val, len(classes)),
        n_trials=args.trials,
    )

    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"\nToplam tamamlanan trial: {done}")
    print(f"Pareto-optimal çözüm sayısı: {len(study.best_trials)}")
    for t in study.best_trials[:5]:
        print(f"  acc={t.values[0]:.4f}  mF1={t.values[1]:.4f}  "
              f"mRec={t.values[2]:.4f}  alpha={t.params['alpha']:.2f}")


if __name__ == "__main__":
    main()
