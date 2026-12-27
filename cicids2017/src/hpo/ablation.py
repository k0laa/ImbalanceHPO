"""Adil baseline ablasyonu: knee konfigürasyonu ama alpha=0 (reweight KAPALI).

macro-F1 kazancının ne kadarı "düzgün eğitim"den (macro-F1 erken durdurma +
uygun kapasite/LR), ne kadarı alpha reweight'ten geliyor, onu ayrıştırır.
Sonuç outputs/faz2_ablation.json'a yazılır; analyze.py raporda gösterir.

Çalıştır:
    python -m src.hpo.ablation --study cicids_mo
    python -m src.hpo.analyze --study cicids_mo   # raporu tazele
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import optuna
from lightgbm import LGBMClassifier, early_stopping

from src.config import OUTPUTS_DIR, SEED, storage_url, utf8_console
from src.data.dataset import train_val_fold_encoded
from src.hpo.metrics import confusion, make_macro_f1_feval, metrics_from_cm
from src.hpo.pareto import pick_knee

HPO_PARAM_KEYS = [
    "n_estimators", "learning_rate", "num_leaves", "min_child_samples",
    "feature_fraction", "lambda_l1", "lambda_l2",
]


def main():
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", default="cicids_mo")
    ap.add_argument("--out", default=str(OUTPUTS_DIR / "faz2_ablation.json"))
    args = ap.parse_args()

    study = optuna.load_study(study_name=args.study, storage=storage_url(args.study))
    pareto = study.best_trials
    knee = pareto[pick_knee(pareto)[0]]
    print(f"Knee: trial {knee.number} (alpha={knee.params['alpha']:.3f})")

    X_tr, X_val, y_tr, y_val, classes = train_val_fold_encoded()
    k = len(classes)

    params = {key: knee.params[key] for key in HPO_PARAM_KEYS}
    params.update(random_state=SEED, n_jobs=-1, verbose=-1,
                  force_col_wise=True, metric="None")

    t0 = time.perf_counter()
    model = LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,  # sample_weight YOK: alpha=0 ile birebir aynı şey
        eval_X=X_val,
        eval_y=y_val,
        eval_metric=make_macro_f1_feval(k),
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
    )
    pred = model.predict_proba(X_val).argmax(axis=1)
    acc, mf1, mrec, recall, f1 = metrics_from_cm(confusion(y_val, pred, k))
    print(f"alpha=0: acc={acc:.4f}  mF1={mf1:.4f}  mRec={mrec:.4f}  "
          f"(durduğu iter: {model.best_iteration_}, {time.perf_counter() - t0:.0f}s)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "knee_trial": knee.number,
        "knee_alpha": knee.params["alpha"],
        "knee_values": list(knee.values),
        "params": {key: knee.params[key] for key in HPO_PARAM_KEYS},
        "alpha0": {
            "accuracy": acc,
            "macro_f1": mf1,
            "macro_recall": mrec,
            "best_iteration": int(model.best_iteration_),
            "per_class_recall": recall.round(4).tolist(),
            "per_class_f1": f1.round(4).tolist(),
        },
    }, indent=2), encoding="utf-8")
    print(f"Yazıldı: {out} — raporu tazelemek için: python -m src.hpo.analyze")


if __name__ == "__main__":
    main()
