"""SMOTE-free model search on the project's EXISTING validation fold.

Run: python -m src.models.benchmark --stop-on-win
Resume: repeat identical command; completed candidates are verified and reused.
A win means validation macro-F1 exceeds the stored HPO reference, not test superiority.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from src.config import OUTPUTS_DIR, SEED
from src.data.dataset import first_fold_indices, load_clean_cached


class BoostingCandidate(BaseEstimator):
    """Fixed boosting configuration; encode labels and use train-only class counts."""

    def __init__(self, family="xgboost", alpha=0.65, depth=6, jobs=4):
        self.family, self.alpha, self.depth, self.jobs = family, alpha, depth, jobs

    def fit(self, X, y, Xval=None, yval=None):
        self.encoder_ = LabelEncoder().fit(y)
        encoded = self.encoder_.transform(y)
        counts = np.bincount(encoded)
        weights = (len(y) / (len(counts) * counts)) ** self.alpha
        if self.family == "xgboost":
            from xgboost import XGBClassifier

            self.model_ = XGBClassifier(
                n_estimators=250,
                max_depth=self.depth,
                learning_rate=0.08,
                tree_method="hist",
                n_jobs=self.jobs,
                random_state=SEED,
                objective="multi:softprob",
            )
        else:
            from lightgbm import LGBMClassifier

            self.model_ = LGBMClassifier(
                n_estimators=250,
                num_leaves=63,
                learning_rate=0.03,
                objective="multiclassova",
                n_jobs=self.jobs,
                random_state=SEED,
                force_col_wise=True,
                verbosity=-1,
            )
        if self.family == "lightgbm" and Xval is not None:
            from lightgbm import early_stopping

            from src.hpo.metrics import make_macro_f1_feval

            self.model_.set_params(metric="None")
            self.model_.fit(
                X,
                encoded,
                sample_weight=weights[encoded],
                eval_X=Xval,
                eval_y=self.encoder_.transform(yval),
                eval_metric=make_macro_f1_feval(len(counts)),
                callbacks=[early_stopping(40, verbose=False)],
            )
        else:
            self.model_.fit(X, encoded, sample_weight=weights[encoded])
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(self.model_.predict(X).astype(int))


def candidates(jobs, suite="trees"):
    if suite == "xgb_extended":
        return [
            ("xgb_depth10_alpha065", BoostingCandidate(depth=10, jobs=jobs)),
            ("xgb_depth12_alpha065", BoostingCandidate(depth=12, jobs=jobs)),
            ("xgb_depth8_alpha1", BoostingCandidate(depth=8, alpha=1, jobs=jobs)),
            ("xgb_depth10_alpha035", BoostingCandidate(depth=10, alpha=0.35, jobs=jobs)),
        ]
    if suite == "boosting":
        return [
            ("xgb_depth6_alpha065", BoostingCandidate(jobs=jobs)),
            ("xgb_depth8_alpha065", BoostingCandidate(depth=8, jobs=jobs)),
            ("xgb_depth6_unweighted", BoostingCandidate(alpha=0, jobs=jobs)),
            ("lgbm_ova_alpha065", BoostingCandidate(family="lightgbm", jobs=jobs)),
        ]
    common = dict(random_state=SEED)
    return [
        (
            "dt_entropy_balanced",
            DecisionTreeClassifier(**common, criterion="entropy", class_weight="balanced"),
        ),
        ("dt_entropy", DecisionTreeClassifier(**common, criterion="entropy")),
        (
            "extra_trees_balanced",
            ExtraTreesClassifier(**common, n_estimators=200, class_weight="balanced", n_jobs=jobs),
        ),
        (
            "rf_entropy",
            RandomForestClassifier(**common, n_estimators=200, criterion="entropy", n_jobs=jobs),
        ),
        (
            "extra_trees_entropy",
            ExtraTreesClassifier(
                **common, n_estimators=200, criterion="entropy", max_features=0.5, n_jobs=jobs
            ),
        ),
        (
            "rf_entropy_balanced",
            RandomForestClassifier(
                **common,
                n_estimators=200,
                criterion="entropy",
                max_features=0.5,
                class_weight="balanced_subsample",
                n_jobs=jobs,
            ),
        ),
    ]


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def write_report(out, manifest, results):
    reference = manifest["reference_macro_f1"]
    lines = [
        "# Çoklu model karşılaştırması",
        "",
        "Aynı %80/%20 eğitim/doğrulama bölünmesi; 15 sınıf ve 76 özellik. SMOTE yok.",
        (
            "Bu sonuçlar bağımsız test değildir. Doğrulama üzerinde rakip arama/model "
            "seçimi yapılmaktadır."
        ),
        (
            "Referans HPO skoru mevcut kayıttan alınmıştır; 200 denemeyle "
            "seçilmiştir. Rakip bütçeleri eşit değildir."
        ),
        (
            f"Geçme ölçütü: macro-F1 > {reference:.8f}. Diğer metriklerde üstünlük "
            "ayrıca değerlendirilmelidir."
        ),
        "",
        (
            "| Model | Accuracy % | Macro-F1 % | Macro recall % | Minority recall % | "
            "Fark (puan) | Eğitim sn |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| HPO referans (kayıt) | {manifest['reference_values'][0] * 100:.4f} | "
            f"{reference * 100:.4f} | {manifest['reference_values'][2] * 100:.4f} | — "
            "| 0 | — |"
        ),
    ]
    for row in sorted(results, key=lambda r: r["macro_f1"], reverse=True):
        lines.append(
            f"| {row['name']} | {row['accuracy'] * 100:.4f} | "
            f"{row['macro_f1'] * 100:.4f} | {row['macro_recall'] * 100:.4f} | "
            f"{row['minority_recall'] * 100:.4f} | "
            f"{(row['macro_f1'] - reference) * 100:+.4f} | {row['fit_seconds']:.1f} |"
        )
    if results:
        best = max(results, key=lambda r: r["macro_f1"])
        lines += [
            "",
            f"## En iyi rakibin sınıfları: {best['name']}",
            "",
            "| Sınıf | Destek | Precision % | Recall % | F1 % |",
            "|---|---:|---:|---:|---:|",
        ]
        for c, r in best["per_class"].items():
            lines.append(
                f"| {c} | {r['support']:.0f} | {r['precision'] * 100:.2f} | "
                f"{r['recall'] * 100:.2f} | {r['f1-score'] * 100:.2f} |"
            )
    lines += [
        "",
        (
            "Heartbleed, SQL Injection ve Infiltration destekleri çok küçüktür; "
            "birkaç örnek macro-F1 sıralamasını değiştirebilir."
        ),
        (
            "2018 genellemesi bu deneyde ölçülmedi. HPO modelinin bağımsız test "
            "macro-F1 %88,94 sonucu bu tabloya dahil değildir."
        ),
        (
            "Bütün adaylar manifest.json içinde önceden kayıtlıdır. Sonuç dosyaları "
            "parametreleri, sürümleri, bölünme özetini ve hata matrisini içerir."
        ),
    ]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "model_benchmark")
    parser.add_argument("--reference", type=Path, default=OUTPUTS_DIR / "faz2_ablation.json")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--suite", choices=["trees", "boosting", "xgb_extended"], default="trees")
    parser.add_argument("--stop-on-win", action="store_true")
    parser.add_argument("--models", nargs="+", help="Run only these candidate names")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = json.loads(args.reference.read_text())
    X, y = load_clean_cached()
    train, val = first_fold_indices(X, y)
    assert not np.intersect1d(train, val).size
    assert len(train) + len(val) == len(y)
    names = sorted(y.unique())
    majority = y.iloc[train].value_counts().idxmax()
    grid = candidates(args.jobs, args.suite)
    if args.models:
        unknown = set(args.models) - {name for name, _ in grid}
        if unknown:
            parser.error(f"Unknown candidate names: {sorted(unknown)}")
        grid = [(name, model) for name, model in grid if name in args.models]
    # Cache-content hash detects data changes even with identical row counts.
    from src.config import CACHE_PATH

    with CACHE_PATH.open("rb") as stream:
        data_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(
        protocol="existing_validation_80_20",
        seed=SEED,
        reference_values=reference["knee_values"],
        reference_macro_f1=reference["knee_values"][1],
        reference_path=str(args.reference.resolve()),
        data_sha256=data_hash,
        split_sha256=hashlib.sha256(train.tobytes() + val.tobytes()).hexdigest(),
        train=len(train),
        validation=len(val),
        features=list(X.columns),
        classes=names,
        sklearn=sklearn.__version__,
        python=platform.python_version(),
        stop_on_win=args.stop_on_win,
        candidates=[dict(name=n, params=m.get_params()) for n, m in grid],
    )
    if args.suite in ("boosting", "xgb_extended"):
        import lightgbm
        import xgboost

        manifest["boosting_versions"] = dict(
            xgboost=xgboost.__version__, lightgbm=lightgbm.__version__
        )
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Manifest changed; use a new output directory.")
    save_json(manifest_path, manifest)
    results = []
    Xtr, Xval, ytr, yval = X.iloc[train], X.iloc[val], y.iloc[train], y.iloc[val]
    del X
    gc.collect()
    for name, model in grid:
        destination = args.out / f"{name}.json"
        if destination.exists():
            row = json.loads(destination.read_text())
        else:
            print(f"START {name}", flush=True)
            started = time.perf_counter()
            model.fit(Xtr, ytr, Xval, yval) if isinstance(model, BoostingCandidate) else model.fit(
                Xtr, ytr
            )
            elapsed = time.perf_counter() - started
            pred = model.predict(Xval)
            report = classification_report(
                yval, pred, labels=names, output_dict=True, zero_division=0
            )
            row = dict(
                name=name,
                params=model.get_params(),
                fit_seconds=elapsed,
                accuracy=accuracy_score(yval, pred),
                macro_f1=report["macro avg"]["f1-score"],
                macro_recall=report["macro avg"]["recall"],
                minority_recall=float(
                    np.mean([report[c]["recall"] for c in names if c != majority])
                ),
                per_class={c: report[c] for c in names},
                confusion_matrix=confusion_matrix(yval, pred, labels=names).tolist(),
            )
            save_json(destination, row)
            np.savez_compressed(
                args.out / f"{name}_predictions.npz",
                indices=val,
                predicted=np.asarray(pred, dtype=str),
            )
        results.append(row)
        write_report(args.out, manifest, results)
        print(
            (
                f"DONE {name}: macro-F1={row['macro_f1']:.6f}, "
                f"delta={(row['macro_f1'] - manifest['reference_macro_f1']) * 100:+.3f} pp"
            ),
            flush=True,
        )
        # Remove fitted estimators held by grid before the next candidate.
        model.__dict__.clear()
        gc.collect()
        if args.stop_on_win and row["macro_f1"] > manifest["reference_macro_f1"]:
            print("STOP: reference exceeded on validation, not independent test.", flush=True)
            break
    else:
        print("Candidate budget exhausted. No further automatic search.", flush=True)


if __name__ == "__main__":
    main()
