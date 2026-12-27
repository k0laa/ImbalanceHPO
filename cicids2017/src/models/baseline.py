"""Faz 1: CICIDS2017 LightGBM baseline — class_weight YOK (bilinçli).

Amaç accuracy paradoksunu göstermek: genel accuracy çok yüksek görünürken
azınlık sınıflarının recall'ı çöker. Optuna araması test setine değil
validation'a bakar; burada da sadece train/val var.

Split, Faz 2 HPO ile AYNI fold'dur (src/data/dataset.py, tek kaynak).

Çalıştır:
    python -m src.models.baseline
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.config import DEFAULT_DATA_DIR, OUTPUTS_DIR, SEED, utf8_console
from src.data.dataset import train_val_fold


def main():
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default=str(OUTPUTS_DIR / "faz1_baseline.md"))
    args = ap.parse_args()

    X_tr, X_val, y_tr, y_val = train_val_fold(args.data_dir)
    print(f"Train: {len(y_tr):,}  Val: {len(y_val):,}")

    # class_weight YOK (bilinçli). 15 sınıflı softmax + aşırı dengesizlikte
    # boosting birkaç iterasyondan sonra kararsızlaşıyor (100 iter -> val_acc
    # 0.83, üstelik train acc de düşüyor); erken durdurma şart.
    # force_col_wise: LightGBM'in satır/sütun oto-seçimi koşular arası sonuç
    # oynatıyor, determinizm için sabit.
    t0 = time.perf_counter()
    model = LGBMClassifier(
        n_estimators=1200, num_leaves=127, learning_rate=0.1,
        random_state=SEED, n_jobs=-1, verbose=-1, force_col_wise=True,
    )
    model.fit(
        X_tr, y_tr,
        eval_X=X_val,
        eval_y=y_val,
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
    )
    print(f"Eğitim bitti: {model.best_iteration_} iterasyon "
          f"({time.perf_counter() - t0:.0f}s)")

    pred = model.predict(X_val)
    proba = model.predict_proba(X_val)

    acc = accuracy_score(y_val, pred)
    macro_f1 = f1_score(y_val, pred, average="macro")
    classes = list(model.classes_)
    report = classification_report(y_val, pred, digits=4, zero_division=0)
    report_dict = classification_report(y_val, pred, output_dict=True, zero_division=0)

    # PR-AUC (one-vs-rest average precision), sınıf başına + makro
    pr_auc = {c: average_precision_score(y_val == c, proba[:, i])
              for i, c in enumerate(classes)}
    macro_pr_auc = float(np.mean(list(pr_auc.values())))

    # confusion matrix, destek sırasına göre (okunabilirlik)
    order = list(y_val.value_counts().index)
    cm = confusion_matrix(y_val, pred, labels=order)

    print(f"\nAccuracy : {acc:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")
    print(f"Macro PR-AUC: {macro_pr_auc:.4f}\n")
    print(report)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    dist = pd.concat([y_tr, y_val]).value_counts()
    n_total = len(y_tr) + len(y_val)
    dist_rows = "\n".join(
        f"| {c} | {n:,} | {100 * n / n_total:.4f}% |" for c, n in dist.items()
    )
    pr_rows = "\n".join(
        f"| {c} | {pr_auc[c]:.4f} |" for c in sorted(pr_auc, key=pr_auc.get)
    )
    cm_header = "| gerçek \\ tahmin | " + " | ".join(
        str(i) for i in range(len(order))) + " |"
    cm_sep = "|---" * (len(order) + 1) + "|"
    cm_rows = "\n".join(
        f"| {i}: {c} | " + " | ".join(f"{v:,}" for v in cm[i]) + " |"
        for i, c in enumerate(order)
    )

    # paradoks cümlesi için: en düşük recall'lu azınlık sınıfı
    recalls = {c: cm[i][i] / cm[i].sum() for i, c in enumerate(order)}
    worst = min(recalls, key=recalls.get)

    md = f"""# Faz 1 — CICIDS2017 LightGBM Baseline (class_weight YOK)

Amaç: accuracy paradoksunu göstermek. Dengesizlik müdahalesi bilinçli olarak
kapalı; karşılaştırma noktası olarak Faz 2 (çok amaçlı HPO) bunun üzerine gelecek.

## Kurulum
- Veri: MachineLearningCVE (8 CSV), temizlik sonrası **{n_total:,} satır x {X_tr.shape[1]} özellik**
- Temizlik: kolon adı kırpma, `Fwd Header Length` dupu, `Destination Port` (sızıntı),
  inf/NaN satırları, duplicate satırlar düşürüldü
- Split: StratifiedKFold(5, shuffle, seed=42) ilk fold → train {len(y_tr):,} / val {len(y_val):,}
- Model: LGBMClassifier(num_leaves=127, lr=0.1), val'de erken durdurma
  (durduğu iterasyon: {model.best_iteration_}), `class_weight=None`, seed=42
- Test seti yok; sonuçlar validation üzerinde.

### Yakınsama / ön-tanı notları
- 15 sınıflı softmax + aşırı dengesizlikte boosting birkaç iterasyondan sonra
  kararsızlaşıyor: val multi_logloss optimumu ~8. iterasyonda, sonrası bozuluyor
  (100 iter → val_acc 0.83; 300 ağaç/127 yaprak → 0.93; train acc bile düşüyor).
  Erken durdurma bu yüzden şart; Faz 2 HPO'da n_estimators bu bilgiyle yorumlanmalı.
- Aynı özelliklerle binary (BENIGN vs saldırı) görevde val_acc 0.9991 →
  özellikler sağlam, zorluk çok-sınıflılık + dengesizlikte.
- `Destination Port` düşürülüp duplicate atılınca PortScan 158.930 → ~1.955
  satıra düşüyor (port bilgisi olmadan scan akışları birbirinin kopyası).
  Bu bilinçli bir sızıntı-önleme tercihi; tezde belgelenecek.

## Sınıf dağılımı (temizlik sonrası)
| Sınıf | Adet | Oran |
|---|---|---|
{dist_rows}

## Genel metrikler (validation)
| Metrik | Değer |
|---|---|
| Accuracy | **{acc:.4f}** |
| Macro-F1 | **{macro_f1:.4f}** |
| Macro PR-AUC | {macro_pr_auc:.4f} |

## Per-class rapor
```
{report}
```

## PR-AUC (one-vs-rest, kötüden iyiye)
| Sınıf | PR-AUC |
|---|---|
{pr_rows}

## Confusion matrix (satır = gerçek, sütun = tahmin, destek sırasıyla)
{cm_header}
{cm_sep}
{cm_rows}

## Sonuç
Accuracy **{acc:.4f}** ile neredeyse kusursuz görünürken, azınlık sınıfı
**{worst}** için recall yalnızca **{recalls[worst]:.4f}** — genel doğruluk,
azınlık sınıflarındaki başarısızlığı tamamen gizliyor (accuracy paradoksu).
"""
    out.write_text(md, encoding="utf-8")

    # Faz 2 analizi (src/hpo/analyze.py) baseline noktasını buradan okur
    summary = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_recall": report_dict["macro avg"]["recall"],
        "macro_pr_auc": macro_pr_auc,
        "best_iteration": model.best_iteration_,
        "per_class": {c: report_dict[c] for c in classes},
    }
    json_path = out.with_suffix(".json")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nRapor yazıldı: {out} + {json_path}")


if __name__ == "__main__":
    main()
