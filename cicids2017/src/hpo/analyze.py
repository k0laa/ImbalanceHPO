"""Faz 2 analizi: Pareto front görselleri, knee point, Faz 1 kıyası, rapor.

Girdi: run.py'nin doldurduğu sqlite study + outputs/faz1_baseline.json.
Çıktı (outputs/): faz2_hpo.md, faz2_pareto_front.html, faz2_hypervolume.{html,png},
faz2_param_importances_*.html, faz2_front.png, faz2_alpha_etki.png, faz2_pareto.csv

Çalıştır:
    python -m src.hpo.analyze --study cicids_mo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import plotly.graph_objects as go

from src.config import OUTPUTS_DIR, utf8_console
from src.config import storage_url as _storage_url
from src.hpo.pareto import OBJ_NAMES, fmt_params, pick_knee

PARAM_KEYS = [
    "alpha", "n_estimators", "learning_rate", "num_leaves",
    "min_child_samples", "feature_fraction", "lambda_l1", "lambda_l2",
]


def _plt():
    """matplotlib'i başsız (Agg) modda tembel yükle."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_pareto_front_3d(study, base_pt, knee, outdir: Path) -> Path:
    """3B interaktif front + baseline ve knee işaretleri."""
    fig = optuna.visualization.plot_pareto_front(study, target_names=OBJ_NAMES)
    fig.add_trace(go.Scatter3d(
        x=[base_pt[0]], y=[base_pt[1]], z=[base_pt[2]],
        mode="markers+text", text=["Faz 1 baseline"], textposition="top center",
        marker={"size": 8, "color": "black", "symbol": "diamond"},
        name="Faz 1 baseline",
    ))
    fig.add_trace(go.Scatter3d(
        x=[knee.values[0]], y=[knee.values[1]], z=[knee.values[2]],
        mode="markers+text", text=["knee"], textposition="bottom center",
        marker={"size": 8, "color": "red", "symbol": "x"},
        name="Knee point",
    ))
    path = outdir / "faz2_pareto_front.html"
    fig.write_html(path)
    return path


def save_hypervolume(study, base_pt, done, outdir: Path):
    """HV tarihçesi (yakınsama kanıtı). Referans: Faz 1 baseline noktası;
    geçersizse trial minimumlarına düşer. (html+png, son HV, son çeyrek payı)"""
    hv_note = "referans = Faz 1 baseline noktası"
    try:
        fig = optuna.visualization.plot_hypervolume_history(
            study, reference_point=list(base_pt)
        )
    except Exception:
        lo = np.array([t.values for t in done]).min(axis=0) - 1e-3
        hv_note = f"referans = trial minimumları {lo.round(4).tolist()}"
        fig = optuna.visualization.plot_hypervolume_history(
            study, reference_point=lo.tolist()
        )
    fig.write_html(outdir / "faz2_hypervolume.html")

    hv_x = np.asarray(fig.data[0].x, dtype=float)
    hv_y = np.asarray(fig.data[0].y, dtype=float)
    plt = _plt()
    f, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hv_x, hv_y)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Hypervolume")
    ax.set_title(f"Hypervolume tarihçesi ({hv_note})")
    ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(outdir / "faz2_hypervolume.png", dpi=150)
    plt.close(f)

    final_hv = float(hv_y[-1])
    q3 = int(len(hv_y) * 0.75)
    last_quarter = (final_hv - hv_y[q3]) / final_hv if final_hv > 0 else 0.0
    return hv_note, final_hv, last_quarter


def save_param_importances(study, outdir: Path) -> list[Path]:
    files = []
    for i, name in enumerate(OBJ_NAMES):
        fig = optuna.visualization.plot_param_importances(
            study, target=lambda t, i=i: t.values[i], target_name=name
        )
        path = outdir / f"faz2_param_importances_{['acc', 'mf1', 'mrec'][i]}.html"
        fig.write_html(path)
        files.append(path)
    return files


def save_front_png(done, pareto, base_pt, knee, outdir: Path) -> Path:
    """Statik 2B projeksiyonlar (tez için)."""
    all_v = np.array([t.values for t in done])
    par_v = np.array([t.values for t in pareto])
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (xi, yi) in zip(axes, [(0, 1), (2, 1)], strict=True):
        ax.scatter(all_v[:, xi], all_v[:, yi], s=10, c="lightgray",
                   label="tüm trial'lar")
        ax.scatter(par_v[:, xi], par_v[:, yi], s=25, c="tab:blue",
                   label="Pareto front")
        ax.scatter(base_pt[xi], base_pt[yi], marker="*", s=220, c="black",
                   label="Faz 1 baseline", zorder=5)
        ax.scatter(knee.values[xi], knee.values[yi], marker="X", s=120,
                   c="red", label="knee", zorder=5)
        ax.set_xlabel(OBJ_NAMES[xi])
        ax.set_ylabel(OBJ_NAMES[yi])
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Faz 2 Pareto front ({len(done)} trial)")
    fig.tight_layout()
    path = outdir / "faz2_front.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_alpha_effect_png(done, pareto, outdir: Path) -> Path:
    """Dengesizlik kolunun etkisi: alpha'ya karşı macro-F1 ve macro-Recall."""
    alphas = np.array([t.params["alpha"] for t in done])
    values = np.array([t.values for t in done])
    p_alphas = np.array([t.params["alpha"] for t in pareto])
    p_values = np.array([t.values for t in pareto])
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, obj_i in zip(axes, [1, 2], strict=True):
        ax.scatter(alphas, values[:, obj_i], s=12, c="lightgray",
                   label="tüm trial'lar")
        ax.scatter(p_alphas, p_values[:, obj_i], s=30, c="tab:blue",
                   label="Pareto front")
        ax.set_xlabel("alpha (dengesizlik kolu)")
        ax.set_ylabel(OBJ_NAMES[obj_i])
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Alpha'nın azınlık metriklerine etkisi")
    fig.tight_layout()
    path = outdir / "faz2_alpha_etki.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_pareto_csv(pareto, outdir: Path) -> Path:
    """Front'u tez tabloları için CSV olarak dök."""
    rows = []
    for t in pareto:
        row = {
            "trial": t.number,
            "accuracy": t.values[0],
            "macro_f1": t.values[1],
            "macro_recall": t.values[2],
            "best_iteration": t.user_attrs.get("best_iteration"),
        }
        row.update({k: t.params[k] for k in PARAM_KEYS})
        rows.append(row)
    path = outdir / "faz2_pareto.csv"
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(
        path, index=False
    )
    return path


def ablation_section(base_pt, knee, outdir: Path) -> str:
    """Varsa ablasyon (knee ayarları, alpha=0) bölümünü kur (bkz. ablation.py)."""
    abl_path = outdir / "faz2_ablation.json"
    if not abl_path.exists():
        return ""
    abl = json.loads(abl_path.read_text(encoding="utf-8"))
    a0 = abl["alpha0"]
    kv = abl["knee_values"]
    stale = (
        f" *(not: ablasyon trial {abl['knee_trial']} knee'sine göre koşuldu;"
        " front o zamandan değişmiş)*"
        if abl["knee_trial"] != knee.number else ""
    )
    rows = []
    for name, (b, m, kn) in [
        ("Accuracy", (base_pt[0], a0["accuracy"], kv[0])),
        ("macro-F1", (base_pt[1], a0["macro_f1"], kv[1])),
        ("macro-Recall", (base_pt[2], a0["macro_recall"], kv[2])),
    ]:
        total = kn - b
        train_part = m - b
        alpha_part = kn - m
        pct = (f"%{100 * train_part / total:.0f} eğitim / "
               f"%{100 * alpha_part / total:.0f} alpha" if abs(total) > 1e-9 else "—")
        rows.append(f"| {name} | {b:.4f} | {m:.4f} | {kn:.4f} "
                    f"| {train_part:+.4f} | {alpha_part:+.4f} | {pct} |")
    body = "\n".join(rows)
    header = (f"| Metrik | Faz 1 baseline | Knee ayarları, alpha=0 "
              f"| Knee (alpha={abl['knee_alpha']:.2f}) | Δ eğitim | Δ alpha | Pay |")
    return f"""
## Ablasyon: kazanç düzgün eğitimden mi, alpha'dan mı?{stale}
Knee'nin TÜM ayarları (kapasite, LR, macro-F1 erken durdurma) sabit tutulup
yalnızca reweight kapatıldı (alpha=0, durduğu iterasyon: {a0["best_iteration"]}).

{header}
|---|---|---|---|---|---|---|
{body}

"Δ eğitim" = (alpha=0) − baseline: macro-F1 erken durdurma + HPO kapasite/LR'nin
tek başına katkısı. "Δ alpha" = knee − (alpha=0): reweight'in eklediği kısım.
"""


def main():
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", default="cicids_mo")
    ap.add_argument("--baseline-json", default=str(OUTPUTS_DIR / "faz1_baseline.json"))
    ap.add_argument("--outdir", default=str(OUTPUTS_DIR))
    args = ap.parse_args()

    study = optuna.load_study(study_name=args.study, storage=_storage_url(args.study))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pareto = study.best_trials
    classes = study.user_attrs["classes"]
    base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
    base_pt = (base["accuracy"], base["macro_f1"], base["macro_recall"])
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Tamamlanan trial: {len(done)}, Pareto: {len(pareto)}")

    knee_i, _ = pick_knee(pareto)
    knee = pareto[knee_i]

    save_pareto_front_3d(study, base_pt, knee, outdir)
    hv_note, final_hv, hv_last_q = save_hypervolume(study, base_pt, done, outdir)
    imp_files = save_param_importances(study, outdir)
    save_front_png(done, pareto, base_pt, knee, outdir)
    save_alpha_effect_png(done, pareto, outdir)
    csv_path = save_pareto_csv(pareto, outdir)

    # per-class yan yana tablo (Faz 1 vs knee)
    kr = knee.user_attrs["per_class_recall"]
    kf = knee.user_attrs["per_class_f1"]
    per_class_rows = []
    for i, c in enumerate(classes):
        br = base["per_class"][c]["recall"]
        bf = base["per_class"][c]["f1-score"]
        per_class_rows.append(
            f"| {c} | {int(base['per_class'][c]['support']):,} "
            f"| {br:.4f} | {kr[i]:.4f} | {kr[i] - br:+.4f} "
            f"| {bf:.4f} | {kf[i]:.4f} | {kf[i] - bf:+.4f} |"
        )
    per_class_table = "\n".join(per_class_rows)

    # temsilci front noktaları
    reps = [("Knee (seçilen)", knee)]
    for i, nm in enumerate(OBJ_NAMES):
        reps.append((f"Max {nm}", max(pareto, key=lambda t, i=i: t.values[i])))
    rep_rows = "\n".join(
        f"| {nm} | {t.number} | {t.values[0]:.4f} | {t.values[1]:.4f} "
        f"| {t.values[2]:.4f} | {t.params['alpha']:.3f} |"
        for nm, t in reps
    )

    md = f"""# Faz 2 — Çok Amaçlı HPO (CICIDS2017)

- Study: `{args.study}` — **{len(done)} tamamlanmış trial**, NSGA-II (pop=50, seed=42)
- Objektifler (maximize): Accuracy, macro-F1, macro-Recall — hepsi validation'da
- Split: Faz 1 ile aynı fold (src/data/dataset.py — StratifiedKFold(5, shuffle,
  seed=42) ilk split)
- Resampling YOK. Dengesizlik kolu: `sample_weight = (N/(K*n_c))**alpha`, alpha∈[0,1]
- Erken durdurma: val macro-F1, sabır 50 (multi_logloss bu veride ıraksıyor,
  bkz. faz1_baseline.md)
- Test setine dokunulmadı.

## Pareto front
- **{len(pareto)} Pareto-optimal çözüm** — tam liste: [faz2_pareto.csv]({csv_path.name})
- Görseller: [faz2_pareto_front.html](faz2_pareto_front.html) (3B, baseline ve
  knee işaretli), [faz2_front.png](faz2_front.png) (2B projeksiyonlar),
  [faz2_alpha_etki.png](faz2_alpha_etki.png) (dengesizlik kolunun etkisi)
- Parametre önemleri: {", ".join(f"[{p.name}]({p.name})" for p in imp_files)}
- Yakınsama: [faz2_hypervolume.png](faz2_hypervolume.png) — son HV
  {final_hv:.6f} ({hv_note}); HV artışının %{100 * hv_last_q:.1f}'i son
  çeyrek trial'larda geldi (düşükse arama plato yapmış demektir).

### Temsilci noktalar
| Nokta | Trial | Accuracy | macro-F1 | macro-Recall | alpha |
|---|---|---|---|---|---|
| Faz 1 baseline | — | {base_pt[0]:.4f} | {base_pt[1]:.4f} | {base_pt[2]:.4f} | — |
{rep_rows}

### Knee point seçimi
Front [0,1]'e ölçeklenip ideal noktaya (1,1,1) Öklid uzaklığı en küçük çözüm
seçildi: **trial {knee.number}**.

```
{fmt_params(knee)}
```

## Per-class: Faz 1 baseline vs knee (validation)
| Sınıf | Support | Recall (F1) | Recall (F2 knee) | Δ | F1 (F1) | F1 (F2 knee) | Δ |
|---|---|---|---|---|---|---|---|
{per_class_table}

> **Taban etkisi notu:** Heartbleed (toplam 11 örnek, val'de 2),
> SQL Injection (21/4) ve Infiltration (36/7) istatistiksel olarak anlamlı
> ölçüm için fazla küçük; recall'ları {{0, 0.25, 0.5, 1}} gibi kaba adımlarla
> oynar ve macro metriklere gürültü katar. Yöntemin kazancı orta-nadir
> sınıflarda (Bot, XSS, Brute Force, PortScan, DoS Slowhttptest, SSH-Patator)
> ölçülmelidir; ultra-nadir sınıflar tezde ayrıca tartışılacak.
{ablation_section(base_pt, knee, outdir)}
## Özet
Knee noktası baseline'a göre: Accuracy {base_pt[0]:.4f} → {knee.values[0]:.4f},
macro-F1 {base_pt[1]:.4f} → {knee.values[1]:.4f},
macro-Recall {base_pt[2]:.4f} → {knee.values[2]:.4f}.
"""
    report = outdir / "faz2_hpo.md"
    report.write_text(md, encoding="utf-8")
    print(f"Rapor: {report}")
    print(f"Knee: trial {knee.number}  acc={knee.values[0]:.4f}  "
          f"mF1={knee.values[1]:.4f}  mRec={knee.values[2]:.4f}")
    print(fmt_params(knee))


if __name__ == "__main__":
    main()
