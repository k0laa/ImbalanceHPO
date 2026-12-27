import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from src.config import OUTPUTS_DIR
from src.data.dataset import SeverstalDataset
from src.models.baseline import build_unet_resnet34
from src.training.cascade_cv import BLENDS, CV, GATES, OUT, infer_counts, metrics, stats
from src.training.transforms import BaselineTransform


@torch.inference_mode()
def main():
    root = Path("kaggle/final_submission")
    root.mkdir(exist_ok=True)
    cascade = json.loads((OUT / "results.json").read_text())
    totals = {"single": [], "cascade": []}
    scores = {k: [] for k in totals}
    choices = []
    for k in range(3):
        z = np.load(OUT / f"fold{k}.npz")
        truth = z["truth"]
        ids = z["ids"]
        manifest = CV / f"fold_{k}.csv"
        frame = pd.read_csv(manifest).set_index("image_id").loc[ids]
        candidates = [z["base"]]
        models = []
        for r in (1, 2):
            m = build_unet_resnet34(False).cuda().eval()
            m.load_state_dict(
                torch.load(
                    OUTPUTS_DIR / f"class2_alerts_v1/fold{k}_b1_r{r}.pth",
                    weights_only=True,
                    map_location="cpu",
                )
            )
            models.append(m)
        batches = [[], []]
        names = []
        for b in DataLoader(
            SeverstalDataset("validation", manifest_path=manifest), batch_size=4, num_workers=2
        ):
            x, y = b["image"].cuda(), b["mask"].cuda()
            x = BaselineTransform(False)(x, y)[0]
            with torch.autocast("cuda"):
                for m, arr in zip(models, batches, strict=False):
                    pred = F.interpolate(
                        (m(x).float().sigmoid() >= 0.5).float(), size=(256, 1600), mode="nearest"
                    ).bool()
                    arr.append(infer_counts(pred, y.bool()).cpu().numpy())
            names += b["image_id"]
        assert list(ids) == names
        candidates += [np.concatenate(a) for a in batches]
        for half, (c, e) in enumerate(
            StratifiedGroupKFold(2, shuffle=True, random_state=314).split(
                frame, frame.class_2, frame.group
            )
        ):

            def stat(p, idx, truth=truth):
                a = np.zeros(len(idx), bool)
                return metrics(stats(p[idx], truth[idx], a, a))

            ref = stat(candidates[0], c)
            eligible = []
            for r, p in enumerate(candidates):
                v = stat(p, c)
                if v["macro"] >= ref["macro"] - 1e-12 and v["false_alarms"] - ref[
                    "false_alarms"
                ] <= 0.01 * (v["images"] - v["positive"]):
                    eligible.append(
                        ((-v["misses"], v["macro"], v["class2"], -v["false_alarms"]), r)
                    )
            r = max(eligible)[1]
            choices.append(r)
            rule = cascade["choices"][2 * k + half]["two"]
            if rule == "B1":
                p = z["base"]
            else:
                g = GATES.index((rule["coarse_threshold"], rule["margin"]))
                w = BLENDS.index((rule["fine_weight"], rule["mask_threshold"]))
                p = (z["gate"][:, :, g, :, None] * z["blend"][:, :, w]).sum(1)
            for name, arr in [("single", candidates[r]), ("cascade", p)]:
                totals[name].append(stat(arr, e))
                n, h = arr[e].transpose(2, 0, 1)
                den = n + truth[e]
                scores[name].extend(
                    np.divide(2 * h, den, out=np.ones_like(den, dtype=float), where=den > 0).ravel()
                )
        print("Fold complete", k, flush=True)
    pooled = {}
    for name, parts in totals.items():
        pooled[name] = metrics(
            {
                k: np.sum([p[k] for p in parts], axis=0).tolist()
                for k in parts[0]
                if k not in ("macro", "class2")
            }
        )
        pooled[name]["local_competition_metric"] = float(np.mean(scores[name]))
    assert abs(pooled["cascade"]["macro"] - cascade["pooled"]["two_stage"]["macro"]) < 1e-10
    winner = max(pooled, key=lambda n: pooled[n]["local_competition_metric"])
    rule = Counter(json.dumps(v["two"], sort_keys=True) for v in cascade["choices"]).most_common(1)[
        0
    ][0]
    report = dict(
        pooled=pooled,
        choices=choices,
        selected=winner,
        deployment_fold=0,
        deployment_recipe=Counter(choices).most_common(1)[0][0],
        deployment_cascade=json.loads(rule),
        policy=(
            "Choose family by pooled validation competition metric. Deploy fold 0, "
            "modal selected settings."
        ),
    )
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
