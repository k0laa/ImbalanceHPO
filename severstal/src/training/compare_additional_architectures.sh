#!/bin/bash
set -eu
for model in deeplabv3plus_resnet34 linknet_resnet34; do
  out="outputs/architecture/${model}_b1_settings"
  if [[ ! -e "$out/baseline_summary.json" ]]; then
    mkdir -p "$out"
    .venv-gpu/bin/python -u -m src.training.train_baseline --architecture "$model" --epochs 20 --patience 20 --batch-size 8 --class-weight-mode sqrt_neg_pos --output-dir "$out" > "$out/train.log" 2>&1
  fi
  .venv-gpu/bin/python -m src.training.compare_models --first outputs/b1_weighted_baseline_local_guarded/baseline_best.pth --second "$out/baseline_best.pth" --second-architecture "$model" --output "$out/paired_vs_b1.json"
done
