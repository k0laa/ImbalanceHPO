"""Proje genelindeki yollar ve tekrar üretilebilirlik sabitleri."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
VAL_SIZE = 0.10
TEST_SIZE = 0.10

# Faz 3 baseline protokolü. Orijinal görüntüler 256x1600'dür; ilk kontrollü
# baseline ve ilk HPO ailesi hesap maliyetini yönetmek için 256x512 kullanır.
BASELINE_IMAGE_HEIGHT = 256
BASELINE_IMAGE_WIDTH = 512

DEFAULT_DATA_DIR = Path(
    os.environ.get("SEVERSTAL_DATA_DIR", ROOT / "data" / "severstal")
)
OUTPUTS_DIR = ROOT / "outputs"
SPLIT_PATH = OUTPUTS_DIR / "severstal_split.csv"
SUMMARY_PATH = OUTPUTS_DIR / "severstal_summary.json"
