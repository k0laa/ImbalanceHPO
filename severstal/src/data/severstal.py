"""Severstal veri denetimi ve tek kaynak train/validation protokolü."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_DATA_DIR, SEED, SPLIT_PATH, SUMMARY_PATH, TEST_SIZE, VAL_SIZE

CLASS_IDS = (1, 2, 3, 4)


def validate_layout(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Zorunlu dosya ve klasörlerin varlığını doğrula."""
    required = (
        data_dir / "train.csv",
        data_dir / "sample_submission.csv",
        data_dir / "train_images",
        data_dir / "test_images",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Eksik Severstal girdileri: " + ", ".join(missing))


def image_table(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Her eğitim görüntüsü için dört sınıflı varlık tablosu oluştur."""
    validate_layout(data_dir)
    annotations = pd.read_csv(data_dir / "train.csv")
    expected = {"ImageId", "ClassId", "EncodedPixels"}
    if not expected.issubset(annotations.columns):
        columns = sorted(annotations.columns)
        raise ValueError(f"train.csv kolonları beklenen şemada değil: {columns}")

    image_ids = sorted(path.name for path in (data_dir / "train_images").glob("*.jpg"))
    table = pd.DataFrame({"image_id": image_ids})
    encoded = annotations["EncodedPixels"].fillna("").astype(str).str.strip()
    positive = annotations.loc[encoded.ne(""), ["ImageId", "ClassId"]].drop_duplicates()

    for class_id in CLASS_IDS:
        members = set(positive.loc[positive["ClassId"].eq(class_id), "ImageId"])
        table[f"class_{class_id}"] = table["image_id"].isin(members).astype("int8")

    class_cols = [f"class_{class_id}" for class_id in CLASS_IDS]
    table["has_defect"] = table[class_cols].any(axis=1).astype("int8")
    table["label_signature"] = table[class_cols].astype(str).agg("".join, axis=1)
    return table


def _strata(table: pd.DataFrame) -> pd.Series:
    """Nadir çoklu-etiket kombinasyonlarını stratify edilebilir hale getir."""
    signature_counts = table["label_signature"].value_counts()
    strata = table["label_signature"].copy()
    rare = strata.map(signature_counts).lt(2)
    # Tek örnekli bir kombinasyon kendi başına stratify edilemez. Onu negatiflerle
    # birleştirmek yerine, en sık görülen kusurlu kombinasyona bağlayarak kusurlu/
    # kusursuz dengesini koru. Sınıf-bazlı dağılım özet dosyasında ayrıca denetlenir.
    positive_signatures = table.loc[table["has_defect"].eq(1), "label_signature"]
    positive_fallback = positive_signatures.value_counts().index[0]
    strata.loc[rare & table["has_defect"].eq(1)] = positive_fallback
    strata.loc[rare & table["has_defect"].eq(0)] = "0000"
    return strata


def split_table(table: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Etiketli görüntülerden sabit %80 train/%10 val/%10 test üret."""
    train_idx, held_out_idx = train_test_split(
        table.index,
        test_size=VAL_SIZE + TEST_SIZE,
        random_state=seed,
        shuffle=True,
        stratify=_strata(table),
    )
    held_out = table.loc[held_out_idx]
    held_out_strata = _strata(held_out)
    if held_out_strata.value_counts().min() < 2:
        held_out_strata = None
    val_idx, test_idx = train_test_split(
        held_out.index,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        random_state=seed + 1,
        shuffle=True,
        stratify=held_out_strata,
    )
    result = table.copy()
    result["split"] = ""
    result.loc[train_idx, "split"] = "train"
    result.loc[val_idx, "split"] = "validation"
    result.loc[test_idx, "split"] = "test"
    return result.sort_values("image_id").reset_index(drop=True)


def summarize(split: pd.DataFrame, data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    """Denetlenebilir veri ve sınıf dağılımı özeti döndür."""
    class_cols = [f"class_{class_id}" for class_id in CLASS_IDS]
    parts = {}
    for name, frame in split.groupby("split", sort=True):
        parts[name] = {
            "images": int(len(frame)),
            "defective_images": int(frame["has_defect"].sum()),
            "negative_images": int((1 - frame["has_defect"]).sum()),
            "class_image_counts": {col: int(frame[col].sum()) for col in class_cols},
        }
    return {
        "data_dir": str(data_dir.resolve()),
        "seed": SEED,
        "validation_fraction": VAL_SIZE,
        "local_test_fraction": TEST_SIZE,
        "train_image_files": len(list((data_dir / "train_images").glob("*.jpg"))),
        "competition_test_image_files": len(list((data_dir / "test_images").glob("*.jpg"))),
        "partitions": parts,
    }


def write_protocol(data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    """Sabit split manifesti ve JSON özetini yaz."""
    split = split_table(image_table(data_dir))
    summary = summarize(split, data_dir)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_PATH, index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--write-split", action="store_true")
    args = parser.parse_args()
    summary = write_protocol(args.data_dir) if args.write_split else summarize(
        split_table(image_table(args.data_dir)), args.data_dir
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
