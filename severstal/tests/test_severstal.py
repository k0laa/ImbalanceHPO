from pathlib import Path

import pandas as pd

from src.data.severstal import image_table, split_table


def _fixture(root: Path) -> Path:
    (root / "train_images").mkdir()
    (root / "test_images").mkdir()
    for number in range(20):
        (root / "train_images" / f"{number:02}.jpg").touch()
    (root / "test_images" / "test.jpg").touch()
    pd.DataFrame(
        {
            "ImageId": ["00.jpg", "01.jpg", "02.jpg", "03.jpg"],
            "ClassId": [1, 1, 4, 4],
            "EncodedPixels": ["1 2", "3 4", "5 6", "7 8"],
        }
    ).to_csv(root / "train.csv", index=False)
    pd.DataFrame({"ImageId": ["test.jpg"]}).to_csv(root / "sample_submission.csv", index=False)
    return root


def test_image_table_includes_negative_images(tmp_path):
    table = image_table(_fixture(tmp_path))
    assert len(table) == 20
    assert table["has_defect"].sum() == 4
    assert table["class_1"].sum() == 2
    assert table["class_4"].sum() == 2


def test_split_is_disjoint_complete_and_repeatable(tmp_path):
    table = image_table(_fixture(tmp_path))
    first = split_table(table)
    second = split_table(table)
    assert first[["image_id", "split"]].equals(second[["image_id", "split"]])
    assert set(first["split"]) == {"train", "validation", "test"}
    assert len(first) == first["image_id"].nunique() == 20
