import numpy as np

from src.data.dataset import build_mask
from src.data.rle import encode_rle


def test_build_mask_creates_four_channels_in_class_order():
    class_2 = np.zeros((4, 5), dtype=np.uint8)
    class_2[1:3, 2] = 1
    class_4 = np.zeros((4, 5), dtype=np.uint8)
    class_4[3, 4] = 1
    annotations = {
        "sample.jpg": {
            2: encode_rle(class_2),
            4: encode_rle(class_4),
        }
    }

    mask = build_mask("sample.jpg", annotations, height=4, width=5)

    assert mask.shape == (4, 4, 5)
    assert mask[0].sum() == 0
    assert np.array_equal(mask[1], class_2)
    assert mask[2].sum() == 0
    assert np.array_equal(mask[3], class_4)


def test_build_mask_returns_empty_target_for_negative_image():
    mask = build_mask("negative.jpg", {}, height=4, width=5)
    assert mask.shape == (4, 4, 5)
    assert mask.sum() == 0
