import numpy as np
import pytest

from src.data.rle import decode_rle, encode_rle


def test_rle_round_trip_preserves_mask_and_column_order():
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[0:3, 1] = 1
    mask[3, 4] = 1
    encoded = encode_rle(mask)
    assert np.array_equal(decode_rle(encoded, height=4, width=5), mask)


def test_empty_rle_is_empty_mask():
    assert decode_rle("", height=3, width=2).sum() == 0
    assert decode_rle(None, height=3, width=2).sum() == 0


def test_invalid_rle_is_rejected():
    with pytest.raises(ValueError):
        decode_rle("1 2 3", height=3, width=2)
