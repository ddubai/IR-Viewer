import numpy as np

from src.analysis.diffmap import difference_map


def test_difference_map_shape_and_dtype():
    a = np.zeros((50, 60), dtype=np.uint16)
    b = np.zeros((50, 60), dtype=np.uint16)
    out = difference_map(a, b)
    assert out.shape == (50, 60, 3)
    assert out.dtype == np.uint8


def test_difference_map_identical_images_are_uniformly_flat():
    a = np.full((30, 30), 1000, dtype=np.uint16)
    out = difference_map(a, a.copy())
    assert np.all(out == out[0, 0])  # zero residual everywhere -> single flat color


def test_difference_map_highlights_the_differing_region():
    a = np.zeros((40, 40), dtype=np.uint16)
    b = a.copy()
    b[10:20, 10:20] = 50000
    out = difference_map(a, b)
    # the differing block should not match the flat background color
    assert not np.array_equal(out[15, 15], out[0, 0])


def test_difference_map_rejects_shape_mismatch():
    import pytest

    a = np.zeros((10, 10), dtype=np.uint16)
    b = np.zeros((10, 20), dtype=np.uint16)
    with pytest.raises(ValueError):
        difference_map(a, b)
