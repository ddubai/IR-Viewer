"""Pure-function checks for src/analysis/projection.py and src/analysis/processing.py
(Analysis mode: x/y projection, banded projection, smoothing, Otsu binarization)."""

import numpy as np

from src.analysis.processing import gaussian_blur, otsu_binarize
from src.analysis.projection import x_projection, y_projection


def test_x_projection_averages_each_column_over_full_height():
    arr = np.array([[1, 2, 3], [3, 4, 5]], dtype=np.uint16)
    np.testing.assert_allclose(x_projection(arr), [2.0, 3.0, 4.0])


def test_y_projection_averages_each_row_over_full_width():
    arr = np.array([[1, 2, 3], [3, 4, 5]], dtype=np.uint16)
    np.testing.assert_allclose(y_projection(arr), [2.0, 4.0])


def test_x_projection_band_restricts_to_row_range():
    arr = np.array([[0, 0], [10, 10], [100, 100]], dtype=np.uint16)
    np.testing.assert_allclose(x_projection(arr, y0=1, y1=2), [10.0, 10.0])
    np.testing.assert_allclose(x_projection(arr, y0=0, y1=3), [110 / 3, 110 / 3])


def test_y_projection_band_restricts_to_column_range():
    arr = np.array([[0, 10, 100], [0, 10, 100]], dtype=np.uint16)
    np.testing.assert_allclose(y_projection(arr, x0=1, x1=2), [10.0, 10.0])


def test_projection_band_clamps_out_of_range_indices():
    arr = np.ones((4, 4), dtype=np.uint16) * 5
    # y1 far beyond height, y0 negative -> should clamp rather than raise/empty-slice
    result = x_projection(arr, y0=-10, y1=1000)
    np.testing.assert_allclose(result, [5.0, 5.0, 5.0, 5.0])


def test_gaussian_blur_preserves_dtype_and_shape():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 65535, size=(20, 20), dtype=np.uint16)
    blurred = gaussian_blur(arr, ksize=5)
    assert blurred.dtype == arr.dtype
    assert blurred.shape == arr.shape


def test_gaussian_blur_smooths_a_sharp_edge():
    arr = np.zeros((10, 10), dtype=np.uint16)
    arr[:, 5:] = 65535
    blurred = gaussian_blur(arr, ksize=5)
    # a pixel right at the edge should end up strictly between the two flat regions
    assert 0 < blurred[5, 5] < 65535


def test_gaussian_blur_accepts_even_ksize_by_rounding_up():
    arr = np.zeros((10, 10), dtype=np.uint16)
    blurred = gaussian_blur(arr, ksize=4)  # must not raise (cv2 requires odd kernels)
    assert blurred.shape == arr.shape


def test_otsu_binarize_preserves_dtype_and_uses_full_range():
    arr = np.zeros((10, 10), dtype=np.uint16)
    arr[:, 5:] = 65535
    result = otsu_binarize(arr)
    assert result.dtype == arr.dtype
    assert set(np.unique(result)) <= {0, 65535}
    assert result[:, :5].max() == 0
    assert result[:, 5:].min() == 65535


def test_otsu_binarize_uint8_input_uses_255_as_high_value():
    arr = np.zeros((10, 10), dtype=np.uint8)
    arr[:, 5:] = 255
    result = otsu_binarize(arr)
    assert result.dtype == np.uint8
    assert set(np.unique(result)) <= {0, 255}
