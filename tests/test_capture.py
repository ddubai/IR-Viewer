"""Phase 3 acceptance checks: ROI crop / merge-save math (see PLAN.md 평가 기준)."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from src.core.capture import crop_roi, merge_side_by_side, roi_bounds, save_tif


def test_roi_bounds_matches_crop_roi_shape():
    shape = (80, 100)
    x0, y0, x1, y1 = roi_bounds(shape, x=20, y=10, w=30, h=15)
    assert (x0, y0, x1, y1) == (20, 10, 50, 25)
    cropped = crop_roi(np.zeros(shape, dtype=np.uint16), x=20, y=10, w=30, h=15)
    assert cropped.shape == (y1 - y0, x1 - x0)


def test_roi_bounds_clamps_like_crop_roi():
    shape = (50, 50)
    x0, y0, x1, y1 = roi_bounds(shape, x=40, y=40, w=30, h=30)
    assert (x0, y0, x1, y1) == (40, 40, 50, 50)


def test_roi_bounds_handles_negative_origin():
    shape = (50, 50)
    x0, y0, x1, y1 = roi_bounds(shape, x=-10, y=-5, w=20, h=20)
    assert (x0, y0, x1, y1) == (0, 0, 10, 15)


def test_crop_roi_matches_numpy_slice_exactly():
    arr = np.arange(100 * 80, dtype=np.uint16).reshape(80, 100)
    cropped = crop_roi(arr, x=20, y=10, w=30, h=15)
    assert cropped.shape == (15, 30)
    np.testing.assert_array_equal(cropped, arr[10:25, 20:50])


def test_crop_roi_clamps_to_bounds():
    arr = np.zeros((50, 50), dtype=np.uint16)
    cropped = crop_roi(arr, x=40, y=40, w=30, h=30)
    assert cropped.shape == (10, 10)


def test_crop_roi_rejects_non_intersecting_or_degenerate():
    arr = np.zeros((50, 50), dtype=np.uint16)
    with pytest.raises(ValueError):
        crop_roi(arr, x=100, y=100, w=10, h=10)
    with pytest.raises(ValueError):
        crop_roi(arr, x=0, y=0, w=0, h=10)


def test_save_tif_roundtrips_dtype_and_shape(tmp_path: Path):
    arr = (np.random.default_rng(0).random((64, 48)) * 65535).astype(np.uint16)
    out = tmp_path / "nested" / "crop.tif"
    save_tif(arr, out)
    loaded = tifffile.imread(out)
    assert loaded.dtype == np.uint16
    np.testing.assert_array_equal(loaded, arr)


def test_merge_side_by_side_lossless_and_positioned():
    a = np.full((10, 20), 100, dtype=np.uint16)
    b = np.full((10, 15), 200, dtype=np.uint16)
    merged = merge_side_by_side([a, b])
    assert merged.shape == (10, 35)
    np.testing.assert_array_equal(merged[:, :20], a)
    np.testing.assert_array_equal(merged[:, 20:], b)


def test_merge_side_by_side_pads_shorter_panels():
    a = np.full((10, 10), 1, dtype=np.uint16)
    b = np.full((6, 10), 2, dtype=np.uint16)
    merged = merge_side_by_side([a, b])
    assert merged.shape == (10, 20)
    np.testing.assert_array_equal(merged[6:, 10:], np.zeros((4, 10), dtype=np.uint16))
