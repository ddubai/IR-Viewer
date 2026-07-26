"""Pure (UI-independent) helpers for ROI crop and side-by-side merge export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile


def crop_roi(arr: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Crop an (h, w) array to the given ROI, clamped to the array bounds."""
    if w <= 0 or h <= 0:
        raise ValueError(f"ROI must have positive size, got w={w}, h={h}")
    height, width = arr.shape[:2]
    x0 = max(0, min(x, width))
    y0 = max(0, min(y, height))
    x1 = max(0, min(x + w, width))
    y1 = max(0, min(y + h, height))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"ROI ({x},{y},{w},{h}) does not intersect array of shape {arr.shape}")
    return arr[y0:y1, x0:x1]


def save_tif(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), arr, photometric="minisblack")


def merge_side_by_side(arrays: list[np.ndarray]) -> np.ndarray:
    """Concatenate same-height grayscale arrays horizontally, padding shorter ones."""
    if not arrays:
        raise ValueError("need at least one array to merge")
    dtype = arrays[0].dtype
    max_h = max(a.shape[0] for a in arrays)
    padded = []
    for a in arrays:
        if a.dtype != dtype:
            raise ValueError("all arrays must share the same dtype to merge")
        if a.shape[0] == max_h:
            padded.append(a)
        else:
            pad = np.zeros((max_h - a.shape[0], a.shape[1]), dtype=dtype)
            padded.append(np.vstack([a, pad]))
    return np.hstack(padded)
