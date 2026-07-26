"""TIF I/O and array<->Qt image conversion."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile
from PyQt6.QtGui import QImage, QPixmap


def load_tif(path: Path) -> np.ndarray:
    arr = tifffile.imread(str(path))
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale TIF, got shape {arr.shape} for {path}")
    return arr


def resize_to(arr: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize an (h, w) array to target (h, w); used to upscale LR images to the HQ canvas size."""
    target_h, target_w = target_size
    if arr.shape == (target_h, target_w):
        return arr
    upscaling = target_h * target_w >= arr.shape[0] * arr.shape[1]
    interp = cv2.INTER_CUBIC if upscaling else cv2.INTER_AREA
    return cv2.resize(arr, (target_w, target_h), interpolation=interp)


def to_display_qimage(arr: np.ndarray) -> QImage:
    """Normalize a grayscale array to 8-bit and wrap it as a QImage for on-screen display."""
    arr = np.ascontiguousarray(arr)
    if arr.dtype != np.uint8:
        lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            scaled = np.zeros(arr.shape, dtype=np.uint8)
        else:
            scaled = ((arr.astype(np.float32) - lo) / (hi - lo) * 255.0).astype(np.uint8)
    else:
        scaled = arr
    h, w = scaled.shape
    qimg = QImage(scaled.data, w, h, w, QImage.Format.Format_Grayscale8)
    return qimg.copy()  # detach the QImage from the numpy buffer's lifetime


def load_pixmap(path: Path, target_size: tuple[int, int] | None = None) -> tuple[np.ndarray, QPixmap]:
    """Load a TIF, optionally resize to target_size, and return (raw array, display pixmap)."""
    arr = load_tif(path)
    if target_size is not None:
        arr = resize_to(arr, target_size)
    qimg = to_display_qimage(arr)
    return arr, QPixmap.fromImage(qimg)
