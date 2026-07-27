"""Pure (UI-independent) preview-processing operations for Analysis mode
(smoothing/blur, Otsu binarization). Both are dtype-preserving so their output can be
saved directly as a 16-bit TIF via src.core.capture.save_tif."""

from __future__ import annotations

import cv2
import numpy as np


def gaussian_blur(arr: np.ndarray, ksize: int = 5) -> np.ndarray:
    if ksize % 2 == 0:
        ksize += 1  # cv2.GaussianBlur requires an odd kernel size
    return cv2.GaussianBlur(arr, (ksize, ksize), 0)


def otsu_binarize(arr: np.ndarray) -> np.ndarray:
    """Otsu-threshold `arr`, returning a same-dtype image with values at the dtype's
    min/max (e.g. 0/65535 for uint16) rather than 0/255, so the result stays directly
    comparable/savable alongside the original 16-bit image."""
    if arr.dtype == np.uint8:
        scaled = arr
    else:
        # cv2's OTSU flag only supports 8-bit input; scale to 8-bit for thresholding,
        # then map the binary result back onto the original dtype's full range.
        scaled = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi = np.iinfo(arr.dtype).max if np.issubdtype(arr.dtype, np.integer) else 1.0
    return np.where(mask > 0, hi, 0).astype(arr.dtype)
