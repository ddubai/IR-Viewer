"""Pure (UI-independent) intensity histogram computation for 16-bit grayscale images."""

from __future__ import annotations

import numpy as np

HISTOGRAM_BINS = 256


def compute_histogram(arr: np.ndarray, bins: int = HISTOGRAM_BINS) -> tuple[np.ndarray, int, int]:
    """Bin `arr`'s intensities across its full dtype range (e.g. 0..65535 for uint16),
    not just the range actually present, so HQ/LQ/DN histograms stay directly
    comparable to each other regardless of each image's own min/max.

    Returns (counts, lo, hi) where lo/hi are the dtype-derived range bins were computed over.
    """
    info = np.iinfo(arr.dtype) if np.issubdtype(arr.dtype, np.integer) else None
    lo, hi = (int(info.min), int(info.max)) if info is not None else (0, 1)
    counts, _ = np.histogram(arr, bins=bins, range=(lo, hi))
    return counts, lo, hi
