"""Pure (UI-independent) |a - b| residual visualization with a Jet/Inferno colormap."""

from __future__ import annotations

import cv2
import numpy as np

COLORMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "jet": cv2.COLORMAP_JET,
}


def difference_map(a: np.ndarray, b: np.ndarray, colormap: str = "inferno") -> np.ndarray:
    """Returns an (H, W, 3) uint8 RGB image colorizing |a - b|, normalized to its own
    min/max so residuals stay visible regardless of absolute magnitude."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    normalized = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(normalized, COLORMAPS[colormap])
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
