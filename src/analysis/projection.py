"""Pure (UI-independent) 1D intensity projections along image axes, optionally
restricted to a band of rows/columns (Analysis mode's "y-range -> x-projection" /
"x-range -> y-projection" tools)."""

from __future__ import annotations

import numpy as np


def x_projection(arr: np.ndarray, y0: int | None = None, y1: int | None = None) -> np.ndarray:
    """Mean intensity per column, optionally restricted to rows [y0, y1)."""
    h = arr.shape[0]
    y0 = 0 if y0 is None else max(0, min(y0, h - 1))
    y1 = h if y1 is None else max(y0 + 1, min(y1, h))
    return arr[y0:y1, :].astype(np.float64).mean(axis=0)


def y_projection(arr: np.ndarray, x0: int | None = None, x1: int | None = None) -> np.ndarray:
    """Mean intensity per row, optionally restricted to columns [x0, x1)."""
    w = arr.shape[1]
    x0 = 0 if x0 is None else max(0, min(x0, w - 1))
    x1 = w if x1 is None else max(x0 + 1, min(x1, w))
    return arr[:, x0:x1].astype(np.float64).mean(axis=1)
