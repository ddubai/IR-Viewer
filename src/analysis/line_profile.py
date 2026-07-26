"""Pure (UI-independent) 1D line-profile sampling and simplified LER (line edge
roughness) primitives."""

from __future__ import annotations

import numpy as np


def sample_line(arr: np.ndarray, x0: float, y0: float, x1: float, y1: float, n_samples: int = 200) -> np.ndarray:
    """Bilinearly sample `arr` along the segment (x0,y0)-(x1,y1) in array coordinates."""
    h, w = arr.shape[:2]
    xs = np.clip(np.linspace(x0, x1, n_samples), 0, w - 1)
    ys = np.clip(np.linspace(y0, y1, n_samples), 0, h - 1)

    x0i = np.floor(xs).astype(int)
    y0i = np.floor(ys).astype(int)
    x1i = np.minimum(x0i + 1, w - 1)  # clamp rather than shrink the query range,
    y1i = np.minimum(y0i + 1, h - 1)  # so a point exactly on the last row/col is exact
    fx, fy = xs - x0i, ys - y0i

    arr_f = arr.astype(np.float64)
    top = arr_f[y0i, x0i] * (1 - fx) + arr_f[y0i, x1i] * fx
    bottom = arr_f[y1i, x0i] * (1 - fx) + arr_f[y1i, x1i] * fx
    return top * (1 - fy) + bottom * fy


def find_edge_crossings(profile: np.ndarray, threshold_frac: float = 0.5) -> list[float]:
    """Sub-pixel sample-index positions where `profile` crosses the given fraction
    between its min and max (linear interpolation between the bracketing samples)."""
    lo, hi = float(profile.min()), float(profile.max())
    if hi <= lo:
        return []
    thresh = lo + (hi - lo) * threshold_frac
    crossings = []
    for i in range(1, len(profile)):
        a, b = float(profile[i - 1]), float(profile[i])
        if (a - thresh) * (b - thresh) < 0:
            crossings.append(i - 1 + (thresh - a) / (b - a))
    return crossings


def line_edge_roughness(profiles: list[np.ndarray], threshold_frac: float = 0.5, edge_index: int = 0) -> dict:
    """Simplified LER: given several parallel intensity profiles crossing the same
    nominal edge, locate each profile's `edge_index`-th threshold crossing and report
    the spread (std) across profiles as a roughness estimate (commonly reported as 3-sigma).
    """
    positions = []
    for profile in profiles:
        crossings = find_edge_crossings(profile, threshold_frac)
        if len(crossings) > edge_index:
            positions.append(crossings[edge_index])
    positions_arr = np.array(positions, dtype=np.float64)
    if positions_arr.size == 0:
        return {"positions": positions_arr, "mean": float("nan"), "std": float("nan"), "ler_3sigma": float("nan")}
    return {
        "positions": positions_arr,
        "mean": float(positions_arr.mean()),
        "std": float(positions_arr.std()),
        "ler_3sigma": float(3 * positions_arr.std()),
    }
