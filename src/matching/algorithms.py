"""Pure (UI-independent) registration algorithms and shift application.

No PyQt imports here by design (see CLAUDE.md "Architecture direction"): this module
must stay callable from a plain script or a future remote inference service, not just
from the QThread worker in worker.py.
"""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np
from loguru import logger


class MatchAlgorithm(Protocol):
    name: str

    def match(self, reference: np.ndarray, moving: np.ndarray) -> tuple[float, float]: ...


def apply_shift(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate arr by (dx, dy) pixels, with sub-pixel precision via linear interpolation."""
    h, w = arr.shape[:2]
    matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(
        arr.astype(np.float32), matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return shifted.astype(arr.dtype)


def _refine_subpixel_peak(response: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """Quadratic (parabolic) interpolation of the correlation peak, per axis."""
    h, w = response.shape
    fx, fy = float(x), float(y)
    if 0 < x < w - 1:
        left, center, right = (
            float(response[y, x - 1]),
            float(response[y, x]),
            float(response[y, x + 1]),
        )
        denom = left - 2 * center + right
        if abs(denom) > 1e-12:
            fx = x + 0.5 * (left - right) / denom
    if 0 < y < h - 1:
        top, center, bottom = (
            float(response[y - 1, x]),
            float(response[y, x]),
            float(response[y + 1, x]),
        )
        denom = top - 2 * center + bottom
        if abs(denom) > 1e-12:
            fy = y + 0.5 * (top - bottom) / denom
    return fx, fy


def template_match_offset(
    reference: np.ndarray, moving: np.ndarray, template_ratio: float = 0.5
) -> tuple[float, float]:
    """OpenCV template-matching registration.

    Cuts a centered patch out of `reference` and locates it within `moving` via
    normalized cross-correlation, refining the peak to sub-pixel precision with a
    parabolic fit. Returns (dx, dy): the offset such that `moving` looks like
    `reference` shifted by (dx, dy). To align `moving` onto `reference`'s frame,
    call `apply_shift(moving, -dx, -dy)`.
    """
    ref = reference.astype(np.float32)
    mov = moving.astype(np.float32)
    h, w = ref.shape[:2]
    th, tw = max(8, int(h * template_ratio)), max(8, int(w * template_ratio))
    y0, x0 = (h - th) // 2, (w - tw) // 2
    template = ref[y0 : y0 + th, x0 : x0 + tw]

    result = cv2.matchTemplate(mov, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(result)
    peak_x, peak_y = _refine_subpixel_peak(result, max_loc[0], max_loc[1])

    return peak_x - x0, peak_y - y0


class TemplateMatching:
    name = "Template Matching"

    def match(self, reference: np.ndarray, moving: np.ndarray) -> tuple[float, float]:
        return template_match_offset(reference, moving)


class RomaStub:
    """Placeholder for the ROMA dense-matching model (see PLAN.md 개발 순서 4단계: '임시로
    ROMA 아키텍처 스터브 코드 작성'). Swap the body for a real model call when integrated."""

    name = "ROMA (stub)"

    def match(self, reference: np.ndarray, moving: np.ndarray) -> tuple[float, float]:
        logger.warning("ROMA is a stub in this build; returning zero offset.")
        return 0.0, 0.0


class MatchAnythingStub:
    name = "MatchAnything (stub)"

    def match(self, reference: np.ndarray, moving: np.ndarray) -> tuple[float, float]:
        logger.warning("MatchAnything is a stub in this build; returning zero offset.")
        return 0.0, 0.0


ALGORITHMS: dict[str, MatchAlgorithm] = {
    a.name: a for a in (TemplateMatching(), RomaStub(), MatchAnythingStub())
}
