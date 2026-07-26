"""QThread wrapper around the pure inference engine in engine.py.

Keep this file thin (see CLAUDE.md "Architecture direction"): all model I/O and
inference logic lives in engine.py, which has no Qt dependency. The model itself is
loaded here inside run() (background thread), not by the caller beforehand —
torch.jit.load()/onnxruntime.InferenceSession() construction can take real time and
must not block the GUI thread.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger
from PyQt6.QtCore import QThread, pyqtSignal

from src.core.capture import roi_bounds
from src.inference.engine import load_model

ROI_MARGIN_PX = 16  # receptive-field padding so the model doesn't see a hard zero edge


class InferenceWorker(QThread):
    resultReady = pyqtSignal(object)  # np.ndarray, same shape as input_array
    errorOccurred = pyqtSignal(str)

    def __init__(
        self,
        model_path: Path,
        input_array: np.ndarray,
        roi: tuple[int, int, int, int] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.input_array = input_array
        self.roi = roi  # (x, y, w, h) in input_array coordinates, or None for full image

    def run(self) -> None:
        try:
            model = load_model(self.model_path)
            result = self._infer_full(model) if self.roi is None else self._infer_roi(model)
            self.resultReady.emit(result)
        except Exception as exc:
            logger.exception("Inference failed")
            self.errorOccurred.emit(str(exc))

    def _infer_full(self, model) -> np.ndarray:
        return model.infer(self.input_array)

    def _infer_roi(self, model) -> np.ndarray:
        x, y, w, h = self.roi
        ix0, iy0, ix1, iy1 = roi_bounds(self.input_array.shape, x, y, w, h)
        if ix1 <= ix0 or iy1 <= iy0:
            raise ValueError(f"ROI ({x},{y},{w},{h}) does not intersect the image")

        # Crop with a margin so the model's receptive field doesn't see a hard
        # zero-padded edge at the ROI boundary, then keep only the inner (requested)
        # rect's worth of the result — avoids a visible seam at the ROI edge.
        px0, py0, px1, py1 = roi_bounds(
            self.input_array.shape,
            ix0 - ROI_MARGIN_PX, iy0 - ROI_MARGIN_PX,
            (ix1 - ix0) + 2 * ROI_MARGIN_PX, (iy1 - iy0) + 2 * ROI_MARGIN_PX,
        )
        padded_crop = self.input_array[py0:py1, px0:px1]
        inferred_padded = model.infer(padded_crop)
        if inferred_padded.shape != padded_crop.shape:
            raise ValueError(
                f"model output shape {inferred_padded.shape} != input crop shape {padded_crop.shape}"
            )

        inner_y0, inner_x0 = iy0 - py0, ix0 - px0
        inner_h, inner_w = iy1 - iy0, ix1 - ix0
        inferred_inner = inferred_padded[inner_y0 : inner_y0 + inner_h, inner_x0 : inner_x0 + inner_w]

        result = self.input_array.copy()
        result[iy0:iy1, ix0:ix1] = inferred_inner
        return result
