"""QThread wrapper around the pure metric functions in metrics.py.

Keep this file thin (see CLAUDE.md "Architecture direction"): all metric math lives
in metrics.py, which has no Qt dependency. Computing PSNR/SSIM/SNR/LPIPS over a full
multi-thousand-pixel image takes on the order of hundreds of milliseconds to ~1s
(SSIM and LPIPS dominate) — far too slow to run synchronously on the GUI thread, so
this worker exists to keep that entirely off the interactive path.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from src.analysis.metrics import compute_dists, compute_lpips, compute_psnr, compute_snr, compute_ssim


class MetricsWorker(QThread):
    resultReady = pyqtSignal(object)  # dict: psnr, ssim, snr, lpips, dists

    def __init__(self, reference: np.ndarray, target: np.ndarray, parent=None) -> None:
        super().__init__(parent)
        self.reference = reference
        self.target = target

    def run(self) -> None:
        result = {
            "psnr": compute_psnr(self.reference, self.target),
            "ssim": compute_ssim(self.reference, self.target),
            "snr": compute_snr(self.reference, self.target),
            "lpips": compute_lpips(self.reference, self.target),
            "dists": compute_dists(self.reference, self.target),
        }
        self.resultReady.emit(result)
