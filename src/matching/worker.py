"""QThread wrapper around the pure matching algorithms in algorithms.py.

Keep this file thin (see CLAUDE.md "Architecture direction"): all registration math
lives in algorithms.py, which has no Qt dependency and can be reused unchanged behind
a future remote inference service. This class only sequences file I/O and reports
progress/results back to the GUI thread via signals.
"""

from __future__ import annotations

import time
from pathlib import Path

from loguru import logger
from PyQt6.QtCore import QThread, pyqtSignal

from src.core.capture import save_tif
from src.core.io import load_tif, resize_to
from src.matching.algorithms import ALGORITHMS, apply_shift


class MatchingWorker(QThread):
    progress = pyqtSignal(int, int)  # (current, total)
    pairMatched = pyqtSignal(str, float, float)  # (filename, dx, dy)
    errorOccurred = pyqtSignal(str, str)  # (filename, message)
    finishedAll = pyqtSignal(str)  # output_dir

    def __init__(
        self,
        hq_dir: Path,
        lq_dir: Path,
        algorithm_name: str,
        canvas_size: tuple[int, int] = (3000, 3000),
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.hq_dir = hq_dir
        self.lq_dir = lq_dir
        self.algorithm_name = algorithm_name
        self.canvas_size = canvas_size
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def output_dir(self) -> Path:
        safe_name = self.algorithm_name.split(" ")[0]  # "Template", "ROMA", "MatchAnything"
        return self.lq_dir.parent / f"LQ_{safe_name}"

    def run(self) -> None:
        run_start = time.perf_counter()
        algorithm = ALGORITHMS[self.algorithm_name]
        pairs = sorted(p.name for p in self.hq_dir.glob("*.tif") if (self.lq_dir / p.name).exists())
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(pairs)
        failures = 0

        for i, name in enumerate(pairs, start=1):
            if self._cancelled:
                break
            pair_start = time.perf_counter()
            try:
                hq = resize_to(load_tif(self.hq_dir / name), self.canvas_size)
                lq = resize_to(load_tif(self.lq_dir / name), self.canvas_size)
                dx, dy = algorithm.match(hq, lq)
                aligned = apply_shift(lq, -dx, -dy)
                save_tif(aligned, out_dir / name)
                self.pairMatched.emit(name, dx, dy)
                logger.debug(
                    "{}: offset=({:.2f}, {:.2f}) in {:.3f}s", name, dx, dy, time.perf_counter() - pair_start
                )
            except Exception as exc:  # keep the batch going; surface the failure per-file
                failures += 1
                logger.exception("Matching failed for {}", name)
                self.errorOccurred.emit(name, str(exc))
            self.progress.emit(i, total)

        elapsed = time.perf_counter() - run_start
        logger.info(
            "Matching run complete: algorithm={}, pairs={}, failures={}, elapsed={:.2f}s -> {}",
            self.algorithm_name, total, failures, elapsed, out_dir,
        )
        self.finishedAll.emit(str(out_dir))
