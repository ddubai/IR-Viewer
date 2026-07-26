"""Phase 4 acceptance checks: QThread worker, LQ_{algo} output, non-blocking UI."""

from pathlib import Path

import numpy as np
import tifffile

from src.matching.algorithms import TemplateMatching
from src.matching.worker import MatchingWorker

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_worker_run_writes_aligned_output_with_matching_filenames_and_size(tmp_path):
    # run() is plain sequential Python (no Qt-thread-specific code), so calling it
    # directly on the test thread gives fast, deterministic assertions; a separate
    # test below exercises real QThread.start() threading + cross-thread signals.
    worker = MatchingWorker(SAMPLES / "HQ", SAMPLES / "LQ", TemplateMatching.name)
    worker.run()

    out_dir = worker.output_dir()
    assert out_dir.name == "LQ_Template"
    out_files = sorted(out_dir.glob("*.tif"))
    in_files = sorted((SAMPLES / "HQ").glob("*.tif"))
    assert [p.name for p in out_files] == [p.name for p in in_files]

    for p in out_files:
        arr = tifffile.imread(p)
        assert arr.shape == (3000, 3000)
        assert arr.dtype == np.uint16


def test_worker_emits_progress_and_pair_matched_per_file(tmp_path, qtbot):
    worker = MatchingWorker(SAMPLES / "HQ", SAMPLES / "LQ", TemplateMatching.name)
    matched = []
    progressed = []
    worker.pairMatched.connect(lambda name, dx, dy: matched.append((name, dx, dy)))
    worker.progress.connect(lambda cur, total: progressed.append((cur, total)))

    worker.run()

    assert len(matched) == 30
    assert progressed[-1] == (30, 30)
    # our dummy LQ is HQ blurred/noised in place (no shift applied), so matching
    # should find close to zero offset for every pair
    for name, dx, dy in matched:
        assert abs(dx) < 1.0 and abs(dy) < 1.0


def test_worker_runs_on_a_real_background_thread_without_blocking_main_thread(qtbot, tmp_path):
    worker = MatchingWorker(SAMPLES / "HQ", SAMPLES / "LQ", TemplateMatching.name)
    ticks = []

    from PyQt6.QtCore import QTimer

    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(1))

    with qtbot.waitSignal(worker.finishedAll, timeout=15000):
        timer.start()
        worker.start()  # real QThread.start(), not run() directly

    timer.stop()
    worker.wait(2000)  # finishedAll fires from run() a moment before the OS thread fully tears down
    assert worker.isRunning() is False
    # the main-thread timer must have kept firing while the worker thread ran,
    # proving the GUI event loop was not blocked by the matching work
    assert len(ticks) > 3
    assert worker.output_dir().exists()
