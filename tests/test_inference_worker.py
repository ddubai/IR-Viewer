"""Phase 3 acceptance checks: InferenceWorker (QThread wrapper around engine.py)."""

from pathlib import Path

import numpy as np
import tifffile

from src.inference.worker import InferenceWorker

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_worker_run_full_image_produces_matching_shape_dtype(dummy_models_dir):
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    # run() is plain sequential Python (no Qt-thread-specific code), so calling it
    # directly gives fast, deterministic assertions; a separate test below exercises
    # real QThread.start() threading + cross-thread signals.
    worker = InferenceWorker(dummy_models_dir / "dummy_model.pt", lq, roi=None)
    results = []
    worker.resultReady.connect(lambda arr: results.append(arr))
    worker.run()

    assert len(results) == 1
    result = results[0]
    assert result.shape == lq.shape
    assert result.dtype == lq.dtype
    assert not np.array_equal(result, lq)


def test_worker_run_roi_changes_only_the_requested_region(dummy_models_dir):
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    roi = (500, 400, 200, 150)  # x, y, w, h
    worker = InferenceWorker(dummy_models_dir / "dummy_model.pt", lq, roi=roi)

    results = []
    worker.resultReady.connect(lambda arr: results.append(arr))
    worker.run()

    assert len(results) == 1
    result = results[0]
    assert result.shape == lq.shape
    assert result.dtype == lq.dtype

    x, y, w, h = roi
    mask = np.ones(lq.shape, dtype=bool)
    mask[y : y + h, x : x + w] = False
    np.testing.assert_array_equal(result[mask], lq[mask])  # untouched outside the ROI
    assert not np.array_equal(result[y : y + h, x : x + w], lq[y : y + h, x : x + w])  # changed inside


def test_worker_does_not_mutate_the_caller_supplied_array(dummy_models_dir):
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    original = lq.copy()
    worker = InferenceWorker(dummy_models_dir / "dummy_model.pt", lq, roi=(100, 100, 50, 50))
    worker.run()
    np.testing.assert_array_equal(lq, original)


def test_worker_roi_near_edge_is_clamped_not_raised(dummy_models_dir):
    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    h, w = lq.shape
    roi = (w - 20, h - 20, 100, 100)  # extends past the bottom-right edge

    results, errors = [], []
    worker = InferenceWorker(dummy_models_dir / "dummy_model.pt", lq, roi=roi)
    worker.resultReady.connect(lambda arr: results.append(arr))
    worker.errorOccurred.connect(lambda msg: errors.append(msg))
    worker.run()

    assert errors == []
    assert len(results) == 1
    assert results[0].shape == lq.shape


def test_worker_bad_model_path_emits_error_not_exception(tmp_path):
    lq = np.zeros((32, 32), dtype=np.uint16)
    worker = InferenceWorker(tmp_path / "does_not_exist.pt", lq, roi=None)
    errors = []
    worker.errorOccurred.connect(lambda msg: errors.append(msg))
    worker.run()  # must not raise
    assert len(errors) == 1


def test_worker_runs_on_a_real_background_thread_without_blocking_main_thread(qtbot, dummy_models_dir):
    from PyQt6.QtCore import QTimer

    lq = tifffile.imread(SAMPLES / "LQ" / "sem_0001.tif")
    worker = InferenceWorker(dummy_models_dir / "dummy_model.pt", lq, roi=None)
    ticks = []
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(1))

    with qtbot.waitSignal(worker.resultReady, timeout=15000):
        timer.start()
        worker.start()  # real QThread.start(), not run() directly

    timer.stop()
    worker.wait(2000)
    assert worker.isRunning() is False
    assert len(ticks) > 0  # GUI-thread timer kept firing while inference ran
