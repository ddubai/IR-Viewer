"""Acceptance checks for the Geeqie/FastStone-inspired additions: cursor pixel-value
readout, zoom % indicator, and the intensity histogram dock."""

from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, QSettings, Qt

from src.analysis.histogram import compute_histogram
from src.ui.main_window import CANVAS_SIZE, MainWindow

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


# ---------- src/analysis/histogram.py (pure function) ----------


def test_compute_histogram_uses_full_dtype_range_not_actual_min_max():
    arr = np.full((4, 4), 1000, dtype=np.uint16)  # narrow actual range
    counts, lo, hi = compute_histogram(arr, bins=4)
    assert (lo, hi) == (0, 65535)  # full uint16 range, not (1000, 1000)
    assert counts.sum() == arr.size


def test_compute_histogram_bins_match_value_distribution():
    arr = np.zeros((10, 10), dtype=np.uint16)
    arr[:, :5] = 0
    arr[:, 5:] = 65535
    counts, lo, hi = compute_histogram(arr, bins=2)
    assert list(counts) == [50, 50]


# ---------- cursor pixel-value readout ----------


def test_pointer_moved_shows_role_coords_and_raw_value(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    hq_panel = window.panels["HQ"]
    scene_pos = QPointF(12.0, 34.0)
    window._on_pointer_moved("HQ", scene_pos)

    expected_value = hq_panel.image_array[34, 12]
    text = window.cursor_label.text()
    assert "HQ" in text
    assert "(12, 34)" in text
    assert str(expected_value) in text


def test_pointer_moved_outside_image_bounds_clears_label(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    window._on_pointer_moved("HQ", QPointF(12.0, 34.0))
    assert window.cursor_label.text() != ""

    window._on_pointer_moved("HQ", QPointF(-5.0, -5.0))
    assert window.cursor_label.text() == ""


def test_pointer_moved_without_loaded_image_is_a_noop(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window._on_pointer_moved("HQ", QPointF(0.0, 0.0))
    assert window.cursor_label.text() == ""


def test_pointer_left_clears_cursor_label(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_pointer_moved("HQ", QPointF(12.0, 34.0))
    assert window.cursor_label.text() != ""

    window._on_pointer_left()
    assert window.cursor_label.text() == ""


# ---------- zoom % indicator ----------


def test_zoom_label_reflects_scale_and_updates_on_zoom(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    assert window.zoom_label.text() == "확대: 100%"  # identity transform before any image loads

    window.load_folder_set(samples_dir)
    hq_view = window.panels["HQ"].view
    hq_view.scale(2.0, 2.0)
    hq_view._broadcast()

    assert window.zoom_label.text() == f"확대: {hq_view.transform().m11() * 100:.0f}%"


# ---------- histogram dock ----------


def test_hovering_a_panel_populates_histogram_dock(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    window._on_pointer_moved("HQ", QPointF(12.0, 34.0))
    assert window.histogram_dock.plot.role == "HQ"
    assert window.histogram_dock.plot.counts is not None
    assert window.histogram_dock.plot.counts.sum() == window.panels["HQ"].image_array.size


def test_histogram_does_not_recompute_on_every_move_within_same_image(qtbot, tmp_path, samples_dir, monkeypatch):
    """Regression guard: recomputing a full-image histogram on every mouse-move tick
    would reintroduce the same class of GUI-blocking bug the metrics/viewChanged fix
    addressed. Only a change of hovered role/image should trigger recomputation."""
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    call_count = 0
    original = window.histogram_dock.show_for

    def counting_show_for(role, arr):
        nonlocal call_count
        call_count += 1
        return original(role, arr)

    monkeypatch.setattr(window.histogram_dock, "show_for", counting_show_for)

    for x, y in [(10, 10), (11, 10), (12, 11), (13, 12)]:
        window._on_pointer_moved("HQ", QPointF(float(x), float(y)))

    assert call_count == 1


def test_histogram_recomputes_when_hovered_role_changes(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.panels["DN"].load_image(samples_dir / "LQ" / "sem_0001.tif", CANVAS_SIZE)

    window._on_pointer_moved("HQ", QPointF(10.0, 10.0))
    assert window.histogram_dock.plot.role == "HQ"

    window._on_pointer_moved("DN", QPointF(10.0, 10.0))
    assert window.histogram_dock.plot.role == "DN"


def test_histogram_plot_paints_without_crashing_empty_and_populated(qtbot):
    from src.ui.histogram_dock import HistogramPlot

    plot = HistogramPlot()
    plot.resize(200, 100)
    plot.repaint()  # empty-state hint text, must not raise

    counts, lo, hi = compute_histogram(np.zeros((4, 4), dtype=np.uint16))
    plot.set_data("HQ", counts, lo, hi)
    plot.repaint()
    plot.toggle_log_scale()
    plot.repaint()
    plot.clear()
    plot.repaint()
