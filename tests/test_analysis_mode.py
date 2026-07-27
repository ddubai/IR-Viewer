"""Analysis mode acceptance checks: X/Y projection (whole-image and banded, via a
draggable band selector), Otsu binarization / smoothing preview, and DISTS wired into
the status bar metrics — all operating on whichever panel is currently "activated"
(clicked; see test_panel_activation.py)."""

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPointF, QSettings, Qt
from PyQt6.QtGui import QMouseEvent

from src.analysis.projection import x_projection, y_projection
from src.ui.main_window import MainWindow

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


# ---------- whole-image X/Y projection ----------


def test_x_full_projection_shows_column_means_of_active_panel(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")

    window.toggle_projection_mode("x_full")
    assert window.action_otsu.isChecked() is False  # sanity: unrelated toggle untouched

    expected = x_projection(window.panels["HQ"].image_array)
    np.testing.assert_allclose(window.projection_dock.plot.values, expected)
    assert window.projection_dock.plot.axis == "x"
    assert window.projection_dock.plot.band is None


def test_y_full_projection_shows_row_means_of_active_panel(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")

    window.toggle_projection_mode("y_full")
    expected = y_projection(window.panels["HQ"].image_array)
    np.testing.assert_allclose(window.projection_dock.plot.values, expected)
    assert window.projection_dock.plot.axis == "y"


def test_projection_modes_are_mutually_exclusive_and_toggle_off(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")

    window.toggle_projection_mode("x_full")
    assert window.projection_actions["x_full"].isChecked() is True
    window.toggle_projection_mode("y_full")
    assert window.projection_actions["x_full"].isChecked() is False
    assert window.projection_actions["y_full"].isChecked() is True

    window.toggle_projection_mode("y_full")  # clicking the active one again turns it off
    assert window.projection_actions["y_full"].isChecked() is False
    assert window.projection_mode is None
    assert window.projection_dock.plot.values is None


def test_projection_updates_when_active_panel_changes(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")
    window.toggle_projection_mode("x_full")

    window._on_panel_activated("LQ")
    expected = x_projection(window.panels["LQ"].image_array)
    np.testing.assert_allclose(window.projection_dock.plot.values, expected)
    assert window.projection_dock.plot.role == "LQ"


def test_no_active_panel_shows_projection_hint_not_a_crash(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.toggle_projection_mode("x_full")  # nothing activated yet
    assert window.projection_dock.plot.values is None


# ---------- banded projection (draggable band selector) ----------


def _drag_band(handle, from_pt: QPointF, to_pt: QPointF) -> None:
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress, from_pt,
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    handle.mousePressEvent(press)
    move = QMouseEvent(
        QMouseEvent.Type.MouseMove, to_pt,
        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    handle.mouseMoveEvent(move)


def test_y_band_projection_arms_handle_on_active_panel_and_computes_banded_x_projection(
    qtbot, tmp_path, samples_dir
):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(900, 600)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")

    window.toggle_projection_mode("y_band_x")
    hq_panel = window.panels["HQ"]
    # isVisibleTo() (not isVisible()) since the window is never actually shown in
    # this test — isVisible() always reports False for an unshown top-level's
    # children regardless of setVisible(), while isVisibleTo() reflects the
    # locally-requested visibility state we actually set.
    assert hq_panel.y_band_handle.isVisibleTo(hq_panel) is True
    assert window.projection_dock.plot.band is not None

    from src.viewer.panel import BAND_HALF_WIDTH

    center = hq_panel._y_band_center
    y0, y1 = int(center - BAND_HALF_WIDTH), int(center + BAND_HALF_WIDTH)
    expected = x_projection(hq_panel.image_array, y0, y1)
    np.testing.assert_allclose(window.projection_dock.plot.values, expected)


def test_dragging_y_band_moves_it_and_recomputes_projection(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(900, 600)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")
    window.toggle_projection_mode("y_band_x")

    hq_panel = window.panels["HQ"]
    center_before = hq_panel._y_band_center
    handle = hq_panel.y_band_handle
    _drag_band(handle, QPointF(handle.width() / 2, 5), QPointF(handle.width() / 2, 200))

    assert hq_panel._y_band_center != center_before  # band actually moved
    from src.viewer.panel import BAND_HALF_WIDTH

    y0, y1 = int(hq_panel._y_band_center - BAND_HALF_WIDTH), int(hq_panel._y_band_center + BAND_HALF_WIDTH)
    expected = x_projection(hq_panel.image_array, y0, y1)
    np.testing.assert_allclose(window.projection_dock.plot.values, expected)


def test_switching_active_panel_moves_band_to_new_panel(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")
    window.toggle_projection_mode("y_band_x")
    hq_panel = window.panels["HQ"]
    assert hq_panel.y_band_handle.isVisibleTo(hq_panel) is True

    window._on_panel_activated("LQ")
    lq_panel = window.panels["LQ"]
    assert hq_panel.y_band_handle.isVisibleTo(hq_panel) is False
    assert lq_panel.y_band_handle.isVisibleTo(lq_panel) is True


# ---------- Otsu binarization / smoothing preview ----------


def test_toggle_otsu_previews_binarized_image_on_active_panel(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")

    window.toggle_otsu()
    panel = window.panels["HQ"]
    assert panel.processed_active == "otsu"
    assert set(np.unique(panel.processed_array)) <= {0, 65535}
    assert window.action_otsu.isChecked() is True

    window.toggle_otsu()  # toggling again turns it back off
    assert panel.processed_active is None
    assert window.action_otsu.isChecked() is False


def test_toggle_blur_and_otsu_are_mutually_exclusive(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")

    window.toggle_otsu()
    assert window.panels["HQ"].processed_active == "otsu"
    window.toggle_blur()
    assert window.panels["HQ"].processed_active == "blur"
    assert window.action_otsu.isChecked() is False
    assert window.action_blur.isChecked() is True


def test_toggle_processing_without_active_panel_is_a_noop(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)  # nothing activated yet

    window.toggle_otsu()
    assert window.action_otsu.isChecked() is False
    for panel in window.panels.values():
        assert panel.processed_active is None


def test_histogram_reflects_processed_preview_not_raw_image(qtbot, tmp_path, samples_dir):
    """active_array() (histogram/projection source) should read the Otsu/blur
    preview, not the raw loaded image, while a processing preview is on — this is
    the whole point of checking e.g. whether an Otsu threshold worked well."""
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window._on_panel_activated("HQ")

    window.toggle_otsu()
    assert window.histogram_dock.plot.counts is not None
    # a binarized image's histogram should only have mass in the first/last bins
    counts = window.histogram_dock.plot.counts
    assert counts[1:-1].sum() == 0


# ---------- DISTS in the status bar (extends the existing PSNR/SSIM/LPIPS metrics) ----------


def test_metrics_placeholder_includes_dists(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    assert "DISTS" in window.metrics_label.text()
