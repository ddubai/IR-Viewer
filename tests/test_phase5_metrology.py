"""Phase 5 acceptance checks: difference map, line profile draw+overlay, and the
real-time PSNR/SSIM status bar wired into MainWindow.

Mouse-drag line drawing is tested the same way as Phase 3's rubber-band capture:
by invoking SyncGraphicsView's own mouse handlers with synthetic QMouseEvents,
since QTest.mouseMove doesn't carry button state between calls (see
test_phase3_interactions.py's module docstring for the full explanation).
"""

from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, QSettings, Qt
from PyQt6.QtGui import QMouseEvent

from src.analysis.line_profile import sample_line
from src.analysis.metrics import compute_psnr, compute_ssim
from src.ui.line_profile_dock import LineProfilePlot
from src.ui.main_window import CANVAS_SIZE, METRICS_COMPUTING_TEXT, MainWindow


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _load_dn(window: MainWindow, samples_dir: Path, name: str = "sem_0001.tif") -> None:
    window.panels["DN"].load_image(samples_dir / "LQ" / name, CANVAS_SIZE)


def _wait_for_metrics(qtbot, window: MainWindow) -> None:
    """MetricsWorker.isRunning() can already report False before its queued
    resultReady signal has actually been delivered to the main-thread slot (the
    thread finishes and the flag flips before the event loop dispatches the
    cross-thread signal) — waiting on isRunning() alone is a race that intermittently
    reads the '지표 계산 중…' placeholder instead of the final text. Wait on the
    label's actual content instead."""
    qtbot.waitUntil(lambda: window.metrics_label.text() != METRICS_COMPUTING_TEXT, timeout=10000)


def test_difference_map_toggle_shows_and_restores(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    _load_dn(window, samples_dir)

    dn_panel = window.panels["DN"]
    dn_own_key_before = dn_panel._own_pixmap.cacheKey()

    window.toggle_difference_map()
    assert dn_panel.diff_map_active is True
    # the displayed pixmap changed to the diff visualization, not DN's own image
    assert dn_panel.pixmap_item.pixmap().cacheKey() != dn_own_key_before

    window.toggle_difference_map()
    assert dn_panel.diff_map_active is False
    assert dn_panel.pixmap_item.pixmap().cacheKey() == dn_own_key_before


def test_difference_map_noop_without_both_images(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)  # DN never loaded

    window.toggle_difference_map()
    assert window.panels["DN"].diff_map_active is False  # nothing to diff against


def test_line_draw_produces_overlaid_profiles_matching_pure_sampling(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(900, 600)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    _load_dn(window, samples_dir)
    qtbot.wait(20)

    hq_view = window.panels["HQ"].view
    window.begin_line_draw()
    assert hq_view._line_draw_mode is True

    start_scene, end_scene = QPointF(200, 300), QPointF(1800, 900)
    start_vp = hq_view.mapFromScene(start_scene)
    end_vp = hq_view.mapFromScene(end_scene)

    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress, start_vp.toPointF(),
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    hq_view.mousePressEvent(press)
    move = QMouseEvent(
        QMouseEvent.Type.MouseMove, end_vp.toPointF(),
        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    hq_view.mouseMoveEvent(move)
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease, end_vp.toPointF(),
        Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    )
    hq_view.mouseReleaseEvent(release)

    assert hq_view._line_draw_mode is False  # single-shot, auto-disarmed
    assert set(window.line_profile_dock.plot.series.keys()) == {"HQ", "LQ", "DN"}

    # actual endpoints delivered to the handler are whatever mapFromScene/mapToScene
    # round-trip to at test viewport size; re-derive the exact scene points used
    actual_start = hq_view.mapToScene(start_vp)
    actual_end = hq_view.mapToScene(end_vp)
    expected_hq = sample_line(
        window.panels["HQ"].image_array, actual_start.x(), actual_start.y(), actual_end.x(), actual_end.y()
    )
    np.testing.assert_allclose(window.line_profile_dock.plot.series["HQ"], expected_hq)

    expected_length = ((actual_end.x() - actual_start.x()) ** 2 + (actual_end.y() - actual_start.y()) ** 2) ** 0.5
    assert window.line_profile_dock.plot.length_px == pytest.approx(expected_length)


def test_line_profile_plot_paints_without_crashing_with_and_without_length(qtbot):
    plot = LineProfilePlot()
    plot.resize(300, 150)
    plot.set_series({"HQ": np.array([1.0, 2.0, 3.0, 2.5])}, length_px=123.4)
    plot.repaint()  # must not raise
    plot.set_series({"HQ": np.array([1.0, 2.0, 3.0, 2.5])})  # length_px omitted -> None
    plot.repaint()
    plot.clear()
    plot.repaint()
    assert plot.length_px is None


def test_status_bar_metrics_match_manual_computation_over_full_image(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(900, 600)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    _load_dn(window, samples_dir)
    window._update_metrics()  # load_image() itself doesn't push a metrics refresh;
    _wait_for_metrics(qtbot, window)

    hq_panel, dn_panel = window.panels["HQ"], window.panels["DN"]
    expected_psnr = compute_psnr(hq_panel.image_array, dn_panel.image_array)
    expected_ssim = compute_ssim(hq_panel.image_array, dn_panel.image_array)

    text = window.metrics_label.text()
    assert f"{expected_psnr:.2f}" in text
    assert f"{expected_ssim:.3f}" in text


def test_status_bar_metrics_include_lpips(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    _load_dn(window, samples_dir)
    window._update_metrics()
    _wait_for_metrics(qtbot, window)

    text = window.metrics_label.text()
    assert "LPIPS" in text
    assert "LPIPS: —" not in text


def test_status_bar_metrics_do_not_recompute_on_zoom(qtbot, tmp_path, samples_dir):
    """Regression test: PSNR/SSIM/LPIPS used to be recomputed on every pan/zoom tick
    (ROI-based), which took hundreds of ms and blocked the GUI thread badly enough to
    make zooming itself feel broken. Metrics are now whole-image and only recomputed
    on file-select/inference events — zooming must not retrigger them."""
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(900, 600)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    _load_dn(window, samples_dir)
    window._update_metrics()
    _wait_for_metrics(qtbot, window)

    before = window.metrics_label.text()
    hq_view = window.panels["HQ"].view
    hq_view.scale(2.0, 2.0)
    hq_view._broadcast()
    qtbot.wait(50)
    after = window.metrics_label.text()

    assert before == after
    assert (window.metrics_worker is None) or not window.metrics_worker.isRunning()


def test_status_bar_shows_placeholder_when_dn_not_loaded(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)  # DN never loaded
    assert "—" in window.metrics_label.text()
