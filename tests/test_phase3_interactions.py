"""Phase 3 acceptance checks: capture/compare features wired into the UI.

Note on mouse-drag testing: QGraphicsView's built-in RubberBandDrag only extends the
band while QMouseEvent.buttons() reports the left button held during a move, but
PyQt6's QTest.mouseMove() does not carry button state between separate calls the way
a real OS-delivered drag does — so simulating an actual rubber-band drag here would
be testing whether QTest can fake mouse chords, not our code. Instead these tests
drive the same callback Qt would invoke (SyncGraphicsView._on_rubber_band_changed /
CurtainHandle.mouse*Event) with the arguments Qt would supply, and verify our glue
logic (crop math, save path, single-shot disarm, curtain positioning) end to end.
Qt's own rubber-band widget and mouse delivery are framework code, not ours to prove.
"""

from pathlib import Path

import numpy as np
import tifffile
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, QSettings, Qt
from PyQt6.QtGui import QMouseEvent

from src.core.capture import crop_roi, merge_side_by_side
from src.ui.main_window import CANVAS_SIZE, MainWindow


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def test_roi_drag_capture_saves_exact_pixel_region(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    window.capture_dir = tmp_path / "captures"
    for panel in window.panels.values():
        panel.capture_dir = window.capture_dir
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)

    hq_view = window.panels["HQ"].view
    window.begin_roi_capture()
    assert hq_view._capture_mode is True

    from_scene, to_scene = QPointF(200.0, 100.0), QPointF(500.0, 400.0)
    hq_view._on_rubber_band_changed(QRect(10, 10, 50, 50), from_scene, to_scene)  # mid-drag
    hq_view._on_rubber_band_changed(QRect(), from_scene, to_scene)  # drag ended

    assert hq_view._capture_mode is False  # single-shot: auto-disarmed after capture

    saved = sorted(window.capture_dir.glob("HQ_*.tif"))
    assert len(saved) == 1

    cropped = tifffile.imread(saved[0])
    assert cropped.shape == (300, 300)
    full = tifffile.imread(samples_dir / "HQ" / "sem_0001.tif")
    np.testing.assert_array_equal(cropped, full[100:400, 200:500])


def test_roi_capture_disarms_sibling_panels_after_one_completes(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    window.capture_dir = tmp_path / "captures"
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)

    window.begin_roi_capture()
    hq_view, lq_view = window.panels["HQ"].view, window.panels["LQ"].view
    assert hq_view._capture_mode is True and lq_view._capture_mode is True

    hq_view._on_rubber_band_changed(QRect(0, 0, 10, 10), QPointF(0, 0), QPointF(50, 50))
    hq_view._on_rubber_band_changed(QRect(), QPointF(0, 0), QPointF(50, 50))

    assert hq_view._capture_mode is False
    assert lq_view._capture_mode is False  # sibling disarmed too, not left mid-drag


def test_merge_save_matches_manual_crop_of_each_visible_panel(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    window.capture_dir = tmp_path / "captures"
    qtbot.addWidget(window)
    window.resize(1200, 800)
    window.show()
    qtbot.waitExposed(window)
    window.set_split(2)
    window.load_folder_set(samples_dir)
    qtbot.wait(20)

    hq_panel, lq_panel = window.panels["HQ"], window.panels["LQ"]

    def visible_crop(panel):
        rect = panel.view.visible_scene_rect()
        x, y = int(rect.x()), int(rect.y())
        w, h = max(1, round(rect.width())), max(1, round(rect.height()))
        return crop_roi(panel.image_array, x, y, w, h)

    expected = merge_side_by_side([visible_crop(hq_panel), visible_crop(lq_panel)])

    window.merge_save()

    merged_files = sorted(window.capture_dir.glob("merge_*.tif"))
    assert len(merged_files) == 1
    np.testing.assert_array_equal(tifffile.imread(merged_files[0]), expected)


def test_ab_flicker_shows_hq_content_in_empty_dn_panel_then_reverts(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)  # samples/ has no DN/ subfolder

    dn_panel, hq_panel = window.panels["DN"], window.panels["HQ"]
    assert dn_panel.pixmap_item is None  # nothing loaded into DN

    window._start_flicker()
    assert dn_panel.pixmap_item is not None
    assert dn_panel.pixmap_item.pixmap().cacheKey() == hq_panel._own_pixmap.cacheKey()

    window._stop_flicker()
    assert dn_panel.pixmap_item is None  # borrowed preview cleared; DN still has no image


def test_ab_flicker_restores_dns_own_image_after_release(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.panels["DN"].load_image(samples_dir / "LQ" / "sem_0002.tif", CANVAS_SIZE)
    dn_panel, hq_panel = window.panels["DN"], window.panels["HQ"]
    dn_own_key = dn_panel._own_pixmap.cacheKey()

    window._start_flicker()
    assert dn_panel.pixmap_item.pixmap().cacheKey() == hq_panel._own_pixmap.cacheKey()

    window._stop_flicker()
    assert dn_panel.pixmap_item.pixmap().cacheKey() == dn_own_key


def test_ab_flicker_bound_to_t_key_not_tab(qtbot, tmp_path, samples_dir):
    """Constructs real QKeyEvents and calls keyPressEvent/keyReleaseEvent directly
    (our own override, not Qt's shortcut/focus dispatch) — consistent with this
    module's approach of testing our code rather than offscreen event delivery."""
    from PyQt6.QtGui import QKeyEvent

    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    dn_panel, hq_panel = window.panels["DN"], window.panels["HQ"]

    press_t = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
    window.keyPressEvent(press_t)
    assert dn_panel.pixmap_item is not None
    assert dn_panel.pixmap_item.pixmap().cacheKey() == hq_panel._own_pixmap.cacheKey()

    release_t = QKeyEvent(QKeyEvent.Type.KeyRelease, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
    window.keyReleaseEvent(release_t)
    assert dn_panel.pixmap_item is None

    # Tab must no longer trigger flicker
    press_tab = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
    window.keyPressEvent(press_tab)
    assert dn_panel.pixmap_item is None


def test_curtain_toggle_and_position(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    window.panels["DN"].load_image(samples_dir / "LQ" / "sem_0001.tif", CANVAS_SIZE)
    dn_panel = window.panels["DN"]

    window.toggle_curtain()
    assert dn_panel.curtain_enabled is True
    assert dn_panel.curtain_handle.isVisible()
    assert dn_panel.curtain_item is not None

    dn_panel.set_curtain_pos(0.3)
    assert abs(dn_panel.curtain_pos - 0.3) < 1e-9
    expected_cut_width = int(dn_panel._curtain_source_pixmap.width() * 0.3)
    assert dn_panel.curtain_item.pixmap().width() == expected_cut_width

    window.toggle_curtain()
    assert dn_panel.curtain_enabled is False
    assert not dn_panel.curtain_handle.isVisible()


def test_curtain_handle_drag_updates_position(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(900, 600)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    window.panels["DN"].load_image(samples_dir / "LQ" / "sem_0001.tif", CANVAS_SIZE)
    dn_panel = window.panels["DN"]
    window.toggle_curtain()

    handle = dn_panel.curtain_handle
    viewport_w = dn_panel.view.viewport().width()
    target_local_x = int(viewport_w * 0.65) - handle.x()

    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(handle.width() / 2, 5),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    handle.mousePressEvent(press)

    move = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(target_local_x, 5),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    handle.mouseMoveEvent(move)

    assert abs(dn_panel.curtain_pos - 0.65) < 0.02
