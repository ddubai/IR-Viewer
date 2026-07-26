"""Phase 2 acceptance checks (see PLAN.md 'src/ 뼈대 및 메인 UI' 평가 기준)."""

from pathlib import Path

from PyQt6.QtCore import Qt, QSettings

from src.ui.main_window import MainWindow


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def test_main_window_boots_with_docks_and_panels(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    assert set(window.panels.keys()) == {"HQ", "LQ", "DN"}
    assert window.file_dock is not None
    assert window.dockWidgetArea(window.file_dock) == Qt.DockWidgetArea.RightDockWidgetArea


def test_window_layout_persists_across_restart(qtbot, tmp_path):
    """
    Note: exact pixel geometry can't be verified under the offscreen QPA platform used
    for headless testing here. Qt's offscreen plugin warns "does not support
    propagateSizeHints()" and silently re-clamps a freshly restored (never-shown)
    window back to its layout's size hint even though restoreGeometry() reports
    success — an offscreen-platform limitation, not something a real windowed run
    (see main.py) exhibits. We instead verify what's reliable headlessly: the
    settings round-trip succeeds (restoreGeometry/State both report True) and the
    dock area assignment, which doesn't depend on pixel geometry, survives a restart.
    """
    settings = make_settings(tmp_path)

    window1 = MainWindow(settings=settings)
    qtbot.addWidget(window1)
    window1.resize(1400, 900)
    window1.move(80, 60)
    window1.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, window1.file_dock)
    window1.close()  # triggers closeEvent -> save_window_state

    window2 = MainWindow(settings=settings)
    qtbot.addWidget(window2)
    assert window2.restored_layout is True
    assert window2.dockWidgetArea(window2.file_dock) == Qt.DockWidgetArea.BottomDockWidgetArea


def test_folder_set_lists_only_tif_files(qtbot, tmp_path, samples_dir):
    hq_dir = tmp_path / "HQ"
    hq_dir.mkdir()
    (hq_dir / "sem_0001.tif").write_bytes((samples_dir / "HQ" / "sem_0001.tif").read_bytes())
    (hq_dir / "notes.txt").write_text("not an image")

    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(tmp_path)

    files = [window.file_dock.list_widget.item(i).text() for i in range(window.file_dock.list_widget.count())]
    assert files == ["sem_0001.tif"]


def test_split_mode_shows_expected_panel_count(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)

    for n in (1, 2, 3):
        window.set_split(n)
        visible = [role for role, panel in window.panels.items() if panel.isVisible()]
        assert len(visible) == n


def _trigger_shortcut(window: MainWindow, key_text: str) -> None:
    """Fire the QAction registered for `key_text` (e.g. "1", "Left").

    The offscreen QPA platform used for headless testing never reports a window as
    active (isActiveWindow() stays False, there's no real window manager), so Qt's
    shortcut map won't dispatch simulated key events the way it does in a real,
    windowed session. That means qtbot.keyClick() can't be used to verify shortcut
    *delivery* here; instead we verify the shortcut is registered with the expected
    key sequence and that triggering its QAction produces the right effect, i.e. the
    wiring is correct. Actual OS-level key delivery to the active window is Qt's own
    responsibility and needs a real windowed run (see main.py) to observe end to end.
    """
    for action in window.actions():
        if action.shortcut().toString() == key_text:
            action.trigger()
            return
    raise AssertionError(f"no action registered for shortcut {key_text!r}")


def test_number_key_shortcuts_change_split(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)

    _trigger_shortcut(window, "1")
    assert window.split_count == 1
    _trigger_shortcut(window, "3")
    assert window.split_count == 3
    _trigger_shortcut(window, "2")
    assert window.split_count == 2


def test_arrow_keys_navigate_file_list(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)

    first = window.file_dock.current_file()
    _trigger_shortcut(window, "Right")
    second = window.file_dock.current_file()
    assert second != first

    _trigger_shortcut(window, "Left")
    assert window.file_dock.current_file() == first


def _scene_center(view) -> tuple[float, float]:
    center = view.mapToScene(view.viewport().rect().center())
    return center.x(), center.y()


def _assert_centers_aligned(view_a, view_b, viewport_px_tolerance: float = 2.0) -> None:
    """QGraphicsView pans via an integer-pixel QScrollBar, so two views can be
    aligned no more precisely than ~1 rendered viewport pixel's worth of scene
    distance — that quantization shrinks as zoom increases, so the tolerance is
    expressed in viewport pixels (converted via the shared transform scale) rather
    than a fixed scene-unit count."""
    ax, ay = _scene_center(view_a)
    bx, by = _scene_center(view_b)
    tolerance = viewport_px_tolerance / view_a.transform().m11()
    assert abs(ax - bx) < tolerance, f"x centers {ax} vs {bx} exceed {tolerance}"
    assert abs(ay - by) < tolerance, f"y centers {ay} vs {by} exceed {tolerance}"


def test_pan_zoom_stays_synced_across_panels(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    qtbot.wait(20)

    hq_view = window.panels["HQ"].view
    lq_view = window.panels["LQ"].view

    hq_view.scale(1.6, 1.6)
    hq_view._broadcast()
    qtbot.wait(20)

    hq_t = hq_view.transform()
    lq_t = lq_view.transform()
    assert abs(hq_t.m11() - lq_t.m11()) < 1e-9
    assert abs(hq_t.m22() - lq_t.m22()) < 1e-9
    # The meaningful sync contract is "same point in the scene stays centered in
    # every panel" (scene-space), not "identical scrollbar pixel values" (viewport-
    # space) — those only coincide when panels happen to share the same width.
    _assert_centers_aligned(hq_view, lq_view)


def test_pan_zoom_stays_aligned_when_panels_have_different_widths(qtbot, tmp_path, samples_dir):
    """Regression test: dragging a QSplitter handle to make HQ/LQ unequal widths
    used to desync the panels on the next zoom/pan, because the old sync mechanism
    copied raw scrollbar pixel values (viewport-size-dependent) instead of a
    scene-space center point. See src/viewer/sync_view.py SyncGroup.broadcast_transform."""
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(1200, 800)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    qtbot.wait(20)

    # Make HQ noticeably wider than LQ, simulating a manually dragged splitter handle.
    window.splitter.setSizes([700, 200, 100])
    qtbot.wait(20)
    hq_view = window.panels["HQ"].view
    lq_view = window.panels["LQ"].view
    assert hq_view.viewport().width() != lq_view.viewport().width()

    hq_view.scale(2.0, 2.0)
    hq_view._broadcast()
    qtbot.wait(20)

    _assert_centers_aligned(hq_view, lq_view)
