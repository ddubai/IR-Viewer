"""End-to-end smoke test: walks through every PLAN.md feature in one continuous
MainWindow session against the real sample data, the way a person would actually use
the app (open folder -> browse -> split -> zoom -> capture -> match -> correct ->
analyze), rather than each feature in isolation. Complements (does not replace) the
per-phase test files, which check exact behavior in more detail."""

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPointF, QRect, QSettings, Qt
from PyQt6.QtGui import QMouseEvent

from src.matching.algorithms import TemplateMatching
from src.ui.main_window import CANVAS_SIZE, MainWindow

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_full_app_walkthrough(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(settings=settings)
    window.capture_dir = tmp_path / "captures"
    for panel in window.panels.values():
        panel.capture_dir = window.capture_dir
    qtbot.addWidget(window)
    window.resize(1400, 900)
    window.show()
    qtbot.waitExposed(window)

    # 1. open a folder set (HQ/LQ subfolders auto-discovered)
    window.load_folder_set(SAMPLES)
    assert window.file_dock.list_widget.count() == 30
    assert window.panels["HQ"].image_array is not None
    assert window.panels["LQ"].image_array is not None
    assert window.panels["DN"].image_array is None  # no DN/ subfolder yet

    # 2. split modes
    for n in (1, 2, 3):
        window.set_split(n)
        assert sum(p.isVisible() for p in window.panels.values()) == n
    window.set_split(3)

    # 3. synchronized zoom across panels
    hq_view, lq_view = window.panels["HQ"].view, window.panels["LQ"].view
    hq_view.scale(1.7, 1.7)
    hq_view._broadcast()
    qtbot.wait(10)
    assert abs(hq_view.transform().m11() - lq_view.transform().m11()) < 1e-9

    # 4. ROI drag-capture ('C')
    window.begin_roi_capture()
    hq_view._on_rubber_band_changed(QRect(0, 0, 5, 5), QPointF(100, 100), QPointF(300, 250))
    hq_view._on_rubber_band_changed(QRect(), QPointF(100, 100), QPointF(300, 250))
    assert len(list(window.capture_dir.glob("HQ_*.tif"))) == 1

    # 5. merge-save ('Ctrl+Shift+S')
    window.merge_save()
    assert len(list(window.capture_dir.glob("merge_*.tif"))) == 1

    # 6. A/B flicker (hold 'Tab')
    window._start_flicker()
    assert window.panels["DN"].pixmap_item is not None  # borrowed HQ content
    window._stop_flicker()
    assert window.panels["DN"].pixmap_item is None  # DN still has no image of its own

    # 7. curtain view ('V') between HQ and DN — give DN a real image first
    window.panels["DN"].load_image(SAMPLES / "LQ" / "sem_0002.tif", CANVAS_SIZE)
    window.toggle_curtain()
    assert window.panels["DN"].curtain_enabled is True
    window.panels["DN"].set_curtain_pos(0.4)
    window.toggle_curtain()
    assert window.panels["DN"].curtain_enabled is False

    # 8. difference map ('D')
    window.toggle_difference_map()
    assert window.panels["DN"].diff_map_active is True
    window.toggle_difference_map()
    assert window.panels["DN"].diff_map_active is False

    # 9. line profile ('L') overlaying all three panels
    window.begin_line_draw()
    start_vp = hq_view.mapFromScene(QPointF(200, 300))
    end_vp = hq_view.mapFromScene(QPointF(1500, 1200))
    hq_view.mousePressEvent(
        QMouseEvent(QMouseEvent.Type.MouseButtonPress, start_vp.toPointF(),
                    Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    )
    hq_view.mouseMoveEvent(
        QMouseEvent(QMouseEvent.Type.MouseMove, end_vp.toPointF(),
                    Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    )
    hq_view.mouseReleaseEvent(
        QMouseEvent(QMouseEvent.Type.MouseButtonRelease, end_vp.toPointF(),
                    Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    )
    assert set(window.line_profile_dock.plot.series.keys()) == {"HQ", "LQ", "DN"}

    # 10. real-time ROI metrics in the status bar (DN now loaded)
    window._update_metrics()
    assert "—" not in window.metrics_label.text()

    # 11. run matching end-to-end on a real QThread, verify LQ_Template + file-list refresh
    window.selected_algorithm = TemplateMatching.name
    window.run_matching()
    with qtbot.waitSignal(window.matching_worker.finishedAll, timeout=20000):
        pass
    assert window.sources["DN"].name == "LQ_Template"
    assert window.sources["DN"].exists()

    # 12. manual sub-pixel correction mode (arrow keys nudge LQ)
    lq_before = window.panels["LQ"].image_array.copy()
    window.toggle_correction_mode()
    window._nav_or_nudge(1, 0)
    window._nav_or_nudge(0, -1)
    assert window.correction_offset != (0.0, 0.0)
    assert not np.array_equal(window.panels["LQ"].image_array, lq_before)
    window.toggle_correction_mode()

    # 13. layout persists across restart
    window.close()
    window2 = MainWindow(settings=settings)
    qtbot.addWidget(window2)
    assert window2.restored_layout is True
