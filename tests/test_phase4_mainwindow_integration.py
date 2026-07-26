"""Phase 4 acceptance checks: matching wired into MainWindow (UI file-list refresh,
algorithm selection) and manual sub-pixel correction mode."""

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QSettings

from src.matching.algorithms import RomaStub, TemplateMatching
from src.ui.main_window import CANVAS_SIZE, CORRECTION_STEP, MainWindow


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _start_and_get_worker(window: MainWindow):
    window.run_matching()
    return window.matching_worker


def test_running_matching_refreshes_file_list_with_aligned_output(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    assert "DN" not in window.sources  # nothing surfaced yet

    window.selected_algorithm = TemplateMatching.name
    worker = _start_and_get_worker(window)
    with qtbot.waitSignal(worker.finishedAll, timeout=20000):
        pass

    assert window.sources["DN"] == worker.output_dir()
    assert worker.output_dir().name == "LQ_Template"
    assert worker.output_dir().exists()

    files_in_dock = [
        window.file_dock.list_widget.item(i).text() for i in range(window.file_dock.list_widget.count())
    ]
    assert "sem_0001.tif" in files_in_dock


def test_matching_algorithm_menu_selection_changes_output_folder_name(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    window.selected_algorithm = RomaStub.name
    worker = _start_and_get_worker(window)
    with qtbot.waitSignal(worker.finishedAll, timeout=20000):
        pass

    assert worker.output_dir().name == "LQ_ROMA"


def test_manual_correction_mode_nudges_lq_panel_by_subpixel_steps(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    qtbot.wait(20)

    lq_panel = window.panels["LQ"]
    original = lq_panel.image_array.copy()

    assert window.correction_mode is False
    window.toggle_correction_mode()
    assert window.correction_mode is True

    window._nav_or_nudge(1, 0)  # Right while in correction mode -> nudge, not file nav
    assert window.correction_offset == (CORRECTION_STEP, 0.0)
    assert window.file_dock.current_file() == "sem_0001.tif"  # unchanged, no navigation happened

    window._nav_or_nudge(0, -1)  # Up
    assert window.correction_offset == (CORRECTION_STEP, -CORRECTION_STEP)

    # the displayed/array content actually changed in response to the nudges
    assert not np.array_equal(lq_panel.image_array, original)
    assert lq_panel.image_array.shape == original.shape == CANVAS_SIZE

    window.toggle_correction_mode()  # off again
    assert window.correction_mode is False


def test_leaving_correction_mode_lets_arrows_navigate_files_again(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    qtbot.wait(20)

    window.toggle_correction_mode()
    window._nav_or_nudge(1, 0)
    window.toggle_correction_mode()  # off

    first = window.file_dock.current_file()
    window._nav_or_nudge(1, 0)  # Right, now correction_mode is False -> normal navigation
    assert window.file_dock.current_file() != first
