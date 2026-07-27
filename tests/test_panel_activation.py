"""Click-to-activate panel selection: Analysis mode's histogram/projection tools
operate on whichever panel was last clicked, highlighted with a border. Real
QMouseEvent construction here (not just calling the handler directly) verifies the
SyncGraphicsView.mousePressEvent -> panelActivated signal wiring itself, mirroring
test_phase3_interactions.py's curtain-handle-drag testing approach."""

from pathlib import Path

from PyQt6.QtCore import QPointF, QSettings, Qt
from PyQt6.QtGui import QMouseEvent

from src.ui.main_window import MainWindow

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _left_click(view) -> None:
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress, QPointF(10, 10),
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    view.mousePressEvent(press)
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease, QPointF(10, 10),
        Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    )
    view.mouseReleaseEvent(release)


def test_clicking_a_panel_sets_it_active_via_real_mouse_event(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    assert window.active_role is None
    _left_click(window.panels["HQ"].view)
    assert window.active_role == "HQ"


def test_clicking_a_different_panel_switches_active_role(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    window._on_panel_activated("HQ")
    assert window.active_role == "HQ"
    window._on_panel_activated("LQ")
    assert window.active_role == "LQ"


def test_active_panel_gets_a_visible_border_style_inactive_ones_dont(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    window._on_panel_activated("HQ")
    assert window.panels["HQ"].view.styleSheet() != ""
    assert window.panels["LQ"].view.styleSheet() == ""
    assert window.panels["DN"].view.styleSheet() == ""

    window._on_panel_activated("LQ")
    assert window.panels["HQ"].view.styleSheet() == ""  # previous active panel un-highlighted
    assert window.panels["LQ"].view.styleSheet() != ""


def test_reactivating_the_same_panel_is_a_noop(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    window._on_panel_activated("HQ")
    style_before = window.panels["HQ"].view.styleSheet()
    window._on_panel_activated("HQ")
    assert window.panels["HQ"].view.styleSheet() == style_before
