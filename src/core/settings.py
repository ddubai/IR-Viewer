"""QSettings-backed persistence for window/dock layout."""

from __future__ import annotations

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QMainWindow

ORG_NAME = "IR-Viewer"
APP_NAME = "IR-Viewer"


def default_settings() -> QSettings:
    return QSettings(ORG_NAME, APP_NAME)


def save_window_state(window: QMainWindow, settings: QSettings) -> None:
    settings.setValue("window/geometry", window.saveGeometry())
    settings.setValue("window/state", window.saveState())
    settings.sync()


def restore_window_state(window: QMainWindow, settings: QSettings) -> bool:
    restored = False
    geometry = settings.value("window/geometry")
    if geometry is not None:
        restored = window.restoreGeometry(geometry) or restored
    state = settings.value("window/state")
    if state is not None:
        restored = window.restoreState(state) or restored
    return restored
