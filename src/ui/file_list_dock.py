"""Right/bottom-dockable list of the currently loaded filenames."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDockWidget, QListWidget, QWidget


class FileListDock(QDockWidget):
    fileSelected = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("파일 목록", parent)
        self.setObjectName("FileListDock")
        self.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.list_widget = QListWidget(self)
        self.setWidget(self.list_widget)
        self.list_widget.currentTextChanged.connect(self._on_current_changed)

    def set_files(self, names: list[str]) -> None:
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        self.list_widget.addItems(names)
        self.list_widget.blockSignals(False)
        if names:
            self.list_widget.setCurrentRow(0)
            self.fileSelected.emit(names[0])

    def current_file(self) -> str | None:
        item = self.list_widget.currentItem()
        return item.text() if item is not None else None

    def _on_current_changed(self, text: str) -> None:
        if text:
            self.fileSelected.emit(text)

    def select_relative(self, delta: int) -> None:
        count = self.list_widget.count()
        if count == 0:
            return
        row = (self.list_widget.currentRow() + delta) % count
        self.list_widget.setCurrentRow(row)
