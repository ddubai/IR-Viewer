"""X/Y intensity projection dock (Analysis mode): shows either a whole-image or
banded mean-intensity profile along one axis of the currently-activated panel.
Plain QPainter rendering, consistent with line_profile_dock.py / histogram_dock.py."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent
from PyQt6.QtWidgets import QDockWidget, QWidget

from src.ui.line_profile_dock import ROLE_COLORS

EMPTY_HINT = "패널을 클릭하고 X/Y Projection 도구를 켜면 표시됩니다"


class ProjectionPlot(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.role: str | None = None
        self.axis: str | None = None  # "x" or "y"
        self.values: np.ndarray | None = None
        self.band: tuple[int, int] | None = None
        self.setMinimumHeight(100)
        self.setAutoFillBackground(True)

    def set_data(self, role: str, axis: str, values: np.ndarray, band: tuple[int, int] | None = None) -> None:
        self.role, self.axis, self.values, self.band = role, axis, values, band
        self.update()

    def clear(self) -> None:
        self.role, self.axis, self.values, self.band = None, None, None, None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        painter.fillRect(rect, QColor(250, 250, 252))

        if self.values is None or len(self.values) < 2 or self.role is None:
            painter.setPen(QColor(150, 155, 160))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, EMPTY_HINT)
            painter.end()
            return

        margin = 8
        label_h = 14
        plot_rect = QRectF(margin, margin, rect.width() - 2 * margin, rect.height() - 2 * margin - label_h)

        lo, hi = float(self.values.min()), float(self.values.max())
        if hi <= lo:
            hi = lo + 1.0

        color = ROLE_COLORS.get(self.role, QColor(120, 120, 120))
        painter.setPen(QColor(210, 214, 218))
        for i in range(5):
            y = plot_rect.top() + plot_rect.height() * i / 4
            painter.drawLine(int(plot_rect.left()), int(y), int(plot_rect.right()), int(y))

        n = len(self.values)
        path = QPainterPath()
        for i, v in enumerate(self.values):
            x = plot_rect.left() + plot_rect.width() * i / (n - 1)
            y = plot_rect.bottom() - (float(v) - lo) / (hi - lo) * plot_rect.height()
            path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
        painter.setPen(color)
        painter.drawPath(path)

        painter.setFont(QFont("monospace", 8))
        painter.setPen(QColor(90, 95, 100))
        axis_label = f"{self.role} · {'X' if self.axis == 'x' else 'Y'} Projection"
        if self.band is not None:
            axis_label += f" · band {self.band[0]}–{self.band[1]}"
        painter.drawText(
            QRectF(margin, rect.height() - label_h, rect.width() - 2 * margin, label_h),
            Qt.AlignmentFlag.AlignLeft, axis_label,
        )
        painter.end()


class ProjectionDock(QDockWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Projection", parent)
        self.setObjectName("ProjectionDock")
        self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.plot = ProjectionPlot(self)
        self.setWidget(self.plot)

    def show_for(self, role: str, axis: str, values: np.ndarray, band: tuple[int, int] | None = None) -> None:
        self.plot.set_data(role, axis, values, band=band)

    def clear(self) -> None:
        self.plot.clear()
