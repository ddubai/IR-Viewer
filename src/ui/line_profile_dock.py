"""1D line-profile plot dock: overlays intensity profiles from multiple panels along
a user-drawn line (spec: '여러 이미지의 프로필을 중첩하여 비교'). Plain QPainter rendering
rather than a plotting library, to keep the dependency footprint aligned with
CLAUDE.md's "Planned tech stack" (PyQt6/OpenCV/NumPy — no matplotlib)."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen
from PyQt6.QtWidgets import QDockWidget, QWidget

ROLE_COLORS: dict[str, QColor] = {
    "HQ": QColor(60, 120, 220),
    "LQ": QColor(220, 90, 60),
    "DN": QColor(40, 160, 100),
}
EMPTY_HINT = "선을 그으면(L) 프로필이 표시됩니다"


class LineProfilePlot(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.series: dict[str, np.ndarray] = {}
        self.length_px: float | None = None
        self.setMinimumHeight(120)
        self.setAutoFillBackground(True)

    def set_series(self, series: dict[str, np.ndarray], length_px: float | None = None) -> None:
        self.series = series
        self.length_px = length_px
        self.update()

    def clear(self) -> None:
        self.series = {}
        self.length_px = None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        painter.fillRect(rect, QColor(250, 250, 252))

        if not self.series:
            painter.setPen(QColor(150, 155, 160))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, EMPTY_HINT)
            painter.end()
            return

        margin = 8
        legend_h = 18
        axis_h = 14
        plot_rect = QRectF(
            margin, margin, rect.width() - 2 * margin, rect.height() - 2 * margin - legend_h - axis_h
        )

        painter.setPen(QPen(QColor(210, 214, 218), 1))
        for i in range(5):
            y = plot_rect.top() + plot_rect.height() * i / 4
            painter.drawLine(int(plot_rect.left()), int(y), int(plot_rect.right()), int(y))

        all_vals = np.concatenate([v for v in self.series.values() if len(v) > 0])
        lo, hi = float(all_vals.min()), float(all_vals.max())
        if hi <= lo:
            hi = lo + 1.0

        for role, values in self.series.items():
            n = len(values)
            if n < 2:
                continue
            color = ROLE_COLORS.get(role, QColor(120, 120, 120))
            painter.setPen(QPen(color, 1.6))
            path = QPainterPath()
            for i, v in enumerate(values):
                x = plot_rect.left() + plot_rect.width() * i / (n - 1)
                y = plot_rect.bottom() - (float(v) - lo) / (hi - lo) * plot_rect.height()
                path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
            painter.drawPath(path)

        # x-axis: pixel distance along the drawn line (spec: 몇 픽셀인지로 x축 표시)
        painter.setFont(QFont("monospace", 8))
        axis_y = plot_rect.bottom()
        painter.setPen(QPen(QColor(190, 195, 200), 1))
        painter.drawLine(int(plot_rect.left()), int(axis_y), int(plot_rect.right()), int(axis_y))
        if self.length_px is not None:
            n_ticks = 5
            for i in range(n_ticks):
                frac = i / (n_ticks - 1)
                x = plot_rect.left() + plot_rect.width() * frac
                painter.setPen(QPen(QColor(190, 195, 200), 1))
                painter.drawLine(int(x), int(axis_y), int(x), int(axis_y) + 3)
                painter.setPen(QColor(120, 125, 130))
                label = f"{frac * self.length_px:.0f}px"
                label_rect = QRectF(x - 24, axis_y + 3, 48, axis_h - 2)
                align = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
                if i == 0:
                    align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
                elif i == n_ticks - 1:
                    align = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
                painter.drawText(label_rect, align, label)

        legend_y = rect.height() - legend_h + 3
        legend_x = margin
        painter.setFont(QFont("monospace", 8))
        for role in self.series:
            color = ROLE_COLORS.get(role, QColor(120, 120, 120))
            painter.setPen(QPen(color, 3))
            painter.drawLine(legend_x, legend_y + 5, legend_x + 14, legend_y + 5)
            painter.setPen(QColor(70, 75, 80))
            painter.drawText(legend_x + 18, legend_y + 9, role)
            legend_x += 60

        painter.end()


class LineProfileDock(QDockWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Line Profile", parent)
        self.setObjectName("LineProfileDock")
        self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea)
        self.plot = LineProfilePlot(self)
        self.setWidget(self.plot)

    def set_series(self, series: dict[str, np.ndarray], length_px: float | None = None) -> None:
        self.plot.set_series(series, length_px=length_px)
