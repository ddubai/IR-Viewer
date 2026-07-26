"""Intensity histogram dock: shows the distribution of the currently-hovered panel's
image (16-bit range, log-scale by default since SEM intensity counts are heavily
peaked). Plain QPainter rendering, consistent with line_profile_dock.py."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPaintEvent
from PyQt6.QtWidgets import QDockWidget, QPushButton, QVBoxLayout, QWidget

from src.analysis.histogram import compute_histogram
from src.ui.line_profile_dock import ROLE_COLORS

EMPTY_HINT = "패널 위에 마우스를 올리면 히스토그램이 표시됩니다"


class HistogramPlot(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.counts: np.ndarray | None = None
        self.lo = 0
        self.hi = 1
        self.role: str | None = None
        self.log_scale = True
        self.setMinimumHeight(100)
        self.setAutoFillBackground(True)

    def set_data(self, role: str, counts: np.ndarray, lo: int, hi: int) -> None:
        self.role, self.counts, self.lo, self.hi = role, counts, lo, hi
        self.update()

    def clear(self) -> None:
        self.role, self.counts = None, None
        self.update()

    def toggle_log_scale(self) -> None:
        self.log_scale = not self.log_scale
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        painter.fillRect(rect, QColor(250, 250, 252))

        if self.counts is None or self.role is None:
            painter.setPen(QColor(150, 155, 160))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, EMPTY_HINT)
            painter.end()
            return

        margin = 8
        plot_rect = QRectF(margin, margin, rect.width() - 2 * margin, rect.height() - 2 * margin)

        heights = np.log1p(self.counts) if self.log_scale else self.counts.astype(np.float64)
        peak = float(heights.max()) or 1.0

        color = ROLE_COLORS.get(self.role, QColor(120, 120, 120))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        n = len(heights)
        bar_w = plot_rect.width() / n
        for i, h in enumerate(heights):
            bar_h = plot_rect.height() * (h / peak)
            x = plot_rect.left() + i * bar_w
            y = plot_rect.bottom() - bar_h
            painter.drawRect(QRectF(x, y, max(1.0, bar_w), bar_h))

        painter.setFont(QFont("monospace", 8))
        painter.setPen(QColor(90, 95, 100))
        painter.drawText(
            QRectF(margin, rect.height() - 14, rect.width() - 2 * margin, 14),
            Qt.AlignmentFlag.AlignLeft, f"{self.role} · {self.lo}–{self.hi}" + (" · log" if self.log_scale else ""),
        )
        painter.end()


class HistogramDock(QDockWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Histogram", parent)
        self.setObjectName("HistogramDock")
        self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)

        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        self.plot = HistogramPlot(container)
        layout.addWidget(self.plot)

        self.log_toggle = QPushButton("Linear/Log", container)
        self.log_toggle.setToolTip("선형/로그 스케일 전환")
        self.log_toggle.clicked.connect(self.plot.toggle_log_scale)
        layout.addWidget(self.log_toggle)

        self.setWidget(container)

    def show_for(self, role: str, arr: np.ndarray) -> None:
        counts, lo, hi = compute_histogram(arr)
        self.plot.set_data(role, counts, lo, hi)

    def clear(self) -> None:
        self.plot.clear()
