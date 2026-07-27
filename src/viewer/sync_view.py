"""QGraphicsView with pan/zoom perfectly mirrored across a group of sibling views."""

from __future__ import annotations

from PyQt6.QtCore import QLineF, QPointF, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QPen, QTransform, QWheelEvent
from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsView

ZOOM_IN_FACTOR = 1.25
ZOOM_OUT_FACTOR = 1 / ZOOM_IN_FACTOR


class SyncGroup:
    """Broadcasts one view's transform/scroll position to every other view in the group."""

    def __init__(self) -> None:
        self._views: list[SyncGraphicsView] = []
        self._last_transform: QTransform | None = None
        self._last_center: QPointF | None = None
        self._broadcasting = False

    def add(self, view: "SyncGraphicsView") -> None:
        view.sync_group = self
        self._views.append(view)
        if self._last_transform is not None:
            view.apply_synced_state(self._last_transform, self._last_center)

    def remove(self, view: "SyncGraphicsView") -> None:
        if view in self._views:
            self._views.remove(view)

    @property
    def has_baseline(self) -> bool:
        return self._last_transform is not None

    def broadcast_transform(self, source: "SyncGraphicsView") -> None:
        # Applying state to sibling views can itself trigger scrollbar/resize signals
        # (e.g. while a panel is being shown/hidden by a split-mode change); a group-level
        # guard prevents those echoes from re-entering broadcast mid-iteration.
        if self._broadcasting:
            return
        self._broadcasting = True
        try:
            transform = source.transform()
            # Scene-space center, not raw scrollbar pixel values: scrollbar ranges
            # depend on each view's own viewport width, so copying absolute values
            # verbatim misaligns panels the moment their widths differ (e.g. after a
            # user drags a QSplitter handle) — centerOn() is invariant to that.
            center = source.mapToScene(source.viewport().rect().center())
            self._last_transform = transform
            self._last_center = center
            # Re-apply to the source view too (not just siblings): scale()'s own
            # AnchorUnderMouse positioning and apply_synced_state()'s centerOn() are
            # different Qt code paths that can round to adjacent integer scrollbar
            # values for the same point. Routing every view — source included —
            # through the identical apply_synced_state() call keeps them bit-exact
            # instead of merely "close".
            for view in list(self._views):
                view.apply_synced_state(transform, center)
        finally:
            self._broadcasting = False

    def sync_view_now(self, view: "SyncGraphicsView") -> None:
        if self._last_transform is not None:
            view.apply_synced_state(self._last_transform, self._last_center)


class SyncGraphicsView(QGraphicsView):
    # purpose travels with the event ("capture" for ROI-save, "inference" for
    # Restoration-mode ROI inference, ...) so a listener never has to guess whether
    # a completed drag was meant for it — see set_capture_mode().
    roiCaptured = pyqtSignal(QRectF, str)
    lineDrawn = pyqtSignal(QPointF, QPointF)
    viewChanged = pyqtSignal()
    pointerMoved = pyqtSignal(QPointF)  # scene coords, for a status-bar pixel-value readout
    pointerLeft = pyqtSignal()
    panelActivated = pyqtSignal()  # click-to-select (Analysis mode's histogram/projection target)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.sync_group: SyncGroup | None = None
        self._applying_sync = False
        self._capture_mode = False
        self._capture_purpose = "capture"
        self._pending_roi: QRectF | None = None
        self._line_draw_mode = False
        self._line_start: QPointF | None = None
        self._temp_line_item: QGraphicsLineItem | None = None

        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setMouseTracking(True)  # so pointerMoved fires on hover, not just while dragging
        self.setHorizontalScrollBarPolicy(self._always_on())
        self.setVerticalScrollBarPolicy(self._always_on())

        self.horizontalScrollBar().valueChanged.connect(self._on_scroll_changed)
        self.verticalScrollBar().valueChanged.connect(self._on_scroll_changed)
        self.rubberBandChanged.connect(self._on_rubber_band_changed)

    @staticmethod
    def _always_on() -> Qt.ScrollBarPolicy:
        return Qt.ScrollBarPolicy.ScrollBarAlwaysOn

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = ZOOM_IN_FACTOR if event.angleDelta().y() > 0 else ZOOM_OUT_FACTOR
        # AnchorUnderMouse's scale() adjusts the horizontal/vertical scrollbars as
        # separate internal steps, each firing valueChanged synchronously — without
        # this guard, _on_scroll_changed reacts to that *mid-flight* intermediate
        # state (e.g. horizontal already updated, vertical not yet) and broadcasts a
        # half-settled position, corrupting the anchor point this zoom was supposed
        # to preserve. Suppress that echo; the explicit _broadcast() below fires once
        # scale() has fully returned with a settled, correct position.
        self._applying_sync = True
        try:
            self.scale(factor, factor)
        finally:
            self._applying_sync = False
        self._broadcast()
        event.accept()

    def _on_scroll_changed(self, _value: int) -> None:
        if self._applying_sync:
            return
        self._broadcast()

    def _broadcast(self) -> None:
        if self.sync_group is not None:
            self.sync_group.broadcast_transform(self)
        self.viewChanged.emit()

    def set_capture_mode(self, enabled: bool, purpose: str = "capture") -> None:
        """Arm/disarm drag-to-crop ROI capture. `purpose` ("capture" for the spec's
        'C' ROI-save, "inference" for Restoration-mode ROI inference, ...) travels
        with the resulting roiCaptured signal so a listener knows the drag was meant
        for it — see the class docstring note on roiCaptured."""
        if enabled:
            self.set_line_draw_mode(False)  # the two drag modes are mutually exclusive
        self._capture_mode = enabled
        self._capture_purpose = purpose
        self._pending_roi = None
        self.setDragMode(
            QGraphicsView.DragMode.RubberBandDrag if enabled else QGraphicsView.DragMode.ScrollHandDrag
        )

    def _on_rubber_band_changed(self, viewport_rect: QRect, from_scene, to_scene) -> None:
        if not self._capture_mode:
            return
        if not viewport_rect.isEmpty():
            self._pending_roi = QRectF(from_scene, to_scene).normalized()
            return
        # Qt emits one final call with an empty viewport rect when the drag ends.
        roi, self._pending_roi = self._pending_roi, None
        purpose = self._capture_purpose
        self.set_capture_mode(False)
        if roi is not None and roi.width() >= 1 and roi.height() >= 1:
            self.roiCaptured.emit(roi, purpose)

    def visible_scene_rect(self) -> QRectF:
        """The portion of the scene currently visible in the viewport (for merge-save)."""
        return self.mapToScene(self.viewport().rect()).boundingRect()

    # ---------- line-profile drawing (spec: draw a line -> 1D profile) ----------

    def set_line_draw_mode(self, enabled: bool) -> None:
        """Arm/disarm mouse-drag line drawing. Mutually exclusive with panning and
        with ROI-capture mode, since the same left-drag gesture would otherwise be
        ambiguous (e.g. pressing 'C' while a line-draw was armed used to silently
        block the rubber band from ever firing, since NoDrag stayed in effect)."""
        if enabled:
            self.set_capture_mode(False)
        self._line_draw_mode = enabled
        self._line_start = None
        if self._temp_line_item is not None and self.scene() is not None:
            self.scene().removeItem(self._temp_line_item)
        self._temp_line_item = None
        self.setDragMode(QGraphicsView.DragMode.NoDrag if enabled else QGraphicsView.DragMode.ScrollHandDrag)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.panelActivated.emit()
        if self._line_draw_mode and event.button() == Qt.MouseButton.LeftButton:
            self._line_start = self.mapToScene(event.pos())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self.pointerMoved.emit(self.mapToScene(event.pos()))
        if self._line_draw_mode and self._line_start is not None:
            end = self.mapToScene(event.pos())
            if self._temp_line_item is None:
                pen = QPen(QColor(87, 209, 214), 0)
                self._temp_line_item = self.scene().addLine(QLineF(self._line_start, end), pen)
            else:
                self._temp_line_item.setLine(QLineF(self._line_start, end))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._line_draw_mode and self._line_start is not None and event.button() == Qt.MouseButton.LeftButton:
            start, end = self._line_start, self.mapToScene(event.pos())
            self.set_line_draw_mode(False)  # single-shot, like ROI capture
            self.lineDrawn.emit(start, end)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self.pointerLeft.emit()
        super().leaveEvent(event)

    def apply_synced_state(self, transform: QTransform, center: QPointF) -> None:
        from PyQt6 import sip

        if sip.isdeleted(self):
            # Defensive: a sibling view can be torn down between being listed in the
            # group and being visited, e.g. while the window is closing.
            return
        self._applying_sync = True
        try:
            self.setTransform(transform)
            self.centerOn(center)
        finally:
            self._applying_sync = False
        self.viewChanged.emit()
