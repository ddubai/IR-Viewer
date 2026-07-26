"""A single labeled viewer panel: role label + synchronized QGraphicsView.

Also owns Phase 3 interactions that operate on a single panel's displayed image:
ROI drag-capture, A/B flicker pixmap swap, and curtain-view overlay.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QMouseEvent, QPixmap
from PyQt6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QLabel, QVBoxLayout, QWidget

import numpy as np

from src.analysis.diffmap import difference_map
from src.core.capture import crop_roi, save_tif
from src.core.io import load_pixmap, to_display_qimage
from src.viewer.sync_view import SyncGraphicsView, SyncGroup

DEFAULT_CAPTURE_DIR = Path("captures")


class CurtainHandle(QWidget):
    """Draggable vertical divider for curtain view, parented to the panel's viewport."""

    def __init__(self, panel: "ViewerPanel") -> None:
        super().__init__(panel.view.viewport())
        self.panel = panel
        self.setFixedWidth(10)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setStyleSheet("background: rgba(87, 209, 214, 0.85);")
        self._dragging = False
        self.hide()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._dragging = True
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._dragging:
            return
        viewport_w = self.panel.view.viewport().width()
        local_x = self.mapToParent(event.pos()).x()
        frac = (local_x / viewport_w) if viewport_w else 0.0
        self.panel.set_curtain_pos(frac)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False
        event.accept()


class ViewerPanel(QWidget):
    captureSaved = pyqtSignal(str)

    def __init__(
        self,
        role: str,
        sync_group: SyncGroup,
        parent: QWidget | None = None,
        capture_dir: Path = DEFAULT_CAPTURE_DIR,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self.current_path: Path | None = None
        self.image_array = None
        self.capture_dir = capture_dir

        self.scene = QGraphicsScene(self)
        self.view = SyncGraphicsView(self)
        self.view.setScene(self.scene)
        sync_group.add(self.view)
        self.sync_group = sync_group
        self.pixmap_item: QGraphicsPixmapItem | None = None
        self._own_pixmap: QPixmap | None = None
        self.diff_map_active = False
        self.view.roiCaptured.connect(self._on_roi_captured)

        # curtain-view state
        self.curtain_item: QGraphicsPixmapItem | None = None
        self.curtain_enabled = False
        self.curtain_pos = 0.5
        self._curtain_source_pixmap: QPixmap | None = None

        self.label = QLabel(role, self)
        self.label.setStyleSheet(
            "background: rgba(20,24,28,0.75); color: #e6ebee; padding: 2px 6px;"
            "border-radius: 3px; font-family: monospace; font-size: 10px;"
        )
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)

        self.label.setParent(self.view.viewport())
        self.label.move(6, 6)
        self.label.raise_()

        self.curtain_handle = CurtainHandle(self)

    def load_image(self, path: Path, target_size: tuple[int, int] | None) -> None:
        arr, pixmap = load_pixmap(path, target_size)
        self.image_array = arr
        self.current_path = path
        self._own_pixmap = pixmap

        if self.pixmap_item is None:
            self.pixmap_item = self.scene.addPixmap(pixmap)
        else:
            self.pixmap_item.setPixmap(pixmap)
        self.scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())

        if not self.sync_group.has_baseline:
            # first image loaded anywhere in the group: establish the shared zoom/pan baseline
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.view._broadcast()
        else:
            self.sync_group.sync_view_now(self.view)

    def refresh_from_array(self, arr: np.ndarray) -> None:
        """Update the displayed pixmap (and image_array) from an in-memory array,
        without touching current_path/zoom baseline. Used for live manual sub-pixel
        correction, where each nudge re-renders a shifted copy of the loaded image."""
        self.image_array = arr
        pixmap = QPixmap.fromImage(to_display_qimage(arr))
        self._own_pixmap = pixmap
        if self.pixmap_item is None:
            self.pixmap_item = self.scene.addPixmap(pixmap)
        else:
            self.pixmap_item.setPixmap(pixmap)

    # ---------- ROI drag-capture (spec: 'C') ----------

    def begin_roi_capture(self) -> None:
        self.view.set_capture_mode(True, purpose="capture")

    def _on_roi_captured(self, rect: QRectF, purpose: str) -> None:
        if purpose != "capture":
            return  # not ours (e.g. Restoration-mode "ROI 추론" armed this same drag)
        if self.image_array is None:
            return
        x, y = int(rect.x()), int(rect.y())
        w, h = max(1, round(rect.width())), max(1, round(rect.height()))
        try:
            cropped = crop_roi(self.image_array, x, y, w, h)
        except ValueError:
            return
        stem = self.current_path.stem if self.current_path else "capture"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.capture_dir / f"{self.role}_{stem}_{timestamp}.tif"
        save_tif(cropped, out_path)
        self.captureSaved.emit(str(out_path))

    # ---------- A/B flicker (spec: hold 'Tab') ----------

    def preview_pixmap(self, pixmap: QPixmap) -> None:
        """Temporarily show another panel's pixmap without touching this panel's own image.

        Works even if this panel has never loaded an image of its own (e.g. an empty
        DN panel previewing HQ before any matching/inference result exists yet).
        """
        if self.pixmap_item is None:
            self.pixmap_item = self.scene.addPixmap(pixmap)
            self.scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
            self.sync_group.sync_view_now(self.view)
        else:
            self.pixmap_item.setPixmap(pixmap)

    def restore_own_pixmap(self) -> None:
        if self._own_pixmap is not None:
            if self.pixmap_item is not None:
                self.pixmap_item.setPixmap(self._own_pixmap)
        elif self.pixmap_item is not None:
            # was only showing a borrowed flicker preview; this panel has no image of its own
            self.scene.removeItem(self.pixmap_item)
            self.pixmap_item = None

    # ---------- difference map (spec: 'D', Jet/Inferno |HQ-DN| view) ----------

    def show_difference_map(self, other: np.ndarray) -> None:
        if self.image_array is None or self.image_array.shape != other.shape:
            return
        diff_rgb = np.ascontiguousarray(difference_map(self.image_array, other))
        h, w, _ = diff_rgb.shape
        qimg = QImage(diff_rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self.preview_pixmap(QPixmap.fromImage(qimg))
        self.diff_map_active = True

    def hide_difference_map(self) -> None:
        if self.diff_map_active:
            self.restore_own_pixmap()
            self.diff_map_active = False

    # ---------- curtain view ----------

    def set_curtain_source(self, pixmap: QPixmap) -> None:
        self._curtain_source_pixmap = pixmap
        if self.curtain_item is None:
            self.curtain_item = self.scene.addPixmap(pixmap)
            self.curtain_item.setZValue(1)
        self._refresh_curtain()

    def enable_curtain(self, enabled: bool) -> None:
        self.curtain_enabled = enabled
        self.curtain_handle.setVisible(enabled)
        if self.curtain_item is not None:
            self.curtain_item.setVisible(enabled)
        self._refresh_curtain()

    def set_curtain_pos(self, frac: float) -> None:
        self.curtain_pos = max(0.0, min(1.0, frac))
        self._refresh_curtain()

    def _refresh_curtain(self) -> None:
        viewport_w = self.view.viewport().width()
        handle_x = int(self.curtain_pos * viewport_w) - self.curtain_handle.width() // 2
        self.curtain_handle.move(handle_x, 0)
        self.curtain_handle.setFixedHeight(self.view.viewport().height())

        if not self.curtain_enabled or self.curtain_item is None or self._curtain_source_pixmap is None:
            return
        w = self._curtain_source_pixmap.width()
        h = self._curtain_source_pixmap.height()
        cut = int(w * self.curtain_pos)
        if cut <= 0:
            self.curtain_item.setVisible(False)
            return
        self.curtain_item.setVisible(True)
        self.curtain_item.setPixmap(self._curtain_source_pixmap.copy(0, 0, cut, h))
