"""Main application window: split synchronized viewer + file list dock."""

from __future__ import annotations

import functools
import math
from datetime import datetime
from pathlib import Path

from loguru import logger
from PyQt6.QtCore import QPointF, QRectF, Qt, QSettings
from PyQt6.QtGui import QAction, QActionGroup, QKeyEvent, QKeySequence
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QSplitter,
    QToolButton,
    QWidget,
)

from src.analysis.line_profile import sample_line
from src.analysis.worker import MetricsWorker
from src.core.capture import crop_roi, merge_side_by_side, save_tif
from src.core.settings import default_settings, restore_window_state, save_window_state
from src.inference.worker import InferenceWorker
from src.matching.algorithms import ALGORITHMS, TemplateMatching, apply_shift
from src.matching.worker import MatchingWorker
from src.ui.file_list_dock import FileListDock
from src.ui.histogram_dock import HistogramDock
from src.ui.line_profile_dock import LineProfileDock
from src.viewer.panel import ViewerPanel
from src.viewer.sync_view import SyncGroup

ROLES = ["HQ", "LQ", "DN"]
CANVAS_SIZE = (3000, 3000)
FLICKER_TARGET, FLICKER_SOURCE = "DN", "HQ"
CURTAIN_TARGET, CURTAIN_SOURCE = "DN", "HQ"
DIFFMAP_TARGET, DIFFMAP_SOURCE = "DN", "HQ"
METRICS_REFERENCE, METRICS_TARGET = "HQ", "DN"
METRICS_PLACEHOLDER = "PSNR: — · SSIM: — · SNR: — · LPIPS: —"
METRICS_COMPUTING_TEXT = "지표 계산 중…"
# The aligned output of a matching run has no dedicated 3rd role of its own in this
# fixed HQ/LQ/DN layout, so it's surfaced through the DN slot once a run completes.
MATCHING_OUTPUT_ROLE = "DN"
CORRECTION_TARGET = "LQ"
CORRECTION_STEP = 0.1  # pixels per arrow-key nudge
LINE_PROFILE_SAMPLES = 200

# (name, label, tooltip) — words, not numbers, so this toggle group is visually
# distinct from the split 1/2/3 group. Everything generically useful (folder
# loading, split/fit, capture/merge-save, curtain/diffmap/line-profile) stays
# visible in every mode; only a small mode-specific toolbar segment swaps.
MODES = [
    ("viewer", "Viewer", "HQ/LQ/DN 비교 워크플로우"),
    ("matching", "Matching", "정합(등록) 워크플로우 — HQ/LQ를 정렬"),
    ("restoration", "Restoration", "학습된 모델로 LQ를 복원/추론"),
]
DEFAULT_MODE = "matching"
INFERENCE_TARGET_ROLE = "DN"
INFERENCE_SOURCE_ROLE = "LQ"
ROI_INFERENCE_PANEL = "LQ"
# Keeps the toolbar's height stable when swapping mode segments (a QComboBox is
# taller than a text-only tool button; without this, switching to a shorter/empty
# segment shrinks the toolbar, resizing the central widget and churning scroll state).
TOOLBAR_SEGMENT_HEIGHT = 26


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self.setWindowTitle("IR-Viewer — SEM Metrology Viewer & Aligner")
        self.settings = settings or default_settings()
        self.sources: dict[str, Path] = {}
        self.split_count = 3
        self.capture_dir = Path("captures")
        self.selected_algorithm = TemplateMatching.name
        self.matching_worker: MatchingWorker | None = None
        self.correction_mode = False
        self.correction_offset = (0.0, 0.0)
        self._correction_base = None

        self.mode = DEFAULT_MODE
        self.inference_model_path: Path | None = None
        self.inference_worker = None

        self.sync_group = SyncGroup()
        self.panels: dict[str, ViewerPanel] = {
            role: ViewerPanel(role, self.sync_group, capture_dir=self.capture_dir) for role in ROLES
        }
        for panel in self.panels.values():
            panel.captureSaved.connect(self._on_capture_saved)
        self.panels[ROI_INFERENCE_PANEL].view.roiCaptured.connect(self._on_inference_roi_captured)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        for role in ROLES:
            self.splitter.addWidget(self.panels[role])
        self.setCentralWidget(self.splitter)

        self.file_dock = FileListDock(self)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.file_dock)
        self.file_dock.fileSelected.connect(self._on_file_selected)

        self.line_profile_dock = LineProfileDock(self)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.line_profile_dock)
        for role, panel in self.panels.items():
            panel.view.lineDrawn.connect(functools.partial(self._on_line_drawn, role))

        self.histogram_dock = HistogramDock(self)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.histogram_dock)
        self.tabifyDockWidget(self.file_dock, self.histogram_dock)
        self.file_dock.raise_()

        self._histogram_cache_key: tuple[str, int] | None = None
        for role, panel in self.panels.items():
            panel.view.pointerMoved.connect(functools.partial(self._on_pointer_moved, role))
            panel.view.pointerLeft.connect(self._on_pointer_left)

        # ---------- status bar: cursor pixel readout + zoom %, always cheap ----------
        self.cursor_label = QLabel("", self)
        self.zoom_label = QLabel("", self)
        self.statusBar().addWidget(self.zoom_label)
        self.statusBar().addWidget(self.cursor_label)
        self.panels[METRICS_REFERENCE].view.viewChanged.connect(self._update_zoom_label)
        self._update_zoom_label()

        self.metrics_label = QLabel(METRICS_PLACEHOLDER, self)
        self.statusBar().addPermanentWidget(self.metrics_label)
        self.metrics_worker: MetricsWorker | None = None
        # Deliberately NOT wired to viewChanged: PSNR/SSIM/LPIPS over a full image
        # take hundreds of ms (SSIM/LPIPS dominate), so recomputing on every pan/zoom
        # tick blocked the GUI thread and made zooming feel broken. Metrics are
        # whole-image (not ROI-based) and only recomputed on file/inference events.

        self._build_shortcuts()
        self._build_menu()
        self._build_toolbar()
        self.set_split(self.split_count)

        self.restored_layout = restore_window_state(self, self.settings)
        if self.restored_layout:
            logger.info("Restored window/dock layout from settings")

    # ---------- menu / shortcuts / toolbar ----------
    #
    # Every user-facing action is built once as a QAction in _build_shortcuts() (with
    # its shortcut attached) and the *same* object is then reused in both the menu
    # and the toolbar, so the shortcut, menu item, and toolbar button can never drift
    # out of sync with each other or with the feature's actual on/off state.

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("파일(&F)")
        file_menu.addAction(self.action_open_pair)
        file_menu.addSeparator()
        for role in ROLES:
            file_menu.addAction(self.role_folder_actions[role])
        file_menu.addSeparator()
        file_menu.addAction(self.action_capture)
        file_menu.addAction(self.action_merge_save)

        view_menu = self.menuBar().addMenu("보기(&V)")
        for n in (1, 2, 3):
            view_menu.addAction(self.split_actions[n])
        view_menu.addAction(self.action_fit)
        view_menu.addSeparator()
        view_menu.addAction(self.action_curtain)
        view_menu.addAction(self.action_diffmap)
        view_menu.addAction(self.action_line)

        for name in ("분석(&A)", "창(&W)", "도움말(&H)"):
            self.menuBar().addMenu(name)

        matching_menu = self.menuBar().addMenu("정합(&M)")
        run_action = QAction("정합 실행", self)
        run_action.triggered.connect(self.run_matching)
        matching_menu.addAction(run_action)
        matching_menu.addAction(self.action_correction)

    def _build_toolbar(self) -> None:
        toolbar = self.addToolBar("도구")
        toolbar.setObjectName("MainToolBar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

        # ---- mode selector (first, most prominent) ----
        self.mode_actions: dict[str, QAction] = {}
        self.mode_action_group = QActionGroup(self)
        self.mode_action_group.setExclusive(True)
        for name, label, tooltip in MODES:
            action = QAction(label, self, checkable=True)
            action.setToolTip(tooltip)
            action.triggered.connect(functools.partial(self.set_mode, name))
            self.mode_action_group.addAction(action)
            toolbar.addAction(action)
            self.mode_actions[name] = action
        self.mode_actions[self.mode].setChecked(True)
        toolbar.addSeparator()

        # ---- always-visible: loading, split/fit, capture/merge, compare tools ----
        self.open_folder_button = QToolButton(self)
        self.open_folder_button.setObjectName("OpenFolderButton")
        self.open_folder_button.setText("폴더 열기 ▾")
        self.open_folder_button.setToolTip("HQ/LQ(/DN) 폴더를 불러옵니다")
        self.open_folder_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.open_folder_menu = QMenu(self.open_folder_button)
        self.open_folder_menu.addAction(self.action_open_pair)
        self.open_folder_menu.addSeparator()
        for role in ROLES:
            self.open_folder_menu.addAction(self.role_folder_actions[role])
        self.open_folder_button.setMenu(self.open_folder_menu)
        toolbar.addWidget(self.open_folder_button)
        toolbar.addSeparator()

        for n in (1, 2, 3):
            toolbar.addAction(self.split_actions[n])
        toolbar.addAction(self.action_fit)
        toolbar.addSeparator()

        toolbar.addAction(self.action_capture)
        toolbar.addAction(self.action_merge_save)
        toolbar.addSeparator()
        toolbar.addAction(self.action_curtain)
        toolbar.addAction(self.action_diffmap)
        toolbar.addAction(self.action_line)
        toolbar.addSeparator()

        # ---- mode-specific segment (only one visible at a time) ----
        self.mode_segment_actions: dict[str, list[QAction]] = {name: [] for name, _, _ in MODES}

        matching_widget = QWidget(toolbar)
        matching_layout = QHBoxLayout(matching_widget)
        matching_layout.setContentsMargins(0, 0, 0, 0)
        matching_layout.setSpacing(4)
        self.algo_combo = QComboBox(matching_widget)
        self.algo_combo.addItems(list(ALGORITHMS))
        self.algo_combo.setCurrentText(self.selected_algorithm)
        self.algo_combo.setToolTip("정합 알고리즘 선택")
        self.algo_combo.setMinimumHeight(TOOLBAR_SEGMENT_HEIGHT)
        self.algo_combo.currentTextChanged.connect(lambda name: setattr(self, "selected_algorithm", name))
        matching_layout.addWidget(self.algo_combo)
        matching_widget.setMinimumHeight(TOOLBAR_SEGMENT_HEIGHT)
        self.mode_segment_actions["matching"].append(toolbar.addWidget(matching_widget))
        run_action = QAction("정합 실행", self)
        run_action.setToolTip("선택한 알고리즘으로 HQ/LQ 전체 쌍을 정합합니다")
        run_action.triggered.connect(self.run_matching)
        toolbar.addAction(run_action)
        self.mode_segment_actions["matching"].append(run_action)
        toolbar.addAction(self.action_correction)
        self.mode_segment_actions["matching"].append(self.action_correction)

        self.action_open_model = QAction("모델 열기 (.pt/.onnx)", self)
        self.action_open_model.setToolTip("학습된 TorchScript(.pt) 또는 ONNX(.onnx) 가중치를 불러옵니다")
        self.action_open_model.triggered.connect(self.open_model_file)
        toolbar.addAction(self.action_open_model)
        self.mode_segment_actions["restoration"].append(self.action_open_model)
        self.action_infer_full = QAction("전체 이미지 추론", self)
        self.action_infer_full.setToolTip("불러온 LQ 전체 이미지에 모델을 실행해 DN에 표시합니다")
        self.action_infer_full.triggered.connect(lambda: self.run_inference(roi=None))
        toolbar.addAction(self.action_infer_full)
        self.mode_segment_actions["restoration"].append(self.action_infer_full)
        self.action_roi_infer = QAction("ROI 추론", self, checkable=True)
        self.action_roi_infer.setToolTip("드래그한 영역에만 모델을 실행합니다")
        self.action_roi_infer.triggered.connect(self.begin_roi_inference)
        toolbar.addAction(self.action_roi_infer)
        self.mode_segment_actions["restoration"].append(self.action_roi_infer)

        self._apply_mode_visibility()

        flicker_hint = QLabel("  T 홀드: A/B Flicker (DN ↔ HQ)  ", self)
        flicker_hint.setStyleSheet("color: palette(mid);")
        toolbar.addWidget(flicker_hint)

    def set_mode(self, name: str) -> None:
        if name not in self.mode_segment_actions:
            return
        self.mode = name
        self.mode_actions[name].setChecked(True)
        self._apply_mode_visibility()
        logger.info("Switched to {} mode", name)

    def _apply_mode_visibility(self) -> None:
        for mode_name, actions in self.mode_segment_actions.items():
            visible = mode_name == self.mode
            for action in actions:
                action.setVisible(visible)

    def _add_shortcut(self, key, slot, text: str = "", tooltip: str = "", checkable: bool = False) -> QAction:
        # ApplicationShortcut (rather than the default WindowShortcut) so these fire
        # regardless of which child widget currently has focus, as long as this is
        # the single active window of the app.
        action = QAction(text, self, checkable=checkable)
        action.setShortcut(key)
        action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        action.setToolTip(tooltip or text)
        action.triggered.connect(slot)
        self.addAction(action)
        return action

    def _build_shortcuts(self) -> None:
        self.action_open_pair = self._add_shortcut(
            QKeySequence.StandardKey.Open, self.open_folder_set,
            text="Pair 폴더 열기…",
            tooltip="하위에 HQ/LQ(/DN) 폴더가 있는 상위 폴더를 선택하면 각각 자동으로 불러옵니다 (Ctrl+O)",
        )

        self.role_folder_actions: dict[str, QAction] = {}
        for role in ROLES:
            action = QAction(f"{role} 폴더 열기…", self)
            action.setToolTip(f"{role} 패널에 쓸 폴더를 직접 선택 (하위폴더 구조와 무관하게 개별 지정)")
            action.triggered.connect(functools.partial(self.open_role_folder, role))
            self.role_folder_actions[role] = action

        self.split_actions: dict[int, QAction] = {}
        self.split_action_group = QActionGroup(self)
        self.split_action_group.setExclusive(True)
        for n in (1, 2, 3):
            action = self._add_shortcut(
                str(n), lambda checked=False, count=n: self.set_split(count),
                text=f"{n}분할", tooltip=f"{n}분할 보기로 전환 ({n})", checkable=True,
            )
            self.split_action_group.addAction(action)
            self.split_actions[n] = action
        self.action_fit = self._add_shortcut(
            "F", self.fit_to_view, text="화면 맞춤 (F)", tooltip="이미지를 패널 크기에 꽉 차게 표시 (F)"
        )

        # Left/Right double as file navigation (default) or sub-pixel nudge (while in
        # manual correction mode, spec: arrow-key correction after matching); Up/Down
        # only ever nudge, since there's no vertical analog for file navigation.
        self._add_shortcut(Qt.Key.Key_Left, lambda: self._nav_or_nudge(-1, 0))
        self._add_shortcut(Qt.Key.Key_Right, lambda: self._nav_or_nudge(1, 0))
        self._add_shortcut(Qt.Key.Key_Up, lambda: self._nav_or_nudge(0, -1))
        self._add_shortcut(Qt.Key.Key_Down, lambda: self._nav_or_nudge(0, 1))

        self.action_capture = self._add_shortcut(
            "C", self.begin_roi_capture, text="ROI 캡처 (C)", tooltip="드래그한 영역을 잘라 저장 (C)"
        )
        self.action_merge_save = self._add_shortcut(
            QKeySequence("Ctrl+Shift+S"), self.merge_save,
            text="병합 저장 (⌃⇧S)", tooltip="보이는 패널들을 가로로 합쳐 저장 (Ctrl+Shift+S)",
        )
        self.action_curtain = self._add_shortcut(
            "V", self.toggle_curtain, text="커튼 뷰 (V)",
            tooltip="DN 패널에서 HQ와 겹쳐보는 슬라이더 (V)", checkable=True,
        )
        self.action_line = self._add_shortcut(
            "L", self.begin_line_draw, text="Line Profile (L)", tooltip="선을 그어 세 패널의 밝기 프로필 비교 (L)"
        )
        self.action_diffmap = self._add_shortcut(
            "D", self.toggle_difference_map, text="Difference Map (D)",
            tooltip="DN과 HQ의 차이를 Inferno 컬러맵으로 표시 (D)", checkable=True,
        )
        self.action_correction = self._add_shortcut(
            "M", self.toggle_correction_mode, text="수동 보정 모드 (M)",
            tooltip="켜진 동안 방향키로 LQ를 sub-pixel 단위로 이동 (M)", checkable=True,
        )

    # ---------- split mode / zoom ----------

    def set_split(self, n: int) -> None:
        n = max(1, min(len(ROLES), n))
        self.split_count = n
        for i, role in enumerate(ROLES):
            self.panels[role].setVisible(i < n)
        self.split_actions[n].setChecked(True)

    def fit_to_view(self) -> None:
        """Scale the image to fill its panel (spec-adjacent: 'view at full panel
        size'), keeping aspect ratio; synced panels follow via the usual broadcast."""
        for role in ROLES:
            panel = self.panels[role]
            if panel.isVisible() and panel.image_array is not None:
                panel.view.fitInView(panel.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
                panel.view._broadcast()
                return

    def _update_zoom_label(self) -> None:
        scale = self.panels[METRICS_REFERENCE].view.transform().m11()
        self.zoom_label.setText(f"확대: {scale * 100:.0f}%")

    # ---------- cursor pixel-value readout ----------

    def _on_pointer_moved(self, role: str, scene_pos: QPointF) -> None:
        panel = self.panels[role]
        arr = panel.image_array
        if arr is None:
            self.cursor_label.setText("")
            return
        x, y = int(scene_pos.x()), int(scene_pos.y())
        h, w = arr.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            self.cursor_label.setText(f"{role} ({x}, {y}) = {arr[y, x]}")
            # np.histogram over a full 3000x3000 array is too slow to redo on every
            # single mouse-move tick (same class of bug as the old ROI-metrics-on-
            # viewChanged slowdown) — only recompute when the hovered image itself
            # changes, not on every pixel the cursor crosses within it.
            cache_key = (role, id(arr))
            if self._histogram_cache_key != cache_key:
                self._histogram_cache_key = cache_key
                self.histogram_dock.show_for(role, arr)
        else:
            self.cursor_label.setText("")

    def _on_pointer_left(self) -> None:
        self.cursor_label.setText("")

    # ---------- folder / file loading ----------

    def open_folder_set(self) -> None:
        """Pick one parent folder containing HQ/LQ/DN subfolders (auto-detected by name).
        For data that isn't already organized that way, use open_role_folder() per role instead."""
        parent_dir = QFileDialog.getExistingDirectory(self, "이미지 폴더 세트 선택 (하위에 HQ/LQ/DN 폴더)")
        if parent_dir:
            self.load_folder_set(Path(parent_dir))

    def open_role_folder(self, role: str) -> None:
        """Pick a folder for a single role directly — the fix for datasets where HQ and
        LQ live in unrelated locations rather than as HQ/LQ siblings under one parent."""
        directory = QFileDialog.getExistingDirectory(self, f"{role} 폴더 선택")
        if not directory:
            return
        self.sources[role] = Path(directory)
        logger.info("Set {} source -> {}", role, directory)
        self._refresh_file_list()

    def load_folder_set(self, parent_dir: Path) -> None:
        self.sources = {}
        for role in ROLES:
            candidate = parent_dir / role
            if candidate.is_dir():
                self.sources[role] = candidate
        if not self.sources and parent_dir.is_dir():
            self.sources["HQ"] = parent_dir  # flat folder fallback
            logger.warning(
                "{} has no HQ/LQ/DN subfolders; loaded it as HQ only. "
                "Use 파일 > LQ 폴더 열기… (or the LQ toolbar button) to add LQ separately.",
                parent_dir,
            )

        logger.info("Loaded folder set {}: sources={}", parent_dir, list(self.sources))
        self._refresh_file_list()

    def _refresh_file_list(self) -> None:
        # Only filenames present in *every* currently loaded source: e.g. with just
        # HQ/LQ loaded, files present in both; with HQ/LQ/DN, files present in all three.
        if not self.sources:
            self.file_dock.set_files([])
            return
        filename_sets = [set(p.name for p in d.glob("*.tif")) for d in self.sources.values()]
        common = set.intersection(*filename_sets)
        self.file_dock.set_files(sorted(common))

    def _on_file_selected(self, name: str) -> None:
        self.correction_mode = False  # switching images invalidates any in-progress nudge
        self.action_correction.setChecked(False)
        for role, panel in self.panels.items():
            src_dir = self.sources.get(role)
            if src_dir is None:
                continue
            path = src_dir / name
            if path.exists():
                panel.load_image(path, CANVAS_SIZE)
        self.line_profile_dock.plot.clear()  # previous line no longer corresponds to the new image
        self._update_metrics(log=True)

    # ---------- ROI capture / merge save (spec: 'C', 'Ctrl+Shift+S') ----------

    def begin_roi_capture(self) -> None:
        for panel in self.panels.values():
            if panel.isVisible():
                panel.begin_roi_capture()

    def _on_capture_saved(self, path: str) -> None:
        logger.info("Saved ROI capture to {}", path)
        # a completed drag on one panel shouldn't leave sibling panels armed
        for panel in self.panels.values():
            panel.view.set_capture_mode(False)

    def merge_save(self) -> None:
        crops = []
        for role, panel in self.panels.items():
            if not panel.isVisible() or panel.image_array is None:
                continue
            rect = panel.view.visible_scene_rect()
            x, y = int(rect.x()), int(rect.y())
            w, h = max(1, round(rect.width())), max(1, round(rect.height()))
            try:
                crops.append(crop_roi(panel.image_array, x, y, w, h))
            except ValueError:
                continue
        if not crops:
            return
        merged = merge_side_by_side(crops)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.capture_dir / f"merge_{timestamp}.tif"
        save_tif(merged, out_path)
        logger.info("Saved merged view to {}", out_path)

    # ---------- A/B flicker (hold 'T') ----------

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        if event.key() == Qt.Key.Key_T and not event.isAutoRepeat():
            self._start_flicker()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        if event.key() == Qt.Key.Key_T and not event.isAutoRepeat():
            self._stop_flicker()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _start_flicker(self) -> None:
        target, source = self.panels.get(FLICKER_TARGET), self.panels.get(FLICKER_SOURCE)
        if target is None or source is None or source._own_pixmap is None:
            return
        target.preview_pixmap(source._own_pixmap)

    def _stop_flicker(self) -> None:
        target = self.panels.get(FLICKER_TARGET)
        if target is not None:
            target.restore_own_pixmap()

    # ---------- curtain view ----------

    def toggle_curtain(self) -> None:
        target, source = self.panels.get(CURTAIN_TARGET), self.panels.get(CURTAIN_SOURCE)
        if target is None or source is None:
            self.action_curtain.setChecked(False)
            return
        if target.curtain_enabled:
            target.enable_curtain(False)
        else:
            if source._own_pixmap is not None:
                target.set_curtain_source(source._own_pixmap)
            target.enable_curtain(True)
        self.action_curtain.setChecked(target.curtain_enabled)

    # ---------- difference map (spec: 'D') ----------

    def toggle_difference_map(self) -> None:
        target, source = self.panels.get(DIFFMAP_TARGET), self.panels.get(DIFFMAP_SOURCE)
        if target is None or source is None:
            self.action_diffmap.setChecked(False)
            return
        if target.diff_map_active:
            target.hide_difference_map()
        elif target.image_array is not None and source.image_array is not None:
            target.show_difference_map(source.image_array)
        self.action_diffmap.setChecked(target.diff_map_active)

    # ---------- line profile (spec: 'L', draw a line -> overlaid 1D profiles) ----------

    def begin_line_draw(self) -> None:
        for panel in self.panels.values():
            if panel.isVisible():
                panel.view.set_line_draw_mode(True)

    def _on_line_drawn(self, source_role: str, start: QPointF, end: QPointF) -> None:
        # a completed drag on one panel shouldn't leave sibling panels armed
        for panel in self.panels.values():
            panel.view.set_line_draw_mode(False)

        series: dict[str, object] = {}
        for role, panel in self.panels.items():
            if panel.image_array is None:
                continue
            series[role] = sample_line(
                panel.image_array, start.x(), start.y(), end.x(), end.y(), n_samples=LINE_PROFILE_SAMPLES
            )
        length_px = math.hypot(end.x() - start.x(), end.y() - start.y())
        self.line_profile_dock.set_series(series, length_px=length_px)

    # ---------- image-quality metrics (spec: PSNR/SSIM/LPIPS in the status bar) ----------
    #
    # Computed over the *full* loaded image (not the visible/zoomed ROI) and only on
    # file-select/inference-done events — not on every pan/zoom tick. SSIM and LPIPS
    # together take on the order of a second on a full-size image; running that
    # synchronously in viewChanged used to block the GUI thread on every wheel event
    # and made zooming feel broken, so this always runs in a background MetricsWorker.

    def _update_metrics(self, log: bool = False) -> None:
        ref_panel = self.panels.get(METRICS_REFERENCE)
        target_panel = self.panels.get(METRICS_TARGET)
        if ref_panel is None or target_panel is None:
            return
        if ref_panel.image_array is None or target_panel.image_array is None:
            self.metrics_label.setText(METRICS_PLACEHOLDER)
            return
        if self.metrics_worker is not None and self.metrics_worker.isRunning():
            return  # a newer file-select/inference event will supersede this one

        self.metrics_label.setText(METRICS_COMPUTING_TEXT)
        # .copy(): the worker runs on a background thread and must not read arrays
        # the GUI thread could mutate concurrently (e.g. manual correction nudges).
        self.metrics_worker = MetricsWorker(ref_panel.image_array.copy(), target_panel.image_array.copy())
        self.metrics_worker.resultReady.connect(functools.partial(self._on_metrics_ready, log=log))
        self.metrics_worker.start()

    def _on_metrics_ready(self, result: dict, log: bool = False) -> None:
        from PyQt6 import sip

        if sip.isdeleted(self.metrics_label):
            # Window closed (or torn down in a test) while the background
            # MetricsWorker was still running; nothing left to update.
            return
        psnr, ssim, snr, lpips = result["psnr"], result["ssim"], result["snr"], result["lpips"]
        psnr_text = "inf" if psnr == float("inf") else f"{psnr:.2f} dB"
        snr_text = "inf" if snr == float("inf") else f"{snr:.2f} dB"
        lpips_text = f"{lpips:.3f}" if lpips is not None else "N/A"
        self.metrics_label.setText(f"PSNR: {psnr_text} · SSIM: {ssim:.3f} · SNR: {snr_text} · LPIPS: {lpips_text}")
        if log:
            logger.info(
                "Metrics ({} vs {}, full image): PSNR={}, SSIM={:.4f}, SNR={}, LPIPS={}",
                METRICS_REFERENCE, METRICS_TARGET, psnr_text, ssim, snr_text, lpips_text,
            )

    # ---------- matching pipeline ----------

    def run_matching(self) -> None:
        hq_dir, lq_dir = self.sources.get("HQ"), self.sources.get("LQ")
        if hq_dir is None or lq_dir is None:
            logger.warning("Matching needs both HQ and LQ source folders loaded first")
            return
        if self.matching_worker is not None and self.matching_worker.isRunning():
            logger.warning("A matching run is already in progress")
            return

        self.matching_worker = MatchingWorker(hq_dir, lq_dir, self.selected_algorithm, canvas_size=CANVAS_SIZE)
        self.matching_worker.pairMatched.connect(self._on_pair_matched)
        self.matching_worker.errorOccurred.connect(self._on_matching_error)
        self.matching_worker.finishedAll.connect(self._on_matching_finished)
        logger.info("Starting matching run: algorithm={}, {} -> {}", self.selected_algorithm, hq_dir, lq_dir)
        self.matching_worker.start()

    def _on_pair_matched(self, name: str, dx: float, dy: float) -> None:
        logger.info("Matched {}: offset=({:.2f}, {:.2f})", name, dx, dy)

    def _on_matching_error(self, name: str, message: str) -> None:
        logger.error("Matching failed for {}: {}", name, message)

    def _on_matching_finished(self, out_dir: str) -> None:
        logger.info("Matching complete -> {}", out_dir)
        self.sources[MATCHING_OUTPUT_ROLE] = Path(out_dir)
        self._refresh_file_list()

    # ---------- manual sub-pixel correction (spec: arrow keys after matching) ----------

    def toggle_correction_mode(self) -> None:
        self.correction_mode = not self.correction_mode
        self.action_correction.setChecked(self.correction_mode)
        if self.correction_mode:
            panel = self.panels.get(CORRECTION_TARGET)
            self._correction_base = panel.image_array.copy() if panel and panel.image_array is not None else None
            self.correction_offset = (0.0, 0.0)
            logger.info("Manual correction mode ON (target={})", CORRECTION_TARGET)
        else:
            logger.info("Manual correction mode OFF, final offset={}", self.correction_offset)

    def _nav_or_nudge(self, dx_dir: int, dy_dir: int) -> None:
        if not self.correction_mode:
            if dx_dir:
                self.file_dock.select_relative(dx_dir)
            return
        self._nudge(dx_dir * CORRECTION_STEP, dy_dir * CORRECTION_STEP)

    def _nudge(self, dx: float, dy: float) -> None:
        panel = self.panels.get(CORRECTION_TARGET)
        if panel is None or self._correction_base is None:
            return
        ox, oy = self.correction_offset
        self.correction_offset = (ox + dx, oy + dy)
        shifted = apply_shift(self._correction_base, *self.correction_offset)
        panel.refresh_from_array(shifted)

    # ---------- image restoration (Restoration mode: load a model, infer LQ->DN) ----------

    def open_model_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "모델 파일 선택", "", "Model files (*.pt *.onnx)"
        )
        if not path:
            return
        self.inference_model_path = Path(path)
        logger.info("Selected inference model: {}", self.inference_model_path)

    def run_inference(self, roi: tuple[int, int, int, int] | None = None) -> None:
        if self.inference_model_path is None:
            logger.warning("Restoration: 모델을 먼저 열어주세요 (모델 열기 (.pt/.onnx))")
            return
        source_panel = self.panels.get(INFERENCE_SOURCE_ROLE)
        if source_panel is None or source_panel.image_array is None:
            logger.warning("Restoration: {} 이미지가 로드되지 않았습니다", INFERENCE_SOURCE_ROLE)
            return
        if self.inference_worker is not None and self.inference_worker.isRunning():
            logger.warning("An inference run is already in progress")
            return

        # .copy(): the worker runs on a background thread and must not read an
        # array the GUI thread could mutate concurrently (e.g. via manual correction).
        input_array = source_panel.image_array.copy()
        self.inference_worker = InferenceWorker(self.inference_model_path, input_array, roi)
        self.inference_worker.resultReady.connect(self._on_inference_result)
        self.inference_worker.errorOccurred.connect(self._on_inference_error)
        logger.info("Starting inference: model={}, roi={}", self.inference_model_path, roi)
        self.inference_worker.start()

    def _on_inference_result(self, result) -> None:
        self.panels[INFERENCE_TARGET_ROLE].refresh_from_array(result)
        self._update_metrics(log=True)
        logger.info("Inference result applied to {} panel", INFERENCE_TARGET_ROLE)

    def _on_inference_error(self, message: str) -> None:
        logger.error("Inference failed: {}", message)

    def begin_roi_inference(self) -> None:
        panel = self.panels.get(ROI_INFERENCE_PANEL)
        if panel is None or not panel.isVisible():
            logger.warning(
                "Restoration: {} 패널이 보이지 않습니다 — 분할 모드를 바꿔 표시해주세요", ROI_INFERENCE_PANEL
            )
            self.action_roi_infer.setChecked(False)
            return
        panel.view.set_capture_mode(self.action_roi_infer.isChecked(), purpose="inference")

    def _on_inference_roi_captured(self, rect: QRectF, purpose: str) -> None:
        if purpose != "inference":
            return  # not ours (e.g. plain ROI capture armed this same drag)
        self.action_roi_infer.setChecked(False)  # single-shot, like ROI capture
        x, y = int(rect.x()), int(rect.y())
        w, h = max(1, round(rect.width())), max(1, round(rect.height()))
        self.run_inference(roi=(x, y, w, h))

    # ---------- lifecycle ----------

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        # Give background workers a chance to finish before their target widgets are
        # torn down; _on_metrics_ready() also guards against this directly (belt and
        # braces — a worker started just before close() can still race past this).
        for worker in (self.matching_worker, self.inference_worker, self.metrics_worker):
            if worker is not None and worker.isRunning():
                worker.wait(3000)
        save_window_state(self, self.settings)
        super().closeEvent(event)
