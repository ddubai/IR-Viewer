"""Phase 3 acceptance checks: 3-mode toolbar restructure and the Image Restoration
workflow (model load + full-image/ROI inference) wired into MainWindow."""

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPointF, QRect, QSettings

from src.ui.main_window import MainWindow

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


# ---------- mode switching ----------


ALL_MODES = ("pair", "ir", "measure", "matching", "sr_dn_inference", "analysis")


def test_default_mode_is_matching(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    assert window.mode == "matching"
    for name in ALL_MODES:
        assert window.mode_actions[name].isChecked() is (name == "matching")


def test_mode_buttons_are_ordered_pair_ir_measure_matching_sr_dn_inference_analysis(qtbot, tmp_path):
    from PyQt6.QtWidgets import QToolBar

    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    toolbar = window.findChild(QToolBar, "MainToolBar")
    mode_actions_in_toolbar_order = [a for a in toolbar.actions() if a in window.mode_actions.values()]
    assert [a.text() for a in mode_actions_in_toolbar_order] == [
        "Pair", "IR", "Measure", "Matching", "SR/DN Inference", "Analysis",
    ]


def test_mode_actions_are_mutually_exclusive(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    for name in ALL_MODES:
        window.set_mode(name)
        for candidate in window.mode_actions:
            assert window.mode_actions[candidate].isChecked() is (candidate == name)


def test_switching_mode_shows_only_that_modes_segment(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)

    window.set_mode("matching")
    assert all(a.isVisible() for a in window.mode_segment_actions["matching"])
    assert all(not a.isVisible() for a in window.mode_segment_actions["sr_dn_inference"])

    window.set_mode("sr_dn_inference")
    assert all(not a.isVisible() for a in window.mode_segment_actions["matching"])
    assert all(a.isVisible() for a in window.mode_segment_actions["sr_dn_inference"])

    window.set_mode("pair")
    assert window.mode_segment_actions["pair"] == []  # nothing extra for Pair mode
    assert window.mode_segment_actions["ir"] == []  # nothing extra for IR mode either
    assert all(not a.isVisible() for a in window.mode_segment_actions["matching"])
    assert all(not a.isVisible() for a in window.mode_segment_actions["sr_dn_inference"])

    window.set_mode("measure")
    assert all(a.isVisible() for a in window.mode_segment_actions["measure"])

    window.set_mode("analysis")
    assert all(a.isVisible() for a in window.mode_segment_actions["analysis"])
    assert all(not a.isVisible() for a in window.mode_segment_actions["measure"])


def test_always_visible_actions_stay_visible_across_modes(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    always_visible = [
        window.action_capture, window.action_merge_save,
        window.action_curtain, window.action_diffmap, window.action_line,
        window.action_fit, *window.split_actions.values(),
    ]
    for name in ALL_MODES:
        window.set_mode(name)
        for action in always_visible:
            assert action.isVisible() is True


def test_pair_ir_measure_modes_apply_their_default_split(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)

    window.set_mode("pair")
    assert window.split_count == 2
    window.set_mode("ir")
    assert window.split_count == 3
    window.set_split(1)
    window.set_mode("measure")
    assert window.split_count == 3

    # Matching/SR-DN Inference/Analysis don't force a split; last split stays.
    window.set_split(1)
    window.set_mode("matching")
    assert window.split_count == 1
    window.set_mode("sr_dn_inference")
    assert window.split_count == 1
    window.set_mode("analysis")
    assert window.split_count == 1


def test_set_mode_ignores_unknown_name(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.set_mode("not-a-real-mode")
    assert window.mode == "matching"


# ---------- Restoration: model loading + inference ----------


def test_open_model_file_stores_path_without_loading(qtbot, tmp_path, dummy_models_dir, monkeypatch):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    model_path = dummy_models_dir / "dummy_model.pt"
    monkeypatch.setattr(
        "src.ui.main_window.QFileDialog.getOpenFileName", lambda *a, **k: (str(model_path), "")
    )
    window.open_model_file()
    assert window.inference_model_path == model_path


def test_open_model_file_cancelled_dialog_is_a_noop(qtbot, tmp_path, monkeypatch):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    monkeypatch.setattr("src.ui.main_window.QFileDialog.getOpenFileName", lambda *a, **k: ("", ""))
    window.open_model_file()
    assert window.inference_model_path is None


def test_run_inference_without_model_is_a_noop(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.run_inference()  # no model loaded
    assert window.panels["DN"].image_array is None


def test_run_inference_full_image_updates_dn_panel(qtbot, tmp_path, samples_dir, dummy_models_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.inference_model_path = dummy_models_dir / "dummy_model.pt"

    window.run_inference()
    qtbot.waitUntil(lambda: window.panels["DN"].image_array is not None, timeout=10000)

    lq = window.panels["LQ"].image_array
    dn = window.panels["DN"].image_array
    assert dn.shape == lq.shape
    assert dn.dtype == lq.dtype


def test_run_inference_roi_updates_only_that_region(qtbot, tmp_path, samples_dir, dummy_models_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.inference_model_path = dummy_models_dir / "dummy_model.pt"
    lq_before = window.panels["LQ"].image_array.copy()

    window.run_inference(roi=(200, 300, 150, 100))
    qtbot.waitUntil(lambda: window.panels["DN"].image_array is not None, timeout=10000)

    dn = window.panels["DN"].image_array
    mask = np.ones(dn.shape, dtype=bool)
    mask[300:400, 200:350] = False
    np.testing.assert_array_equal(dn[mask], lq_before[mask])


def test_begin_roi_inference_arms_lq_view_and_does_not_leak_into_capture(
    qtbot, tmp_path, samples_dir, dummy_models_dir
):
    """Regression test for the cross-panel/cross-purpose leak the Plan-agent review
    flagged: arming ROI-inference must not also trigger the LQ panel's own
    ROI-capture-save handler when the drag completes."""
    window = MainWindow(settings=make_settings(tmp_path))
    window.capture_dir = tmp_path / "captures"
    for panel in window.panels.values():
        panel.capture_dir = window.capture_dir
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    window.inference_model_path = dummy_models_dir / "dummy_model.pt"

    window.action_roi_infer.setChecked(True)
    window.begin_roi_inference()
    lq_view = window.panels["LQ"].view
    assert lq_view._capture_mode is True
    assert lq_view._capture_purpose == "inference"

    lq_view._on_rubber_band_changed(QRect(0, 0, 10, 10), QPointF(100, 100), QPointF(250, 220))
    lq_view._on_rubber_band_changed(QRect(), QPointF(100, 100), QPointF(250, 220))

    qtbot.waitUntil(lambda: window.panels["DN"].image_array is not None, timeout=10000)
    assert window.action_roi_infer.isChecked() is False  # single-shot, auto-disarmed
    assert list(window.capture_dir.glob("LQ_*.tif")) == []  # no stray capture-save fired


def test_roi_capture_still_works_normally_after_inference_wiring(qtbot, tmp_path, samples_dir):
    """Sanity check that adding the inference purpose-tag didn't break plain 'C' capture."""
    window = MainWindow(settings=make_settings(tmp_path))
    window.capture_dir = tmp_path / "captures"
    for panel in window.panels.values():
        panel.capture_dir = window.capture_dir
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)

    window.begin_roi_capture()
    lq_view = window.panels["LQ"].view
    lq_view._on_rubber_band_changed(QRect(0, 0, 5, 5), QPointF(50, 50), QPointF(200, 180))
    lq_view._on_rubber_band_changed(QRect(), QPointF(50, 50), QPointF(200, 180))
    assert len(list(window.capture_dir.glob("LQ_*.tif"))) == 1
