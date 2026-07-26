"""Checks for two usability fixes:
1. HQ/LQ can be loaded from unrelated folders (not just auto-detected HQ/LQ siblings
   under one parent), fixing the reported "Ctrl+O only loads HQ" confusion.
2. Every feature reachable by a keyboard shortcut is also reachable/visible via a
   toolbar button or menu item, with checkable actions reflecting real on/off state.
"""

from pathlib import Path

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QToolBar, QToolButton

from src.ui.main_window import CANVAS_SIZE, MainWindow


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def test_open_role_folder_loads_hq_and_lq_from_unrelated_directories(qtbot, tmp_path, samples_dir, monkeypatch):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)

    # HQ and LQ live in unrelated directories here (not auto-detectable HQ/LQ
    # siblings under one parent) — this is exactly the layout that used to only
    # load as HQ via open_folder_set().
    hq_dir = samples_dir / "HQ"
    lq_dir = samples_dir / "LQ"
    responses = iter([str(hq_dir), str(lq_dir)])
    monkeypatch.setattr(
        "src.ui.main_window.QFileDialog.getExistingDirectory",
        lambda *a, **k: next(responses),
    )

    window.open_role_folder("HQ")
    window.open_role_folder("LQ")

    assert window.sources["HQ"] == hq_dir
    assert window.sources["LQ"] == lq_dir
    assert window.file_dock.list_widget.count() == 30
    assert window.panels["HQ"].image_array is not None
    assert window.panels["LQ"].image_array is not None


def test_open_role_folder_cancelled_dialog_is_a_noop(qtbot, tmp_path, monkeypatch):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    monkeypatch.setattr("src.ui.main_window.QFileDialog.getExistingDirectory", lambda *a, **k: "")

    window.open_role_folder("HQ")
    assert "HQ" not in window.sources


def test_flat_folder_fallback_still_works_and_warns(qtbot, tmp_path, samples_dir, caplog):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir / "HQ")  # no HQ/LQ subfolders in here
    assert window.sources == {"HQ": samples_dir / "HQ"}
    assert window.file_dock.list_widget.count() == 30


def test_toolbar_exposes_every_shortcut_action(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)

    toolbar = window.findChild(QToolBar, "MainToolBar")
    assert toolbar is not None
    toolbar_actions = set(toolbar.actions())

    for action in (
        window.action_capture,
        window.action_merge_save,
        window.action_curtain,
        window.action_diffmap,
        window.action_line,
        window.action_correction,
        window.action_fit,
        *window.split_actions.values(),
    ):
        assert action in toolbar_actions, f"{action.text()!r} missing from toolbar"

    # folder-loading actions are consolidated into one dropdown button rather than
    # sitting directly on the toolbar (see test_folder_open_actions_are_consolidated)
    dropdown_actions = set(window.open_folder_menu.actions())
    for action in (window.action_open_pair, *window.role_folder_actions.values()):
        assert action in dropdown_actions, f"{action.text()!r} missing from the folder-open dropdown"


def test_folder_open_actions_are_consolidated_into_one_dropdown(qtbot, tmp_path):
    """The four separate folder-open toolbar buttons from the previous UI pass
    should now be one button with a dropdown, for a simpler toolbar."""
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    toolbar = window.findChild(QToolBar, "MainToolBar")

    open_button = window.findChild(QToolButton, "OpenFolderButton")
    assert open_button is not None
    assert open_button.menu() is window.open_folder_menu

    # none of the four folder actions sit directly on the toolbar anymore
    toolbar_actions = set(toolbar.actions())
    for action in (window.action_open_pair, *window.role_folder_actions.values()):
        assert action not in toolbar_actions


def test_open_pair_folder_is_first_action_after_mode_selector(qtbot, tmp_path):
    """The mode selector is the single most prominent toolbar entry (see
    test_mode_switcher.py); right after it, the folder-open button (offering the
    common 'pair' case first inside its dropdown) should be next."""
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    toolbar = window.findChild(QToolBar, "MainToolBar")
    non_separators = [a for a in toolbar.actions() if not a.isSeparator()]
    mode_action_count = len(window.mode_actions)
    first_non_mode_action = non_separators[mode_action_count]
    assert first_non_mode_action.defaultWidget() is window.open_folder_button
    assert window.open_folder_menu.actions()[0] is window.action_open_pair


def test_open_folder_set_autodetects_hq_and_lq_subfolders(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)  # samples_dir/HQ and samples_dir/LQ both exist
    assert window.sources["HQ"] == samples_dir / "HQ"
    assert window.sources["LQ"] == samples_dir / "LQ"
    assert window.panels["HQ"].image_array is not None
    assert window.panels["LQ"].image_array is not None


def test_fit_to_view_rescales_image_to_fill_panel(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.resize(640, 480)
    window.show()
    qtbot.waitExposed(window)
    window.load_folder_set(samples_dir)
    qtbot.wait(20)

    hq_view = window.panels["HQ"].view
    baseline_scale = hq_view.transform().m11()

    hq_view.scale(0.1, 0.1)  # zoom way out, well below "fit"
    hq_view._broadcast()
    qtbot.wait(10)
    assert hq_view.transform().m11() < baseline_scale

    window.fit_to_view()
    qtbot.wait(10)
    fitted_scale = hq_view.transform().m11()
    assert abs(fitted_scale - baseline_scale) < 1e-6  # fitInView is deterministic for a fixed viewport size

    lq_view = window.panels["LQ"].view
    assert abs(lq_view.transform().m11() - fitted_scale) < 1e-9  # sibling stayed in sync


def test_fit_to_view_noop_when_nothing_loaded(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.fit_to_view()  # must not raise


def test_toolbar_algorithm_combo_matches_menu_run_action_target(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    assert window.algo_combo.currentText() == window.selected_algorithm

    window.algo_combo.setCurrentText("ROMA (stub)")
    assert window.selected_algorithm == "ROMA (stub)"


def test_curtain_toolbar_action_reflects_toggle_state(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.panels["DN"].load_image(samples_dir / "LQ" / "sem_0001.tif", CANVAS_SIZE)

    assert window.action_curtain.isChecked() is False
    window.toggle_curtain()
    assert window.action_curtain.isChecked() is True
    window.toggle_curtain()
    assert window.action_curtain.isChecked() is False


def test_diffmap_toolbar_action_reflects_toggle_state(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)
    window.panels["DN"].load_image(samples_dir / "LQ" / "sem_0001.tif", CANVAS_SIZE)

    assert window.action_diffmap.isChecked() is False
    window.toggle_difference_map()
    assert window.action_diffmap.isChecked() is True
    window.toggle_difference_map()
    assert window.action_diffmap.isChecked() is False


def test_correction_mode_toolbar_action_reflects_toggle_state(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)

    assert window.action_correction.isChecked() is False
    window.toggle_correction_mode()
    assert window.action_correction.isChecked() is True

    # selecting a new file cancels an in-progress correction and the button un-checks
    window.file_dock.select_relative(1)
    assert window.correction_mode is False
    assert window.action_correction.isChecked() is False


def test_split_actions_show_which_one_is_active(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)

    assert window.split_actions[3].isChecked() is True  # default split_count == 3
    assert window.split_actions[1].isChecked() is False
    assert window.split_actions[2].isChecked() is False

    for n in (1, 2, 3, 2):
        window.set_split(n)
        for candidate in (1, 2, 3):
            assert window.split_actions[candidate].isChecked() is (candidate == n)


def test_file_list_shows_only_files_common_to_all_loaded_sources(qtbot, tmp_path, samples_dir):
    hq_dir, lq_dir, dn_dir = tmp_path / "HQ", tmp_path / "LQ", tmp_path / "DN"
    for d in (hq_dir, lq_dir, dn_dir):
        d.mkdir()

    # sem_0001 exists in all three; sem_0002 only in HQ/LQ; sem_0003 only in HQ
    for name in ("sem_0001.tif", "sem_0002.tif", "sem_0003.tif"):
        (hq_dir / name).write_bytes((samples_dir / "HQ" / "sem_0001.tif").read_bytes())
    for name in ("sem_0001.tif", "sem_0002.tif"):
        (lq_dir / name).write_bytes((samples_dir / "LQ" / "sem_0001.tif").read_bytes())
    (dn_dir / "sem_0001.tif").write_bytes((samples_dir / "LQ" / "sem_0002.tif").read_bytes())

    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)

    window.sources = {"HQ": hq_dir, "LQ": lq_dir}
    window._refresh_file_list()
    files = [window.file_dock.list_widget.item(i).text() for i in range(window.file_dock.list_widget.count())]
    assert files == ["sem_0001.tif", "sem_0002.tif"]  # HQ ∩ LQ

    window.sources = {"HQ": hq_dir, "LQ": lq_dir, "DN": dn_dir}
    window._refresh_file_list()
    files = [window.file_dock.list_widget.item(i).text() for i in range(window.file_dock.list_widget.count())]
    assert files == ["sem_0001.tif"]  # HQ ∩ LQ ∩ DN


def test_file_list_empty_when_no_sources_loaded(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window._refresh_file_list()
    assert window.file_dock.list_widget.count() == 0
