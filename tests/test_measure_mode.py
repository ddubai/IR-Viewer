"""Measure mode: HQ/{SR·DN} toggle between the normal image and its
{role}/result/{same filename} counterpart."""

from pathlib import Path

import shutil

from PyQt6.QtCore import QSettings

from src.ui.main_window import MainWindow

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def make_settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _make_hq_result_variant(samples_dir: Path, tmp_path: Path, filename: str = "sem_0001.tif") -> Path:
    """Copies samples/HQ into a scratch dir and adds a result/ subfolder with a
    byte-different copy of one file (borrowed from LQ, so it's guaranteed distinct)."""
    hq_dir = tmp_path / "HQ"
    shutil.copytree(samples_dir / "HQ", hq_dir)
    result_dir = hq_dir / "result"
    result_dir.mkdir()
    shutil.copy(samples_dir / "LQ" / filename, result_dir / filename)
    lq_dir = tmp_path / "LQ"
    shutil.copytree(samples_dir / "LQ", lq_dir)
    return tmp_path


def test_toggle_result_view_switches_to_result_folder_image(qtbot, tmp_path, samples_dir):
    root = _make_hq_result_variant(samples_dir, tmp_path / "data")
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(root)
    window._on_file_selected("sem_0001.tif")

    normal_array = window.panels["HQ"].image_array.copy()

    window.toggle_result_view("HQ")
    assert window.result_view_active["HQ"] is True
    assert window.action_toggle_hq_result.isChecked() is True
    result_array = window.panels["HQ"].image_array
    assert result_array.shape == normal_array.shape
    assert (result_array != normal_array).any()  # actually swapped to the result variant

    window.toggle_result_view("HQ")
    assert window.result_view_active["HQ"] is False
    assert window.action_toggle_hq_result.isChecked() is False
    assert (window.panels["HQ"].image_array == normal_array).all()  # reverted to the normal image


def test_toggle_result_view_reverts_and_warns_when_result_file_missing(qtbot, tmp_path, samples_dir):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(samples_dir)  # no result/ subfolder anywhere
    window._on_file_selected("sem_0001.tif")
    normal_array = window.panels["HQ"].image_array.copy()

    window.toggle_result_view("HQ")

    assert window.result_view_active["HQ"] is False  # reverted, nothing to show
    assert window.action_toggle_hq_result.isChecked() is False
    assert (window.panels["HQ"].image_array == normal_array).all()  # image unchanged


def test_result_toggle_actions_have_r_and_shift_r_shortcuts(qtbot, tmp_path):
    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    assert window.action_toggle_hq_result.shortcut().toString() == "R"
    assert window.action_toggle_dn_result.shortcut().toString() == "Shift+R"


def test_toggle_result_view_ignores_lq_role():
    # LQ was deliberately excluded from RESULT_TOGGLE_ROLES per spec (only HQ/SR·DN toggle)
    from src.ui.main_window import RESULT_TOGGLE_ROLES

    assert "LQ" not in RESULT_TOGGLE_ROLES
    assert set(RESULT_TOGGLE_ROLES) == {"HQ", "DN"}


def test_toggle_result_view_persists_across_file_navigation(qtbot, tmp_path, samples_dir):
    """Once toggled on, selecting a *different* file should keep trying the result
    variant for that new file too (falling back to normal if that one has none)."""
    root = tmp_path / "data"
    hq_dir = root / "HQ"
    shutil.copytree(samples_dir / "HQ", hq_dir)
    (hq_dir / "result").mkdir()
    shutil.copy(samples_dir / "LQ" / "sem_0001.tif", hq_dir / "result" / "sem_0001.tif")
    shutil.copy(samples_dir / "LQ" / "sem_0002.tif", hq_dir / "result" / "sem_0002.tif")
    shutil.copytree(samples_dir / "LQ", root / "LQ")

    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(root)
    window._on_file_selected("sem_0001.tif")
    window.toggle_result_view("HQ")
    first_result_array = window.panels["HQ"].image_array.copy()

    window._on_file_selected("sem_0002.tif")
    assert window.result_view_active["HQ"] is True  # toggle stays on across navigation
    import tifffile

    expected = tifffile.imread(hq_dir / "result" / "sem_0002.tif")
    assert (window.panels["HQ"].image_array == expected).all()
    assert first_result_array.shape == window.panels["HQ"].image_array.shape


def test_save_processed_as_result_then_measure_toggle_shows_it(qtbot, tmp_path, samples_dir):
    """The Analysis-mode 'Otsu/blur -> 결과로 저장' flow should feed directly into
    Measure mode's result toggle (same {role}/result/{filename} path)."""
    root = tmp_path / "data"
    shutil.copytree(samples_dir / "HQ", root / "HQ")
    shutil.copytree(samples_dir / "LQ", root / "LQ")

    window = MainWindow(settings=make_settings(tmp_path))
    qtbot.addWidget(window)
    window.load_folder_set(root)
    window._on_file_selected("sem_0001.tif")

    window._on_panel_activated("HQ")
    window.toggle_otsu()
    assert window.panels["HQ"].processed_active == "otsu"

    window.save_processed_as_result()
    saved_path = root / "HQ" / "result" / "sem_0001.tif"
    assert saved_path.exists()

    window.toggle_otsu()  # turn preview back off before toggling Measure's result view
    window.toggle_result_view("HQ")
    assert window.result_view_active["HQ"] is True
