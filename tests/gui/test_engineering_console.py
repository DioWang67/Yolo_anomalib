"""The engineering console: side navigation, page layout, compact sources."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

from app.gui.inspection_version_workspace import short_source_name  # noqa: E402
from app.gui.main_window import DetectionSystemGUI  # noqa: E402


@pytest.fixture
def gui(qtbot, monkeypatch):
    window = DetectionSystemGUI()
    qtbot.addWidget(window)
    monkeypatch.setattr(window.control_panel, "_verify_pin", lambda: True)
    window.control_panel.engineering_toggle_btn.click()
    yield window
    window.close()


def test_side_navigation_replaces_the_tab_strip(gui) -> None:
    page = gui.engineering_settings_page
    tabs = gui.control_panel.engineering_tabs

    assert tabs.tabBar().isHidden()
    assert [button.text() for button in page.nav_buttons] == [tabs.tabText(i) for i in range(tabs.count())]
    assert [button.text() for button in page.nav_buttons] == [
        "版本與上線", "模型補訓", "新模型", "設備與系統", "一般與安全"
    ]

    page.nav_buttons[3].click()

    assert tabs.currentWidget() is gui.control_panel.equipment_workspace
    assert [button.isChecked() for button in page.nav_buttons] == [False, False, False, True, False]


def test_programmatic_page_changes_move_the_highlight(gui) -> None:
    gui.control_panel.engineering_tabs.setCurrentIndex(4)

    assert gui.engineering_settings_page.nav_buttons[4].isChecked()


def test_navigation_follows_the_language(gui) -> None:
    gui.apply_language("en")

    assert gui.engineering_settings_page.nav_buttons[2].text() == "New Model"
    assert gui.engineering_settings_page.nav_buttons[4].text() == "General & Security"


def test_calibration_preview_lives_in_the_calibration_it_serves(gui) -> None:
    panel = gui.control_panel
    preview = gui.engineering_settings_page.preview_card

    assert panel.calib_group.isAncestorOf(preview)


def test_rarely_changed_settings_have_their_own_page(gui) -> None:
    panel = gui.control_panel

    assert panel.system_workspace.isAncestorOf(panel.general_group)
    assert panel.system_workspace.isAncestorOf(panel.sec_group)
    assert not panel.equipment_workspace.isAncestorOf(panel.sec_group)
    # The header's 返回檢測並鎖定 already locks; a second red bar is gone.
    assert panel._lock_btn.isHidden()


def test_action_buttons_are_not_stretched_across_the_page(gui, qtbot) -> None:
    panel = gui.control_panel
    panel.engineering_tabs.setCurrentWidget(panel.equipment_workspace)
    gui.resize(1920, 1080)
    gui.show()
    qtbot.waitExposed(gui)

    assert panel.reconnect_camera_btn.width() < panel.camera_group.width() / 2
    assert panel._calib_empty_btn.width() < panel.calib_group.width() / 2


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (r"D:\station\models\Cable1\A\yolo\versions\Cable1_A_v1.0.6.onnx", "Cable1_A_v1.0.6.onnx"),
        (r"D:\station\.color_revisions\edd13955f263\3926114e-8425\config.json", "3926114e…/config.json"),
        (r"D:\station\.color_profiles\e6b7116434c98514\manifest.json", "e6b71164…/manifest.json"),
        ("", ""),
    ),
)
def test_component_sources_are_shortened_for_the_table(source: str, expected: str) -> None:
    assert short_source_name(Path(source) if source else source) == expected
