"""The redesigned station screen: top bar, verdict column, and their wiring."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

from PyQt5.QtCore import QSize, Qt  # noqa: E402
from PyQt5.QtTest import QSignalSpy  # noqa: E402
from PyQt5.QtWidgets import QLabel, QPushButton, QWidget  # noqa: E402

from app.gui import theme  # noqa: E402
from app.gui.main_window import DetectionSystemGUI  # noqa: E402
from app.gui.panels.top_bar import StationTopBar, scope_display_text  # noqa: E402
from app.gui.verdict_presentation import VerdictRow  # noqa: E402
from app.gui.widgets import (  # noqa: E402
    BigStatusLabel,
    CurrentPageStack,
    ToggleSwitch,
    VerdictDetailList,
)
from core.types import DetectionResult  # noqa: E402

# -- top bar ---------------------------------------------------------------------


@pytest.fixture
def top_bar(qtbot) -> StationTopBar:
    bar = StationTopBar()
    qtbot.addWidget(bar)
    bar.set_language("zh")
    return bar


def test_scope_selector_mirrors_without_emitting_and_emits_on_operator_choice(top_bar, qtbot) -> None:
    spy = QSignalSpy(top_bar.scope_selected)
    top_bar.set_scopes([("Cable1", "A"), ("LED", "B")])

    top_bar.set_current_scope("LED", "B")

    assert top_bar.current_scope() == ("LED", "B")
    assert top_bar.scope_combo.currentText() == scope_display_text("LED", "B")
    assert len(spy) == 0

    top_bar.scope_combo.activated.emit(0)

    assert len(spy) == 1
    assert list(spy[0]) == ["Cable1", "A", ""]


def test_scope_list_refresh_keeps_the_current_choice(top_bar) -> None:
    top_bar.set_scopes([("Cable1", "A"), ("LED", "B")])
    top_bar.set_current_scope("LED", "B")

    top_bar.set_scopes([("PCBA1", "A"), ("LED", "B"), ("Cable1", "A")])

    assert top_bar.current_scope() == ("LED", "B")


MULTI_TYPE_SCOPES = [
    ("Cable1", "A", "yolo"),
    ("PCBA1", "B", "yolo"),
    ("PCBA1", "B", "anomalib"),
    ("PCBA1", "B", "fusion"),
]


def _entries(combo) -> list[str]:
    return [combo.itemText(i) for i in range(combo.count())]


def test_the_product_selector_lists_each_product_once_whatever_its_model_types(top_bar) -> None:
    # 2.1.0 listed PCBA1 · B · YOLO / · Anomalib / · 混合 as three products, so
    # every model type a product gained lengthened the product list.
    top_bar.set_scopes(MULTI_TYPE_SCOPES)

    assert _entries(top_bar.scope_combo) == ["Cable1 · A", "PCBA1 · B"]


def test_the_model_selector_lists_the_chosen_products_types_yolo_first(top_bar) -> None:
    # The models folder lists anomalib before yolo (alphabetical).
    top_bar.set_scopes(
        [("PCBA1", "B", "anomalib"), ("PCBA1", "B", "yolo"), ("PCBA1", "B", "fusion"), ("Cable1", "A", "yolo")]
    )

    top_bar.set_current_scope("PCBA1", "B")

    assert _entries(top_bar.type_combo) == ["YOLO", "Anomalib", "混合"]
    assert top_bar.type_combo.isEnabled()
    assert top_bar.model_caption.text() == "模型"


def test_a_single_model_type_is_shown_but_offers_no_choice(top_bar) -> None:
    top_bar.set_scopes(MULTI_TYPE_SCOPES)

    top_bar.set_current_scope("Cable1", "A", "yolo")

    assert _entries(top_bar.type_combo) == ["YOLO"]
    assert not top_bar.type_combo.isHidden()
    assert not top_bar.type_combo.isEnabled()


def test_choosing_a_model_type_emits_the_product_area_and_that_type(top_bar) -> None:
    spy = QSignalSpy(top_bar.scope_selected)
    top_bar.set_scopes(MULTI_TYPE_SCOPES)
    top_bar.set_current_scope("PCBA1", "B", "yolo")

    top_bar.type_combo.activated.emit(1)

    assert list(spy[0]) == ["PCBA1", "B", "anomalib"]


def test_choosing_a_product_starts_it_on_its_first_model_type(top_bar) -> None:
    # Not the type the previous product ran: YOLO is the main inspection.
    spy = QSignalSpy(top_bar.scope_selected)
    top_bar.set_scopes(MULTI_TYPE_SCOPES + [("LED", "A", "anomalib"), ("LED", "A", "yolo")])
    top_bar.set_current_scope("PCBA1", "B", "anomalib")

    top_bar.scope_combo.activated.emit(2)  # LED · A

    assert list(spy[0]) == ["LED", "A", "yolo"]
    assert top_bar.type_combo.currentText() == "YOLO"


def test_the_mirrored_model_type_is_selected_in_the_model_selector(top_bar) -> None:
    top_bar.set_scopes(MULTI_TYPE_SCOPES)

    top_bar.set_current_scope("PCBA1", "B", "fusion")
    assert top_bar.scope_combo.currentText() == "PCBA1 · B"
    assert top_bar.type_combo.currentText() == "混合"
    assert top_bar.current_scope() == ("PCBA1", "B")
    assert top_bar.current_model_type() == "fusion"

    top_bar.set_current_scope("Cable1", "A", "yolo")
    assert top_bar.scope_combo.currentText() == "Cable1 · A"
    assert top_bar.current_model_type() == "yolo"


def test_a_model_type_the_product_lacks_falls_back_to_its_first(top_bar) -> None:
    top_bar.set_scopes(MULTI_TYPE_SCOPES)

    top_bar.set_current_scope("Cable1", "A", "anomalib")

    assert top_bar.current_model_type() == "yolo"


def test_model_type_names_follow_the_language(top_bar) -> None:
    top_bar.set_scopes(MULTI_TYPE_SCOPES)
    top_bar.set_current_scope("PCBA1", "B", "fusion")

    top_bar.set_language("en")

    assert _entries(top_bar.type_combo) == ["YOLO", "Anomalib", "Fusion"]
    assert top_bar.model_caption.text() == "Model"
    assert top_bar.current_model_type() == "fusion"


def test_a_scope_listed_without_types_hides_the_model_selector(top_bar) -> None:
    top_bar.set_scopes([("Cable1", "A"), ("LED", "B")])

    top_bar.set_current_scope("LED", "B")

    assert top_bar.type_combo.isHidden()
    assert top_bar.model_caption.isHidden()
    assert top_bar.current_model_type() == ""


def test_the_lock_covers_the_model_selector_and_survives_a_list_refresh(top_bar) -> None:
    top_bar.set_scopes(MULTI_TYPE_SCOPES)
    top_bar.set_current_scope("PCBA1", "B")

    top_bar.set_scope_enabled(False)
    top_bar.set_scopes(MULTI_TYPE_SCOPES)

    assert not top_bar.scope_combo.isEnabled()
    assert not top_bar.type_combo.isEnabled()

    top_bar.set_scope_enabled(True)
    assert top_bar.scope_combo.isEnabled()
    assert top_bar.type_combo.isEnabled()


def test_no_deployed_product_disables_the_selector(top_bar) -> None:
    top_bar.set_scopes([])

    assert not top_bar.scope_combo.isEnabled()
    assert top_bar.scope_combo.currentText() == "沒有可用產品"
    assert top_bar.type_combo.isHidden()
    top_bar.set_scope_enabled(True)
    assert not top_bar.scope_combo.isEnabled()


@pytest.mark.parametrize(
    ("mode", "badge", "tone"),
    (
        ("RISK_ACCEPTED", "風險接受", "warn"),
        ("LIMITED_TRIAL", "有限試跑", "warn"),
        ("FULL", "正式", "ok"),
        ("SOMETHING_NEW", "SOMETHING_NEW", "warn"),
    ),
)
def test_release_badge_flags_anything_short_of_full_approval(top_bar, mode: str, badge: str, tone: str) -> None:
    top_bar.set_release("inspection-v1.0.10", mode)

    assert top_bar.release_value.text() == "inspection-v1.0.10"
    assert top_bar.release_badge.text() == badge
    assert not top_bar.release_badge.isHidden()
    assert theme.tone(tone).soft in top_bar.release_badge.styleSheet()


def test_missing_release_says_so_and_explains_the_fallback(top_bar) -> None:
    top_bar.set_release(None, None)

    assert top_bar.release_value.text() == "未發版"
    assert "config.yaml" in top_bar.release_value.toolTip()
    assert top_bar.release_badge.isHidden()

    top_bar.set_release_unreadable("disk error")

    assert top_bar.release_value.text() == "無法讀取"
    assert top_bar.release_value.toolTip() == "disk error"


@pytest.mark.parametrize(
    ("state", "percent", "text", "tone"),
    (
        ("on", 80, "光源 80%", "ok"),
        ("off", 0, "光源 關", "neutral"),
        ("error", 0, "光源異常", "ng"),
        ("unknown", 0, "光源 —", "neutral"),
    ),
)
def test_light_chip_reads_state_in_words_and_tone(top_bar, state: str, percent: int, text: str, tone: str) -> None:
    top_bar.set_light_state(state, percent)

    assert text in top_bar.light_chip.text()
    assert theme.tone(tone).soft in top_bar.light_chip.styleSheet()


def test_navigation_buttons_are_relabelled_for_the_top_bar(top_bar) -> None:
    records, engineering = QPushButton("Inspection Records >"), QPushButton("Engineer Settings >")
    top_bar.install_navigation(records, engineering)

    assert (records.text(), engineering.text()) == ("檢測紀錄", "工程控制台")
    assert not engineering.icon().isNull()

    top_bar.set_language("en")

    assert (records.text(), engineering.text()) == ("Records", "Engineering")


# -- verdict column widgets ------------------------------------------------------


def test_lamp_reports_status_tone_and_change(qtbot) -> None:
    lamp = BigStatusLabel()
    qtbot.addWidget(lamp)
    lamp.set_language("zh")
    spy = QSignalSpy(lamp.status_changed)

    lamp.set_status("DETECTION_FAIL")

    assert (lamp.status, lamp.tone, lamp.text()) == ("DETECTION_FAIL", "ng", "NG")
    assert theme.NG.fill in lamp.styleSheet()
    assert list(spy[0]) == ["DETECTION_FAIL"]


def test_lamp_compact_mode_shrinks_without_clipping_the_word(qtbot) -> None:
    lamp = BigStatusLabel()
    qtbot.addWidget(lamp)
    lamp.resize(360, lamp.height())
    lamp.set_status("PASS")

    lamp.set_compact(True)

    assert lamp.height() == BigStatusLabel._COMPACT_HEIGHT
    assert lamp.font().pixelSize() <= int(BigStatusLabel._COMPACT_HEIGHT * 0.72)


def test_idle_lamp_is_quieter_than_a_verdict(qtbot) -> None:
    lamp = BigStatusLabel()
    qtbot.addWidget(lamp)
    lamp.resize(600, lamp.height())
    lamp.set_language("zh")

    lamp.set_status("READY")
    idle_size = lamp.font().pixelSize()
    lamp.set_status("FAIL")

    assert idle_size < lamp.font().pixelSize()


def test_detail_rows_replace_the_previous_board_immediately(qtbot) -> None:
    details = VerdictDetailList()
    qtbot.addWidget(details)
    details.show()

    details.set_rows((VerdictRow("sequence", "線序", False, "位置 1、3 不符"),))
    details.set_rows((VerdictRow("sequence", "線序", True, "6 條順序正確"),))
    # Qt shows children added to a visible parent on the next event cycle;
    # the stale row, by contrast, must already be gone without one.
    qtbot.wait(20)

    visible_text = [
        label.text()
        for label in details.findChildren(QLabel)
        if label.isVisibleTo(details) and label.text()
    ]
    assert "6 條順序正確" in visible_text
    assert "位置 1、3 不符" not in visible_text
    assert details.placeholder_label.isHidden()


def test_detail_rows_mark_each_check_with_a_glyph_not_only_a_colour(qtbot) -> None:
    details = VerdictDetailList()
    qtbot.addWidget(details)
    details.show()

    details.set_rows(
        (
            VerdictRow("sequence", "線序", False, "位置 1 不符"),
            VerdictRow("color", "顏色", True, "6 項符合基準"),
        )
    )

    glyphs = [label.text() for label in details.findChildren(QLabel) if label.text() in {"✓", "✕"}]
    assert glyphs == ["✕", "✓"]


def test_next_action_is_shown_after_an_ng_and_cleared_with_the_rows(qtbot) -> None:
    details = VerdictDetailList()
    qtbot.addWidget(details)
    details.set_language("zh")

    details.set_next_action("請重新放置")
    assert not details.next_action_label.isHidden()
    assert details.next_action_label.text() == "下一步：請重新放置"

    details.clear_rows()
    assert details.next_action_label.isHidden()
    assert not details.placeholder_label.isHidden()


def test_toggle_switch_keeps_the_checkbox_contract(qtbot) -> None:
    switch = ToggleSwitch("自動觸發")
    qtbot.addWidget(switch)
    switch.show()
    toggled = QSignalSpy(switch.toggled)

    qtbot.mouseClick(switch, Qt.LeftButton, pos=switch.rect().center())

    assert switch.isChecked()
    assert list(toggled[0]) == [True]
    assert switch.sizeHint().width() > switch.fontMetrics().horizontalAdvance("自動觸發")


def test_stack_minimum_follows_the_page_on_screen(qtbot) -> None:
    stack = CurrentPageStack()
    qtbot.addWidget(stack)
    short_page, tall_page = QWidget(), QWidget()
    short_page.setMinimumSize(QSize(100, 200))
    tall_page.setMinimumSize(QSize(100, 900))
    stack.addWidget(short_page)
    stack.addWidget(tall_page)

    stack.setCurrentWidget(short_page)
    assert stack.minimumSizeHint().height() == 200

    stack.setCurrentWidget(tall_page)
    assert stack.minimumSizeHint().height() == 900


# -- main window wiring ----------------------------------------------------------


@pytest.fixture
def gui(qtbot):
    window = DetectionSystemGUI()
    qtbot.addWidget(window)
    yield window
    window.close()


def _load_scopes(gui) -> None:
    areas = {"Cable1": ["A"], "LED": ["B"]}
    gui._catalog.products = lambda: list(areas)
    gui._catalog.areas = lambda product: areas.get(product, [])
    gui._catalog.inference_types = lambda product, area: ["yolo"]
    gui._update_model_combos()
    gui.station_top_bar.set_scopes([("Cable1", "A"), ("LED", "B")])
    gui._sync_station_header(force_release=True)


def test_station_layout_hosts_existing_controls_in_their_new_places(gui) -> None:
    assert gui.station_top_bar.isAncestorOf(gui.camera_status_indicator)
    assert gui.station_top_bar.isAncestorOf(gui.control_panel.inspection_history_btn)
    assert gui.station_top_bar.isAncestorOf(gui.control_panel.engineering_toggle_btn)
    assert gui.info_panel.isAncestorOf(gui.start_btn)
    assert gui.info_panel.isAncestorOf(gui.auto_mode_chk)
    assert gui.control_panel.isHidden()
    assert gui.start_btn.objectName() == "primaryAction"
    assert gui.engineering_settings_page.isAncestorOf(gui.control_panel.language_combo)
    assert gui.engineering_settings_page.isAncestorOf(gui.inference_combo)


def test_top_bar_product_choice_drives_the_hidden_selection(gui) -> None:
    _load_scopes(gui)

    gui.station_top_bar.scope_selected.emit("LED", "B", "")

    assert gui.product_combo.currentText() == "LED"
    assert gui.area_combo.currentText() == "B"
    assert gui.inference_combo.currentText() == "yolo"
    assert gui.station_top_bar.current_scope() == ("LED", "B")


def _load_multi_type_scopes(gui) -> None:
    areas = {"Cable1": ["A"], "PCBA1": ["B"]}
    types = {("Cable1", "A"): ["yolo"], ("PCBA1", "B"): ["yolo", "anomalib", "fusion"]}
    gui._catalog.products = lambda: list(areas)
    gui._catalog.areas = lambda product: areas.get(product, [])
    gui._catalog.inference_types = lambda product, area: list(types.get((product, area), []))
    gui._update_model_combos()
    gui._publish_scopes()
    gui._sync_station_header(force_release=True)


def test_the_top_bar_lists_each_product_once_and_its_types_beside_it(gui) -> None:
    _load_multi_type_scopes(gui)
    bar = gui.station_top_bar

    assert [bar.scope_combo.itemData(i) for i in range(bar.scope_combo.count())] == [
        ("Cable1", "A"),
        ("PCBA1", "B"),
    ]
    bar.scope_selected.emit("PCBA1", "B", "yolo")
    assert [bar.type_combo.itemData(i) for i in range(bar.type_combo.count())] == [
        "yolo",
        "anomalib",
        "fusion",
    ]


def test_the_model_selector_switches_the_hidden_model_type(gui) -> None:
    _load_multi_type_scopes(gui)
    bar = gui.station_top_bar
    bar.scope_selected.emit("PCBA1", "B", "yolo")

    bar.type_combo.activated.emit(1)

    assert gui.product_combo.currentText() == "PCBA1"
    assert gui.area_combo.currentText() == "B"
    assert gui.inference_combo.currentText() == "anomalib"
    assert bar.current_model_type() == "anomalib"


def test_choosing_a_product_in_the_top_bar_runs_its_yolo_model(gui) -> None:
    _load_multi_type_scopes(gui)
    bar = gui.station_top_bar
    bar.scope_selected.emit("PCBA1", "B", "anomalib")
    bar.set_current_scope("Cable1", "A")

    bar.scope_combo.activated.emit(1)  # PCBA1 · B

    assert gui.inference_combo.currentText() == "yolo"
    assert bar.type_combo.currentText() == "YOLO"


def test_a_model_type_chosen_in_the_engineering_console_is_mirrored(gui) -> None:
    _load_multi_type_scopes(gui)
    gui.station_top_bar.scope_selected.emit("PCBA1", "B", "yolo")

    gui.inference_combo.setCurrentText("fusion")

    assert gui.station_top_bar.current_scope() == ("PCBA1", "B")
    assert gui.station_top_bar.current_model_type() == "fusion"


def test_selection_made_elsewhere_is_mirrored_in_the_top_bar(gui) -> None:
    _load_scopes(gui)

    gui._apply_preset("LED", "B", "yolo")

    assert gui.station_top_bar.current_scope() == ("LED", "B")


def test_top_bar_shows_the_active_release_for_the_scope(gui, monkeypatch) -> None:
    class _Release:
        display_version = "inspection-v1.0.10"

    monkeypatch.setattr(
        gui,
        "_load_active_release",
        lambda product, area, inference_type: (_Release(), {"mode": "RISK_ACCEPTED"}),
    )

    _load_scopes(gui)

    assert gui.station_top_bar.release_value.text() == "inspection-v1.0.10"
    assert not gui.station_top_bar.release_badge.isHidden()


def test_auto_mode_locks_the_top_bar_selector_like_the_combos(gui) -> None:
    _load_scopes(gui)

    gui.auto_mode_chk.setChecked(True)

    assert not gui.station_top_bar.scope_combo.isEnabled()
    assert not gui.station_top_bar.type_combo.isEnabled()
    assert "開" in gui.station_top_bar.auto_chip.text()


def test_failed_auto_start_unlocks_the_product_choice(gui) -> None:
    """Regression: a refused auto start used to leave the combos locked."""
    _load_scopes(gui)
    gui.auto_mode_chk.setChecked(True)
    assert not gui.product_combo.isEnabled()

    gui._disarm_auto_mode_silently()

    assert not gui.auto_mode_chk.isChecked()
    assert gui.product_combo.isEnabled()
    assert gui.station_top_bar.scope_combo.isEnabled()
    assert "關" in gui.station_top_bar.auto_chip.text()


def test_disarm_does_not_re_enter_the_auto_mode_handler(gui) -> None:
    gui.auto_mode_chk.setChecked(True)
    spy = QSignalSpy(gui.control_panel.auto_mode_toggled)

    gui.control_panel.disarm_auto_mode_silently()

    assert len(spy) == 0


def test_light_changes_reach_the_top_bar(gui) -> None:
    class _Controller:
        max_value = 255

    gui._light_controller = _Controller()

    gui._start_light_keepalive(204)
    assert "光源 80%" in gui.station_top_bar.light_chip.text()

    gui._stop_light_keepalive()
    assert "光源 關" in gui.station_top_bar.light_chip.text()


def test_verdict_column_clears_the_last_board_when_a_new_run_starts(gui) -> None:
    result = DetectionResult(
        status="DETECTION_FAIL",
        missing_items=["B"],
    )
    gui.big_status_label.set_status(result.status)
    gui.info_panel.update_result(result)
    assert gui.info_panel.detail_list.rows

    gui.big_status_label.set_status("RUNNING...")

    assert gui.info_panel.detail_list.rows == ()
    assert gui.info_panel.verdict_subtitle_label.text() == "檢測中，請勿移動工件"


def test_language_switch_rerenders_the_shown_result(gui) -> None:
    result = DetectionResult(status="DETECTION_FAIL", missing_items=["B"])
    gui.big_status_label.set_status(result.status)
    gui.info_panel.update_result(result)

    gui.apply_language("en")

    assert gui.info_panel.detail_list.rows[0].label == "Count"
    assert gui.station_top_bar.product_caption.text() == "Product"
