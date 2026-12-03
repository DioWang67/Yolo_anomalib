"""The 開線校正 window and the gate it holds, on the real station window.

2026-11-30: the exposure loop ran by itself at camera-ready on whichever board
was in the fixture, a darker one set 25088 us, and good parts then failed on
Green. Now nothing calibrates at startup: once the camera is ready and the
product is settled, a window asks whether the golden sample is in place, and
the light is calibrated only when the operator says yes. Camera inspection
waits for that, unless an engineer signs for running without it.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

from app.gui.i18n import tr  # noqa: E402
from app.gui.line_start_state import LineStartPhase  # noqa: E402
from app.gui.main_window import DetectionSystemGUI  # noqa: E402

CABLE1 = ("Cable1", "A", "yolo")
LED = ("LED", "B", "yolo")


@pytest.fixture
def gui(qtbot):
    window = DetectionSystemGUI()
    qtbot.addWidget(window)
    yield window
    window.close()


@pytest.fixture
def station(gui, monkeypatch):
    """Cable1/A has a recorded target brightness; LED/B has none."""
    areas = {"Cable1": ["A"], "LED": ["B"]}
    gui._catalog.products = lambda: list(areas)
    gui._catalog.areas = lambda product: areas.get(product, [])
    gui._catalog.inference_types = lambda product, area: ["yolo"]
    gui._update_model_combos()
    gui.station_top_bar.set_scopes([("Cable1", "A"), ("LED", "B")])
    gui._select_scope("Cable1", "A", "yolo", reason="test")

    gui.targets = {CABLE1: 46.0, LED: None}
    monkeypatch.setattr(
        gui, "_existing_calibration", lambda *scope: (gui.targets.get(tuple(scope)), 1.0)
    )
    gui.camera = object()
    monkeypatch.setattr(gui, "_active_camera", lambda: gui.camera)
    gui.cleared = []
    monkeypatch.setattr(
        gui.controller, "clear_runtime_exposure_override", lambda: gui.cleared.append(1)
    )
    gui.calibrations = []
    gui.calibration_result = (True, "曝光已調為 21413 µs")

    def calibrate(scope, done):
        gui.calibrations.append(scope)
        if gui.calibration_result is not None:
            done(*gui.calibration_result)
        else:
            gui.pending_done = done

    monkeypatch.setattr(gui, "_calibrate_exposure", calibrate)
    gui._line_start_status = None
    gui._line_start_prompted = None
    # Camera input on, without reaching for a camera: the toggle handler
    # would open the MVS SDK or a modal.
    gui.use_camera_chk.blockSignals(True)
    gui.use_camera_chk.setChecked(True)
    gui.use_camera_chk.blockSignals(False)
    gui.update_start_enabled()
    return gui


def _t(gui, key, **kwargs):
    text = tr(gui.current_language, key)
    return text.format(**kwargs) if kwargs else text


def _settle(gui):
    """What the debounce timer does once the selection stops moving."""
    gui._reconcile_station_context()


def _switch(gui, scope):
    gui._select_scope(*scope, reason="scope_change")
    _settle(gui)


def _dialog(gui):
    dialog = gui._line_start_dialog
    assert dialog is not None, "the 開線校正 window never opened"
    return dialog


# -- no calibration at startup; the window asks once things settle ------------------


def test_nothing_is_calibrated_until_the_operator_confirms(station) -> None:
    _settle(station)

    assert station.calibrations == []
    assert not station.start_btn.isEnabled()
    assert _dialog(station).isVisible()


def test_the_window_names_the_product_it_asks_about(station) -> None:
    _settle(station)

    assert _dialog(station).current_scope() == ("Cable1", "A")
    assert _dialog(station).confirm_button.text() == _t(station, "line_start_confirm")


def test_the_window_waits_for_the_camera(station) -> None:
    """Camera-ready asks again; a window it cannot act on would only confuse."""
    station.camera = None
    _settle(station)
    assert station._line_start_dialog is None

    station.camera = object()
    station._station_context_changed("camera_ready")
    _settle(station)
    assert _dialog(station).isVisible()


def test_not_placed_yet_closes_without_calibrating_and_does_not_nag(station) -> None:
    _settle(station)
    _dialog(station).later_button.click()

    assert not _dialog(station).isVisible()
    assert station.calibrations == []
    assert not station.start_btn.isEnabled()
    # A model reload on the same product must not reopen it.
    _settle(station)
    assert not _dialog(station).isVisible()


def test_the_top_bar_chip_reopens_it(station) -> None:
    _settle(station)
    _dialog(station).later_button.click()

    station.station_top_bar.line_start_chip.click()

    assert _dialog(station).isVisible()


# -- confirming calibrates ------------------------------------------------------------


def test_confirming_calibrates_this_product_and_releases_the_line(station) -> None:
    _settle(station)

    _dialog(station).confirm_button.click()

    assert station.calibrations == [CABLE1]
    status = station.current_line_start()
    assert status.phase is LineStartPhase.PASSED
    assert station.start_btn.isEnabled()
    assert not _dialog(station).isVisible(), "success is quiet: the window closes"
    assert "已校正" in station.station_top_bar.line_start_chip.text() or "calibrated" in (
        station.station_top_bar.line_start_chip.text()
    )


def test_while_it_calibrates_the_window_cannot_be_pressed_again(station) -> None:
    station.calibration_result = None
    _settle(station)
    _dialog(station).confirm_button.click()

    assert station.current_line_start().phase is LineStartPhase.RUNNING
    assert not _dialog(station).confirm_button.isEnabled()
    assert not _dialog(station).scope_combo.isEnabled()
    assert not station.start_btn.isEnabled()

    station.pending_done(True, "曝光已調為 21413 µs")
    assert station.current_line_start().phase is LineStartPhase.PASSED


def test_a_calibration_that_does_not_land_keeps_the_window_up_with_why(station) -> None:
    station.calibration_result = (False, "最佳亮度 12.0")
    _settle(station)
    cleared_before = len(station.cleared)

    _dialog(station).confirm_button.click()

    assert station.current_line_start().phase is LineStartPhase.FAILED
    assert not station.start_btn.isEnabled()
    assert len(station.cleared) == cleared_before + 1, "back to the configured exposure"
    dialog = _dialog(station)
    assert dialog.isVisible()
    assert "最佳亮度 12.0" in dialog.status_label.text()
    assert dialog.confirm_button.text() == _t(station, "line_start_retry")

    station.calibration_result = (True, "曝光已調為 21413 µs")
    dialog.confirm_button.click()
    assert station.current_line_start().phase is LineStartPhase.PASSED


def test_correcting_the_product_in_the_window_calibrates_the_new_one(station) -> None:
    station.targets[LED] = 50.0
    _settle(station)
    dialog = _dialog(station)
    index = next(i for i in range(dialog.scope_combo.count()) if dialog.scope_combo.itemData(i) == ("LED", "B"))

    dialog.scope_combo.activated.emit(index)
    _settle(station)
    dialog.confirm_button.click()

    assert station.product_combo.currentText() == "LED"
    assert station.calibrations == [LED]
    assert station.current_line_start().phase is LineStartPhase.PASSED


# -- the gate -----------------------------------------------------------------------


def test_start_and_auto_mode_are_refused_until_calibrated(station, monkeypatch) -> None:
    auto = Mock()
    monkeypatch.setattr(station, "_start_auto_mode", auto)

    station.start_detection()
    assert station.statusBar().currentMessage() == _t(station, "line_start_blocks_start")
    assert station.info_panel.verdict_subtitle_label.text() == _t(station, "line_start_idle_hint")

    station.auto_mode_chk.setChecked(True)
    station.start_detection()
    auto.assert_not_called()


def test_the_golden_checks_own_shots_are_not_held(station, monkeypatch) -> None:
    critical = Mock()
    monkeypatch.setattr("app.gui.main_window.QMessageBox.critical", critical)
    monkeypatch.setattr(station._catalog, "config_exists", lambda *scope: False)

    station.start_detection(golden_sample=True)

    assert station.statusBar().currentMessage() != _t(station, "line_start_blocks_start")
    critical.assert_called_once()  # got as far as looking for the model config


def test_inspecting_a_saved_image_is_not_held_or_asked_about(station) -> None:
    station.use_camera_chk.blockSignals(True)
    station.use_camera_chk.setChecked(False)
    station.use_camera_chk.blockSignals(False)

    _settle(station)

    assert station.start_btn.isEnabled()
    assert station._line_start_dialog is None


# -- a product with no target brightness (changed 2026-12-03) -------------------------


def test_a_product_without_a_target_asks_an_engineer_to_set_one(station) -> None:
    # Was: never held or asked about. On 2026-12-03 such a product ran the
    # camera at the global 51170 us instead of about 22000 us.
    _switch(station, LED)

    assert station.current_line_start().phase is LineStartPhase.NEEDS_TARGET
    assert not station.start_btn.isEnabled()
    dialog = _dialog(station)
    assert dialog.isVisible()
    assert dialog.confirm_button.text() == _t(station, "line_start_set_target")
    assert dialog.status_label.text() == _t(station, "line_start_needs_target")
    assert _t(station, "line_start_chip_needs_target") in station.station_top_bar.line_start_chip.text()


def test_setting_the_target_needs_the_engineering_pin(station, monkeypatch) -> None:
    monkeypatch.setattr(station.control_panel, "authorize_engineering_action", lambda: False)
    opened = []
    monkeypatch.setattr(station, "open_calibration_dialog", lambda: opened.append(1))
    _switch(station, LED)

    _dialog(station).confirm_button.click()

    assert opened == []
    assert station.current_line_start().phase is LineStartPhase.NEEDS_TARGET


def test_a_target_set_by_an_engineer_turns_into_the_normal_line_start(station, monkeypatch) -> None:
    monkeypatch.setattr(station.control_panel, "authorize_engineering_action", lambda: True)
    # The light calibration dialog saves the target into the model config.
    monkeypatch.setattr(station, "open_calibration_dialog", lambda: station.targets.__setitem__(LED, 52.0))
    _switch(station, LED)

    _dialog(station).confirm_button.click()

    assert station.current_line_start().phase is LineStartPhase.PENDING
    assert _dialog(station).confirm_button.text() == _t(station, "line_start_confirm")
    assert not station.start_btn.isEnabled()

    _dialog(station).confirm_button.click()

    assert station.calibrations == [LED]
    assert station.current_line_start().phase is LineStartPhase.PASSED
    assert station.start_btn.isEnabled()


def test_an_engineer_who_closes_the_calibration_without_a_target_leaves_it_held(station, monkeypatch) -> None:
    monkeypatch.setattr(station.control_panel, "authorize_engineering_action", lambda: True)
    monkeypatch.setattr(station, "open_calibration_dialog", lambda: None)
    _switch(station, LED)

    _dialog(station).confirm_button.click()

    assert station.current_line_start().phase is LineStartPhase.NEEDS_TARGET
    assert not station.start_btn.isEnabled()


def test_a_product_without_a_target_can_run_on_an_engineering_bypass(station, monkeypatch) -> None:
    monkeypatch.setattr(station.control_panel, "authorize_engineering_action", lambda: True)
    _switch(station, LED)

    _dialog(station).bypass_button.click()

    assert station.current_line_start().phase is LineStartPhase.BYPASSED
    assert station.start_btn.isEnabled()


def test_saved_images_are_never_held_for_a_missing_target(station) -> None:
    station.use_camera_chk.blockSignals(True)
    station.use_camera_chk.setChecked(False)
    station.use_camera_chk.blockSignals(False)
    _switch(station, LED)

    assert not station._line_start_blocks_inspection()


# -- the engineering bypass ------------------------------------------------------------


def test_a_bypass_needs_the_engineering_pin(station, monkeypatch) -> None:
    monkeypatch.setattr(station.control_panel, "authorize_engineering_action", lambda: False)
    _settle(station)

    _dialog(station).bypass_button.click()

    assert station.current_line_start().phase is LineStartPhase.PENDING
    assert not station.start_btn.isEnabled()


def test_a_bypass_runs_on_the_configured_exposure_and_stays_amber(station, monkeypatch) -> None:
    monkeypatch.setattr(station.control_panel, "authorize_engineering_action", lambda: True)
    _settle(station)
    cleared_before = len(station.cleared)

    _dialog(station).bypass_button.click()

    assert station.current_line_start().phase is LineStartPhase.BYPASSED
    assert station.start_btn.isEnabled()
    assert len(station.cleared) == cleared_before + 1
    assert not _dialog(station).isVisible()
    assert _t(station, "line_start_chip_bypassed") in station.station_top_bar.line_start_chip.text()


# -- what asks again ---------------------------------------------------------------------


def _pass(gui):
    gui._set_line_start(gui.current_line_start().passed(datetime.now()))


def test_changing_product_asks_again_for_the_new_one(station) -> None:
    station.targets[LED] = 50.0
    _pass(station)

    _switch(station, LED)

    assert station.current_line_start().phase is LineStartPhase.PENDING
    assert _dialog(station).isVisible()
    assert _dialog(station).current_scope() == ("LED", "B")


def test_switching_product_and_back_needs_a_new_calibration(station) -> None:
    _pass(station)

    _switch(station, LED)
    _switch(station, CABLE1)

    assert station.current_line_start().phase is LineStartPhase.PENDING
    assert not station.start_btn.isEnabled()


@pytest.mark.parametrize("change", ["camera_ready", "reset"])
def test_a_new_camera_session_needs_a_new_calibration(station, change) -> None:
    _pass(station)

    if change == "reset":
        station._reset_autocalibration_for_camera_change()
    else:
        station._station_context_changed("camera_ready")

    assert station.current_line_start().phase is LineStartPhase.PENDING


def test_a_late_result_from_the_previous_product_is_ignored(station) -> None:
    station.calibration_result = None
    _settle(station)
    _dialog(station).confirm_button.click()
    _switch(station, LED)

    station.pending_done(True, "曝光已調為 21413 µs")

    assert station.current_line_start().scope == LED
    assert station.current_line_start().phase is LineStartPhase.NEEDS_TARGET


def test_a_model_reload_that_passes_through_another_area_keeps_the_calibration(station, monkeypatch) -> None:
    """Regression: rebuilding the combos visits the default area first.

    ``_update_model_combos`` selects the product's first area, reloads, then
    restores the operator's last one. A read in between used to replace the
    stored status with that transient area's, so activating a release or
    reloading models mid-shift silently threw the calibration away.
    """
    areas = {"Cable1": ["A"], "LED": ["A", "B"]}
    station._catalog.areas = lambda product: areas.get(product, [])
    station.targets[("LED", "A", "yolo")] = None
    station.targets[LED] = 50.0
    _switch(station, LED)
    _pass(station)
    monkeypatch.setattr(station.preferences, "restore_last_selection", lambda: ("LED", "B", "yolo"))
    seen = []
    original = station.update_start_enabled

    def spy():
        seen.append(station._current_calibration_scope())
        original()

    monkeypatch.setattr(station, "update_start_enabled", spy)

    station._update_model_combos()
    _settle(station)

    assert ("LED", "A", "yolo") in seen, "the rebuild must really pass through LED/A"
    assert station.current_line_start().scope == LED
    assert station.current_line_start().phase is LineStartPhase.PASSED


def test_the_window_follows_a_language_change(station) -> None:
    _settle(station)

    station.apply_language("en")

    assert _dialog(station).confirm_button.text() == "Golden sample placed - calibrate"
    assert "Light: not calibrated" in station.station_top_bar.line_start_chip.text()
