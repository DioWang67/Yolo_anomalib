"""Calibrate the light on the golden sample, and only when the operator says so.

What a line start is, and why, is in :mod:`app.gui.line_start_state`. This
mixin owns the one piece of state (the current station's
:class:`LineStartStatus`), opens the 開線校正 window once the camera is ready and
the product is settled, runs the calibration when the operator confirms the
golden sample is in place, and keeps the top-bar chip and the start button in
step with it.

The status belongs to one station and one camera session. Switching product
drops it (the session exposure is dropped with it) and so does any change of
camera session (see ``_reset_autocalibration_for_camera_change``): the
exposure it vouched for is no longer the one in force.

Single-threaded by construction: every entry point is a Qt slot on the GUI
thread, and the calibration worker reports back through queued signals, so no
lock guards the status.
"""

from __future__ import annotations

from datetime import datetime

from PyQt5.QtCore import QTimer

from app.gui.i18n import tr
from app.gui.line_start_dialog import LineStartDialog
from app.gui.line_start_state import (
    LineStartPhase,
    LineStartStatus,
    line_start_block_message,
    line_start_chip,
)

#: The product -> area -> inference cascade fires three scope changes for one
#: operator action; only where it settles decides what is dropped or asked.
_CONTEXT_DEBOUNCE_MS = 400

#: Changes of camera session: whatever was measured before them is gone.
_CAMERA_SESSION_REASONS = frozenset({"camera_ready", "camera_reconnect"})


class LineStartHandlerMixin:
    """The 開線校正 prompt and the gate it holds on camera inspection.

    Relies on ``DetectionSystemGUI`` host attributes: from
    ``AutoCalibrationHandlerMixin`` --- ``_current_calibration_scope``,
    ``_calibrate_exposure``, ``_drop_session_exposure``; from
    ``CalibrationHandlerMixin`` --- ``_existing_calibration`` and
    ``_active_camera``; and ``_select_scope``, ``available_products``,
    ``available_areas``, ``control_panel``, ``use_camera_chk``,
    ``is_detection_running``, ``update_start_enabled``, ``statusBar``,
    ``log_message``, ``_logger`` and ``current_language``. The top bar and
    info panel are optional, so a partial host still gets the gate.
    """

    def _t(self, key: str, **kwargs: object) -> str:  # pragma: no cover - trivial
        text = tr(getattr(self, "current_language", "en"), key)
        return text.format(**kwargs) if kwargs else text

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def current_line_start(self) -> LineStartStatus | None:
        """The selected station's line start; ``None`` while none is selected.

        A stored status for another station is reported around, never
        replaced, here. Rebuilding the combos after a model reload passes
        through the default product and area before it restores the operator's
        choice, and a read in that moment must not wipe a calibration that is
        still good. Only :meth:`_reconcile_station_context`, once the selection
        has settled, drops a status that belongs elsewhere.
        """
        scope = self._current_calibration_scope()
        if scope is None:
            return None
        status = getattr(self, "_line_start_status", None)
        if status is not None and status.scope == scope:
            return status
        target, _tolerance = self._existing_calibration(*scope)
        fresh = LineStartStatus.fresh(scope, has_target=target is not None)
        if status is None:
            self._line_start_status = fresh
        return fresh

    def _line_start_blocks_inspection(self) -> bool:
        """Whether 開始檢測 must wait for the light to be calibrated.

        Only for camera input: inspecting a saved image involves no exposure,
        so there is nothing for a calibration to protect.
        """
        camera_input = getattr(self, "use_camera_chk", None)
        if camera_input is None or not camera_input.isChecked():
            return False
        status = self.current_line_start()
        return status is not None and status.blocks_inspection()

    def _line_start_gate_message(self) -> str:
        status = self.current_line_start()
        if status is None:
            return ""
        return line_start_block_message(status, getattr(self, "current_language", "en"))

    def _set_line_start(self, status: LineStartStatus) -> None:
        self._line_start_status = status
        # Re-evaluates the start button and repaints the chip.
        self.update_start_enabled()

    # ------------------------------------------------------------------
    # Station and camera changes
    # ------------------------------------------------------------------
    def _station_context_changed(self, reason: str = "") -> None:
        """The product selection or the camera session may have changed.

        Called from independent callbacks (camera ready, the combos filling,
        the top bar) that race and cascade; debounced so only where they
        settle counts. A new camera session is acted on at once: nothing
        measured in the previous one may linger into the debounce window.
        """
        try:
            if reason in _CAMERA_SESSION_REASONS:
                self._line_start_status = None
            timer = getattr(self, "_line_start_timer", None)
            if timer is None:
                timer = QTimer(self)
                timer.setSingleShot(True)
                timer.timeout.connect(self._reconcile_station_context)
                self._line_start_timer = timer
            # Re-arming an armed timer is what collapses the cascade.
            timer.start(_CONTEXT_DEBOUNCE_MS)
        except Exception as exc:  # noqa: BLE001 - never raise into a Qt slot
            self._logger.debug("Station change could not be scheduled: %s", exc)

    def _reconcile_station_context(self) -> None:
        """Drop what belongs to another station, then ask about the golden sample."""
        try:
            scope = self._current_calibration_scope()
            if scope is None:
                return
            status = getattr(self, "_line_start_status", None)
            if status is not None and status.scope != scope:
                # Not kept for a return trip: the exposure it vouched for is
                # dropped below, and the next product needs its own calibration.
                self._line_start_status = None
            if scope != getattr(self, "_last_autocalibrated_scope", None):
                # Stop lighting this product with a number measured on another,
                # now rather than at the next inspection.
                self._drop_session_exposure()
            self.update_start_enabled()
            self._prompt_line_start_if_due()
        except Exception as exc:  # noqa: BLE001 - never raise into a Qt slot
            self._logger.warning("Line start could not follow the station change: %s", exc)

    def _prompt_line_start_if_due(self) -> None:
        """Open the window once per pending calibration, when it can be acted on.

        Not while the camera is still opening (camera-ready asks again), not
        while inspecting, and not twice for the same pending status: an
        operator who answered 還沒放好 opens it again from the top bar.
        """
        status = self.current_line_start()
        if status is None or status.phase not in (
            LineStartPhase.PENDING,
            LineStartPhase.NEEDS_TARGET,
        ):
            return
        if not self._line_start_blocks_inspection():
            return
        if self.is_detection_running() or self._active_camera() is None:
            return
        if getattr(self, "_line_start_prompted", None) is status:
            return
        self._line_start_prompted = status
        self.open_line_start_dialog()

    # ------------------------------------------------------------------
    # The window
    # ------------------------------------------------------------------
    def open_line_start_dialog(self) -> None:
        """Show the 開線校正 window for the selected product."""
        status = self.current_line_start()
        if status is None:
            return
        scopes = [
            (product, area)
            for product in getattr(self, "available_products", [])
            for area in getattr(self, "available_areas", {}).get(product, [])
        ]
        current = status.scope[:2]
        dialog = getattr(self, "_line_start_dialog", None)
        if dialog is None:
            dialog = LineStartDialog(
                scopes, current, language=getattr(self, "current_language", "en"), parent=self
            )
            dialog.scope_chosen.connect(self._on_line_start_scope_chosen)
            dialog.confirmed.connect(self.begin_line_start)
            dialog.bypass_requested.connect(self.bypass_line_start)
            dialog.set_target_requested.connect(self.set_line_start_target)
            self._line_start_dialog = dialog
        else:
            dialog.set_scopes(scopes, current)
            dialog.set_language(getattr(self, "current_language", "en"))
        if status.phase is LineStartPhase.RUNNING:
            dialog.show_running()
        elif status.phase is LineStartPhase.FAILED:
            dialog.show_failed(status.detail)
        elif status.phase is LineStartPhase.NEEDS_TARGET:
            dialog.show_needs_target()
        else:
            dialog.show_ready()
        # Window-modal without a nested event loop: the calibration worker
        # reports back through queued signals while it is up.
        dialog.open()
        dialog.raise_()
        dialog.activateWindow()

    def _on_line_start_scope_chosen(self, product: str, area: str) -> None:
        """The operator corrected the target inside the window."""
        if self._select_scope(product, area, "", reason="scope_change"):
            self.log_message(f"切換產品：{product} / {area}")
            # The window answers for the new product; do not ask again.
            self._line_start_prompted = self.current_line_start()

    def _close_line_start_dialog(self) -> None:
        dialog = getattr(self, "_line_start_dialog", None)
        if dialog is not None and dialog.isVisible():
            dialog.accept()

    # ------------------------------------------------------------------
    # Running it
    # ------------------------------------------------------------------
    def begin_line_start(self) -> None:
        """The operator says the golden sample is in place: calibrate on it."""
        status = self.current_line_start()
        if status is None or status.phase is LineStartPhase.RUNNING:
            return
        if status.phase is LineStartPhase.NEEDS_TARGET:
            # Nothing to calibrate to yet; the window offers set_line_start_target.
            return
        if self.is_detection_running():
            self.statusBar().showMessage(self._t("line_start_stop_first"))
            return
        scope = status.scope
        self._set_line_start(status.running())
        dialog = getattr(self, "_line_start_dialog", None)
        if dialog is not None:
            dialog.show_running()
        self._calibrate_exposure(
            scope, lambda ok, detail: self._finish_line_start(scope, ok, detail)
        )

    def _finish_line_start(self, scope, passed: bool, detail: str) -> None:
        status = getattr(self, "_line_start_status", None)
        if status is None or status.scope != scope:
            # The product or camera changed while it ran: whatever it measured
            # was about a session that is gone.
            self._logger.info("Calibration for %s ended after the station changed; ignored", scope)
            return
        label = "/".join(scope)
        dialog = getattr(self, "_line_start_dialog", None)
        if passed:
            self._set_line_start(status.passed(datetime.now(), detail))
            self._logger.info("Light calibrated on the golden sample for %s: %s", label, detail)
            self.log_message(self._t("line_start_passed_log", scope=label, detail=detail))
            self._close_line_start_dialog()
            return
        # Whatever the run left is not trusted: back to the number a person chose.
        self._drop_session_exposure()
        self._set_line_start(status.failed(detail, datetime.now()))
        self._logger.warning("Light calibration failed for %s: %s", label, detail)
        self.log_message(self._t("line_start_failed_log", scope=label, detail=detail))
        if dialog is not None:
            dialog.show_failed(detail)

    # ------------------------------------------------------------------
    # A product with no target brightness
    # ------------------------------------------------------------------
    def set_line_start_target(self) -> None:
        """An engineer sets the target on the golden sample, behind the PIN.

        Opens the light calibration dialog (live preview, target and
        tolerance), which saves the target into the model config. Once a
        target is recorded the window turns into the ordinary line start; if
        the engineer closed the dialog without one, the station stays held.
        """
        status = self.current_line_start()
        if status is None or status.phase is not LineStartPhase.NEEDS_TARGET:
            return
        if self.is_detection_running():
            self.statusBar().showMessage(self._t("line_start_stop_first"))
            return
        if not self.control_panel.authorize_engineering_action():
            return
        self.open_calibration_dialog()
        target, _tolerance = self._existing_calibration(*status.scope)
        if target is None:
            return
        # The target now exists: start over as an ordinary line start.
        self._line_start_status = None
        fresh = self.current_line_start()
        label = "/".join(status.scope)
        self._logger.info("Target brightness %s set by engineering for %s", target, label)
        self.update_start_enabled()
        dialog = getattr(self, "_line_start_dialog", None)
        if dialog is not None and fresh is not None:
            dialog.show_ready()
        # The window that is up answers for this status; do not open it twice.
        self._line_start_prompted = fresh

    # ------------------------------------------------------------------
    # Engineering bypass
    # ------------------------------------------------------------------
    def bypass_line_start(self) -> None:
        """Let the line run uncalibrated, behind the engineering PIN.

        The station then inspects on its configured exposure --- the last one
        a person chose --- and the chip stays amber for the rest of the session.
        """
        status = self.current_line_start()
        if status is None or not status.blocks_inspection():
            return
        if status.phase is LineStartPhase.RUNNING:
            self.statusBar().showMessage(self._t("line_start_blocks_running"))
            return
        if not self.control_panel.authorize_engineering_action():
            return
        self._drop_session_exposure()
        self._set_line_start(status.bypassed(datetime.now()))
        label = "/".join(status.scope)
        self._logger.warning("Line start bypassed by engineering for %s", label)
        self.log_message(self._t("line_start_bypassed_log", scope=label))
        self._close_line_start_dialog()

    # ------------------------------------------------------------------
    # Chip and lamp
    # ------------------------------------------------------------------
    def _refresh_line_start_ui(self) -> None:
        """Repaint the top-bar chip and the lamp's hint from the status."""
        try:
            language = getattr(self, "current_language", "en")
            status = self.current_line_start()
            blocks = self._line_start_blocks_inspection()
            bar = getattr(self, "station_top_bar", None)
            if bar is not None:
                # Inspecting saved images involves no exposure: nothing to calibrate.
                camera_input = getattr(self, "use_camera_chk", None)
                camera_in_use = camera_input is not None and camera_input.isChecked()
                bar.set_line_start(line_start_chip(status, language) if camera_in_use else None)
            panel = getattr(self, "info_panel", None)
            if panel is not None:
                panel.set_idle_hint_override(tr(language, "line_start_idle_hint") if blocks else None)
        except Exception as exc:  # noqa: BLE001 - a repaint must never break a slot
            self._logger.debug("Line start prompt could not be refreshed: %s", exc)
