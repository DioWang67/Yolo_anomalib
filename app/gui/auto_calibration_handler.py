"""Re-deriving the exposure at line start, because the light moved.

This station is lit by daylight and room fluorescents, so the exposure that
was right yesterday is wrong today. Measured on Cable1/A over one working
day: 20149 us at 15:30, 22006 us at 16:02 --- 9.2% in half an hour. The
operator's workaround was to open 光源校正 and run it by hand after every
restart. Nothing was failing to persist; the light had genuinely changed.
This runs the same loop for them.

**It runs when the operator confirms the golden sample, not at camera-ready.**
The loop drives the whole frame's mean brightness to the target, so it fits
whatever board is in the fixture: on 2026-11-30 a darker board set 25088 us at
startup and the normal board then failed on Green. It now runs from the
開線校正 window, after the operator has confirmed the product and said its
golden sample is in place --- see :mod:`app.gui.line_start_state`.

**It moves brightness, not colour.** Over that day's pre-shift checks the
error decomposed into 28.9 of lightness against 262.3 of chroma --- nine
parts in ten sit in a*/b*, where exposure has no reach at all, because what
is moving is the spectrum as daylight and fluorescent trade places. A
shroud and a controlled LED are the fix for that. This removes a manual
step and the tenth part; it is not a colour control.

The result is deliberately **not** written to the station's ``config.yaml``.
Under uncontrolled light the right exposure is a measurement of today rather
than a setting, and that file keeps its meaning as the last exposure a
person deliberately chose --- which is also why a human calibration clears
whatever this arrived at.

Only stations that already record ``calibration.target_luma`` take part.
There is no toggle and no new config key: a station nobody has ever
calibrated has no target to drive toward, and inventing one would be this
module deciding how bright a station it has never seen ought to be.
"""

from __future__ import annotations

from typing import NamedTuple

from app.gui.calibration_dialog import AutoCalibrateWorker
from app.gui.i18n import tr
from core.detection_system import calibration_scope
from core.services.auto_calibrator import CalibrationTarget
from core.services.calibration_session import CalibrationSession


class CalibrationStatus(NamedTuple):
    """The last illumination result, in a form a precondition can read.

    The loop already logs and flashes the status bar when it cannot converge,
    then marks the scope so it will not retry. Nothing outranks that: the
    golden-sample check could find every one of its preconditions green while
    the station sat outside its own luma band, run three inspections at the
    wrong brightness, and report the result as a colour deviation at some
    position. The operator then looks at the board and the colour model, which
    are both fine.

    Recorded for success and for every failure path, so a reader can tell
    "converged", "did not converge" and "never ran" apart. Plain GUI-thread
    state by design: the readiness poll must stay free of I/O.
    """

    scope: tuple[str, str, str]
    converged: bool
    reason: str
    final_luma: float | None = None
    target_luma: float | None = None
    tolerance: float | None = None


#: The loop is bounded at 20 iterations of roughly 0.2s, so this is slack
#: over the worst case rather than a guess.
_AUTOCALIB_SHUTDOWN_WAIT_MS = 5000


class AutoCalibrationHandlerMixin:
    """Run the illumination loop on request, and drop it when it stops applying.

    Relies on ``DetectionSystemGUI`` host attributes: ``controller``, the
    product/area/inference combos, ``statusBar``, ``log_message``,
    ``is_detection_running``, ``_logger``, and two mixins it must follow in
    the MRO --- ``CalibrationHandlerMixin`` for :meth:`_active_camera` and
    :meth:`_existing_calibration`, and ``LightHandlerMixin`` for the LED
    keepalive.

    Every entry point is written so that failing is quiet: it may never raise
    into a Qt slot or open a modal. When it cannot run, or does not converge,
    the configured exposure stays in force and the caller is told why.
    """

    def _t(self, key: str, **kwargs: object) -> str:  # pragma: no cover - trivial
        text = tr(getattr(self, "current_language", "en"), key)
        return text.format(**kwargs) if kwargs else text

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------
    def _current_calibration_scope(self) -> tuple[str, str, str] | None:
        """The selected station, or None while the combos are still empty."""
        product = self.product_combo.currentText().strip()
        area = self.area_combo.currentText().strip()
        inference_type = self.inference_combo.currentText().strip()
        if not all([product, area, inference_type]):
            return None
        return calibration_scope(product, area, inference_type)

    def _calibrate_exposure(self, scope, on_done) -> None:
        """Run the loop for ``scope`` now; report through ``on_done(ok, detail)``.

        ``on_done`` is called exactly once, on the GUI thread, after the worker
        has released the camera --- so a caller can start an inspection from
        it. A station with no recorded target reports success at once: there
        is nothing to calibrate, and the configured exposure is the answer.
        """

        def report(ok: bool, detail: str) -> None:
            try:
                on_done(ok, detail)
            except Exception as exc:  # noqa: BLE001 - never raise into a Qt slot
                self._logger.exception("Calibration callback failed: %s", exc)

        try:
            scope = calibration_scope(*scope)
            if getattr(self, "_autocalib_worker", None) is not None:
                report(False, self._t("autocalib_busy"))
                return
            if getattr(self, "_closing", False) or self.is_detection_running():
                report(False, self._t("autocalib_unavailable"))
                return
            camera = self._active_camera() if self.controller.has_system() else None
            if camera is None:
                report(False, self._t("autocalib_unavailable"))
                return
            # Start from the configured exposure, so a run that does not land
            # leaves the station on the number a person chose.
            self._drop_session_exposure()
            target, tolerance = self._existing_calibration(*scope)
            if target is None:
                # Recorded as converged: a station with no target has no band to
                # be outside of, so this must not block its golden-sample check.
                self._last_autocalibration_status = CalibrationStatus(
                    scope, True, "no_target"
                )
                self.log_message(self._t("autocalib_skipped_no_target"))
                report(True, self._t("autocalib_skipped_no_target"))
                return
            self._autocalib_on_done = report
            self._autocalib_result = None
            self._start_autocalibration(scope, camera, target, tolerance)
        except Exception as exc:  # noqa: BLE001 - never raise into a Qt slot
            self._autocalib_on_done = None
            message = self._t("autocalib_error", error=exc)
            self.log_message(message)
            report(False, message)

    def _drop_session_exposure(self) -> None:
        """Go back to the configured exposure for whatever station is selected."""
        self._last_autocalibrated_scope = None
        try:
            self.controller.clear_runtime_exposure_override()
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("Could not clear the session exposure: %s", exc)

    # ------------------------------------------------------------------
    # The run
    # ------------------------------------------------------------------
    def _start_autocalibration(self, scope, camera, target, tolerance) -> None:
        light = getattr(self, "_light_controller", None)
        session = CalibrationSession(
            camera, light if (light and light.is_open) else None
        )
        # The keepalive would re-send the stored brightness mid-loop and
        # overwrite what the calibrator just set -- same reason
        # open_calibration_dialog suspends it.
        self._stop_light_keepalive()
        # Whatever the loop leaves on the hardware, the next apply re-pushes
        # the effective value rather than skipping on a stale match.
        self.controller.invalidate_applied_camera_settings()

        calibration_target = (
            CalibrationTarget(target_luma=float(target))
            if tolerance is None
            else CalibrationTarget(
                target_luma=float(target), tolerance=float(tolerance)
            )
        )
        worker = AutoCalibrateWorker(session, calibration_target, self)
        worker.finished_ok.connect(self._on_autocalibration_finished)
        worker.failed.connect(self._on_autocalibration_failed)
        worker.progress.connect(self._on_autocalibration_progress)
        worker.finished.connect(self._finish_autocalibration)
        self._autocalib_worker = worker
        self._autocalib_scope = scope
        # Stashed so the outcome handlers can report the band the run was
        # driving toward, not just the luma it ended on.
        self._autocalib_band = (
            float(calibration_target.target_luma),
            float(calibration_target.tolerance),
        )
        self.update_start_enabled()
        self.statusBar().showMessage(self._t("autocalib_running"))
        worker.start()

    def _on_autocalibration_progress(self, iteration, phase, luma, error) -> None:
        # Log only. A status bar that redraws twenty times in four seconds
        # reads as a fault rather than as progress.
        self._logger.debug(
            "auto-calibration step %s (%s): luma %.1f, error %.1f",
            iteration, phase, luma, error,
        )

    def _on_autocalibration_finished(self, outcome) -> None:
        scope = getattr(self, "_autocalib_scope", None)
        # Marked whatever the outcome: a station that cannot converge must not
        # re-run the loop every time the combos repaint.
        self._last_autocalibrated_scope = scope
        band = getattr(self, "_autocalib_band", (None, None))
        if scope is not None:
            self._last_autocalibration_status = CalibrationStatus(
                scope,
                bool(getattr(outcome, "success", False)),
                str(getattr(outcome.reason, "value", outcome.reason)),
                float(outcome.final_luma),
                band[0],
                band[1],
            )

        if not getattr(outcome, "success", False):
            message = self._t(
                "autocalib_not_converged",
                reason=getattr(outcome.reason, "value", outcome.reason),
                luma=f"{outcome.final_luma:.1f}",
            )
            self.log_message(message)
            self.statusBar().showMessage(message)
            self._restore_station_light(scope)
            self._autocalib_result = (False, message)
            return

        if scope is not None:
            self.controller.set_runtime_exposure_override(
                scope, float(outcome.final_exposure)
            )
        # The loop's own LED result, not the file's: re-reading the config
        # here would undo what it just converged on.
        led = int(getattr(outcome, "final_led_brightness", 0) or 0)
        if led > 0:
            self._start_light_keepalive(led)
        else:
            self._stop_light_keepalive()

        message = self._t(
            "autocalib_success",
            luma=f"{outcome.final_luma:.1f}",
            exposure=f"{outcome.final_exposure:.0f}",
            iterations=outcome.iterations,
        )
        self.log_message(message)
        self.statusBar().showMessage(message)
        self._autocalib_result = (True, message)

    def _on_autocalibration_failed(self, message: str) -> None:
        self._last_autocalibrated_scope = getattr(self, "_autocalib_scope", None)
        band = getattr(self, "_autocalib_band", (None, None))
        if self._last_autocalibrated_scope is not None:
            # A crashed run leaves the illumination wherever it stopped, which
            # is no safer than one that ran out of iterations.
            self._last_autocalibration_status = CalibrationStatus(
                self._last_autocalibrated_scope, False, "error", None, band[0], band[1]
            )
        text = self._t("autocalib_error", error=message)
        self.log_message(text)
        self.statusBar().showMessage(text)
        self._restore_station_light(self._last_autocalibrated_scope)
        # A crashed run's exposure is not kept, whatever the hardware holds.
        self._drop_session_exposure()
        self._autocalib_result = (False, text)

    def _finish_autocalibration(self) -> None:
        """Connected to QThread.finished, so it runs on every exit path."""
        self._autocalib_worker = None
        self._autocalib_scope = None
        on_done = getattr(self, "_autocalib_on_done", None)
        result = getattr(self, "_autocalib_result", None)
        self._autocalib_on_done = None
        self._autocalib_result = None
        try:
            self.update_camera_controls()
            self.update_start_enabled()
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("Post-calibration UI refresh failed: %s", exc)
        if on_done is not None:
            # After the worker is gone: the caller may start an inspection.
            on_done(*(result or (False, self._t("autocalib_error", error="no result"))))

    # ------------------------------------------------------------------
    # Helpers used by the window
    # ------------------------------------------------------------------
    def _restore_station_light(self, scope) -> None:
        """Put the configured brightness back after a run that did not land."""
        if scope is None:
            return
        try:
            self._apply_model_light_brightness(*scope)
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("Could not restore station light: %s", exc)

    def _autocalibration_in_progress(self) -> bool:
        return getattr(self, "_autocalib_worker", None) is not None

    def _stop_autocalibration_for_shutdown(
        self, timeout_ms: int = _AUTOCALIB_SHUTDOWN_WAIT_MS
    ) -> bool:
        """Wait out a running loop so its thread is not destroyed mid-step."""
        worker = getattr(self, "_autocalib_worker", None)
        if worker is None:
            return True
        try:
            return bool(worker.wait(timeout_ms))
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("Waiting for auto-calibration failed: %s", exc)
            return False

    def _reset_autocalibration_for_camera_change(self) -> None:
        """A different camera session has measured nothing yet.

        So the line start that exposure belonged to no longer holds either.
        """
        self._drop_session_exposure()
        self._line_start_status = None
