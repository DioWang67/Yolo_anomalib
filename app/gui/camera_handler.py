"""Mixin that handles all camera-related UI interactions."""

from __future__ import annotations

import time

from PyQt5.QtWidgets import QMessageBox

from app.gui.i18n import tr


class CameraHandlerMixin:
    """Camera control methods extracted from DetectionSystemGUI.

    Connecting or dropping the camera also ends the session exposure measured
    against the old one, and with it the line start, so the host must supply
    ``AutoCalibrationHandlerMixin``'s
    ``_reset_autocalibration_for_camera_change`` and ``LineStartHandlerMixin``'s
    ``_station_context_changed`` and ``_line_start_blocks_inspection``.
    """

    def _t(self, key: str, **kwargs: object) -> str:
        text = tr(getattr(self, "current_language", "en"), key)
        return text.format(**kwargs) if kwargs else text

    def _set_camera_status(self, state: str) -> None:
        indicator = getattr(self, "camera_status_indicator", None)
        if indicator is not None:
            indicator.set_state(state)

    def _sync_camera_status(
        self,
        *,
        camera_connected: bool,
        running: bool,
    ) -> None:
        """Reconcile durable UI state without downgrading a verified frame."""
        indicator = getattr(self, "camera_status_indicator", None)
        if indicator is None:
            return
        indicator.set_reconnect_allowed(not running)
        state = indicator.state
        if camera_connected:
            if state in {
                "connecting",
                "reconnecting",
                "unavailable",
                "lost",
                "disconnected",
            }:
                indicator.set_state("connected")
            return
        if state in {"connected", "ready"}:
            indicator.set_state("unavailable")

    def update_camera_controls(self) -> None:
        """Sync camera-related widgets with the current connection state."""
        try:
            running = self.is_detection_running()
            camera_connected = False
            if self.controller.has_system():
                now = time.monotonic()
                if now - getattr(self, "_camera_check_ts", 0) > 2.0:
                    self._camera_connected_cache = self.controller.is_camera_connected()
                    self._camera_check_ts = now
                camera_connected = getattr(self, "_camera_connected_cache", False)

            if getattr(self, "reconnect_camera_btn", None):
                self.reconnect_camera_btn.setEnabled(not running)
            if getattr(self, "disconnect_camera_btn", None):
                self.disconnect_camera_btn.setEnabled(camera_connected and not running)
            if getattr(self, "use_camera_chk", None):
                if not camera_connected and self.use_camera_chk.isChecked():
                    self.use_camera_chk.blockSignals(True)
                    self.use_camera_chk.setChecked(False)
                    self.use_camera_chk.blockSignals(False)
                self.use_camera_chk.setEnabled(camera_connected and not running)
            auto_mode_chk = getattr(self, "auto_mode_chk", None)
            if auto_mode_chk is not None and not auto_mode_chk.isChecked():
                auto_mode_chk.setEnabled(camera_connected and not running)
            # Enable image-file controls when not in camera mode, regardless of
            # whether a camera is physically connected.  Previously this branch
            # only ran when the camera was disconnected, leaving pick_image_btn
            # permanently disabled after the first camera-mode inspection.
            use_cam_checked = (
                getattr(self, "use_camera_chk", None) is not None
                and self.use_camera_chk.isChecked()
            )
            if not camera_connected or (not use_cam_checked and not running):
                if getattr(self, "pick_image_btn", None):
                    self.pick_image_btn.setEnabled(True)
                if getattr(self, "clear_image_btn", None):
                    self.clear_image_btn.setEnabled(
                        bool(getattr(self, "selected_image_path", None))
                    )
            self._sync_camera_status(
                camera_connected=camera_connected,
                running=running,
            )
        except Exception:
            pass

    def handle_reconnect_camera(self) -> None:
        """Manually reconnect the camera via the detection system."""
        if self.is_detection_running():
            QMessageBox.warning(
                self,
                self._t("camera_action_title"),
                self._t("camera_stop_before_reconnect"),
            )
            return
        if not self.controller.has_system():
            self.init_system()
            if not self.controller.has_system():
                return
        self._set_camera_status("reconnecting")
        self.log_message(self._t("camera_reconnecting"))
        # A different camera session has measured nothing yet, so the exposure
        # the last one converged on stops applying here rather than lingering.
        self._reset_autocalibration_for_camera_change()
        try:
            success = self.controller.reconnect_camera()
        except Exception as exc:
            self._set_camera_status("unavailable")
            self.log_message(self._t("camera_reconnect_failed_log", error=exc))
            QMessageBox.critical(
                self,
                self._t("camera_error_title"),
                self._t("camera_reconnect_failed", error=exc),
            )
        else:
            if success:
                self._set_camera_status("connected")
                self.log_message(self._t("camera_reconnect_success_log"))
                QMessageBox.information(
                    self,
                    self._t("camera_status_title"),
                    self._t("camera_reconnect_success"),
                )
                if getattr(self, "use_camera_chk", None):
                    self.use_camera_chk.blockSignals(True)
                    self.use_camera_chk.setChecked(True)
                    self.use_camera_chk.blockSignals(False)
                    self.on_use_camera_toggled(True)
            else:
                self._set_camera_status("unavailable")
                self.log_message(self._t("camera_reconnect_failed_log", error=""))
                QMessageBox.critical(
                    self,
                    self._t("camera_error_title"),
                    self._t("camera_reconnect_check"),
                )
        self._camera_check_ts = 0
        self.update_camera_controls()
        self._station_context_changed("camera_reconnect")

    def handle_disconnect_camera(self) -> None:
        """Allow the operator to disconnect the camera manually."""
        if self.is_detection_running():
            QMessageBox.warning(
                self,
                self._t("camera_action_title"),
                self._t("camera_stop_before_disconnect"),
            )
            return
        if not self.controller.has_system():
            QMessageBox.information(
                self,
                self._t("camera_status_title"),
                self._t("system_uninitialized"),
            )
            return
        self.log_message(self._t("camera_disconnecting"))
        self._reset_autocalibration_for_camera_change()
        disconnect_succeeded = False
        try:
            self.controller.disconnect_camera()
            disconnect_succeeded = True
            self.log_message(self._t("camera_disconnected_log"))
            QMessageBox.information(
                self,
                self._t("camera_status_title"),
                self._t("camera_disconnected"),
            )
        except Exception as exc:
            self.log_message(self._t("camera_disconnect_failed_log", error=exc))
            QMessageBox.critical(
                self,
                self._t("camera_error_title"),
                self._t("camera_disconnect_failed", error=exc),
            )
        if disconnect_succeeded and getattr(self, "use_camera_chk", None):
            self.use_camera_chk.blockSignals(True)
            self.use_camera_chk.setChecked(False)
            self.use_camera_chk.blockSignals(False)
            self.on_use_camera_toggled(False)
        if disconnect_succeeded:
            self._set_camera_status("disconnected")
        self._camera_check_ts = 0
        self.update_camera_controls()

    def on_use_camera_toggled(self, checked: bool) -> None:
        """Switch between camera mode and static-image mode."""
        try:
            if self.is_detection_running():
                return
            camera_ready = (
                self.controller.is_camera_connected()
                if self.controller.has_system()
                else False
            )
            if checked:
                if not camera_ready:
                    QMessageBox.warning(
                        self,
                        self._t("camera_unavailable_title"),
                        self._t("camera_unavailable"),
                    )
                    if getattr(self, "use_camera_chk", None):
                        self.use_camera_chk.blockSignals(True)
                        self.use_camera_chk.setChecked(False)
                        self.use_camera_chk.blockSignals(False)
                    self.log_message(self._t("camera_mode_failed"))
                    return
                self.selected_image_path = None
                if getattr(self, "pick_image_btn", None):
                    self.pick_image_btn.setEnabled(False)
                if getattr(self, "clear_image_btn", None):
                    self.clear_image_btn.setEnabled(False)
                if getattr(self, "image_path_label", None):
                    self.image_path_label.setText(self._t("camera_input"))
                indicator = getattr(self, "camera_status_indicator", None)
                if indicator is None or indicator.state != "ready":
                    self._set_camera_status("connected")
            else:
                self._set_camera_status("image_mode")
                if getattr(self, "pick_image_btn", None):
                    self.pick_image_btn.setEnabled(True)
                if getattr(self, "clear_image_btn", None):
                    self.clear_image_btn.setEnabled(bool(self.selected_image_path))
                if not self.selected_image_path and getattr(self, "image_path_label", None):
                    self.image_path_label.setText(self._t("select_image_or_camera"))
        except Exception:
            if checked:
                self._set_camera_status("unavailable")
            pass
        finally:
            try:
                self.update_camera_controls()
            except Exception:
                pass

    def _on_camera_disconnected(self) -> None:
        """Camera disconnected mid-pipeline and starts recovery."""
        try:
            self.controller.bridge.end_run(getattr(self, "_run_generation", None))
            self._run_generation += 1
            self._shutdown_in_progress = True
        except Exception:
            pass
        self._set_camera_status("lost")
        self.log_message(self._t("camera_lost_log"))
        self.stats_timer.stop()
        self._shutdown_worker = self.controller.build_shutdown_worker()
        self._shutdown_worker.shutdown_complete.connect(self._on_camera_lost_pipeline_stopped)
        self._shutdown_worker.start()

    def _on_camera_lost_pipeline_stopped(self) -> None:
        """Pipeline fully stopped after camera loss, then show reconnect dialog."""
        self._reset_ui_state()
        reply = QMessageBox.question(
            self,
            self._t("camera_lost_title"),
            self._t("camera_lost_prompt"),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Yes:
            self.handle_reconnect_camera()
            if self.controller.has_system() and self.controller.is_camera_connected():
                if self._line_start_blocks_inspection():
                    # A new camera session: its exposure was never fitted to
                    # the golden sample, so production waits for 開線校正.
                    self.log_message(self._t("line_start_blocks_start"))
                    self.update_start_enabled()
                    return
                self.log_message(self._t("camera_restarted"))
                self.start_detection()
            else:
                self.log_message(self._t("camera_manual_check"))
        else:
            self.log_message(self._t("camera_reconnect_canceled"))
