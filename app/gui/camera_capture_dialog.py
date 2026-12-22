"""用相機拍: set the brightness, then a live view and a shutter; nothing is inspected.

What is captured, at which brightness and where it goes is decided in
:mod:`core.services.station_capture`; this is the window around it.

The engineer puts a board in the fixture and presses 自動調整曝光: the exposure
is driven to the target brightness on that board, as 開線校正 does on the
golden sample. Only then does the shutter open, and every photo of the session
is taken at that one exposure. A changed target closes the shutter until the
exposure is driven to it; the first photo fixes the target for the session.

One worker thread owns the camera while the window is open. The window only
asks it to adjust, to take the next frame or to stop (flags behind a lock) and
hears back through queued signals, so the camera is never touched from two
threads. The window is modal, so no inspection can start while it is open.

A press saves the first frame whose grab *began after* the press. A frame
already on its way when the button went down may show the board before it
settled, or the hand that placed it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QShortcut,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.calibration_dialog import _frame_to_pixmap
from app.gui.i18n import normalize_language
from core.services.new_model_job import MIN_LABELLED_IMAGES
from core.services.station_capture import (
    BrightnessReading,
    BrightnessTarget,
    ExposureAdjustment,
    SavedCapture,
    StationCaptureError,
    StationCaptureSession,
    measure_brightness,
)

logger = logging.getLogger(__name__)

#: How often the live view is refreshed; the camera itself runs faster.
PREVIEW_INTERVAL_S = 0.2
#: The live view is sent at this width, so the window thread never scales a
#: 6-megapixel frame.
PREVIEW_WIDTH = 960
#: Empty grabs in a row before the session is given up as lost.
MAX_EMPTY_GRABS = 5

SaveFrame = Callable[[np.ndarray], SavedCapture]


class CaptureWorker(QThread):
    """Applies the starting settings, then adjusts and grabs until told to stop."""

    prepared = pyqtSignal()
    preview_ready = pyqtSignal(object, object)  # small frame, BrightnessReading
    adjust_step = pyqtSignal(int, float)  # iteration, measured luma
    adjusted = pyqtSignal(object)  # ExposureAdjustment, successful or not
    captured = pyqtSignal(object)  # SavedCapture
    capture_failed = pyqtSignal(str)  # one photo could not be saved; the session goes on
    failed = pyqtSignal(str)  # the session cannot go on

    def __init__(self, session: StationCaptureSession, save_frame: SaveFrame, parent=None) -> None:
        super().__init__(parent)
        self._session = session
        self._save_frame = save_frame
        self._stop = threading.Event()
        self._request_lock = threading.Lock()
        self._requested_at: float | None = None
        self._adjust_target: BrightnessTarget | None = None

    def request_capture(self) -> None:
        with self._request_lock:
            if self._requested_at is None:
                self._requested_at = time.monotonic()

    def request_adjust(self, target: BrightnessTarget) -> None:
        with self._request_lock:
            self._adjust_target = target
            self._requested_at = None

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        try:
            self._session.prepare()
            self.prepared.emit()
            self._grab_until_stopped()
        except StationCaptureError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - thread boundary: logged and reported
            logger.exception("Camera capture session failed")
            self.failed.emit(str(exc))

    def _grab_until_stopped(self) -> None:
        last_preview = 0.0
        empty_grabs = 0
        while not self._stop.is_set():
            self._adjust_if_requested()
            started = time.monotonic()
            frame = self._session.grab()
            if frame is None:
                empty_grabs += 1
                if empty_grabs >= MAX_EMPTY_GRABS:
                    raise StationCaptureError(f"相機連續 {MAX_EMPTY_GRABS} 次沒有回傳畫面")
                continue
            empty_grabs = 0
            if self._take_request_begun_before(started):
                self._save(frame)
            if started - last_preview >= PREVIEW_INTERVAL_S:
                last_preview = started
                self.preview_ready.emit(_preview_frame(frame), measure_brightness(frame, step=4))

    def _adjust_if_requested(self) -> None:
        with self._request_lock:
            target, self._adjust_target = self._adjust_target, None
        if target is None:
            return
        result = self._session.adjust_to(
            target, on_step=lambda iteration, _phase, luma, _error: self.adjust_step.emit(iteration, luma)
        )
        self.adjusted.emit(result)

    def _take_request_begun_before(self, grab_started: float) -> bool:
        with self._request_lock:
            if self._requested_at is None or grab_started < self._requested_at:
                return False
            self._requested_at = None
            return True

    def _save(self, frame: np.ndarray) -> None:
        if not self._session.adjusted:
            self.capture_failed.emit("請先按「自動調整曝光」")
            return
        try:
            saved = self._save_frame(frame)
        except StationCaptureError as exc:
            self.capture_failed.emit(str(exc))
            return
        self.captured.emit(saved)


def _preview_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= PREVIEW_WIDTH:
        return frame.copy()
    scale = PREVIEW_WIDTH / float(width)
    return cv2.resize(frame, (PREVIEW_WIDTH, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


_T: dict[str, dict[str, str]] = {
    "zh": {
        "title": "用相機拍：{scope}",
        "waiting": "正在套用拍照設定…",
        "target": "目標亮度",
        "tolerance": "± {tolerance:g}",
        "target_locked": "（{why}，不可改）",
        "locked_product": "這個產品開線用的目標",
        "locked_draft": "這個工作先前的照片用的目標",
        "adjust": "自動調整曝光",
        "adjust_first": "先放一片板子，按「自動調整曝光」把亮度調到目標，調好才能拍。整批都用調好的曝光。",
        "adjusting": "調整中…第 {step} 步，亮度 {luma:.1f}",
        "adjust_ok": "已調到亮度 {luma:.1f}（目標 {target:g}），曝光 {exposure:.0f} µs・增益 {gain:g}。可以開始拍。",
        "adjust_failed": "調不到目標亮度（{reason}，最後亮度 {luma:.1f}，曝光 {exposure:.0f} µs）。換一片板子或改目標後再試。",
        "target_changed": "目標亮度改了，請重新按「自動調整曝光」。",
        "start_settings": "起始曝光 {exposure:.0f} µs・增益 {gain:g}",
        "brightness": "亮度 {luma:.0f}・到頂畫素 {clipped:.1f}%（產線正常約 46、2%）",
        "overexposed": "過曝：{clipped:.0f}% 的畫素亮到頂，細節會消失。",
        "too_dark": "太暗：平均亮度只有 {luma:.0f}。",
        "hint": "最好每張換一片板子。板子不夠時，同一片要拿起來重新放再拍，不要原地連拍。"
        "同一片拍太多張，報告的分數會比上線後實際的好。至少要 {minimum} 張標註好的照片；空白鍵也能拍。",
        "shoot": "拍照",
        "done": "完成",
        "count_none": "還沒拍",
        "count": "已拍 {count} 張，存在 {folder}",
        "saved_warning": "（最後一張亮度異常，建議刪掉重拍）",
        "capture_failed": "這張沒存成：{error}",
        "failed": "相機無法拍照：{error}",
    },
    "en": {
        "title": "Take photos: {scope}",
        "waiting": "Applying the capture settings...",
        "target": "Target brightness",
        "tolerance": "± {tolerance:g}",
        "target_locked": " ({why}; fixed)",
        "locked_product": "this product's line-start target",
        "locked_draft": "the target of this job's earlier photos",
        "adjust": "Adjust exposure",
        "adjust_first": "Put a board in the fixture and press Adjust exposure to bring it to the target; "
        "photos are taken only after that, all at the adjusted exposure.",
        "adjusting": "Adjusting... step {step}, brightness {luma:.1f}",
        "adjust_ok": "At brightness {luma:.1f} (target {target:g}), exposure {exposure:.0f} µs, gain {gain:g}. "
        "Ready to take photos.",
        "adjust_failed": "Could not reach the target ({reason}; last brightness {luma:.1f}, exposure {exposure:.0f} µs). "
        "Try another board or another target.",
        "target_changed": "The target changed; press Adjust exposure again.",
        "start_settings": "Starting exposure {exposure:.0f} µs, gain {gain:g}",
        "brightness": "Brightness {luma:.0f}, clipped {clipped:.1f}% (normal on the line: ~46, 2%)",
        "overexposed": "Overexposed: {clipped:.0f}% of the pixels are clipped and lose detail.",
        "too_dark": "Too dark: mean brightness {luma:.0f}.",
        "hint": "Best: another board for every photo. Too few boards? Take the board out and put it back before the "
        "next photo; do not shoot it again where it lies. Many photos of one board make the report's score better "
        "than the line will see. At least {minimum} labelled photos are needed; Space also takes a photo.",
        "shoot": "Take photo",
        "done": "Done",
        "count_none": "No photos yet",
        "count": "{count} taken, saved in {folder}",
        "saved_warning": " (the last one's brightness is off; consider retaking it)",
        "capture_failed": "This photo was not saved: {error}",
        "failed": "The camera cannot take photos: {error}",
    },
}


class CameraCaptureDialog(QDialog):
    """Target brightness, live view, a shutter, and the list of what was saved."""

    def __init__(
        self,
        *,
        session: StationCaptureSession,
        save_frame: SaveFrame,
        target: BrightnessTarget,
        scope_text: str,
        locked_reason: str = "product",
        language: str = "en",
        parent: QWidget | None = None,
        worker: CaptureWorker | None = None,
    ) -> None:
        super().__init__(parent)
        self._language = normalize_language(language)
        self._session = session
        self._target = target
        self._locked_reason = locked_reason
        self.saved: list[SavedCapture] = []
        #: The last successful adjustment; what the photos were taken at.
        self.adjustment: ExposureAdjustment | None = None
        self._prepared = False
        self._adjusting = False
        self._session_failed = False
        self.setWindowTitle(self._text("title").format(scope=scope_text))
        self.setMinimumSize(900, 760)
        self.setFocusPolicy(Qt.StrongFocus)
        self._build()
        self._show_start_settings()
        self._worker = worker or CaptureWorker(session, save_frame, self)
        self._worker.prepared.connect(self._on_prepared)
        self._worker.preview_ready.connect(self._on_preview)
        self._worker.adjust_step.connect(self._on_adjust_step)
        self._worker.adjusted.connect(self._on_adjusted)
        self._worker.captured.connect(self._on_captured)
        self._worker.capture_failed.connect(self._on_capture_failed)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()
        self._sync_controls()

    # -- building ------------------------------------------------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        self.preview_label = QLabel(self)
        self.preview_label.setMinimumSize(640, 427)
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet(
            f"background-color:{theme.IMAGE_BACKDROP};color:{theme.IMAGE_BACKDROP_TEXT};"
            f"border:1px solid {theme.IMAGE_BACKDROP_BORDER};"
        )
        self.preview_label.setText(self._text("waiting"))
        layout.addWidget(self.preview_label, 1)
        layout.addLayout(self._build_target_row())
        self.adjust_label = QLabel(self._text("adjust_first"), self)
        self.adjust_label.setWordWrap(True)
        layout.addWidget(self.adjust_label)
        self.settings_label = QLabel(self)
        self.settings_label.setWordWrap(True)
        self.settings_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        layout.addWidget(self.settings_label)
        self.brightness_label = QLabel(self)
        self.brightness_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        layout.addWidget(self.brightness_label)
        self.warning_label = QLabel(self)
        self.warning_label.setWordWrap(True)
        self.warning_label.hide()
        layout.addWidget(self.warning_label)
        # What to photograph decides whether the report can be trusted, so it is
        # a box next to the shutter, not grey small print among the readings.
        self.hint_label = QLabel(self._text("hint").format(minimum=MIN_LABELLED_IMAGES), self)
        self.hint_label.setWordWrap(True)
        self._set_tone(self.hint_label, "info")
        layout.addWidget(self.hint_label)
        layout.addLayout(self._build_shutter_row())

        # Space is the shutter, as it starts an inspection on the main screen;
        # no button may take focus, or Space would press that button instead.
        for button in (self.adjust_button, self.shoot_button, self.done_button):
            button.setFocusPolicy(Qt.NoFocus)
            button.setAutoDefault(False)
            button.setDefault(False)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.take_photo)

    def _build_target_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel(self._text("target"), self))
        self.target_spin = QDoubleSpinBox(self)
        self.target_spin.setRange(5.0, 250.0)
        self.target_spin.setDecimals(1)
        self.target_spin.setSingleStep(1.0)
        self.target_spin.setKeyboardTracking(False)
        self.target_spin.setValue(self._target.target_luma)
        self.target_spin.valueChanged.connect(self._on_target_changed)
        row.addWidget(self.target_spin)
        tolerance = self._text("tolerance").format(tolerance=self._target.tolerance)
        if self._target.locked:
            why = self._text("locked_draft" if self._locked_reason == "draft" else "locked_product")
            tolerance += self._text("target_locked").format(why=why)
        self.tolerance_label = QLabel(tolerance, self)
        self.tolerance_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        row.addWidget(self.tolerance_label)
        row.addStretch(1)
        self.adjust_button = QPushButton(self._text("adjust"), self)
        self.adjust_button.setObjectName("primaryAction")
        self.adjust_button.setMinimumHeight(40)
        self.adjust_button.clicked.connect(self.adjust_exposure)
        row.addWidget(self.adjust_button)
        return row

    def _build_shutter_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.count_label = QLabel(self._text("count_none"), self)
        self.count_label.setWordWrap(True)
        self.count_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.count_label, 1)
        self.shoot_button = QPushButton(self._text("shoot"), self)
        self.shoot_button.setObjectName("primaryAction")
        self.shoot_button.setMinimumSize(160, 48)
        self.shoot_button.clicked.connect(self.take_photo)
        row.addWidget(self.shoot_button)
        self.done_button = QPushButton(self._text("done"), self)
        self.done_button.setObjectName("secondaryAction")
        self.done_button.setMinimumHeight(48)
        self.done_button.clicked.connect(self.accept)
        row.addWidget(self.done_button)
        return row

    def _show_start_settings(self) -> None:
        settings = self._session.settings
        self.settings_label.setText(
            self._text("start_settings").format(exposure=settings.exposure_time, gain=settings.gain)
        )

    # -- state ---------------------------------------------------------------------

    def current_target(self) -> BrightnessTarget:
        return BrightnessTarget(
            target_luma=float(self.target_spin.value()),
            tolerance=self._target.tolerance,
            locked=self._target.locked,
        )

    def _ready_to_shoot(self) -> bool:
        adjustment = self.adjustment
        return (
            self._prepared
            and not self._session_failed
            and not self._adjusting
            and adjustment is not None
            and adjustment.target.target_luma == float(self.target_spin.value())
        )

    def _sync_controls(self) -> None:
        live = self._prepared and not self._session_failed
        self.adjust_button.setEnabled(live and not self._adjusting)
        self.target_spin.setEnabled(live and not self._adjusting and not self._target.locked and not self.saved)
        self.shoot_button.setEnabled(self._ready_to_shoot())

    # -- actions -------------------------------------------------------------------

    def adjust_exposure(self) -> None:
        if not self.adjust_button.isEnabled():
            return
        self._adjusting = True
        self.adjust_label.setText(self._text("adjusting").format(step=0, luma=0.0))
        self._set_tone(self.adjust_label, "info")
        self._worker.request_adjust(self.current_target())
        self._sync_controls()

    def take_photo(self) -> None:
        if self._ready_to_shoot():
            self._worker.request_capture()

    def done(self, result: int) -> None:  # noqa: D102 - stop the camera before closing
        self._stop_worker()
        super().done(result)

    def _stop_worker(self) -> None:
        worker = self._worker
        worker.stop()
        if worker.isRunning() and not worker.wait(5000):
            logger.error("Camera capture worker did not stop within 5 s")

    # -- worker signals --------------------------------------------------------------

    def _on_prepared(self) -> None:
        self._prepared = True
        self._sync_controls()

    def _on_target_changed(self, _value: float) -> None:
        if self.adjustment is not None and not self._ready_to_shoot():
            self.adjust_label.setText(self._text("target_changed"))
            self._set_tone(self.adjust_label, "warn")
        self._sync_controls()

    def _on_adjust_step(self, step: int, luma: float) -> None:
        self.adjust_label.setText(self._text("adjusting").format(step=step, luma=luma))

    def _on_adjusted(self, result: ExposureAdjustment) -> None:
        self._adjusting = False
        values = {
            "luma": result.final_luma,
            "target": result.target.target_luma,
            "exposure": result.exposure_time,
            "gain": result.gain,
            "reason": result.reason,
        }
        if result.success:
            self.adjustment = result
            self.adjust_label.setText(self._text("adjust_ok").format(**values))
            self._set_tone(self.adjust_label, "ok")
            self.setFocus()  # Space shoots, not the target box
        else:
            self.adjustment = None
            self.adjust_label.setText(self._text("adjust_failed").format(**values))
            self._set_tone(self.adjust_label, "ng")
        self._sync_controls()

    def _on_preview(self, frame: np.ndarray, reading: BrightnessReading) -> None:
        pixmap = _frame_to_pixmap(frame, self.preview_label.size())
        if pixmap is not None:
            self.preview_label.setPixmap(pixmap)
        self.brightness_label.setText(
            self._text("brightness").format(luma=reading.mean_luma, clipped=reading.clipped_fraction * 100)
        )
        self._show_brightness_warning(reading)

    def _show_brightness_warning(self, reading: BrightnessReading) -> None:
        verdict = reading.verdict
        if verdict == "ok":
            self.warning_label.hide()
            return
        self._set_tone(self.warning_label, "warn")
        self.warning_label.setText(
            self._text(verdict).format(luma=reading.mean_luma, clipped=reading.clipped_fraction * 100)
        )
        self.warning_label.show()

    def _on_captured(self, saved: SavedCapture) -> None:
        self.saved.append(saved)
        text = self._text("count").format(count=len(self.saved), folder=saved.image_path.parent)
        if saved.brightness.verdict != "ok":
            text += self._text("saved_warning")
        self.count_label.setText(text)
        self._sync_controls()

    def _on_capture_failed(self, message: str) -> None:
        self._set_tone(self.warning_label, "ng")
        self.warning_label.setText(self._text("capture_failed").format(error=message))
        self.warning_label.show()

    def _on_failed(self, message: str) -> None:
        self._session_failed = True
        self._adjusting = False
        self._set_tone(self.warning_label, "ng")
        self.warning_label.setText(self._text("failed").format(error=message))
        self.warning_label.show()
        self._sync_controls()

    # -- helpers -----------------------------------------------------------------------

    @staticmethod
    def _set_tone(label: QLabel, tone_name: str) -> None:
        palette = theme.tone(tone_name)
        label.setStyleSheet(
            f"background:{palette.soft};color:{palette.on_soft};border:1px solid {palette.border};"
            "border-radius:6px;padding:8px 12px;"
        )

    def _text(self, key: str) -> str:
        return _T[self._language].get(key, _T["en"].get(key, key))

    @property
    def saved_paths(self) -> list[Path]:
        return [saved.image_path for saved in self.saved]

    @property
    def camera_in_use(self) -> bool:
        """Whether the worker still holds the camera (it did not stop in time)."""
        return self._worker.isRunning()
