"""用相機拍 window: brightness first, then the shutter; a fake camera, real threads and files."""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

from app.gui import theme  # noqa: E402
from app.gui.camera_capture_dialog import CameraCaptureDialog  # noqa: E402
from core.services.new_model_job import MIN_LABELLED_IMAGES  # noqa: E402
from core.services.station_capture import (  # noqa: E402
    SOURCE_STATION_DEFAULT,
    BrightnessTarget,
    CaptureSettings,
    StationCaptureError,
    StationCaptureSession,
    save_capture,
)

#: The Cable1 board in the fixture read luma 110 at 51170 us on 2026-12-18.
LUMA_PER_US = 110.0 / 51170.0


class FakeCamera:
    """Frame brightness follows the exposure; each grab takes a short exposure."""

    def __init__(self, *, accept_exposure=True, empty=False, exposure_max=200000.0, scene=1.0):
        self.accept_exposure = accept_exposure
        self.empty = empty
        self.exposure_max = exposure_max
        self.scene = scene
        self.exposure = None

    def set_exposure(self, value):
        if self.accept_exposure:
            self.exposure = value
        return self.accept_exposure

    def set_gain(self, value):
        return True

    def get_exposure(self):
        return self.exposure

    def get_exposure_range(self):
        return {"current": self.exposure, "min": 20.0, "max": self.exposure_max}

    def clear_image_buffer(self):
        return True

    def capture_frame(self, timeout_ms=None):
        time.sleep(0.005)
        if self.empty:
            return None
        level = round(min(255.0, (self.exposure or 0.0) * LUMA_PER_US * self.scene))
        return np.full((120, 160, 3), level, dtype=np.uint8)


def _settings():
    return CaptureSettings(exposure_time=51170.0, gain=23.0, jpeg_quality=95, source=SOURCE_STATION_DEFAULT)


def _dialog(qtbot, tmp_path, camera, *, target=None, save_frame=None, locked_reason="product", language="zh"):
    session = StationCaptureSession(camera, _settings(), sleep=lambda _s: None)
    saver = save_frame or (
        lambda frame: save_capture(
            frame,
            tmp_path,
            product="DemoPCB",
            area="A",
            settings=session.settings,
            captured_at=datetime.now(),
            target=session.target,
        )
    )
    dialog = CameraCaptureDialog(
        session=session,
        save_frame=saver,
        target=target or BrightnessTarget(46.0, 1.0),
        scope_text="DemoPCB · A",
        locked_reason=locked_reason,
        language=language,
    )
    qtbot.addWidget(dialog)
    return dialog


def _adjusted(qtbot, dialog):
    qtbot.waitUntil(dialog.adjust_button.isEnabled, timeout=3000)
    dialog.adjust_exposure()
    qtbot.waitUntil(dialog.shoot_button.isEnabled, timeout=5000)


def test_the_shutter_stays_closed_until_the_brightness_is_set(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera())
    qtbot.waitUntil(dialog.adjust_button.isEnabled, timeout=3000)

    assert not dialog.shoot_button.isEnabled()
    dialog.take_photo()
    qtbot.wait(100)
    assert dialog.saved == []
    assert "自動調整曝光" in dialog.adjust_label.text()
    dialog.reject()


def test_adjusting_brings_the_board_to_the_target_and_opens_the_shutter(qtbot, tmp_path):
    camera = FakeCamera()
    dialog = _dialog(qtbot, tmp_path, camera)

    _adjusted(qtbot, dialog)

    assert dialog.adjustment.success
    assert abs(dialog.adjustment.final_luma - 46.0) <= 1.0
    assert "已調到亮度" in dialog.adjust_label.text()
    assert camera.exposure < 25000, "driven down from the 51170 us default"
    dialog.reject()


def test_photos_are_taken_at_the_adjusted_exposure_and_counted(qtbot, tmp_path):
    camera = FakeCamera()
    dialog = _dialog(qtbot, tmp_path, camera)
    _adjusted(qtbot, dialog)

    dialog.take_photo()
    qtbot.waitUntil(lambda: len(dialog.saved) == 1, timeout=3000)
    dialog.take_photo()
    qtbot.waitUntil(lambda: len(dialog.saved) == 2, timeout=3000)
    dialog.accept()

    assert all(path.is_file() for path in dialog.saved_paths)
    assert "已拍 2 張" in dialog.count_label.text()
    assert all(abs(saved.brightness.mean_luma - 46.0) <= 1.5 for saved in dialog.saved)
    assert not dialog.camera_in_use, "closing stops the camera thread"


def test_a_changed_target_closes_the_shutter_until_adjusted_again(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera())
    _adjusted(qtbot, dialog)

    dialog.target_spin.setValue(60.0)

    assert not dialog.shoot_button.isEnabled()
    assert "重新" in dialog.adjust_label.text()
    dialog.adjust_exposure()
    qtbot.waitUntil(dialog.shoot_button.isEnabled, timeout=5000)
    assert dialog.adjustment.target.target_luma == 60.0
    dialog.reject()


def test_the_first_photo_fixes_the_target_for_the_session(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera())
    _adjusted(qtbot, dialog)
    assert dialog.target_spin.isEnabled()

    dialog.take_photo()
    qtbot.waitUntil(lambda: len(dialog.saved) == 1, timeout=3000)

    assert not dialog.target_spin.isEnabled()
    dialog.reject()


def test_a_recorded_target_is_shown_and_cannot_be_changed(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera(), target=BrightnessTarget(52.0, 2.0, locked=True))
    qtbot.waitUntil(dialog.adjust_button.isEnabled, timeout=3000)

    assert dialog.target_spin.value() == 52.0
    assert not dialog.target_spin.isEnabled()
    assert "不可改" in dialog.tolerance_label.text()
    dialog.reject()


def test_a_target_out_of_reach_says_so_and_keeps_the_shutter_closed(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera(exposure_max=10000.0))
    qtbot.waitUntil(dialog.adjust_button.isEnabled, timeout=3000)

    dialog.adjust_exposure()
    qtbot.waitUntil(lambda: "調不到" in dialog.adjust_label.text(), timeout=5000)

    assert not dialog.shoot_button.isEnabled()
    assert dialog.adjustment is None
    assert dialog.adjust_button.isEnabled(), "another board or target can be tried"
    dialog.reject()


def test_the_live_view_shows_the_frame_and_its_brightness(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera())

    qtbot.waitUntil(lambda: dialog.preview_label.pixmap() is not None, timeout=3000)
    qtbot.waitUntil(lambda: "亮度 110" in dialog.brightness_label.text(), timeout=3000)
    assert "起始曝光 51170" in dialog.settings_label.text()
    dialog.reject()


def test_an_overexposed_view_warns(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera(scene=3.0))

    qtbot.waitUntil(lambda: not dialog.warning_label.isHidden(), timeout=3000)
    assert "過曝" in dialog.warning_label.text()
    dialog.reject()


def test_a_refused_exposure_keeps_everything_off(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera(accept_exposure=False))

    qtbot.waitUntil(lambda: "相機無法拍照" in dialog.warning_label.text(), timeout=3000)
    assert not dialog.shoot_button.isEnabled()
    assert not dialog.adjust_button.isEnabled()
    dialog.reject()


def test_a_camera_that_stops_sending_frames_ends_the_session(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera(empty=True))

    qtbot.waitUntil(lambda: "沒有回傳畫面" in dialog.warning_label.text(), timeout=3000)
    assert not dialog.shoot_button.isEnabled()
    dialog.reject()


def test_one_photo_that_cannot_be_saved_does_not_end_the_session(qtbot, tmp_path):
    calls = {"count": 0}

    def flaky_save(frame):
        calls["count"] += 1
        if calls["count"] == 1:
            raise StationCaptureError("disk full")
        return save_capture(
            frame, tmp_path, product="DemoPCB", area="A", settings=_settings(), captured_at=datetime.now()
        )

    dialog = _dialog(qtbot, tmp_path, FakeCamera(), save_frame=flaky_save)
    _adjusted(qtbot, dialog)

    dialog.take_photo()
    qtbot.waitUntil(lambda: "沒存成" in dialog.warning_label.text(), timeout=3000)
    assert dialog.shoot_button.isEnabled()
    dialog.take_photo()
    qtbot.waitUntil(lambda: len(dialog.saved) == 1, timeout=3000)
    dialog.accept()


# -- what to photograph ----------------------------------------------------------------


def test_the_hint_asks_for_different_boards_and_says_why(qtbot, tmp_path):
    """Two photos of one board can land on both sides of the train/test split,
    and nothing downstream can tell; the report's score then runs high. The
    window is the only place that can say so before the photos exist."""
    dialog = _dialog(qtbot, tmp_path, FakeCamera())

    text = dialog.hint_label.text()
    assert "換一片板子" in text
    assert "重新放" in text, "what to do when there are too few boards"
    assert "分數會比上線後實際的好" in text, "why it matters"
    assert str(MIN_LABELLED_IMAGES) in text
    assert theme.tone("info").border in dialog.hint_label.styleSheet(), "a box, not grey small print"
    assert dialog.hint_label.isVisibleTo(dialog)
    dialog.reject()


def test_the_english_hint_says_the_same(qtbot, tmp_path):
    dialog = _dialog(qtbot, tmp_path, FakeCamera(), language="en")

    text = dialog.hint_label.text()
    assert "another board" in text
    assert "put it back" in text
    assert "score" in text
    assert str(MIN_LABELLED_IMAGES) in text
    dialog.reject()
