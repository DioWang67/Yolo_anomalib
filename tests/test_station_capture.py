"""用相機拍: what a capture is taken at, how it is saved, when the camera is refused."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime

import cv2
import numpy as np
import pytest

from core.services.camera_settle import SETTLE_FRAMES
from core.services.station_capture import (
    CAPTURES_DIRNAME,
    DEFAULT_TARGET_LUMA,
    DEFAULT_TARGET_TOLERANCE,
    OVEREXPOSED_CLIPPED_FRACTION,
    SOURCE_BRIGHTNESS_TARGET,
    SOURCE_PRODUCT_CONFIG,
    SOURCE_STATION_DEFAULT,
    BrightnessTarget,
    CaptureSettings,
    StationCaptureError,
    StationCaptureSession,
    capture_folder,
    measure_brightness,
    resolve_brightness_target,
    resolve_capture_settings,
    save_capture,
)

# The station's global config.yaml and Cable1/A's station config on 2026-12-18.
STATION_DEFAULTS = {"exposure_time": "51170.0000", "gain": "23.0", "jpeg_quality": 95}
CABLE1_CONFIG = {
    "exposure_time": "21453.0000",
    "gain": "23.0",
    "imgsz": [640, 640],
    "calibration": {"target_luma": 46.0, "tolerance": 1.0},
}
#: On 2026-12-18 the Cable1 board in the fixture read luma 110 at 51170 us
#: and 54.6 at 21453 us: about 0.0022 luma per microsecond.
LUMA_PER_US = 110.0 / 51170.0


# -- settings ---------------------------------------------------------------------


def test_a_new_product_starts_from_the_station_defaults():
    settings = resolve_capture_settings(STATION_DEFAULTS, None)

    assert (settings.exposure_time, settings.gain) == (51170.0, 23.0)
    assert settings.source == SOURCE_STATION_DEFAULT
    assert settings.jpeg_quality == 95


def test_an_existing_product_starts_from_its_own_exposure_not_the_cameras_last():
    settings = resolve_capture_settings(STATION_DEFAULTS, CABLE1_CONFIG)

    assert settings.exposure_time == 21453.0
    assert settings.source == SOURCE_PRODUCT_CONFIG


def test_a_product_config_without_camera_keys_falls_back_key_by_key():
    settings = resolve_capture_settings(STATION_DEFAULTS, {"gain": "12"})

    assert (settings.exposure_time, settings.gain) == (51170.0, 12.0)
    assert settings.source == SOURCE_PRODUCT_CONFIG

    untouched = resolve_capture_settings(STATION_DEFAULTS, {"imgsz": [640, 640], "exposure_time": ""})
    assert untouched.exposure_time == 51170.0
    assert untouched.source == SOURCE_STATION_DEFAULT


@pytest.mark.parametrize(
    "defaults",
    [
        {"exposure_time": None, "gain": "23"},
        {"exposure_time": "fast", "gain": "23"},
        {"exposure_time": "0", "gain": "23"},
        {"exposure_time": "51170", "gain": "-1"},
    ],
)
def test_an_unknowable_exposure_refuses_to_capture(defaults):
    with pytest.raises(StationCaptureError):
        resolve_capture_settings(defaults, None)


# -- the brightness target ---------------------------------------------------------


def test_a_new_product_gets_the_stations_validated_target_and_may_change_it():
    target = resolve_brightness_target(None)

    assert (target.target_luma, target.tolerance) == (DEFAULT_TARGET_LUMA, DEFAULT_TARGET_TOLERANCE)
    assert (DEFAULT_TARGET_LUMA, DEFAULT_TARGET_TOLERANCE) == (46.0, 1.0), "Cable1/A's line-start target"
    assert not target.locked


def test_an_existing_product_keeps_its_line_start_target():
    target = resolve_brightness_target(CABLE1_CONFIG)

    assert (target.target_luma, target.tolerance, target.locked) == (46.0, 1.0, True)


def test_a_draft_that_already_has_photos_keeps_their_target():
    """Earlier photos of the same job fix it, even over the product's own."""
    target = resolve_brightness_target(CABLE1_CONFIG, {"target_luma": 52.0, "tolerance": 2.0})

    assert (target.target_luma, target.tolerance, target.locked) == (52.0, 2.0, True)


@pytest.mark.parametrize(("luma", "tolerance"), [(0.0, 1.0), (255.0, 1.0), (46.0, 0.0)])
def test_an_impossible_target_is_refused(luma, tolerance):
    with pytest.raises(StationCaptureError):
        BrightnessTarget(luma, tolerance)


# -- brightness ------------------------------------------------------------------


def test_a_normal_frame_reads_ok():
    frame = np.full((200, 300, 3), 46, dtype=np.uint8)
    frame[:4, :] = 255  # 2% clipped, as specular highlights on the line

    reading = measure_brightness(frame)

    assert reading.verdict == "ok"
    assert reading.clipped_fraction == pytest.approx(0.02)


def test_a_clipped_frame_reads_overexposed():
    frame = np.full((100, 100, 3), 120, dtype=np.uint8)
    rows = int(100 * OVEREXPOSED_CLIPPED_FRACTION) + 1
    frame[:rows, :, 1] = 255  # one channel at the top is enough to lose detail

    assert measure_brightness(frame).verdict == "overexposed"


def test_a_dark_frame_reads_too_dark():
    assert measure_brightness(np.full((50, 50, 3), 10, dtype=np.uint8)).verdict == "too_dark"


def test_an_empty_frame_is_refused():
    with pytest.raises(StationCaptureError):
        measure_brightness(np.zeros((0, 0, 3), dtype=np.uint8))


# -- the camera ------------------------------------------------------------------


class FakeCamera:
    """A camera whose frame brightness follows its exposure, like the station's."""

    def __init__(self, *, accept_exposure=True, readback=None, clears=True, exposure_max=200000.0):
        self.accept_exposure = accept_exposure
        self.readback = readback
        self.clears = clears
        self.exposure_max = exposure_max
        self.exposure = None
        self.gain = None
        self.captures = 0
        self.empty = False

    def set_exposure(self, value):
        if self.accept_exposure:
            self.exposure = value
        return self.accept_exposure

    def set_gain(self, value):
        self.gain = value
        return True

    def get_exposure(self):
        return self.readback if self.readback is not None else self.exposure

    def get_exposure_range(self):
        return {"current": self.exposure, "min": 20.0, "max": self.exposure_max}

    def get_gain(self):
        return self.gain

    def clear_image_buffer(self):
        return self.clears

    def capture_frame(self, timeout_ms=None):
        self.captures += 1
        if self.empty:
            return None
        level = min(255.0, (self.exposure or 0.0) * LUMA_PER_US)
        return np.full((8, 8, 3), level, dtype=np.uint8)


def _settings(**overrides):
    values = {"exposure_time": 51170.0, "gain": 23.0, "jpeg_quality": 95, "source": SOURCE_STATION_DEFAULT}
    values.update(overrides)
    return CaptureSettings(**values)


def _session(camera, **overrides):
    return StationCaptureSession(camera, _settings(**overrides), sleep=lambda _s: None)


def test_prepare_puts_the_camera_at_the_starting_settings():
    camera = FakeCamera()
    session = _session(camera)

    session.prepare()

    assert (camera.exposure, camera.gain) == (51170.0, 23.0)
    assert session.readback_exposure == 51170.0
    assert not session.adjusted, "no photo before the exposure is driven to a target"


def test_a_refused_exposure_stops_the_session_before_any_photo():
    session = _session(FakeCamera(accept_exposure=False))

    with pytest.raises(StationCaptureError, match="51170"):
        session.prepare()
    with pytest.raises(StationCaptureError):
        session.grab()


def test_a_camera_that_reports_another_exposure_is_not_trusted():
    camera = FakeCamera(readback=21453.0)  # still at Cable1/A's exposure

    with pytest.raises(StationCaptureError, match="21453"):
        _session(camera).prepare()


@pytest.mark.parametrize("clears", [True, False])
def test_stale_frames_are_dropped_even_after_a_buffer_clear(clears):
    """On the station the two frames after a clear were still at the old
    exposure (2026-12-18), so a clear alone does not settle the camera."""
    camera = FakeCamera(clears=clears)

    _session(camera).prepare()

    assert camera.captures == SETTLE_FRAMES


def test_an_empty_grab_is_reported_as_none_not_a_frame():
    camera = FakeCamera()
    session = _session(camera)
    session.prepare()
    camera.empty = True

    assert session.grab() is None


def test_adjusting_drives_the_exposure_to_the_target_brightness():
    """From the 51170 us default (luma 110) down to Cable1/A's target 46."""
    camera = FakeCamera()
    session = _session(camera)
    session.prepare()
    steps = []

    result = session.adjust_to(BrightnessTarget(46.0, 1.0), on_step=lambda *args: steps.append(args))

    assert result.success, result
    assert abs(result.final_luma - 46.0) <= 1.0
    assert result.exposure_time == pytest.approx(camera.exposure)
    assert 46.0 / LUMA_PER_US * 0.95 < camera.exposure < 46.0 / LUMA_PER_US * 1.05
    assert session.adjusted and session.target == BrightnessTarget(46.0, 1.0)
    assert session.settings.exposure_time == camera.exposure
    assert session.settings.source == SOURCE_BRIGHTNESS_TARGET
    assert steps, "progress is reported step by step"


def test_a_target_the_camera_cannot_reach_leaves_the_shutter_closed():
    camera = FakeCamera(exposure_max=10000.0)  # tops out near luma 21
    session = _session(camera, exposure_time=5000.0)
    session.prepare()

    result = session.adjust_to(BrightnessTarget(46.0, 1.0))

    assert not result.success
    assert not session.adjusted
    assert session.settings.source == SOURCE_STATION_DEFAULT


def test_a_failed_adjustment_closes_a_shutter_an_earlier_one_opened():
    camera = FakeCamera(exposure_max=60000.0)
    session = _session(camera)
    session.prepare()
    assert session.adjust_to(BrightnessTarget(46.0, 1.0)).success

    assert not session.adjust_to(BrightnessTarget(200.0, 1.0)).success
    assert not session.adjusted


def test_adjusting_before_prepare_is_refused():
    with pytest.raises(StationCaptureError):
        _session(FakeCamera()).adjust_to(BrightnessTarget(46.0, 1.0))


def test_a_camera_that_stops_sending_frames_while_adjusting_is_reported():
    camera = FakeCamera()
    session = _session(camera)
    session.prepare()
    camera.empty = True

    with pytest.raises(StationCaptureError, match="沒有回傳畫面"):
        session.adjust_to(BrightnessTarget(46.0, 1.0))


def test_restore_puts_back_what_the_camera_had_before():
    camera = FakeCamera()
    camera.exposure, camera.gain = 21453.0, 23.0  # Cable1/A, as inspection left it
    session = _session(camera)
    session.prepare()
    session.adjust_to(BrightnessTarget(60.0, 1.0))
    assert camera.exposure != 21453.0
    camera.captures = 0

    assert session.restore() is True
    assert (camera.exposure, camera.gain) == (21453.0, 23.0)
    assert camera.captures == SETTLE_FRAMES, "the next inspection must not get a capture-exposure frame"


def test_restore_without_knowing_the_previous_values_reports_it():
    camera = FakeCamera()
    session = _session(camera)

    assert session.restore() is False, "never prepared: nothing known to restore"

    session.prepare()  # the fake camera read back None before the first set
    assert session.previous_exposure is None
    assert session.restore() is False


def test_restore_refused_by_the_camera_reports_it():
    camera = FakeCamera()
    camera.exposure, camera.gain = 21453.0, 23.0
    session = _session(camera)
    session.prepare()
    camera.accept_exposure = False

    assert session.restore() is False


# -- the files ---------------------------------------------------------------------


def test_the_folder_is_per_product_area_and_day(tmp_path):
    folder = capture_folder(tmp_path, "DemoPCB", "A", date(2026, 12, 18))

    assert folder == tmp_path / CAPTURES_DIRNAME / "DemoPCB" / "A" / "20261218"


@pytest.mark.parametrize("product", ["", "../Result", "a/b", ".labelling"])
def test_a_name_that_is_not_one_folder_is_refused(tmp_path, product):
    with pytest.raises(StationCaptureError):
        capture_folder(tmp_path, product, "A", date(2026, 12, 18))


def test_a_capture_is_saved_like_an_inspection_original_with_its_record(tmp_path):
    # Flat channels far apart: JPEG keeps them within a few levels, a swap
    # of the first and last would move them by 190.
    frame = np.empty((48, 64, 3), dtype=np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = 30, 120, 220
    captured_at = datetime(2026, 12, 18, 10, 15, 30, 123456)

    saved = save_capture(
        frame,
        tmp_path,
        product="DemoPCB",
        area="A",
        settings=_settings(exposure_time=20910.0, source=SOURCE_BRIGHTNESS_TARGET),
        captured_at=captured_at,
        target=BrightnessTarget(46.0, 1.0),
        readback_exposure=20910.0,
        readback_gain=23.0,
    )

    assert saved.image_path.name == "DemoPCB_A_101530_123456.jpg"
    assert saved.image_path.parent == tmp_path / "captures" / "DemoPCB" / "A" / "20261218"
    data = saved.image_path.read_bytes()
    assert saved.sha256 == hashlib.sha256(data).hexdigest()
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == frame.shape
    # Same channel order in and out: the file holds the frame as the camera gave it.
    assert np.abs(decoded.astype(int) - frame.astype(int)).max() <= 4

    record = json.loads(saved.record_path.read_text(encoding="utf-8"))
    assert record["sha256"] == saved.sha256
    assert (record["target_luma"], record["target_tolerance"]) == (46.0, 1.0)
    assert record["exposure_time"] == 20910.0
    assert record["readback_exposure_time"] == 20910.0
    assert record["camera_settings_source"] == SOURCE_BRIGHTNESS_TARGET
    assert record["brightness_verdict"] == saved.brightness.verdict
    assert (record["width"], record["height"]) == (64, 48)
    assert not list(saved.image_path.parent.glob("*.tmp"))


def test_a_chinese_product_name_saves(tmp_path):
    saved = save_capture(
        np.full((8, 8, 3), 60, dtype=np.uint8),
        tmp_path,
        product="新板",
        area="A",
        settings=_settings(),
        captured_at=datetime(2026, 12, 18, 9, 0, 0),
    )

    assert saved.image_path.is_file()
    assert saved.image_path.parent.parts[-3] == "新板"


def test_a_failed_record_write_leaves_no_photo_behind(tmp_path, monkeypatch):
    import core.services.station_capture as module

    real_write = module._write_atomic

    def fail_on_record(path, data):
        if path.suffix == ".json":
            raise OSError("disk full")
        real_write(path, data)

    monkeypatch.setattr(module, "_write_atomic", fail_on_record)

    with pytest.raises(StationCaptureError, match="disk full"):
        save_capture(
            np.full((8, 8, 3), 60, dtype=np.uint8),
            tmp_path,
            product="DemoPCB",
            area="A",
            settings=_settings(),
            captured_at=datetime(2026, 12, 18, 9, 0, 0),
        )
    folder = tmp_path / "captures" / "DemoPCB" / "A" / "20261218"
    assert not list(folder.iterdir())


def test_the_job_names_its_copy_from_the_same_digest(tmp_path):
    """The record's sha256 is what new_model_job names the copy by, so a job
    image leads back to the capture it came from."""
    from core.services.new_model_job import create_new_model_job

    saved = save_capture(
        np.full((8, 8, 3), 60, dtype=np.uint8),
        tmp_path / "station",
        product="DemoPCB",
        area="A",
        settings=_settings(),
        captured_at=datetime(2026, 12, 18, 9, 0, 0),
    )
    job = create_new_model_job(
        tmp_path / "data", product="DemoPCB", area="A", class_names=["Red"], images=[saved.image_path]
    )

    assert [image.name for image in job.images()] == [f"DemoPCB_A_{saved.sha256[:16]}.jpg"]
