"""Opening 用相機拍: which settings, and the camera put back afterwards."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytestmark = pytest.mark.gui

import app.gui.camera_capture_handler as handler  # noqa: E402
from core.services.station_capture import CaptureRequest, StationCaptureError  # noqa: E402


class FakeCamera:
    is_initialized = True
    is_healthy = True


class FakeSystem:
    def __init__(self, camera):
        self.camera = camera

    def station_camera_defaults(self):
        return {"exposure_time": "51170.0000", "gain": "23.0", "jpeg_quality": 95}


class FakeController:
    def __init__(self, camera=None, *, system=True):
        self._system = FakeSystem(camera) if system else None
        self.invalidations = 0

    def has_system(self):
        return self._system is not None

    @property
    def detection_system(self):
        return self._system

    def invalidate_applied_camera_settings(self):
        self.invalidations += 1


class FakeCatalog:
    def __init__(self, root: Path):
        self.root = root

    def config_path(self, product, area, inference_type):
        return self.root / product / area / inference_type / "config.yaml"


class FakeSession:
    def __init__(self, restored=True, raises=None):
        self.restored = restored
        self.raises = raises
        self.restore_calls = 0

    def restore(self):
        self.restore_calls += 1
        if self.raises is not None:
            raise self.raises
        return self.restored


def test_camera_ready_reads_flags_only():
    assert handler.camera_ready(FakeController(FakeCamera()))
    assert not handler.camera_ready(FakeController(None))
    assert not handler.camera_ready(FakeController(system=False))
    unhealthy = FakeCamera()
    unhealthy.is_healthy = False
    assert not handler.camera_ready(FakeController(unhealthy))


def test_no_camera_refuses_before_any_window(tmp_path):
    with pytest.raises(StationCaptureError, match="相機未連線"):
        handler.run_camera_capture(
            controller=FakeController(None),
            catalog=FakeCatalog(tmp_path),
            station_data=tmp_path,
            request=CaptureRequest("DemoPCB", "A", existing_product=False),
            language="zh",
            parent=None,
        )


def test_an_existing_products_station_config_is_read(tmp_path):
    path = tmp_path / "Cable1" / "A" / "yolo" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("exposure_time: '21453.0000'\ngain: '23.0'\n", encoding="utf-8")

    assert handler._product_config(FakeCatalog(tmp_path), "Cable1", "A")["exposure_time"] == "21453.0000"
    assert handler._product_config(FakeCatalog(tmp_path), "Nothing", "A") is None


def test_an_unreadable_product_config_refuses_rather_than_guessing(tmp_path):
    path = tmp_path / "Cable1" / "A" / "yolo" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("exposure_time: [unclosed\n", encoding="utf-8")

    with pytest.raises(StationCaptureError, match="曝光"):
        handler._product_config(FakeCatalog(tmp_path), "Cable1", "A")


def test_a_restored_camera_needs_no_re_apply():
    controller = FakeController(FakeCamera())

    handler._put_camera_back(FakeSession(restored=True), controller, camera_free=True)

    assert controller.invalidations == 0


@pytest.mark.parametrize(
    ("session", "camera_free"),
    [
        (FakeSession(restored=False), True),
        (FakeSession(raises=RuntimeError("camera gone")), True),
        (FakeSession(restored=True), False),
    ],
)
def test_a_camera_not_put_back_is_re_applied_by_the_next_inspection(session, camera_free):
    controller = FakeController(FakeCamera())

    handler._put_camera_back(session, controller, camera_free=camera_free)

    assert controller.invalidations == 1
    if not camera_free:
        assert session.restore_calls == 0, "the capture thread still holds the camera"
