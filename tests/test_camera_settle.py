"""The one settle every exposure change goes through: inspection, line start, 用相機拍."""

from __future__ import annotations

import numpy as np

from core.services.camera_settle import SETTLE_DELAY_SECONDS, SETTLE_FRAMES, drop_stale_frames


class Camera:
    def __init__(self, frames=None, *, clears=True):
        self.frames = list(frames) if frames is not None else None
        self.clears = clears
        self.cleared = 0
        self.captures = 0

    def clear_image_buffer(self):
        self.cleared += 1
        return self.clears

    def capture_frame(self, timeout_ms=None):
        self.captures += 1
        if self.frames is None:
            return np.zeros((2, 2, 3), dtype=np.uint8)
        return self.frames.pop(0) if self.frames else None


def test_three_frames_are_dropped_after_a_clear_that_succeeded():
    """Measured on the station 2026-12-18: two frames still came at the old
    exposure after a successful clear, so a clear is never enough by itself."""
    assert SETTLE_FRAMES == 3
    sleeps = []
    camera = Camera()

    dropped = drop_stale_frames(camera, sleep=sleeps.append)

    assert sleeps == [SETTLE_DELAY_SECONDS]
    assert camera.cleared == 1
    assert camera.captures == dropped == SETTLE_FRAMES


def test_a_camera_without_a_buffer_clear_still_drops_its_frames():
    class NoClear:
        captures = 0

        def capture_frame(self, timeout_ms=None):
            self.captures += 1
            return np.zeros((2, 2, 3), dtype=np.uint8)

    camera = NoClear()

    assert drop_stale_frames(camera, sleep=lambda _s: None) == SETTLE_FRAMES
    assert camera.captures == SETTLE_FRAMES


def test_empty_grabs_are_counted_so_the_caller_can_report_them():
    camera = Camera(frames=[np.zeros((2, 2, 3), dtype=np.uint8)])

    assert drop_stale_frames(camera, sleep=lambda _s: None) == 1
    assert camera.captures == SETTLE_FRAMES


def test_the_line_starts_longer_delay_is_kept():
    sleeps = []

    drop_stale_frames(Camera(), delay=0.2, sleep=sleeps.append)

    assert sleeps == [0.2]


def test_no_delay_means_no_sleep():
    sleeps = []

    drop_stale_frames(Camera(), delay=0.0, sleep=sleeps.append)

    assert sleeps == []
