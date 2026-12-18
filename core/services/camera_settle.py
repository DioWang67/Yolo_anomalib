"""Letting the camera catch up after its exposure or gain changed.

The station camera free-runs: frames that were already exposing or in transfer
when a value changed still arrive afterwards, and an SDK buffer clear does not
reach them. Measured on the station 2026-12-18 (51170 <-> 21453 us, 12
switches): after a 0.1 s sleep and a clear that succeeded, the next frame was
still at the old exposure 12/12, the one after it 11/12, the third 0/12.

Three places change the exposure and then look at frames, and each had its own
settle: inspection (cleared, dropped none after a successful clear), 開線校正
and 光源校正 (slept 0.2 s, dropped one, never cleared; 5 of 12 measurements
were stale) and 用相機拍. They all settle here now.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

#: The inspection path's delay before clearing (``DetectionSystem``).
SETTLE_DELAY_SECONDS = 0.10
#: Frames dropped after every change, *even after a buffer clear*: one more
#: than was ever seen stale.
SETTLE_FRAMES = 3


def drop_stale_frames(
    camera: Any,
    *,
    delay: float = SETTLE_DELAY_SECONDS,
    frames: int = SETTLE_FRAMES,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Wait, clear the SDK buffer where supported, then drop ``frames`` frames.

    Returns:
        How many frames were actually dropped; fewer than ``frames`` means the
        camera returned nothing some of the time, which the caller may report.
    """
    if delay > 0:
        sleep(delay)
    clear_buffer = getattr(camera, "clear_image_buffer", None)
    if callable(clear_buffer):
        clear_buffer()
    dropped = 0
    for _ in range(frames):
        if camera.capture_frame() is not None:
            dropped += 1
    return dropped
