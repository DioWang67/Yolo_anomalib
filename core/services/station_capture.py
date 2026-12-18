"""Photos for a new model, taken with the station camera and not inspected.

The 新模型 page could only pick images from disk, so a product the station had
never run needed its photos taken some other way first. This takes them at the
station, through the camera the product will later be inspected with.

**The photos are taken at the brightness the product will be inspected at.**
開線校正 drives the exposure to a product's target brightness (full-frame mean
luma) at every line start, and a product without a target is held until an
engineer records one. For a new product that used to happen at its first line
start, after its photos were taken: taken at the 51170 us station default the
Cable1 board read luma 110 and clipped 17%, while Cable1/A's own target is 46.
The model would learn one brightness and be inspected at another.

So the target comes first. A capture session drives the exposure to the target
on the board in the fixture (:meth:`StationCaptureSession.adjust_to`, the same
controller 開線校正 uses), and only then takes photos, all at that one exposure,
as an inspection keeps one exposure after its line start. The target is the
product's own when its station config records one, the draft's when earlier
photos fixed it, and :data:`DEFAULT_TARGET_LUMA` otherwise. The new-model job
records it, and the deployed product's config is given it (see
:func:`core.services.new_model_job.apply_station_calibration`), so the first
line start calibrates to the same brightness instead of holding the line.

The camera is set explicitly and read back: it keeps whatever the last product
set (Cable1/A ~21450 us against the 51170 us default on 2026-12-18).

**Saved like an inspection original**: the frame exactly as
``CameraController.capture_frame`` returns it (its channel contract included),
JPEG at the station's ``jpeg_quality``. Captures and production originals can
then share one training set. Each photo gets a sidecar recording the target,
exposure, gain and brightness it was taken at, and the file's SHA-256, which the
new-model job uses to name its copy::

    <station_data>/captures/<product>/<area>/<YYYYMMDD>/
        <product>_<area>_<HHMMSS_ffffff>.jpg
        <product>_<area>_<HHMMSS_ffffff>.json

Nothing here writes to Result, the inspection history or the shift counts.
No Qt here; :mod:`app.gui.camera_capture_dialog` drives it.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from core._version import __version__
from core.services.auto_calibrator import (
    AutoCalibrator,
    CalibrationTarget,
    HardwareState,
    drive_calibration,
    measure_luma,
)
from core.services.new_model_job import NewModelJobError, validate_segment

CAPTURES_DIRNAME = "captures"
SOURCE_PRODUCT_CONFIG = "product_config"
SOURCE_STATION_DEFAULT = "station_default"
SOURCE_BRIGHTNESS_TARGET = "brightness_target"

#: Cable1/A's line-start target and band, the only target this station has
#: validated (2026-12-18). A new product starts from it; the engineer may
#: change it before the first photo.
DEFAULT_TARGET_LUMA = 46.0
DEFAULT_TARGET_TOLERANCE = 1.0
#: The line start's own cap (``CalibrationSession.run_auto``).
MAX_ADJUST_ITERATIONS = 20
#: Empty grabs tolerated while measuring one adjustment step.
MEASURE_ATTEMPTS = 3

#: A pixel whose brightest channel reaches this has lost its detail.
CLIPPED_LEVEL = 250
#: Full-resolution Cable1/A PASS originals since 2026-11-30 clip 2.1-2.2% of
#: their pixels (specular highlights) at a mean luma of ~46; the over-bright
#: failures among them clip 14% at ~97. 8% stays clear of both.
OVEREXPOSED_CLIPPED_FRACTION = 0.08
#: The same PASS set never fell below a mean luma of 44.
TOO_DARK_MEAN_LUMA = 20.0
#: How far the camera's read-back exposure may sit from the request; the SDK
#: rounds to its own step, which is far finer than this.
EXPOSURE_READBACK_TOLERANCE = 0.02
SETTLE_DELAY_SECONDS = 0.10
#: Frames dropped after every exposure change, *even after a buffer clear*, as
#: inspection does since 2.1.3. Measured on this station 2026-12-18 (51170 <->
#: 21453 us, 12 switches): after 0.1 s and a clear that succeeded, the next
#: frame was still at the old exposure 12/12, the one after it 11/12, the third
#: 0/12. The camera free-runs, so a frame already exposing when the value
#: changed arrives after the clear. Three: one more than was ever seen stale.
SETTLE_FRAMES = 3


class StationCaptureError(RuntimeError):
    """The camera or the disk cannot produce a capture that can be trusted."""


@dataclass(frozen=True)
class CaptureSettings:
    """What a capture is taken and saved with."""

    exposure_time: float
    gain: float
    jpeg_quality: int
    #: ``brightness_target`` once the exposure was driven to a target;
    #: before that ``product_config`` or ``station_default``, the starting point.
    source: str


@dataclass(frozen=True)
class BrightnessTarget:
    """The full-frame mean luma the photos are taken at, and its band."""

    target_luma: float
    tolerance: float
    #: Recorded already (the product's config or the draft's earlier photos);
    #: changing it here would split one product's photos or its line start.
    locked: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < float(self.target_luma) < 255.0:
            raise StationCaptureError(f"目標亮度必須在 0 到 255 之間：{self.target_luma}")
        if float(self.tolerance) <= 0.0:
            raise StationCaptureError(f"亮度容許誤差必須大於 0：{self.tolerance}")


@dataclass(frozen=True)
class ExposureAdjustment:
    """How driving the exposure to a target went."""

    success: bool
    reason: str
    target: BrightnessTarget
    exposure_time: float
    gain: float
    final_luma: float
    iterations: int


@dataclass(frozen=True)
class CaptureRequest:
    """Whom the photos are for, as the 新模型 page knows it."""

    product: str
    area: str
    existing_product: bool
    #: The draft's recorded station calibration (``new_model_job``), which
    #: fixes the target for every later session of the same job.
    recorded: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class CaptureResult:
    """What one capture session produced."""

    photos: tuple[Path, ...]
    #: The adjustment the photos were taken at; ``None`` when none was taken.
    adjustment: ExposureAdjustment | None = None


@dataclass(frozen=True)
class BrightnessReading:
    """Mean luma and the share of pixels driven to the top of the range."""

    mean_luma: float
    clipped_fraction: float

    @property
    def verdict(self) -> str:
        if self.clipped_fraction >= OVEREXPOSED_CLIPPED_FRACTION:
            return "overexposed"
        if self.mean_luma < TOO_DARK_MEAN_LUMA:
            return "too_dark"
        return "ok"


@dataclass(frozen=True)
class SavedCapture:
    image_path: Path
    record_path: Path
    sha256: str
    brightness: BrightnessReading


class CaptureCamera(Protocol):
    """The part of ``CameraController`` a capture session uses."""

    def capture_frame(self, timeout_ms: int | None = None) -> np.ndarray | None: ...
    def set_exposure(self, exposure_time: float) -> bool: ...
    def set_gain(self, gain: float) -> bool: ...
    def get_exposure(self) -> float | None: ...
    def get_exposure_range(self) -> dict | None: ...


# -- what to capture with -----------------------------------------------------------


def resolve_capture_settings(
    station_defaults: Mapping[str, Any],
    product_config: Mapping[str, Any] | None,
) -> CaptureSettings:
    """Where the camera starts: the product's exposure and gain, else the station's.

    The product's station config wins key by key over the global one, as it
    does when the station loads the model. The exposure is only the starting
    point for :meth:`StationCaptureSession.adjust_to`; the gain is kept.
    """
    merged = dict(station_defaults)
    from_product = False
    for key in ("exposure_time", "gain", "jpeg_quality"):
        if product_config is not None and product_config.get(key) not in (None, ""):
            merged[key] = product_config[key]
            from_product = from_product or key != "jpeg_quality"
    exposure = _number(merged.get("exposure_time"), "exposure_time")
    gain = _number(merged.get("gain"), "gain")
    if exposure <= 0:
        raise StationCaptureError(f"曝光時間必須大於 0：{exposure}")
    if gain < 0:
        raise StationCaptureError(f"增益不可小於 0：{gain}")
    quality = int(_number(merged.get("jpeg_quality", 95), "jpeg_quality"))
    return CaptureSettings(
        exposure_time=exposure,
        gain=gain,
        jpeg_quality=max(1, min(100, quality)),
        source=SOURCE_PRODUCT_CONFIG if from_product else SOURCE_STATION_DEFAULT,
    )


def resolve_brightness_target(
    product_config: Mapping[str, Any] | None,
    recorded: Mapping[str, Any] | None = None,
) -> BrightnessTarget:
    """The target the photos are taken at, and whether it may still change.

    A draft whose earlier photos fixed a target keeps it, so one job's photos
    share a brightness. Otherwise the product's recorded line-start target,
    which inspection calibrates to. Otherwise :data:`DEFAULT_TARGET_LUMA`,
    editable until the first photo.
    """
    for source in (recorded, _calibration_block(product_config)):
        if source and source.get("target_luma") is not None:
            return BrightnessTarget(
                target_luma=_number(source["target_luma"], "target_luma"),
                tolerance=_number(source.get("tolerance", DEFAULT_TARGET_TOLERANCE), "tolerance"),
                locked=True,
            )
    return BrightnessTarget(DEFAULT_TARGET_LUMA, DEFAULT_TARGET_TOLERANCE)


def _calibration_block(product_config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    block = (product_config or {}).get("calibration")
    return block if isinstance(block, Mapping) else None


def _number(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise StationCaptureError(f"設定值 {name} 不是數字：{value!r}") from exc


# -- brightness ---------------------------------------------------------------------


def measure_brightness(frame: np.ndarray, *, step: int = 1) -> BrightnessReading:
    """Mean luma (as 光源校正 measures it) and the clipped-pixel share.

    ``step`` samples every n-th row and column; the live preview uses it to
    keep a 6-megapixel frame cheap, saved captures measure every pixel.
    """
    if frame is None or frame.ndim not in (2, 3) or frame.size == 0:
        raise StationCaptureError("畫面是空的或格式不對")
    sampled = frame[::step, ::step] if step > 1 else frame
    peak = sampled if sampled.ndim == 2 else sampled.max(axis=2)
    clipped = float(np.count_nonzero(peak >= CLIPPED_LEVEL)) / float(peak.size)
    return BrightnessReading(mean_luma=float(measure_luma(sampled)), clipped_fraction=clipped)


# -- the camera ---------------------------------------------------------------------


class StationCaptureSession:
    """Puts the camera at the capture settings, drives it to a target, puts it back.

    It drives the camera behind ``DetectionSystem``'s back, like
    ``CalibrationSession``; :meth:`restore` puts the previous exposure and gain
    back, so the next inspection finds the camera as it left it.
    """

    def __init__(
        self,
        camera: CaptureCamera,
        settings: CaptureSettings,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._camera = camera
        self.settings = settings
        self._sleep = sleep
        self._prepared = False
        #: The target the exposure was last driven to; ``None`` until then.
        self.target: BrightnessTarget | None = None
        #: What the camera held before this session changed it.
        self.previous_exposure: float | None = None
        self.previous_gain: float | None = None
        #: What the camera reported after the settings were applied.
        self.readback_exposure: float | None = None
        self.readback_gain: float | None = None

    @property
    def adjusted(self) -> bool:
        """Whether photos may be taken: the exposure sits at a target."""
        return self.target is not None

    def prepare(self) -> None:
        """Apply the starting exposure and gain, check they held, drop stale frames.

        Raises:
            StationCaptureError: The camera refused a value or reports another.
        """
        settings = self.settings
        self.previous_exposure = _read_optional(self._camera, "get_exposure")
        self.previous_gain = _read_optional(self._camera, "get_gain")
        self._apply_exposure(settings.exposure_time)
        if not self._camera.set_gain(settings.gain):
            raise StationCaptureError(f"相機拒絕增益設定 {settings.gain:g}")
        self.readback_gain = _read_optional(self._camera, "get_gain")
        self._settle()
        self._prepared = True

    def adjust_to(
        self,
        target: BrightnessTarget,
        *,
        on_step: Callable[[int, Any, float, float], None] | None = None,
    ) -> ExposureAdjustment:
        """Drive the exposure until the full-frame luma sits in the target's band.

        The controller and its loop are 開線校正's; only the settle differs
        (buffer clear and three dropped frames, see :data:`SETTLE_FRAMES`).
        Photos are refused until this has succeeded.

        Raises:
            StationCaptureError: The camera refused an exposure, reports another,
                or stopped returning frames.
        """
        if not self._prepared:
            raise StationCaptureError("相機尚未套用拍照設定")
        self.target = None
        outcome = drive_calibration(
            AutoCalibrator(CalibrationTarget(target_luma=target.target_luma, tolerance=target.tolerance)),
            measure_fn=self._measure_luma,
            read_state_fn=self._read_state,
            apply_fn=lambda exposure, _led: self._apply_exposure(exposure),
            settle_fn=self._settle,
            max_iterations=MAX_ADJUST_ITERATIONS,
            on_step=on_step,
        )
        exposure = _read_optional(self._camera, "get_exposure") or float(outcome.final_exposure)
        if outcome.success:
            self.settings = replace(self.settings, exposure_time=exposure, source=SOURCE_BRIGHTNESS_TARGET)
            self.target = target
        return ExposureAdjustment(
            success=bool(outcome.success),
            reason=str(outcome.reason.value),
            target=target,
            exposure_time=exposure,
            gain=self.settings.gain,
            final_luma=float(outcome.final_luma),
            iterations=int(outcome.iterations),
        )

    def grab(self) -> np.ndarray | None:
        """One frame, or ``None`` when the camera returned nothing this time."""
        if not self._prepared:
            raise StationCaptureError("相機尚未套用拍照設定")
        frame = self._camera.capture_frame()
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        return frame

    def restore(self) -> bool:
        """Put back the exposure and gain the camera had before :meth:`prepare`.

        Returns:
            False when they were never read or the camera refused them; the
            caller must then make the next inspection apply its own.
        """
        if self.previous_exposure is None or self.previous_gain is None:
            return False
        if not self._camera.set_exposure(self.previous_exposure):
            return False
        if not self._camera.set_gain(self.previous_gain):
            return False
        self._settle()
        return True

    def _apply_exposure(self, exposure: float) -> None:
        if not self._camera.set_exposure(float(exposure)):
            raise StationCaptureError(f"相機拒絕曝光設定 {float(exposure):g} µs")
        readback = _read_optional(self._camera, "get_exposure")
        if readback is not None and abs(readback - exposure) / exposure > EXPOSURE_READBACK_TOLERANCE:
            raise StationCaptureError(f"相機曝光是 {readback:g} µs，不是要求的 {float(exposure):g} µs")
        self.readback_exposure = readback

    def _measure_luma(self) -> float:
        for _ in range(MEASURE_ATTEMPTS):
            frame = self.grab()
            if frame is not None:
                return float(measure_luma(frame))
        raise StationCaptureError(f"相機連續 {MEASURE_ATTEMPTS} 次沒有回傳畫面")

    def _read_state(self) -> HardwareState:
        exposure = _read_optional(self._camera, "get_exposure")
        bounds = self._camera.get_exposure_range() if hasattr(self._camera, "get_exposure_range") else None
        if exposure is None or not bounds:
            raise StationCaptureError("讀不到相機的曝光與可調範圍")
        return HardwareState(
            exposure=exposure,
            exposure_min=float(bounds.get("min", exposure)),
            exposure_max=float(bounds.get("max", exposure)),
        )

    def _settle(self) -> None:
        self._sleep(SETTLE_DELAY_SECONDS)
        clear_buffer = getattr(self._camera, "clear_image_buffer", None)
        if callable(clear_buffer):
            clear_buffer()
        for _ in range(SETTLE_FRAMES):
            self._camera.capture_frame()


def _read_optional(camera: object, method: str) -> float | None:
    reader = getattr(camera, method, None)
    if not callable(reader):
        return None
    value = reader()
    return None if value is None else float(value)


# -- the files ----------------------------------------------------------------------


def capture_folder(station_data: str | Path, product: str, area: str, day: date) -> Path:
    """Where one day's captures for one product/area go."""
    try:
        product = validate_segment(product, "產品名稱")
        area = validate_segment(area, "工位")
    except NewModelJobError as exc:
        raise StationCaptureError(str(exc)) from exc
    return Path(station_data) / CAPTURES_DIRNAME / product / area / day.strftime("%Y%m%d")


def save_capture(
    frame: np.ndarray,
    station_data: str | Path,
    *,
    product: str,
    area: str,
    settings: CaptureSettings,
    captured_at: datetime,
    target: BrightnessTarget | None = None,
    readback_exposure: float | None = None,
    readback_gain: float | None = None,
) -> SavedCapture:
    """Write the frame as JPEG plus its sidecar; both appear whole or not at all."""
    folder = capture_folder(station_data, product, area, captured_at.date())
    brightness = measure_brightness(frame)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), settings.jpeg_quality])
    if not ok:
        raise StationCaptureError("照片編碼失敗")
    data = encoded.tobytes()
    digest = hashlib.sha256(data).hexdigest()
    stem = f"{product}_{area}_{captured_at:%H%M%S_%f}"
    image_path = folder / f"{stem}.jpg"
    record_path = folder / f"{stem}.json"
    record = {
        "schema_version": 1,
        "kind": "station_capture",
        "product": product,
        "area": area,
        "captured_at": captured_at.astimezone().isoformat(),
        "image": image_path.name,
        "sha256": digest,
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "target_luma": None if target is None else target.target_luma,
        "target_tolerance": None if target is None else target.tolerance,
        "exposure_time": settings.exposure_time,
        "gain": settings.gain,
        "camera_settings_source": settings.source,
        "readback_exposure_time": readback_exposure,
        "readback_gain": readback_gain,
        "jpeg_quality": settings.jpeg_quality,
        "mean_luma": round(brightness.mean_luma, 2),
        "clipped_fraction": round(brightness.clipped_fraction, 5),
        "brightness_verdict": brightness.verdict,
        "app_version": __version__,
    }
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if image_path.exists():
            raise StationCaptureError(f"照片檔已存在：{image_path}")
        _write_atomic(image_path, data)
        _write_atomic(record_path, json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8"))
    except OSError as exc:
        image_path.unlink(missing_ok=True)
        raise StationCaptureError(f"無法寫入照片：{exc}") from exc
    return SavedCapture(image_path=image_path, record_path=record_path, sha256=digest, brightness=brightness)


def _write_atomic(path: Path, data: bytes) -> None:
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
