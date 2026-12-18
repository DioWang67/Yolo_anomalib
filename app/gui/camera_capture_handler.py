"""Open 用相機拍 for the 新模型 page with the station's live camera.

Resolves where the camera starts (:func:`resolve_capture_settings`) and which
brightness the photos are taken at (:func:`resolve_brightness_target`), hands
the camera to the dialog, and afterwards puts the camera back at the exposure
and gain it had, so the next inspection finds it as it left it. Only when that
is not possible is the detection system told to re-apply its own values.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt5.QtWidgets import QWidget

from app.gui.camera_capture_dialog import CameraCaptureDialog
from app.gui.panels.top_bar import scope_display_text
from core.services.model_config_editor import ModelConfigEditError, load_model_config
from core.services.station_capture import (
    CaptureRequest,
    CaptureResult,
    SavedCapture,
    StationCaptureError,
    StationCaptureSession,
    resolve_brightness_target,
    resolve_capture_settings,
    save_capture,
)

logger = logging.getLogger(__name__)


def camera_ready(controller: Any) -> bool:
    """Whether a live camera is there to take photos with (flags only, no I/O)."""
    return _live_camera(controller) is not None


def run_camera_capture(
    *,
    controller: Any,
    catalog: Any,
    station_data: str | Path,
    request: CaptureRequest,
    language: str,
    parent: QWidget | None,
) -> CaptureResult:
    """Show the capture window; return the photos it saved and their brightness.

    Raises:
        StationCaptureError: No live camera, or the settings cannot be known.
    """
    camera = _live_camera(controller)
    if camera is None:
        raise StationCaptureError("相機未連線")
    product_config = _product_config(catalog, request.product, request.area) if request.existing_product else None
    settings = resolve_capture_settings(controller.detection_system.station_camera_defaults(), product_config)
    target = resolve_brightness_target(product_config, request.recorded)
    session = StationCaptureSession(camera, settings)

    def save_frame(frame) -> SavedCapture:
        return save_capture(
            frame,
            station_data,
            product=request.product,
            area=request.area,
            settings=session.settings,
            captured_at=datetime.now(),
            target=session.target,
            readback_exposure=session.readback_exposure,
            readback_gain=session.readback_gain,
        )

    dialog: CameraCaptureDialog | None = None
    try:
        dialog = CameraCaptureDialog(
            session=session,
            save_frame=save_frame,
            target=target,
            scope_text=scope_display_text(request.product, request.area),
            locked_reason="draft" if request.recorded else "product",
            language=language,
            parent=parent,
        )
        dialog.exec_()
        photos = tuple(dialog.saved_paths)
        return CaptureResult(photos=photos, adjustment=dialog.adjustment if photos else None)
    finally:
        camera_free = dialog is None or not dialog.camera_in_use
        _put_camera_back(session, controller, camera_free=camera_free)


def _put_camera_back(session: StationCaptureSession, controller: Any, *, camera_free: bool) -> None:
    """Previous exposure and gain back on the camera, or the system re-applies its own."""
    restored = False
    if camera_free:
        try:
            restored = session.restore()
        except RuntimeError:
            logger.exception("Could not put the camera back after 用相機拍")
    if not restored:
        controller.invalidate_applied_camera_settings()


def _live_camera(controller: Any) -> Any:
    if controller is None or not controller.has_system():
        return None
    camera = getattr(controller.detection_system, "camera", None)
    if camera is None or not getattr(camera, "is_initialized", False):
        return None
    if not getattr(camera, "is_healthy", True):
        return None
    return camera


def _product_config(catalog: Any, product: str, area: str) -> dict[str, Any] | None:
    """The product's YOLO station config, or None when it has none yet."""
    path = catalog.config_path(product, area, "yolo")
    if not path.exists():
        return None
    try:
        return load_model_config(path)
    except ModelConfigEditError as exc:
        raise StationCaptureError(f"讀不到 {product}/{area} 的設定檔，不知道該用哪個曝光：{exc}") from exc
