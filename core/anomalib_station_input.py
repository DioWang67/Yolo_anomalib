"""What the station feeds an Anomalib model, and the refusal when a model expects otherwise.

``AnomalibInferenceModel.infer`` never hands Anomalib the camera frame. It
letterboxes the frame to ``config.imgsz`` (``ImageUtils.letterbox``,
INTER_AREA) with black bars, writes the result as a JPEG and lets Anomalib read
that file. A model trained on any other picture scores it on a different scale:
on 2026-12-02 a Cable1/A model trained on raw 3072x2048 frames scored every
replayed frame 1.0, and the PCBA1/B package in this repository, trained on YOLO
split images, scores every raw camera frame near 1.0 (spec GAP-19).

Yolo11_auto_train 0.5.0 trains on this same input and records it in the
compatibility stamp as ``input_transform``. The station compares that record
with :func:`station_input_transform` and refuses any model whose record is
missing or different. The repositories never import each other; the
description here is a deliberate copy of the training side's
``STATION_INPUT_TRANSFORM``, pinned by ``tests/test_anomalib_station_input.py``.

This module imports neither torch nor Anomalib, so the GUI, the model manager
and the build check can use it without loading the Anomalib stack.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: Bars painted around the letterboxed frame (RGB order, as passed to letterbox).
STATION_INPUT_FILL: tuple[int, int, int] = (0, 0, 0)

_KIND = "letterbox_jpeg"
_VERSION = 1
_INTERPOLATION = "area"  # ImageUtils.letterbox resizes with cv2.INTER_AREA
_ENCODING = "jpeg"  # infer() writes the letterboxed frame to a .jpg file


class AnomalibInputMismatch(ValueError):
    """The model was trained on a different picture than the station feeds it."""


def station_input_transform(imgsz: Sequence[int]) -> dict[str, Any]:
    """Describe the picture ``AnomalibInferenceModel.infer`` gives Anomalib.

    Args:
        imgsz: ``DetectionConfig.imgsz``. infer() passes it to
            ``ImageUtils.letterbox`` unchanged, which reads it as (height, width).

    Returns:
        The same fields, in the same units, that Yolo11_auto_train records as
        ``input_transform``.
    """
    height, width = (int(v) for v in imgsz)
    return {
        "kind": _KIND,
        "version": _VERSION,
        "size": [height, width],
        "fill": list(STATION_INPUT_FILL),
        "interpolation": _INTERPOLATION,
        "encoding": _ENCODING,
    }


def check_input_transform(stamp: Any, station_input: Mapping[str, Any]) -> None:
    """Refuse a model whose stamp does not record the station's input.

    Raises:
        AnomalibInputMismatch: The stamp has no ``input_transform`` (the model
            was packaged before Yolo11_auto_train 0.5.0, or by hand), or it
            records a different picture than ``station_input``.
    """
    recorded = stamp.get("input_transform") if isinstance(stamp, Mapping) else None
    if not isinstance(recorded, Mapping):
        raise AnomalibInputMismatch(
            "The model's compatibility stamp has no input_transform, so nothing shows it "
            "was trained on what this station feeds it "
            f"({_describe(station_input)}). Models trained on other pictures score every "
            "station frame near 1.0. Retrain it with Yolo11_auto_train 0.5.0 or later, "
            "which trains on the station's input, and deploy the new package."
        )
    differences = [
        f"{key}: trained on {recorded.get(key)!r}, station feeds {station_input.get(key)!r}"
        for key in sorted(set(recorded) | set(station_input))
        if recorded.get(key) != station_input.get(key)
    ]
    if differences:
        raise AnomalibInputMismatch(
            "The model was trained on a different picture than this station feeds it ("
            + "; ".join(differences)
            + "). Retrain it on the station's input, or change the station's imgsz back."
        )


def _describe(transform: Mapping[str, Any]) -> str:
    size = transform.get("size") or ["?", "?"]
    return (
        f"{transform.get('kind')} {size[0]}x{size[1]}, fill {transform.get('fill')}, "
        f"{transform.get('interpolation')}, {transform.get('encoding')}"
    )
