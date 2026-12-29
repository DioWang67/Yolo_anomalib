"""將不同推論後端的輸出格式化，供後續流程共用。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.exceptions import ModelInferenceError

_VERDICTS = frozenset({"PASS", "FAIL", "DETECTION_FAIL", "ERROR", "INFERENCE_ERROR"})


def _ensure_list(v, default=None):
    if v is None:
        return default or []
    if isinstance(v, list):
        return v
    return list(v)


def require_anomaly_score(value: Any) -> float:
    """Return a usable score; without one there is no verdict to give.

    Reading a missing score as 0 or comparing NaN to the threshold both come out
    as "not anomalous".
    """
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = math.nan
    if not math.isfinite(score):
        raise ModelInferenceError(f"異常分數無效，無法判定：{value!r}")
    return score


def normalize_result(
    result: dict[str, Any], inference_type: str, fallback_frame: np.ndarray
) -> dict[str, Any]:
    """Normalize backend-specific outputs into a common shape.

    Ensures presence of keys consumed by downstream pipeline/sinks:
    - status: str
    - detections: list[dict]
    - missing_items: list[str]
    - processed_image: np.ndarray
    - anomaly_score: float | None
    - output_path: str | '' (for anomalib-like)
    - ckpt_path: str | ''
    - inference_type: original name (lower)
    """
    out: dict[str, Any] = dict(result or {})
    out["inference_type"] = str(inference_type).lower()

    # Status
    reported = out.get("status") or out.get("Status")
    status = str(reported or "").strip().upper()
    if status not in _VERDICTS:
        # Finalizing recomputes the verdict from the findings, and a backend that
        # reported nothing has none, so anything but an error would become PASS.
        status = "INFERENCE_ERROR"
        out["error"] = out.get("error") or f"推論沒有回傳有效的判定：{reported!r}"
    out["status"] = status

    # Detections / missing
    out["detections"] = _ensure_list(out.get("detections"), default=[])
    out["missing_items"] = _ensure_list(out.get("missing_items"), default=[])
    out["over_items"] = _ensure_list(out.get("over_items"), default=[])
    out["unexpected_items"] = _ensure_list(out.get("unexpected_items"), default=[])

    # Processed image
    proc = out.get("processed_image")
    if proc is None or not isinstance(proc, np.ndarray):
        proc = fallback_frame
    out["processed_image"] = proc

    # Anomaly fields (for anomalib-like backends)
    anomaly_score = out.get("anomaly_score", None)
    if anomaly_score is not None:
        try:
            anomaly_score = float(anomaly_score)
        except Exception:
            anomaly_score = None
    out["anomaly_score"] = anomaly_score
    out["output_path"] = out.get("output_path", "") or ""
    out["ckpt_path"] = out.get("ckpt_path", "") or ""

    return out
