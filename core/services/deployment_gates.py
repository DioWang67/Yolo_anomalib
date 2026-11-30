"""Read the deploy gates a retrain passed, from its deployment manifest.

The training project runs six gates before it deploys. Only a successful
deploy leaves their evidence behind, in ``deployment_manifest.yaml``: a failed
gate is reported as free text in the job's ``status.json`` and its numbers stay
in the training run directory. So this module describes what a *deployed*
model passed, and says "not recorded" for anything the manifest does not
carry — notably the evaluation thresholds and the current model's evaluation
metrics, which are never copied into it (SYSTEM_SPEC GAP-12).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.services.deployment_liveness import DEPLOYMENT_MANIFEST_NAME

_YOLO = "yolo"

#: Metric keys shown per gate, in display order.
EVALUATION_KEYS = ("precision", "recall", "map50", "map50_95")
POSITION_KEYS = ("ng_recall", "ok_false_reject_rate")
ACCEPTANCE_KEYS = ("fn", "fp")


@dataclass(frozen=True)
class GateEvidence:
    """One gate as the manifest records it.

    ``passed`` is ``None`` when the gate was not required or its outcome was
    not recorded; the screen must say so rather than show a tick.
    """

    key: str
    passed: bool | None
    current: tuple[tuple[str, float], ...] = ()
    candidate: tuple[tuple[str, float], ...] = ()
    detail: str = ""


def read_deployment_manifest(models_root: str | Path, product: str, area: str) -> Mapping[str, Any] | None:
    """The scope's manifest, or ``None`` when nothing was deployed there."""
    path = Path(models_root) / product / area / _YOLO / DEPLOYMENT_MANIFEST_NAME
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is not a mapping")
    return payload


def summarize_deployment_gates(manifest: Mapping[str, Any]) -> tuple[GateEvidence, ...]:
    """The six deploy gates, in the order the training project runs them."""
    verification = manifest.get("runtime_pair_verification")
    max_error = (
        _number(verification.get("max_abs_error"))
        if isinstance(verification, Mapping)
        else None
    )
    # Absent is "not recorded"; only an explicit False means "not required".
    position_required = manifest.get("position_gate_required")
    if position_required is False:
        position = GateEvidence("position", None, detail="not_required")
    else:
        position = GateEvidence(
            "position",
            _flag(manifest.get("position_gate_passed")) if position_required else None,
            current=_metrics(manifest.get("position_baseline_metrics"), POSITION_KEYS),
            candidate=_metrics(manifest.get("position_metrics"), POSITION_KEYS),
        )
    return (
        GateEvidence(
            "evaluation",
            _flag(manifest.get("evaluation_gate_passed")),
            candidate=_metrics(manifest.get("evaluation_metrics"), EVALUATION_KEYS),
        ),
        position,
        GateEvidence(
            "runtime_provenance",
            True if manifest.get("training_weight_sha256") else None,
        ),
        GateEvidence(
            "runtime_match",
            _flag(manifest.get("runtime_pair_verified")),
            candidate=(("max_abs_error", max_error),) if max_error is not None else (),
        ),
        GateEvidence(
            "acceptance",
            _flag(manifest.get("model_acceptance_gate_passed")),
            current=_metrics(manifest.get("model_acceptance_baseline_metrics"), ACCEPTANCE_KEYS),
            candidate=_metrics(manifest.get("model_acceptance_metrics"), ACCEPTANCE_KEYS),
        ),
        GateEvidence(
            "color_model",
            True if manifest.get("color_model_sha256") else None,
            detail=Path(str(manifest.get("color_model_file") or "")).name,
        ),
    )


def _flag(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _metrics(payload: object, keys: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
    if not isinstance(payload, Mapping):
        return ()
    values: list[tuple[str, float]] = []
    for key in keys:
        number = _number(payload.get(key))
        if number is not None:
            values.append((key, number))
    return tuple(values)
