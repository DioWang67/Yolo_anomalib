"""The ordered class names a station's deployed YOLO model was trained with.

Starting an existing product over must keep its class list and order: the
station's expected items, colour rules and the new model's comparison against
the deployed one all key on class IDs. The authoritative list is the one
baked into the deployed weights, so it is read from there rather than
reconstructed from ``expected_items``, which repeats names and loses order.
"""

from __future__ import annotations

import ast
from pathlib import Path

import yaml


def station_class_names(
    *,
    models_dir: str | Path,
    project_root: str | Path,
    product: str,
    area: str,
) -> tuple[str, ...]:
    """Class names of the model ``models/<product>/<area>/yolo/config.yaml`` runs.

    Empty when there is no such station or its weights cannot be read; the
    caller then asks for the names instead of guessing them.
    """
    station = Path(models_dir) / product / area / "yolo"
    try:
        config = yaml.safe_load((station / "config.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return ()
    weights = str(config.get("weights") or "").strip() if isinstance(config, dict) else ""
    if not weights:
        return ()
    path = Path(weights)
    candidates = [path] if path.is_absolute() else [
        Path(project_root) / path,
        Path(models_dir).parent / path,
        station / path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return read_weights_class_names(candidate)
    return ()


def read_weights_class_names(weights_path: str | Path) -> tuple[str, ...]:
    """Ordered names from an Ultralytics ONNX export's metadata; ``()`` otherwise.

    Only ONNX is read: it is what stations deploy, and its metadata is plain
    text, where reading a ``.pt`` would mean loading torch for one list.
    """
    path = Path(weights_path)
    if path.suffix.lower() != ".onnx":
        return ()
    try:
        import onnxruntime  # preloaded before Qt by GUI.py

        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        raw = session.get_modelmeta().custom_metadata_map.get("names", "")
    except Exception:  # noqa: BLE001 - an unreadable model means "ask", never a crash
        return ()
    return parse_class_names(raw)


def parse_class_names(raw: str) -> tuple[str, ...]:
    """``"{0: 'Red', 1: 'Green'}"`` (Ultralytics' format) or a list, in ID order."""
    try:
        value = ast.literal_eval(str(raw))
    except (ValueError, SyntaxError):
        return ()
    if isinstance(value, dict):
        try:
            return tuple(str(value[key]) for key in sorted(value, key=int))
        except (TypeError, ValueError):
            return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(name) for name in value)
    return ()
