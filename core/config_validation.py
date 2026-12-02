from __future__ import annotations

from pathlib import Path
from typing import Any

from core.color_baseline_contract import color_model_vocabulary
from core.path_utils import resolve_path

CUSTOM_BACKEND_PREFIX = "core.backends."
#: Checker type whose baseline carries one statistics block per color name.
_STATS_CHECKER_TYPE = "stats"


def _resolve_with_fallback(rel_path: str, model_cfg_dir: Path | None) -> Path | None:
    """Try resolve_path first, then fall back to model_cfg_dir-relative lookup."""
    resolved = resolve_path(rel_path)
    if resolved and resolved.exists():
        return resolved
    if model_cfg_dir:
        candidate = (model_cfg_dir / rel_path).resolve()
        if candidate.exists():
            return candidate
    return None


def _validate_configured_colors(
    cfg: dict[str, Any], product: str, area: str, color_model_path: Path
) -> None:
    """Reject a configured color the deployed baseline cannot score.

    The runtime folds an unscoreable color into *every* item's verdict, so one
    unknown or misspelled name in ``expected_items`` makes every board fail the
    color check for as long as it stays in the config -- and under ``warn`` as
    much as under ``strict``. Failing here costs a startup that names the color;
    failing at the first board costs a shift and looks like a camera problem.
    """
    checker_type = str(cfg.get("color_checker_type") or "").strip().casefold()
    if checker_type != _STATS_CHECKER_TYPE:
        return
    # Imported here rather than at module scope: this module is also loaded by
    # the runtime environment checks, which have no reason to pull in the image
    # stack that the station color settings depend on.
    from core.services.station_color_settings import expected_color_names

    step_options = (cfg.get("steps") or {}).get("color_check") or {}
    configured = expected_color_names(
        cfg,
        product,
        area,
        generic_classes=step_options.get("generic_classes"),
    )
    if not configured:
        return
    vocabulary = color_model_vocabulary(color_model_path)
    if vocabulary is None:
        # Unreadable, or no summary at all. The loader reports that precisely;
        # a complaint about every color would only bury it.
        return
    unknown = sorted(
        {name for name in configured if name.casefold() not in vocabulary}
    )
    if unknown:
        raise ValueError(
            f"expected_items for {product}/{area} names colors the deployed "
            f"color baseline cannot score: {', '.join(unknown)}. "
            f"Every configured color must exist in {color_model_path}, which "
            f"scores: {', '.join(sorted(vocabulary))}. Correct the name, or "
            f"rebuild the baseline with evidence for the new color before "
            f"adding it here."
        )


def validate_model_cfg(
    cfg: dict[str, Any], product: str, area: str, selected_backend: str | None = None, model_cfg_dir: Path | None = None
) -> None:
    """Validate a model-level config before any backend is built.

    Raises ValueError when a check the config switches on cannot run because
    its file is missing: YOLO weights, the color model or the anomalib
    checkpoint. A check is never switched off here so that inspection can
    carry on without it. That is what this function used to do for color and
    anomalib (spec GAP-02), and it let color-NG boards replay as PASS. Raising
    here turns the inspection into an ERROR that names the missing file.
    """
    # YOLO weights — critical, cannot proceed without
    enable_yolo = cfg.get("enable_yolo", False)
    if enable_yolo:
        weights = cfg.get("weights")
        if not weights:
            raise ValueError(
                "YOLO 'weights' is required when enable_yolo=True")
        if not _resolve_with_fallback(weights, model_cfg_dir):
            raise ValueError(f"YOLO weights not found: {weights} (checked root and {model_cfg_dir})")

    # Color model. ``color_baseline_algorithm_enforcement`` decides how strictly
    # the baseline's *algorithm* is checked once loaded; it has no say over
    # whether a missing baseline may be skipped.
    if cfg.get("enable_color_check", False):
        color_path = cfg.get("color_model_path")
        if not color_path:
            raise ValueError(
                f"enable_color_check is on for {product}/{area} but color_model_path is not set"
            )
        resolved_color_path = _resolve_with_fallback(color_path, model_cfg_dir)
        if resolved_color_path is None:
            raise ValueError(
                f"Color model not found: {color_path} (checked root and {model_cfg_dir})"
            )
        _validate_configured_colors(cfg, product, area, resolved_color_path)

    # Anomalib checkpoint.
    if cfg.get("enable_anomalib", False):
        acfg = cfg.get("anomalib_config") or {}
        models = (acfg.get("models") or {}).get(product, {})
        model_entry = models.get(area)
        if not model_entry or not model_entry.get("ckpt_path"):
            raise ValueError(
                f"enable_anomalib is on for {product}/{area} but no anomalib ckpt_path is configured"
            )
        ckpt_path = str(model_entry["ckpt_path"])
        if not _resolve_with_fallback(ckpt_path, model_cfg_dir):
            raise ValueError(
                f"Anomalib checkpoint not found: {ckpt_path} (checked root and {model_cfg_dir})"
            )

    # Custom backend (when a non-builtin type is selected)
    if selected_backend:
        name = str(selected_backend).lower().strip()
        if name not in ("yolo", "anomalib"):
            backs = cfg.get("backends") or {}
            spec = backs.get(name) if isinstance(backs, dict) else None
            if not spec:
                raise ValueError(
                    f"Custom backend '{name}' not configured under backends"
                )
            if not spec.get("class_path"):
                raise ValueError(
                    f"Custom backend '{name}' missing class_path in backends"
                )
            if not bool(cfg.get("enable_custom_backends", False)):
                raise ValueError(
                    f"Custom backend '{name}' requires enable_custom_backends=True"
                )
            class_path = str(spec.get("class_path"))
            if not class_path.startswith(CUSTOM_BACKEND_PREFIX):
                raise ValueError(
                    "Custom backend class_path must start with "
                    f"'{CUSTOM_BACKEND_PREFIX}'"
                )
